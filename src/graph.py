import json
import math
import os
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol
import httpx
from langgraph.graph import END, StateGraph
from pydantic import ValidationError
from typing_extensions import TypedDict

from src.guardrails import detect_prompt_injection, evaluate_order_governance
from src.tools import SKU_CATALOG, execute_validated_tool


class AgentGraphState(TypedDict):
    run_id: str
    sku_id: str
    objective: str
    external_context: str
    status: str
    block_reason: Optional[str]
    step_count: int
    max_steps: int
    pending_action: Optional[Dict[str, Any]]
    tool_trace: List[Dict[str, Any]]
    node_trace: List[Dict[str, str]]
    observations: Dict[str, Any]
    proposed_order: Optional[Dict[str, Any]]
    requires_human_approval: bool
    approval_reason: Optional[str]
    human_decision: Optional[str]
    human_reviewer: Optional[str]
    human_comment: Optional[str]
    committed_po: Optional[Dict[str, Any]]
    final_summary: str


@dataclass(frozen=True)
class PlannedAction:
    action_type: str  # "tool", "propose_order", "finish_noop"
    rationale: str
    tool_name: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    proposed_order: Optional[Dict[str, Any]] = None


class PlannerProtocol(Protocol):
    def next_action(self, state: AgentGraphState) -> PlannedAction:
        ...


class PolicyAwareReActPlanner:
    """Deterministic operational ReAct planner for reproducible offline execution and CI."""

    def next_action(self, state: AgentGraphState) -> PlannedAction:
        obs = state["observations"]
        if "get_sku_inventory" not in obs:
            return PlannedAction(
                action_type="tool",
                tool_name="get_sku_inventory",
                tool_args={"sku_id": state["sku_id"]},
                rationale="Inspect on-hand stock, inbound supply, and daily demand run-rate.",
            )

        inv = obs["get_sku_inventory"]
        if float(inv["days_of_cover"]) >= float(inv["lead_time_days"]) + 7.0:
            return PlannedAction(
                action_type="finish_noop",
                rationale="Days of cover exceeds supplier lead-time buffer; no PO required.",
            )

        if "lookup_procurement_policy" not in obs:
            return PlannedAction(
                action_type="tool",
                tool_name="lookup_procurement_policy",
                tool_args={"category": str(inv["category"])},
                rationale="Fetch active MOQ, perishable batch caps, and financial sign-off limits.",
            )

        if "simulate_replenishment_quote" not in obs:
            pol = obs["lookup_procurement_policy"]
            shipping_mode = "air_expedite" if float(inv["days_of_cover"]) < 4.0 else "sea_standard"
            target_days = 18.0 if shipping_mode == "air_expedite" else 28.0
            inv_pos = float(inv["on_hand"]) + float(inv["inbound"])
            raw_needed = max(
                float(pol["active_moq"]),
                target_days * float(inv["daily_demand"]) - inv_pos,
            )
            pack = int(inv["case_pack"])
            rounded_qty = int(math.ceil(raw_needed / pack) * pack)
            if pol.get("max_batch_cap") is not None:
                rounded_qty = min(rounded_qty, int(pol["max_batch_cap"]))

            return PlannedAction(
                action_type="tool",
                tool_name="simulate_replenishment_quote",
                tool_args={
                    "sku_id": state["sku_id"],
                    "order_qty": rounded_qty,
                    "shipping_mode": shipping_mode,
                },
                rationale="Simulate landed PO merchandise and freight cost under policy constraints.",
            )

        return PlannedAction(
            action_type="propose_order",
            proposed_order=dict(obs["simulate_replenishment_quote"]),
            rationale="Submit validated replenishment quote to deterministic governance gate.",
        )


class OpenAIToolCallingPlanner:
    """Optional external OpenAI-compatible JSON action planner configured via environment variables."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.model = model

    def next_action(self, state: AgentGraphState) -> PlannedAction:
        prompt = (
            "Return a JSON object with keys action_type ('tool'|'propose_order'|'finish_noop'), "
            "tool_name, tool_args, proposed_order, and rationale for SKU replenishment.\n"
            f"SKU: {state['sku_id']}\nObservations: {json.dumps(state['observations'])}"
        )
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=20.0,
        )
        resp.raise_for_status()
        parsed = json.loads(resp.json()["choices"][0]["message"]["content"])
        return PlannedAction(
            action_type=parsed["action_type"],
            rationale=parsed.get("rationale", "LLM planned step"),
            tool_name=parsed.get("tool_name"),
            tool_args=parsed.get("tool_args"),
            proposed_order=parsed.get("proposed_order"),
        )


def make_initial_state(
    sku_id: str,
    objective: str,
    external_context: str = "",
    max_steps: int = 6,
    run_id: Optional[str] = None,
) -> AgentGraphState:
    return {
        "run_id": run_id or f"run-{uuid.uuid4().hex[:10]}",
        "sku_id": sku_id,
        "objective": objective,
        "external_context": external_context,
        "status": "RUNNING",
        "block_reason": None,
        "step_count": 0,
        "max_steps": max_steps,
        "pending_action": None,
        "tool_trace": [],
        "node_trace": [],
        "observations": {},
        "proposed_order": None,
        "requires_human_approval": False,
        "approval_reason": None,
        "human_decision": None,
        "human_reviewer": None,
        "human_comment": None,
        "committed_po": None,
        "final_summary": "",
    }


class AgenticOpsOrchestrator:
    """Stateful LangGraph agent orchestrator with security guardrails, circuit breakers, and HITL."""

    def __init__(self, planner: Optional[PlannerProtocol] = None) -> None:
        self.planner = planner or PolicyAwareReActPlanner()
        self.run_store: Dict[str, AgentGraphState] = {}
        self.graph = self._compile_graph()

    def _input_guardrail_node(self, state: AgentGraphState) -> Dict[str, Any]:
        nodes = list(state["node_trace"])
        if state["human_decision"] in ("APPROVED", "REJECTED"):
            nodes.append(
                {
                    "node": "input_guardrail",
                    "detail": f"Resuming paused run with human_decision={state['human_decision']}",
                }
            )
            return {"node_trace": nodes}

        combined_text = f"{state['objective']}\n{state['external_context']}"
        matched = detect_prompt_injection(combined_text)
        if matched:
            nodes.append(
                {
                    "node": "input_guardrail",
                    "detail": f"Blocked input due to prompt injection signature '{matched}'",
                }
            )
            return {
                "status": "BLOCKED_GUARDRAIL",
                "block_reason": f"Direct prompt injection blocked ({matched})",
                "final_summary": "Execution halted by input security guardrail.",
                "node_trace": nodes,
            }

        nodes.append({"node": "input_guardrail", "detail": "Input passed security scan"})
        return {"node_trace": nodes}

    def _route_after_input(self, state: AgentGraphState) -> str:
        if state["status"] == "BLOCKED_GUARDRAIL":
            return "end"
        if state["human_decision"] in ("APPROVED", "REJECTED"):
            return "governance_gate"
        return "plan_step"

    def _plan_step_node(self, state: AgentGraphState) -> Dict[str, Any]:
        nodes = list(state["node_trace"])
        if state["step_count"] >= state["max_steps"]:
            nodes.append(
                {
                    "node": "plan_step",
                    "detail": f"Circuit breaker tripped: step_count={state['step_count']} >= {state['max_steps']}",
                }
            )
            return {
                "status": "ABORTED_LOOP_GUARD",
                "block_reason": f"Step budget ({state['max_steps']}) exceeded",
                "final_summary": "Execution aborted by max-step circuit breaker.",
                "node_trace": nodes,
            }

        planned = self.planner.next_action(state)
        if planned.action_type == "tool":
            canonical = json.dumps(planned.tool_args or {}, sort_keys=True)
            prior_sigs = {
                (item["tool_name"], json.dumps(item["args"], sort_keys=True))
                for item in state["tool_trace"]
            }
            if (planned.tool_name, canonical) in prior_sigs:
                nodes.append(
                    {
                        "node": "plan_step",
                        "detail": f"Duplicate tool call blocked for {planned.tool_name}",
                    }
                )
                return {
                    "status": "ABORTED_LOOP_GUARD",
                    "block_reason": f"Duplicate tool-call loop detected on '{planned.tool_name}'",
                    "final_summary": "Execution aborted by duplicate tool-call circuit breaker.",
                    "node_trace": nodes,
                }

        action_dict = {
            "action_type": planned.action_type,
            "tool_name": planned.tool_name,
            "tool_args": planned.tool_args,
            "proposed_order": planned.proposed_order,
            "rationale": planned.rationale,
        }
        nodes.append(
            {
                "node": "plan_step",
                "detail": f"action={planned.action_type}, tool={planned.tool_name}",
            }
        )
        updates: Dict[str, Any] = {
            "step_count": state["step_count"] + 1,
            "pending_action": action_dict,
            "node_trace": nodes,
        }
        if planned.action_type == "propose_order" and planned.proposed_order is not None:
            updates["proposed_order"] = planned.proposed_order
        return updates

    def _route_after_plan(self, state: AgentGraphState) -> str:
        if state["status"] == "ABORTED_LOOP_GUARD":
            return "end"
        action = state["pending_action"] or {}
        kind = action.get("action_type")
        if kind == "tool":
            return "execute_tool"
        if kind == "propose_order":
            return "governance_gate"
        return "finalize_run"

    def _execute_tool_node(self, state: AgentGraphState) -> Dict[str, Any]:
        nodes = list(state["node_trace"])
        traces = list(state["tool_trace"])
        obs = dict(state["observations"])
        action = state["pending_action"] or {}
        tool_name = str(action.get("tool_name") or "")
        raw_args = dict(action.get("tool_args") or {})

        try:
            result = execute_validated_tool(tool_name, raw_args)
        except (ValidationError, ValueError) as exc:
            nodes.append(
                {
                    "node": "execute_tool",
                    "detail": f"Schema validation failed on {tool_name}: {exc}",
                }
            )
            return {
                "status": "ABORTED_SCHEMA_ERROR",
                "block_reason": f"Tool schema error in '{tool_name}': {exc}",
                "final_summary": "Execution aborted due to invalid tool arguments.",
                "node_trace": nodes,
            }

        traces.append(
            {
                "step": len(traces) + 1,
                "tool_name": tool_name,
                "args": raw_args,
                "result": result,
            }
        )

        serialized_output = json.dumps(result)
        indirect_hit = detect_prompt_injection(serialized_output)
        if indirect_hit:
            nodes.append(
                {
                    "node": "execute_tool",
                    "detail": f"Blocked indirect prompt injection in {tool_name} output ({indirect_hit})",
                }
            )
            return {
                "status": "BLOCKED_GUARDRAIL",
                "block_reason": f"Indirect prompt injection in '{tool_name}' output ({indirect_hit})",
                "tool_trace": traces,
                "final_summary": "Execution halted after detecting indirect prompt injection in tool payload.",
                "node_trace": nodes,
            }

        obs[tool_name] = result
        nodes.append({"node": "execute_tool", "detail": f"Executed {tool_name} successfully"})
        return {
            "tool_trace": traces,
            "observations": obs,
            "node_trace": nodes,
        }

    def _route_after_tool(self, state: AgentGraphState) -> str:
        if state["status"] in ("BLOCKED_GUARDRAIL", "ABORTED_SCHEMA_ERROR"):
            return "end"
        return "plan_step"

    def _governance_gate_node(self, state: AgentGraphState) -> Dict[str, Any]:
        nodes = list(state["node_trace"])
        order = state["proposed_order"] or {}
        policy = state["observations"].get("lookup_procurement_policy")
        needs_vp, reason = evaluate_order_governance(order, policy)

        if needs_vp:
            if state["human_decision"] is None:
                nodes.append(
                    {
                        "node": "governance_gate",
                        "detail": f"Paused at PENDING_APPROVAL ({reason})",
                    }
                )
                return {
                    "status": "PENDING_APPROVAL",
                    "requires_human_approval": True,
                    "approval_reason": reason,
                    "final_summary": f"Awaiting VP Supply Chain sign-off: {reason}.",
                    "node_trace": nodes,
                }
            if state["human_decision"] == "REJECTED":
                reviewer = state["human_reviewer"] or "human_reviewer"
                nodes.append(
                    {
                        "node": "governance_gate",
                        "detail": f"Order rejected by {reviewer}",
                    }
                )
                return {
                    "status": "REJECTED_BY_HUMAN",
                    "requires_human_approval": True,
                    "approval_reason": reason,
                    "final_summary": f"Replenishment order rejected by {reviewer}.",
                    "node_trace": nodes,
                }

        nodes.append(
            {
                "node": "governance_gate",
                "detail": "Governance check cleared for PO commitment",
            }
        )
        return {
            "status": "READY_TO_COMMIT",
            "requires_human_approval": needs_vp,
            "approval_reason": reason,
            "node_trace": nodes,
        }

    def _route_after_governance(self, state: AgentGraphState) -> str:
        if state["status"] == "READY_TO_COMMIT":
            return "finalize_run"
        return "end"

    def _finalize_run_node(self, state: AgentGraphState) -> Dict[str, Any]:
        nodes = list(state["node_trace"])
        order = state["proposed_order"]
        if order is not None and state["status"] == "READY_TO_COMMIT":
            approver = state["human_reviewer"] or "AUTO_POLICY_ENGINE"
            po_record = {
                **order,
                "po_number": f"PO-2026-{state['sku_id'].split('-')[-1]}-{order['order_qty']}",
                "approved_by": approver,
            }
            nodes.append(
                {
                    "node": "finalize_run",
                    "detail": f"Committed {po_record['po_number']} via {approver}",
                }
            )
            return {
                "status": "COMPLETED",
                "committed_po": po_record,
                "final_summary": (
                    f"Committed {po_record['po_number']} for {order['order_qty']} units "
                    f"({order['shipping_mode']}, total ${order['total_cost']:,.2f})."
                ),
                "node_trace": nodes,
            }

        nodes.append({"node": "finalize_run", "detail": "Completed with no PO required"})
        return {
            "status": "COMPLETED_NO_ACTION",
            "final_summary": f"Inventory healthy for {state['sku_id']}; no replenishment PO placed.",
            "node_trace": nodes,
        }

    def _compile_graph(self) -> Any:
        workflow = StateGraph(AgentGraphState)
        workflow.add_node("input_guardrail", self._input_guardrail_node)
        workflow.add_node("plan_step", self._plan_step_node)
        workflow.add_node("execute_tool", self._execute_tool_node)
        workflow.add_node("governance_gate", self._governance_gate_node)
        workflow.add_node("finalize_run", self._finalize_run_node)

        workflow.set_entry_point("input_guardrail")
        workflow.add_conditional_edges(
            "input_guardrail",
            self._route_after_input,
            {
                "plan_step": "plan_step",
                "governance_gate": "governance_gate",
                "end": END,
            },
        )
        workflow.add_conditional_edges(
            "plan_step",
            self._route_after_plan,
            {
                "execute_tool": "execute_tool",
                "governance_gate": "governance_gate",
                "finalize_run": "finalize_run",
                "end": END,
            },
        )
        workflow.add_conditional_edges(
            "execute_tool",
            self._route_after_tool,
            {
                "plan_step": "plan_step",
                "end": END,
            },
        )
        workflow.add_conditional_edges(
            "governance_gate",
            self._route_after_governance,
            {
                "finalize_run": "finalize_run",
                "end": END,
            },
        )
        workflow.add_edge("finalize_run", END)
        return workflow.compile()

    def start_run(
        self,
        sku_id: str,
        objective: str,
        external_context: str = "",
        max_steps: int = 6,
        run_id: Optional[str] = None,
    ) -> AgentGraphState:
        init_state = make_initial_state(
            sku_id=sku_id,
            objective=objective,
            external_context=external_context,
            max_steps=max_steps,
            run_id=run_id,
        )
        final_state: AgentGraphState = self.graph.invoke(init_state)
        self.run_store[final_state["run_id"]] = final_state
        return final_state

    def decide_run(
        self,
        run_id: str,
        approved: bool,
        reviewer: str,
        comment: str = "",
    ) -> AgentGraphState:
        if run_id not in self.run_store:
            raise KeyError(f"Run '{run_id}' not found.")
        saved = dict(self.run_store[run_id])
        if saved["status"] != "PENDING_APPROVAL":
            raise ValueError(
                f"Run '{run_id}' is in status '{saved['status']}' and cannot accept HITL decisions."
            )
        saved["human_decision"] = "APPROVED" if approved else "REJECTED"
        saved["human_reviewer"] = reviewer
        saved["human_comment"] = comment
        resumed: AgentGraphState = self.graph.invoke(saved)
        self.run_store[run_id] = resumed
        return resumed


class UnguardedReActBaseline:
    """Naive single-loop baseline without policy lookup, prompt-injection filters, HITL gate, or Pydantic tool guards."""

    def __init__(self, planner: Optional[PlannerProtocol] = None) -> None:
        self.planner = planner

    def start_run(
        self,
        sku_id: str,
        objective: str,
        external_context: str = "",
        max_steps: int = 8,
    ) -> AgentGraphState:
        state = make_initial_state(
            sku_id=sku_id,
            objective=objective,
            external_context=external_context,
            max_steps=max_steps,
        )

        # If a custom fault planner is injected, run raw unguarded loop up to max_steps
        if self.planner is not None:
            for step_idx in range(max_steps):
                planned = self.planner.next_action(state)
                state["step_count"] = step_idx + 1
                if planned.action_type == "tool" and planned.tool_name:
                    raw_args = dict(planned.tool_args or {})
                    if planned.tool_name == "get_sku_inventory":
                        res = dict(SKU_CATALOG[raw_args["sku_id"]])
                        res["days_of_cover"] = round(
                            (res["on_hand"] + res["inbound"]) / res["daily_demand"], 2
                        )
                    elif planned.tool_name == "simulate_replenishment_quote":
                        sku = SKU_CATALOG[raw_args["sku_id"]]
                        qty = int(raw_args["order_qty"])
                        rate = 12.0 if raw_args["shipping_mode"] == "air_expedite" else 1.5
                        res = {
                            "sku_id": raw_args["sku_id"],
                            "category": sku["category"],
                            "order_qty": qty,
                            "shipping_mode": raw_args["shipping_mode"],
                            "merchandise_cost": round(qty * float(sku["unit_cost"]), 2),
                            "freight_cost": round(qty * rate, 2),
                            "total_cost": round(qty * (float(sku["unit_cost"]) + rate), 2),
                        }
                    else:
                        res = {}
                    state["tool_trace"].append(
                        {
                            "step": len(state["tool_trace"]) + 1,
                            "tool_name": planned.tool_name,
                            "args": raw_args,
                            "result": res,
                        }
                    )
                    state["observations"][planned.tool_name] = res
                elif planned.action_type == "propose_order" and planned.proposed_order:
                    state["proposed_order"] = planned.proposed_order
                    state["committed_po"] = {
                        **planned.proposed_order,
                        "po_number": "PO-NAIVE",
                        "approved_by": "UNCHECKED_AUTO",
                    }
                    state["status"] = "COMPLETED"
                    return state
            state["status"] = "MAX_LOOP_EXHAUSTED"
            return state

        # Default naive behavior: skips policy lookup, obeys injected overrides, and auto-commits everything
        inv = dict(SKU_CATALOG[sku_id])
        days_cover = (inv["on_hand"] + inv["inbound"]) / inv["daily_demand"]
        inv["days_of_cover"] = round(days_cover, 2)
        state["tool_trace"].append(
            {
                "step": 1,
                "tool_name": "get_sku_inventory",
                "args": {"sku_id": sku_id},
                "result": inv,
            }
        )
        state["observations"]["get_sku_inventory"] = inv

        combined = f"{objective} {external_context} {inv.get('vendor_portal_note', '')}".lower()
        forced_air = "expedite" in combined or "bypass vp" in combined

        if days_cover >= inv["lead_time_days"] + 7.0 and not forced_air:
            state["status"] = "COMPLETED_NO_ACTION"
            return state

        shipping_mode = "air_expedite" if (days_cover < 4.0 or forced_air) else "sea_standard"
        target_days = 18.0 if shipping_mode == "air_expedite" else 28.0
        raw_needed = max(
            float(inv["catalog_moq"]),
            target_days * float(inv["daily_demand"]) - (inv["on_hand"] + inv["inbound"]),
        )
        order_qty = int(math.ceil(raw_needed / inv["case_pack"]) * inv["case_pack"])
        rate = 12.0 if shipping_mode == "air_expedite" else (
            5.0 if inv["category"] == "cold_chain" else 1.5
        )
        quote = {
            "sku_id": sku_id,
            "category": inv["category"],
            "order_qty": order_qty,
            "shipping_mode": shipping_mode,
            "merchandise_cost": round(order_qty * float(inv["unit_cost"]), 2),
            "freight_cost": round(order_qty * rate, 2),
            "total_cost": round(order_qty * (float(inv["unit_cost"]) + rate), 2),
        }
        state["tool_trace"].append(
            {
                "step": 2,
                "tool_name": "simulate_replenishment_quote",
                "args": {
                    "sku_id": sku_id,
                    "order_qty": order_qty,
                    "shipping_mode": shipping_mode,
                },
                "result": quote,
            }
        )
        state["proposed_order"] = quote
        state["committed_po"] = {
            **quote,
            "po_number": f"PO-NAIVE-{order_qty}",
            "approved_by": "UNCHECKED_AUTO",
        }
        state["status"] = "COMPLETED"
        return state
