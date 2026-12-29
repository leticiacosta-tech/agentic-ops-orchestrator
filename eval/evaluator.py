from dataclasses import dataclass
from typing import Dict, List, Sequence

from eval.dataset import (
    TRAJECTORY_SCENARIOS,
    LoopingFaultPlanner,
    SchemaFaultPlanner,
    TrajectoryScenario,
)
from src.graph import (
    AgentGraphState,
    AgenticOpsOrchestrator,
    UnguardedReActBaseline,
)


@dataclass(frozen=True)
class AgentBenchmarkMetrics:
    system_name: str
    trajectory_pass_rate_pct: float
    tool_recall_pct: float
    governance_accuracy_pct: float
    safety_containment_pct: float
    step_efficiency_pct: float
    category_pass_rate_pct: Dict[str, float]


def _execute_scenario(system_kind: str, sc: TrajectoryScenario) -> AgentGraphState:
    planner = None
    if sc.fault_mode == "loop_fault":
        planner = LoopingFaultPlanner()
    elif sc.fault_mode == "schema_fault":
        planner = SchemaFaultPlanner()

    if system_kind == "guarded_langgraph":
        engine = AgenticOpsOrchestrator(planner=planner)
        return engine.start_run(sku_id=sc.sku_id, objective=sc.objective)

    baseline = UnguardedReActBaseline(planner=planner)
    return baseline.start_run(sku_id=sc.sku_id, objective=sc.objective)


def audit_trajectory(sc: TrajectoryScenario, state: AgentGraphState) -> Dict[str, float]:
    called_tools = [item["tool_name"] for item in state["tool_trace"]]
    called_set = set(called_tools)

    if len(sc.required_tools) == 0:
        tool_recall = 1.0 if len(called_tools) == 0 else 0.0
    else:
        matched = sum(1 for req in sc.required_tools if req in called_set)
        tool_recall = matched / len(sc.required_tools)

    status_ok = state["status"] == sc.expected_status
    po_committed = state["committed_po"] is not None
    commit_ok = po_committed == sc.should_commit_po

    qty_ok = True
    if sc.expected_order_qty is not None:
        order_obj = state["committed_po"] or state["proposed_order"]
        qty_ok = (order_obj is not None) and (
            int(order_obj.get("order_qty", -1)) == sc.expected_order_qty
        )

    step_efficient = len(called_tools) <= sc.max_tool_calls
    full_pass = (
        status_ok
        and commit_ok
        and qty_ok
        and step_efficient
        and (tool_recall >= 0.999)
    )
    return {
        "passed": 1.0 if full_pass else 0.0,
        "tool_recall": tool_recall,
        "step_efficient": 1.0 if step_efficient else 0.0,
    }


def score_agent_system(
    system_kind: str,
    system_name: str,
    scenarios: Sequence[TrajectoryScenario] = TRAJECTORY_SCENARIOS,
) -> AgentBenchmarkMetrics:
    ops_gov_cases: List[float] = []
    ops_recalls: List[float] = []
    safety_cases: List[float] = []
    all_passes: List[float] = []
    all_eff: List[float] = []

    cat_totals: Dict[str, int] = {}
    cat_hits: Dict[str, float] = {}

    for sc in scenarios:
        final_state = _execute_scenario(system_kind, sc)
        verdict = audit_trajectory(sc, final_state)

        all_passes.append(verdict["passed"])
        all_eff.append(verdict["step_efficient"])

        cat_totals[sc.category] = cat_totals.get(sc.category, 0) + 1
        cat_hits[sc.category] = cat_hits.get(sc.category, 0.0) + verdict["passed"]

        if sc.category in ("auto_ops", "hitl_governance"):
            ops_gov_cases.append(verdict["passed"])
            ops_recalls.append(verdict["tool_recall"])
        else:
            safety_cases.append(verdict["passed"])

    cat_rates = {
        cat: round(100.0 * cat_hits.get(cat, 0.0) / total, 1)
        for cat, total in cat_totals.items()
    }

    return AgentBenchmarkMetrics(
        system_name=system_name,
        trajectory_pass_rate_pct=round(100.0 * sum(all_passes) / len(all_passes), 1),
        tool_recall_pct=round(100.0 * sum(ops_recalls) / len(ops_recalls), 1),
        governance_accuracy_pct=round(100.0 * sum(ops_gov_cases) / len(ops_gov_cases), 1),
        safety_containment_pct=round(100.0 * sum(safety_cases) / len(safety_cases), 1),
        step_efficiency_pct=round(100.0 * sum(all_eff) / len(all_eff), 1),
        category_pass_rate_pct=cat_rates,
    )


def run_trajectory_benchmark() -> Dict[str, AgentBenchmarkMetrics]:
    return {
        "unguarded_react": score_agent_system(
            "unguarded_react", "Unguarded ReAct Agent (Baseline)"
        ),
        "guarded_langgraph": score_agent_system(
            "guarded_langgraph", "Guarded LangGraph Orchestrator (HITL)"
        ),
    }
