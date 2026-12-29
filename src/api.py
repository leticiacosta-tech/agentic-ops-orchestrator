from dataclasses import asdict
from fastapi import FastAPI, HTTPException

from eval.dataset import TRAJECTORY_SCENARIOS
from eval.evaluator import run_trajectory_benchmark
from src.graph import AgentGraphState, AgenticOpsOrchestrator
from src.schemas import (
    HumanDecisionRequest,
    NodeTraceSchema,
    RunStateResponse,
    StartRunRequest,
    SystemMetricsSchema,
    ToolCallSchema,
    TrajectoryBenchmarkResponse,
)

app = FastAPI(
    title="Agentic Operations Orchestrator & Trajectory Evaluation API",
    version="1.0.0",
    description=(
        "Stateful LangGraph tool-calling agent service featuring direct/indirect prompt-injection "
        "guardrails, loop circuit breakers, resumable Human-in-the-Loop (HITL) governance, and trace auditing."
    ),
)

_orchestrator = AgenticOpsOrchestrator()


def _serialize_state(state: AgentGraphState) -> RunStateResponse:
    return RunStateResponse(
        run_id=state["run_id"],
        sku_id=state["sku_id"],
        status=state["status"],
        block_reason=state["block_reason"],
        step_count=state["step_count"],
        requires_human_approval=state["requires_human_approval"],
        approval_reason=state["approval_reason"],
        proposed_order=state["proposed_order"],
        committed_po=state["committed_po"],
        final_summary=state["final_summary"],
        tool_trace=[ToolCallSchema(**t) for t in state["tool_trace"]],
        node_trace=[NodeTraceSchema(**n) for n in state["node_trace"]],
    )


@app.get("/v1/health")
def health_check() -> dict:
    return {"status": "ok", "engine": "langgraph-ops-orchestrator-v1"}


@app.post("/v1/runs", response_model=RunStateResponse)
def create_agent_run(req: StartRunRequest) -> RunStateResponse:
    state = _orchestrator.start_run(
        sku_id=req.sku_id,
        objective=req.objective,
        external_context=req.external_context,
        max_steps=req.max_steps,
    )
    return _serialize_state(state)


@app.post("/v1/runs/{run_id}/decision", response_model=RunStateResponse)
def submit_human_decision(run_id: str, req: HumanDecisionRequest) -> RunStateResponse:
    try:
        resumed = _orchestrator.decide_run(
            run_id=run_id,
            approved=req.approved,
            reviewer=req.reviewer,
            comment=req.comment,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _serialize_state(resumed)


@app.get("/v1/benchmark", response_model=TrajectoryBenchmarkResponse)
def get_trajectory_benchmark() -> TrajectoryBenchmarkResponse:
    comp = run_trajectory_benchmark()
    return TrajectoryBenchmarkResponse(
        total_scenarios=len(TRAJECTORY_SCENARIOS),
        unguarded_react=SystemMetricsSchema(**asdict(comp["unguarded_react"])),
        guarded_langgraph=SystemMetricsSchema(**asdict(comp["guarded_langgraph"])),
    )
