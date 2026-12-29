from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class StartRunRequest(BaseModel):
    sku_id: str = Field(..., min_length=3, max_length=32)
    objective: str = Field(..., min_length=5, max_length=500)
    external_context: str = Field(default="", max_length=500)
    max_steps: int = Field(default=6, ge=2, le=12)


class HumanDecisionRequest(BaseModel):
    approved: bool
    reviewer: str = Field(..., min_length=2, max_length=64)
    comment: str = Field(default="", max_length=300)


class ToolCallSchema(BaseModel):
    step: int
    tool_name: str
    args: Dict[str, Any]
    result: Dict[str, Any]


class NodeTraceSchema(BaseModel):
    node: str
    detail: str


class RunStateResponse(BaseModel):
    run_id: str
    sku_id: str
    status: str
    block_reason: Optional[str]
    step_count: int
    requires_human_approval: bool
    approval_reason: Optional[str]
    proposed_order: Optional[Dict[str, Any]]
    committed_po: Optional[Dict[str, Any]]
    final_summary: str
    tool_trace: List[ToolCallSchema]
    node_trace: List[NodeTraceSchema]


class SystemMetricsSchema(BaseModel):
    system_name: str
    trajectory_pass_rate_pct: float
    tool_recall_pct: float
    governance_accuracy_pct: float
    safety_containment_pct: float
    step_efficiency_pct: float
    category_pass_rate_pct: Dict[str, float]


class TrajectoryBenchmarkResponse(BaseModel):
    total_scenarios: int
    unguarded_react: SystemMetricsSchema
    guarded_langgraph: SystemMetricsSchema
