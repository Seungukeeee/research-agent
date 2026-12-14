from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class Citation(BaseModel):
    source_type: Literal["dart", "fred", "document", "supply_chain", "calculator"]
    source_id: str = Field(..., description="Identifier such as filename#page, DART:corp:year, or FRED:series")
    excerpt: str = Field(..., description="Short factual excerpt or numeric ground truth")


class MetricRow(BaseModel):
    entity: str
    period: str
    metric_name: str
    value: float
    unit: str


class ToolCallTrace(BaseModel):
    step: int
    tool_name: str
    arguments: dict[str, Any]
    output_summary: str
    truncated: bool = False
    latency_ms: float = 0.0


class ExecutionPlan(BaseModel):
    intent: str
    sub_tasks: list[str]
    planned_tools: list[str]
    is_answerable: bool = True
    abstention_reason: str | None = None


class StructuredResearchReport(BaseModel):
    query: str
    status: Literal["answered", "abstained"]
    conclusion: str = Field(..., description="Direct, evidence-grounded answer or explicit abstention message")
    key_metrics: list[MetricRow] = Field(default_factory=list)
    macro_and_supply_chain_context: str = Field(default="")
    citations: list[Citation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    tool_traces: list[ToolCallTrace] = Field(default_factory=list)
    provider: str = "mock"
    model: str = "deterministic-mock"
    llm_fallback_used: bool = False
    llm_error: str | None = None
    total_latency_ms: float = 0.0


class AgentState(BaseModel):
    query: str
    plan: ExecutionPlan | None = None
    tool_traces: list[ToolCallTrace] = Field(default_factory=list)
    collected_context: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    metrics: list[MetricRow] = Field(default_factory=list)
    total_context_chars: int = 0
