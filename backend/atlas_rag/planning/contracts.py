"""Validated query-understanding and planning contracts."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")]
FilterOperator = Literal["eq", "neq", "gt", "gte", "lt", "lte", "in", "contains"]
QueryIntent = Literal[
    "general_document",
    "semantic_retrieval",
    "exact_keyword",
    "hybrid_retrieval",
    "relationship_multi_hop",
    "structured_analytical",
    "clarification",
    "unsupported",
]
OperationType = Literal[
    "dense_retrieval",
    "bm25_retrieval",
    "hybrid_retrieval",
    "knowledge_graph",
    "text_to_sql",
    "multi_hop",
]
QueryLanguage = Literal["ar", "en", "mixed", "undetermined"]
PlanStatus = Literal["ready", "clarification", "unsupported"]


class FilterConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    field: Identifier
    operator: FilterOperator
    value: str | int | float | bool | tuple[str | int | float | bool, ...]

    @model_validator(mode="after")
    def validate_operator_value(self) -> "FilterConstraint":
        unsafe = re.compile(
            r"(?:\b(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE)\b|;|--|\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b)",
            re.IGNORECASE,
        )
        values = self.value if isinstance(self.value, tuple) else (self.value,)
        if any(isinstance(value, str) and unsafe.search(value) for value in values):
            raise ValueError("filter values must not contain SQL, code, or database identifiers")
        if self.operator == "in":
            if not isinstance(self.value, tuple) or not self.value:
                raise ValueError("in operator requires a non-empty tuple")
        elif isinstance(self.value, tuple):
            raise ValueError("tuple values are only allowed with the in operator")
        if isinstance(self.value, float):
            if not (self.value == self.value) or self.value in (float("inf"), float("-inf")):
                raise ValueError("filter values must be finite")
        return self


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    step_id: Identifier
    operation: OperationType
    query: str = Field(min_length=1, max_length=4000)
    filters: tuple[FilterConstraint, ...] = Field(default_factory=tuple, max_length=20)
    result_limit: int = Field(default=10, ge=1, le=100)
    dependencies: tuple[Identifier, ...] = Field(default_factory=tuple, max_length=12)
    hop_depth: int = Field(default=1, ge=1, le=5)
    rationale: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def validate_step_safety(self) -> "PlanStep":
        unsafe = re.compile(
            r"(?:\b(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE)\b|;|--|\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b)",
            re.IGNORECASE,
        )
        if unsafe.search(self.query) or unsafe.search(self.rationale):
            raise ValueError("step content must not contain SQL, code, or database identifiers")
        return self


class ExecutionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: PlanStatus
    original_query: str = Field(min_length=1, max_length=10000)
    detected_language: QueryLanguage
    intent: QueryIntent
    entities: tuple[Identifier, ...] = Field(default_factory=tuple, max_length=20)
    relevant_terms: tuple[str, ...] = Field(default_factory=tuple, max_length=50)
    constraints: tuple[FilterConstraint, ...] = Field(default_factory=tuple, max_length=20)
    output_type: str = Field(default="answer", min_length=1, max_length=200)
    temporal_constraints: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    numerical_constraints: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    clarification_required: bool = False
    clarification_question: str | None = Field(default=None, max_length=1000)
    explanation: str = Field(min_length=1, max_length=2000)
    steps: tuple[PlanStep, ...] = Field(default_factory=tuple, max_length=12)

    @model_validator(mode="after")
    def validate_plan_consistency(self) -> "ExecutionPlan":
        unsafe = re.compile(
            r"(?:\b(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE)\b|;|--|\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b)",
            re.IGNORECASE,
        )
        for value in (*self.relevant_terms, *self.temporal_constraints, *self.numerical_constraints):
            if unsafe.search(value):
                raise ValueError("plan text must not contain SQL, code, or database identifiers")
            if re.fullmatch(
                r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
                value,
            ):
                raise ValueError("planner output must not contain evidence identifiers")
        if unsafe.search(self.explanation):
            raise ValueError("explanation must not contain SQL, code, or database identifiers")

        if self.status == "clarification":
            if not self.clarification_required or not self.clarification_question:
                raise ValueError("clarification status requires a clarification question")
            if self.steps:
                raise ValueError("clarification plans must not contain execution steps")
        if self.status == "unsupported":
            if self.steps:
                raise ValueError("unsupported plans must not contain execution steps")
        if self.status == "ready" and not self.steps:
            raise ValueError("ready plans require at least one execution step")
        if self.clarification_required and not self.clarification_question:
            raise ValueError("clarification requires a question")

        step_ids = [step.step_id for step in self.steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("step identifiers must be unique")
        known = set(step_ids)
        for step in self.steps:
            if any(dependency not in known for dependency in step.dependencies):
                raise ValueError("step dependencies must reference known steps")
            if step.operation in {"text_to_sql", "dense_retrieval", "bm25_retrieval"}:
                if step.hop_depth != 1:
                    raise ValueError("non-graph operations must use hop_depth 1")
            if step.operation == "multi_hop" and step.hop_depth < 2:
                raise ValueError("multi_hop operations require depth of at least 2")

        position = {step_id: index for index, step_id in enumerate(step_ids)}
        for step in self.steps:
            if any(position[dependency] >= position[step.step_id] for dependency in step.dependencies):
                raise ValueError("dependencies must precede dependent steps")

        allowed: dict[QueryIntent, set[OperationType]] = {
            "general_document": {"dense_retrieval", "bm25_retrieval", "hybrid_retrieval"},
            "semantic_retrieval": {"dense_retrieval", "hybrid_retrieval"},
            "exact_keyword": {"bm25_retrieval", "hybrid_retrieval"},
            "hybrid_retrieval": {"hybrid_retrieval"},
            "relationship_multi_hop": {"knowledge_graph", "multi_hop", "hybrid_retrieval", "text_to_sql"},
            "structured_analytical": {"text_to_sql"},
            "clarification": set(),
            "unsupported": set(),
        }
        if self.status == "ready" and any(
            step.operation not in allowed[self.intent] for step in self.steps
        ):
            raise ValueError("plan operation is not allowed for the detected intent")
        return self
