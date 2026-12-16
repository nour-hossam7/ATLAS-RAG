"""Ollama-backed standalone query understanding and planning."""

from __future__ import annotations

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.llm.contracts import GenerationResult
from atlas_rag.llm.provider import (
    OllamaGenerationError,
    OllamaMissingModelError,
    OllamaProvider,
    OllamaUnavailableError,
)
from atlas_rag.planning.contracts import ExecutionPlan


class PlanningError(RuntimeError):
    """Sanitized planning service error."""


class PlanningUnavailableError(PlanningError):
    pass


class PlanningModelUnavailableError(PlanningError):
    pass


class PlanningOutputError(PlanningError):
    pass


class QueryPlanner:
    """Create a bounded, validated plan without executing it."""

    def __init__(
        self,
        provider: OllamaProvider | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider = provider or OllamaProvider(self.settings)

    def plan(self, query: str) -> ExecutionPlan:
        if not isinstance(query, str) or not query.strip():
            raise PlanningOutputError("Query must be non-empty.")
        if len(query) > 10000:
            raise PlanningOutputError("Query exceeds the planning limit.")

        system = (
            "You are the ATLAS-RAG query planner. Produce only a JSON object matching "
            "the supplied schema. Never invent entities, evidence IDs, filters, databases, "
            "schemas, SQL, code, or tools. Use only approved operation values. "
            f"Return no more than {self.settings.planning_max_steps} steps and "
            f"multi_hop hop_depth no greater than {self.settings.planning_max_hops}. "
            f"Use result_limit no greater than {self.settings.retrieval_top_k}. "
            "If the request is ambiguous, return status=clarification and no steps. "
            "If unsupported, return status=unsupported and no steps."
        )
        try:
            result: GenerationResult = self.provider.generate(
                query,
                system=system,
                structured_schema=ExecutionPlan,
            )
        except OllamaUnavailableError as error:
            raise PlanningUnavailableError("Planning service is unavailable.") from error
        except OllamaMissingModelError as error:
            raise PlanningModelUnavailableError("Planning model is unavailable.") from error
        except OllamaGenerationError as error:
            raise PlanningOutputError("Planner returned invalid or unusable output.") from error

        if not isinstance(result.structured, ExecutionPlan):
            raise PlanningOutputError("Planner did not return a validated execution plan.")

        plan = result.structured
        if len(plan.steps) > self.settings.planning_max_steps:
            raise PlanningOutputError("Planner exceeded the configured step limit.")
        if len(plan.entities) > self.settings.planning_max_entities:
            raise PlanningOutputError("Planner exceeded the configured entity limit.")
        for step in plan.steps:
            if step.result_limit > self.settings.retrieval_top_k:
                raise PlanningOutputError("Planner exceeded the configured result limit.")
            if step.hop_depth > self.settings.planning_max_hops:
                raise PlanningOutputError("Planner exceeded the configured multi-hop depth.")
            if step.operation == "multi_hop" and step.hop_depth < 2:
                raise PlanningOutputError("Multi-hop operations require bounded depth of at least 2.")
        return plan
