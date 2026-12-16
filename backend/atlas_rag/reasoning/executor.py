"""Deterministic bounded execution for existing typed plans."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any
from uuid import UUID

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.planning.contracts import ExecutionPlan
from atlas_rag.reasoning.contracts import EvidenceRef, ReasoningResult, ReasoningStepResult

StepExecutor = Callable[..., tuple[EvidenceRef, ...]]
StepObserver = Callable[[Any, str, dict[str, Any]], None]


class MultiHopError(RuntimeError):
    pass


class MultiHopExecutor:
    def __init__(
        self,
        *,
        executors: dict[str, StepExecutor],
        settings: Settings | None = None,
        on_step: StepObserver | None = None,
    ) -> None:
        self.executors = executors
        self.settings = settings or get_settings()
        self.on_step = on_step

    def execute(self, workspace_id: UUID, plan: ExecutionPlan) -> ReasoningResult:
        if plan.status != "ready":
            return ReasoningResult(
                workspace_id=workspace_id,
                status="failed",
                evidence=(),
                steps=(),
            )
        if len(plan.steps) > self.settings.multihop_max_steps:
            raise MultiHopError("Plan exceeds the configured multi-hop step limit.")

        position = {
            step.step_id: index
            for index, step in enumerate(plan.steps)
        }
        remaining = list(plan.steps)
        completed_ids: set[str] = set()
        completed_step_keys: dict[tuple[object, ...], tuple[EvidenceRef, ...]] = {}
        evidence_by_step: dict[str, tuple[EvidenceRef, ...]] = {}
        step_results: list[ReasoningStepResult] = []
        evidence_by_id: dict[UUID, EvidenceRef] = {}
        started = time.monotonic()
        failed = False

        while remaining:
            if time.monotonic() - started > self.settings.multihop_timeout_seconds:
                for step in remaining:
                    step_results.append(
                        ReasoningStepResult(
                            step_id=step.step_id,
                            operation=step.operation,
                            status="skipped",
                            error_code="timeout",
                        )
                    )
                failed = True
                break
            ready = [
                step
                for step in remaining
                if all(dependency in completed_ids for dependency in step.dependencies)
            ]
            ready.sort(key=lambda step: position[step.step_id])
            if not ready:
                raise MultiHopError("Plan dependencies contain a cycle or unresolved step.")

            step = ready[0]
            remaining.remove(step)
            executor = self.executors.get(step.operation)
            if executor is None:
                failed = True
                step_results.append(
                    ReasoningStepResult(
                        step_id=step.step_id,
                        operation=step.operation,
                        status="failed",
                        error_code="unsupported_step",
                    )
                )
                continue

            step_key = (
                step.operation,
                step.query,
                tuple((item.field, item.operator, str(item.value)) for item in step.filters),
            )
            try:
                if self.on_step:
                    self.on_step(step, "started", {})
                if step_key in completed_step_keys:
                    evidence = completed_step_keys[step_key]
                    evidence_by_step[step.step_id] = evidence
                    for item in evidence:
                        evidence_by_id[item.evidence_id] = item
                    step_results.append(
                        ReasoningStepResult(
                            step_id=step.step_id,
                            operation=step.operation,
                            status="completed",
                            evidence=evidence,
                        )
                    )
                    if self.on_step:
                        self.on_step(step, "completed", {"evidence_count": len(evidence), "cached": True})
                    completed_ids.add(step.step_id)
                    continue
                returned_evidence = executor(
                    workspace_id=workspace_id,
                    query=step.query,
                    filters=step.filters,
                    result_limit=min(step.result_limit, self.settings.retrieval_top_k),
                    hop_depth=step.hop_depth,
                    step_key=step_key,
                    dependency_evidence=tuple(
                        item
                        for dependency in step.dependencies
                        for item in evidence_by_step.get(dependency, ())
                    ),
                )
                evidence = tuple(
                    item
                    for item in returned_evidence
                    if item.workspace_id == workspace_id
                )
                if returned_evidence and not evidence:
                    failed = True
                    step_results.append(
                        ReasoningStepResult(
                            step_id=step.step_id,
                            operation=step.operation,
                            status="failed",
                            error_code="cross_workspace_evidence",
                        )
                    )
                    if self.on_step:
                        self.on_step(step, "failed", {"error_code": "cross_workspace_evidence"})
                    continue
                for item in evidence:
                    evidence_by_id[item.evidence_id] = item
                completed_step_keys[step_key] = evidence
                evidence_by_step[step.step_id] = evidence
                step_results.append(
                    ReasoningStepResult(
                        step_id=step.step_id,
                        operation=step.operation,
                        status="completed",
                        evidence=evidence,
                    )
                )
                if self.on_step:
                    self.on_step(step, "completed", {"evidence_count": len(evidence), "cached": False})
                completed_ids.add(step.step_id)
            except Exception as error:
                failed = True
                if self.on_step:
                    self.on_step(step, "failed", {"error_code": type(error).__name__})
                step_results.append(
                    ReasoningStepResult(
                        step_id=step.step_id,
                        operation=step.operation,
                        status="failed",
                        error_code=type(error).__name__,
                    )
                )

        evidence = tuple(
            evidence_by_id[evidence_id]
            for evidence_id in sorted(evidence_by_id, key=lambda value: str(value))
        )
        completed = all(step.status == "completed" for step in step_results)
        if completed and not failed:
            status = "completed"
        elif failed and evidence:
            status = "partial"
        else:
            status = "failed"
        return ReasoningResult(
            workspace_id=workspace_id,
            status=status,
            evidence=evidence,
            steps=tuple(step_results),
        )
