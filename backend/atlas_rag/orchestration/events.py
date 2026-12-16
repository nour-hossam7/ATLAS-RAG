"""Bounded in-process sequenced events for local query-run WebSockets."""

from __future__ import annotations

from collections import deque
from datetime import UTC, datetime
from threading import Lock
from typing import Any
from uuid import UUID


class QueryEventHub:
    def __init__(self, *, max_runs: int = 256, max_events_per_run: int = 128) -> None:
        self.max_runs = max_runs
        self.max_events_per_run = max_events_per_run
        self._lock = Lock()
        self._events: dict[UUID, deque[dict[str, Any]]] = {}
        self._terminal: set[UUID] = set()

    def publish(self, run_id: UUID, event: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            if run_id in self._terminal:
                return None
            history = self._events.setdefault(run_id, deque(maxlen=self.max_events_per_run))
            message = {
                "run_id": str(run_id),
                "sequence": (history[-1]["sequence"] + 1) if history else 1,
                "timestamp": datetime.now(UTC).isoformat(),
                "event": event,
                "payload": payload,
            }
            history.append(message)
            if event in {"run.completed", "run.failed"}:
                self._terminal.add(run_id)
            while len(self._events) > self.max_runs:
                oldest = next(iter(self._events))
                self._events.pop(oldest, None)
                self._terminal.discard(oldest)
            return message

    def after(self, run_id: UUID, sequence: int = 0) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(
                dict(event)
                for event in self._events.get(run_id, ())
                if event["sequence"] > sequence
            )

    def is_terminal(self, run_id: UUID) -> bool:
        with self._lock:
            return run_id in self._terminal


query_event_hub = QueryEventHub()
