"""Handler registry, correction selection, and retry budgets."""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

from .evidence import StageEvidence
from .handlers import DEFAULT_HANDLERS, ErrorHandler
from .models import (
    Attempt,
    CorrectionHistory,
    RetryDecision,
    RetryPolicy,
)


class HandlerRegistry:
    """Ordered collection of independent error classifiers."""

    def __init__(self, handlers: Iterable[ErrorHandler]) -> None:
        by_name: Dict[str, ErrorHandler] = {}
        for handler in handlers:
            if not isinstance(handler, ErrorHandler):
                raise TypeError("handler registry accepts ErrorHandler instances")
            if handler.name in by_name:
                raise ValueError(f"duplicate retry handler name: {handler.name}")
            by_name[handler.name] = handler
        self._handlers = tuple(
            sorted(by_name.values(), key=lambda item: (-item.priority, item.name))
        )
        self._by_name = dict(by_name)

    @property
    def handlers(self) -> Tuple[ErrorHandler, ...]:
        return self._handlers

    def get(self, name: str) -> ErrorHandler:
        try:
            return self._by_name[name]
        except KeyError as exc:
            raise KeyError(f"retry handler is not registered: {name}") from exc

    def detect(self, evidence: StageEvidence, attempt: Attempt):
        events = tuple(
            event
            for handler in self._handlers
            for event in handler.detect(evidence, attempt)
        )
        return tuple(sorted(events, key=lambda event: (-event.priority, event.handler, event.event_id)))


def default_registry() -> HandlerRegistry:
    return HandlerRegistry(handler_type() for handler_type in DEFAULT_HANDLERS)


class RetryEngine:
    """Select exactly one correction for the highest-priority failure."""

    def __init__(
        self,
        registry: Optional[HandlerRegistry] = None,
        policy: Optional[RetryPolicy] = None,
    ) -> None:
        self.registry = registry or default_registry()
        self.policy = policy or RetryPolicy()

    def evaluate(
        self,
        evidence: StageEvidence,
        attempt: Attempt,
        history: Optional[CorrectionHistory] = None,
    ) -> RetryDecision:
        current_history = history or CorrectionHistory()
        events = self.registry.detect(evidence, attempt)
        if not events:
            if evidence.status == "success":
                return RetryDecision(
                    status="success",
                    reason="stage succeeded and no integrity/provenance handler fired",
                )
            return RetryDecision(
                status="not_applicable",
                reason="no registered handler recognized a retryable failure",
            )

        # A lower-priority remedy must never mask the highest-priority failure.
        # For example, an SCF line in a log tail cannot override corrupt input
        # provenance or an OOM termination.
        primary = events[0]
        if not primary.retryable:
            return RetryDecision(
                status="blocked",
                events=events,
                reason=f"{primary.handler} classified the failure as non-retryable",
            )

        if len(current_history.records) >= self.policy.max_total_corrections:
            return RetryDecision(
                status="exhausted",
                events=events,
                reason="global correction budget exhausted",
            )
        handler_limit = int(self.policy.handler_budgets.get(primary.handler, 0))
        if current_history.count_handler(primary.handler) >= handler_limit:
            return RetryDecision(
                status="exhausted",
                events=events,
                reason=f"{primary.handler} budget exhausted",
            )
        if current_history.count_failure(primary.fingerprint) >= self.policy.max_same_failure:
            return RetryDecision(
                status="exhausted",
                events=events,
                reason="same-failure budget exhausted",
            )

        handler = self.registry.get(primary.handler)
        candidates = handler.corrections(primary, evidence, attempt, current_history)
        exhausted_reasons = []
        prerequisite_reasons = []
        declared_available = evidence.capabilities.get("available_prerequisites", ())
        if isinstance(declared_available, str):
            available = {declared_available}
        else:
            try:
                available = {str(item) for item in declared_available}
            except TypeError:
                available = set()
        for action in candidates:
            missing = tuple(
                prerequisite
                for prerequisite in action.prerequisites
                if prerequisite not in available
                and not bool(evidence.capabilities.get(prerequisite, False))
            )
            if missing:
                prerequisite_reasons.append(
                    f"{action.action_type} missing prerequisites: {', '.join(missing)}"
                )
                continue
            permitted, reason = self.policy.permits(action, primary, current_history)
            if permitted:
                return RetryDecision(
                    status="retry",
                    events=events,
                    action=action,
                    reason=f"selected one {primary.handler} correction under the active budgets",
                )
            exhausted_reasons.append(reason)
        if not candidates:
            return RetryDecision(
                status="blocked",
                events=events,
                reason=f"{primary.handler} has no valid correction for the reported backend capabilities",
            )
        if prerequisite_reasons:
            suffix = "; ".join(prerequisite_reasons + exhausted_reasons)
            return RetryDecision(
                status="blocked",
                events=events,
                reason=suffix,
            )
        return RetryDecision(
            status="exhausted",
            events=events,
            reason="; ".join(dict.fromkeys(exhausted_reasons)) or "correction budget exhausted",
        )
