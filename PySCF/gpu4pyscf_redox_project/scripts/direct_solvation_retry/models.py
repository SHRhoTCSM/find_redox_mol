"""Immutable, JSON-serializable records for direct-solvation retries.

The retry package deliberately keeps chemistry-specific objects out of its
state.  Charge, spin, fragment definitions, composition, method settings, and
backend capabilities travel as validated JSON metadata.  This lets the same
engine manage an ion--solvent cluster, a neat-solvent cluster, or any later
composition without teaching the retry layer molecule names.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, Optional, Tuple

def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class FrozenDict(Mapping[str, Any]):
    """A recursively immutable mapping with deterministic JSON conversion."""

    __slots__ = ("_data",)

    def __init__(self, value: Optional[Mapping[str, Any]] = None) -> None:
        raw = {} if value is None else value
        if not isinstance(raw, Mapping):
            raise TypeError("FrozenDict requires a mapping")
        normalized: Dict[str, Any] = {}
        for key, item in raw.items():
            if not isinstance(key, str):
                raise TypeError("retry metadata keys must be strings")
            normalized[key] = freeze_json(item)
        object.__setattr__(self, "_data", MappingProxyType(normalized))

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"FrozenDict({dict(self._data)!r})"

    def to_dict(self) -> Dict[str, Any]:
        return {key: thaw_json(value) for key, value in self._data.items()}


def freeze_json(value: Any) -> Any:
    if isinstance(value, FrozenDict):
        return value
    if isinstance(value, Mapping):
        return FrozenDict(value)
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json(item) for item in value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("retry metadata cannot contain NaN or infinity")
        return value
    raise TypeError(f"retry metadata is not JSON-compatible: {type(value).__name__}")


def thaw_json(value: Any) -> Any:
    if isinstance(value, FrozenDict):
        return value.to_dict()
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        thaw_json(freeze_json(value)),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def stable_id(prefix: str, value: Any) -> str:
    digest = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()[:20]
    return f"{prefix}-{digest}"


def _require_text(value: str, label: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise ValueError(f"{label} must be non-empty")
    return normalized


def _typed_tuple(value: Any, item_type: Any, label: str) -> Tuple[Any, ...]:
    normalized = tuple(value)
    for index, item in enumerate(normalized):
        if not isinstance(item, item_type):
            raise TypeError(
                f"{label}[{index}] must be {item_type.__name__}, "
                f"not {type(item).__name__}"
            )
    return normalized


@dataclass(frozen=True)
class ArtifactRecord:
    """A declared input, checkpoint, result, or diagnostic artifact."""

    role: str
    path: str
    sha256: Optional[str] = None
    size_bytes: Optional[int] = None
    required: bool = True
    producer_attempt_id: Optional[str] = None
    metadata: FrozenDict = field(default_factory=FrozenDict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", _require_text(self.role, "artifact role"))
        object.__setattr__(self, "path", _require_text(self.path, "artifact path"))
        if self.sha256 is not None:
            digest = str(self.sha256).lower()
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError("artifact sha256 must be a 64-character hex digest")
            object.__setattr__(self, "sha256", digest)
        if self.size_bytes is not None and int(self.size_bytes) < 0:
            raise ValueError("artifact size_bytes cannot be negative")
        if self.size_bytes is not None:
            object.__setattr__(self, "size_bytes", int(self.size_bytes))
        if not isinstance(self.required, bool):
            raise TypeError("artifact required must be a bool")
        object.__setattr__(self, "metadata", FrozenDict(self.metadata))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "path": self.path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "required": self.required,
            "producer_attempt_id": self.producer_attempt_id,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ArtifactRecord":
        return cls(**dict(value))


@dataclass(frozen=True)
class ArtifactIssue:
    code: str
    role: str
    path: str
    message: str
    expected: Optional[str | int] = None
    observed: Optional[str | int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", _require_text(self.code, "artifact issue code"))
        object.__setattr__(self, "role", _require_text(self.role, "artifact issue role"))
        object.__setattr__(self, "path", str(self.path))
        object.__setattr__(self, "message", _require_text(self.message, "artifact issue message"))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "role": self.role,
            "path": self.path,
            "message": self.message,
            "expected": self.expected,
            "observed": self.observed,
        }


@dataclass(frozen=True)
class Attempt:
    """Immutable identity and inputs for one calculation attempt.

    Runtime completion is stored separately by :class:`RetryStateStore`, so a
    planned attempt is never rewritten in-place after a kill or preemption.
    """

    run_id: str
    case_id: str
    stage: str
    state_id: str
    generation: int
    attempt_index: int
    force_mode: int
    restart_mode: str
    input_artifacts: Tuple[ArtifactRecord, ...] = ()
    metadata: FrozenDict = field(default_factory=FrozenDict)
    parent_attempt_id: Optional[str] = None
    correction_action_id: Optional[str] = None
    created_at: str = field(default_factory=utc_now)
    attempt_id: str = ""
    schema_version: int = 1

    def __post_init__(self) -> None:
        for label in ("run_id", "case_id", "stage", "state_id", "restart_mode"):
            object.__setattr__(self, label, _require_text(getattr(self, label), label))
        if int(self.generation) < 0 or int(self.attempt_index) < 0:
            raise ValueError("generation and attempt_index must be non-negative")
        if int(self.force_mode) not in (0, 1):
            raise ValueError("force_mode must be 0 or 1")
        if self.restart_mode not in {"pristine", "checkpoint", "resume_existing"}:
            raise ValueError("restart_mode must be pristine, checkpoint, or resume_existing")
        object.__setattr__(self, "generation", int(self.generation))
        object.__setattr__(self, "attempt_index", int(self.attempt_index))
        object.__setattr__(self, "force_mode", int(self.force_mode))
        object.__setattr__(
            self,
            "input_artifacts",
            _typed_tuple(self.input_artifacts, ArtifactRecord, "input_artifacts"),
        )
        object.__setattr__(self, "metadata", FrozenDict(self.metadata))
        identity = {
            "run_id": self.run_id,
            "case_id": self.case_id,
            "stage": self.stage,
            "state_id": self.state_id,
            "generation": self.generation,
            "attempt_index": self.attempt_index,
        }
        generated = stable_id("attempt", identity)
        if self.attempt_id and str(self.attempt_id) != generated:
            raise ValueError("attempt_id does not match the deterministic attempt identity")
        object.__setattr__(self, "attempt_id", generated)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "attempt_id": self.attempt_id,
            "run_id": self.run_id,
            "case_id": self.case_id,
            "stage": self.stage,
            "state_id": self.state_id,
            "generation": self.generation,
            "attempt_index": self.attempt_index,
            "force_mode": self.force_mode,
            "restart_mode": self.restart_mode,
            "parent_attempt_id": self.parent_attempt_id,
            "correction_action_id": self.correction_action_id,
            "created_at": self.created_at,
            "input_artifacts": [item.to_dict() for item in self.input_artifacts],
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Attempt":
        data = dict(value)
        data["input_artifacts"] = tuple(
            ArtifactRecord.from_dict(item) for item in data.get("input_artifacts", [])
        )
        return cls(**data)


@dataclass(frozen=True)
class AttemptCompletion:
    attempt_id: str
    status: str
    completed_at: str = field(default_factory=utc_now)
    result_artifacts: Tuple[ArtifactRecord, ...] = ()
    summary: FrozenDict = field(default_factory=FrozenDict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "attempt_id", _require_text(self.attempt_id, "attempt_id"))
        if self.status not in {"success", "failed", "interrupted", "cancelled"}:
            raise ValueError("invalid attempt completion status")
        object.__setattr__(
            self,
            "result_artifacts",
            _typed_tuple(self.result_artifacts, ArtifactRecord, "result_artifacts"),
        )
        object.__setattr__(self, "summary", FrozenDict(self.summary))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "status": self.status,
            "completed_at": self.completed_at,
            "result_artifacts": [item.to_dict() for item in self.result_artifacts],
            "summary": self.summary.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AttemptCompletion":
        data = dict(value)
        data["result_artifacts"] = tuple(
            ArtifactRecord.from_dict(item) for item in data.get("result_artifacts", [])
        )
        return cls(**data)


@dataclass(frozen=True)
class FailureEvent:
    handler: str
    category: str
    stage: str
    state_id: str
    message: str
    priority: int
    retryable: bool = True
    details: FrozenDict = field(default_factory=FrozenDict)
    fingerprint: str = ""
    event_id: str = ""

    def __post_init__(self) -> None:
        for label in ("handler", "category", "stage", "state_id", "message"):
            object.__setattr__(self, label, _require_text(getattr(self, label), label))
        if not isinstance(self.retryable, bool):
            raise TypeError("failure retryable must be a bool")
        object.__setattr__(self, "priority", int(self.priority))
        object.__setattr__(self, "details", FrozenDict(self.details))
        fingerprint = self.fingerprint or stable_id(
            "failure",
            {
                "handler": self.handler,
                "category": self.category,
                "stage": self.stage,
                "state_id": self.state_id,
            },
        )
        event_id = self.event_id or stable_id(
            "event",
            {
                "fingerprint": fingerprint,
                "message": self.message,
                "details": self.details,
            },
        )
        object.__setattr__(self, "fingerprint", fingerprint)
        object.__setattr__(self, "event_id", event_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "fingerprint": self.fingerprint,
            "handler": self.handler,
            "category": self.category,
            "stage": self.stage,
            "state_id": self.state_id,
            "message": self.message,
            "priority": self.priority,
            "retryable": self.retryable,
            "details": self.details.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FailureEvent":
        return cls(**dict(value))


@dataclass(frozen=True)
class CorrectionAction:
    handler: str
    action_type: str
    event_id: str
    reason: str
    parameters: FrozenDict = field(default_factory=FrozenDict)
    invalidates: Tuple[str, ...] = ()
    prerequisites: Tuple[str, ...] = ()
    max_applications: int = 1
    action_id: str = ""

    def __post_init__(self) -> None:
        for label in ("handler", "action_type", "event_id", "reason"):
            object.__setattr__(self, label, _require_text(getattr(self, label), label))
        if int(self.max_applications) < 1:
            raise ValueError("max_applications must be positive")
        object.__setattr__(self, "max_applications", int(self.max_applications))
        object.__setattr__(self, "parameters", FrozenDict(self.parameters))
        object.__setattr__(
            self,
            "invalidates",
            tuple(_require_text(item, "invalidation key") for item in self.invalidates),
        )
        object.__setattr__(
            self,
            "prerequisites",
            tuple(_require_text(item, "prerequisite key") for item in self.prerequisites),
        )
        action_id = self.action_id or stable_id(
            "correction",
            {
                "handler": self.handler,
                "action_type": self.action_type,
                "event_id": self.event_id,
                "parameters": self.parameters,
            },
        )
        object.__setattr__(self, "action_id", action_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_id": self.action_id,
            "handler": self.handler,
            "action_type": self.action_type,
            "event_id": self.event_id,
            "reason": self.reason,
            "parameters": self.parameters.to_dict(),
            "invalidates": list(self.invalidates),
            "prerequisites": list(self.prerequisites),
            "max_applications": self.max_applications,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CorrectionAction":
        return cls(**dict(value))


@dataclass(frozen=True)
class CorrectionRecord:
    source_attempt_id: str
    failure: FailureEvent
    action: CorrectionAction
    applied_at: str = field(default_factory=utc_now)
    outcome: str = "scheduled"

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_attempt_id", _require_text(self.source_attempt_id, "source_attempt_id"))
        if not isinstance(self.failure, FailureEvent):
            raise TypeError("correction failure must be a FailureEvent")
        if not isinstance(self.action, CorrectionAction):
            raise TypeError("correction action must be a CorrectionAction")
        if self.action.event_id != self.failure.event_id:
            raise ValueError("correction action is not linked to its failure event")
        if self.outcome not in {"scheduled", "applied", "failed", "superseded"}:
            raise ValueError("invalid correction outcome")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_attempt_id": self.source_attempt_id,
            "failure": self.failure.to_dict(),
            "action": self.action.to_dict(),
            "applied_at": self.applied_at,
            "outcome": self.outcome,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CorrectionRecord":
        return cls(
            source_attempt_id=str(value["source_attempt_id"]),
            failure=FailureEvent.from_dict(value["failure"]),
            action=CorrectionAction.from_dict(value["action"]),
            applied_at=str(value.get("applied_at") or utc_now()),
            outcome=str(value.get("outcome", "scheduled")),
        )


@dataclass(frozen=True)
class CorrectionHistory:
    records: Tuple[CorrectionRecord, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "records",
            _typed_tuple(self.records, CorrectionRecord, "correction records"),
        )

    def append(self, record: CorrectionRecord) -> "CorrectionHistory":
        return CorrectionHistory(self.records + (record,))

    def count_handler(self, handler: str) -> int:
        return sum(record.action.handler == handler for record in self.records)

    def count_action(self, handler: str, action_type: str) -> int:
        return sum(
            record.action.handler == handler and record.action.action_type == action_type
            for record in self.records
        )

    def count_failure(self, fingerprint: str) -> int:
        return sum(record.failure.fingerprint == fingerprint for record in self.records)

    def to_dict(self) -> Dict[str, Any]:
        return {"schema_version": 1, "records": [record.to_dict() for record in self.records]}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CorrectionHistory":
        return cls(tuple(CorrectionRecord.from_dict(item) for item in value.get("records", [])))


DEFAULT_HANDLER_BUDGETS = FrozenDict(
    {
        "InputAndProvenanceHandler": 2,
        "SCFConvergenceHandler": 5,
        "ElectronicStateHandler": 6,
        "GeometryMaxStepsHandler": 3,
        "GeometryStagnationHandler": 4,
        "CoordinateSystemHandler": 2,
        "HessianCapabilityHandler": 2,
        "FrequencyFlatteningHandler": 10,
        "PCMBackendHandler": 3,
        "OOMHandler": 3,
        "WalltimePreemptionHandler": 3,
        "ArtifactCorruptionHandler": 2,
    }
)


@dataclass(frozen=True)
class RetryPolicy:
    max_total_corrections: int = 20
    max_same_failure: int = 6
    handler_budgets: FrozenDict = field(default_factory=lambda: DEFAULT_HANDLER_BUDGETS)
    action_budgets: FrozenDict = field(default_factory=FrozenDict)

    def __post_init__(self) -> None:
        if int(self.max_total_corrections) < 1 or int(self.max_same_failure) < 1:
            raise ValueError("retry budgets must be positive")
        object.__setattr__(self, "max_total_corrections", int(self.max_total_corrections))
        object.__setattr__(self, "max_same_failure", int(self.max_same_failure))
        object.__setattr__(self, "handler_budgets", FrozenDict(self.handler_budgets))
        object.__setattr__(self, "action_budgets", FrozenDict(self.action_budgets))
        for label, values in (
            ("handler_budgets", self.handler_budgets),
            ("action_budgets", self.action_budgets),
        ):
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values.values()):
                raise ValueError(f"{label} values must be non-negative integers")

    def action_limit(self, action: CorrectionAction) -> int:
        key = f"{action.handler}:{action.action_type}"
        configured = self.action_budgets.get(key, action.max_applications)
        return min(int(configured), action.max_applications)

    def permits(
        self,
        action: CorrectionAction,
        event: FailureEvent,
        history: CorrectionHistory,
    ) -> Tuple[bool, str]:
        if len(history.records) >= self.max_total_corrections:
            return False, "global correction budget exhausted"
        handler_limit = int(self.handler_budgets.get(action.handler, 0))
        if history.count_handler(action.handler) >= handler_limit:
            return False, f"{action.handler} budget exhausted"
        if history.count_failure(event.fingerprint) >= self.max_same_failure:
            return False, "same-failure budget exhausted"
        if history.count_action(action.handler, action.action_type) >= self.action_limit(action):
            return False, f"{action.action_type} budget exhausted"
        return True, "permitted"


@dataclass(frozen=True)
class RetryDecision:
    status: str
    events: Tuple[FailureEvent, ...] = ()
    action: Optional[CorrectionAction] = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.status not in {"retry", "not_applicable", "blocked", "exhausted", "success"}:
            raise ValueError("invalid retry decision status")
        object.__setattr__(
            self,
            "events",
            _typed_tuple(self.events, FailureEvent, "retry events"),
        )
        if self.action is not None and not isinstance(self.action, CorrectionAction):
            raise TypeError("retry action must be a CorrectionAction")
        if self.status == "retry" and self.action is None:
            raise ValueError("retry decision requires one correction action")
        if self.status != "retry" and self.action is not None:
            raise ValueError("only retry decisions may contain an action")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "events": [event.to_dict() for event in self.events],
            "action": self.action.to_dict() if self.action is not None else None,
        }
