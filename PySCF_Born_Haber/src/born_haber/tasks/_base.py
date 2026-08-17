"""Common task-construction and fail-closed execution behavior."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from ..models import ArtifactRef, TaskSpec


class TaskBackendNotImplemented(RuntimeError):
    """Raised when an execution stub is called before backend implementation."""


def _require_unique_artifact_ids(task_type: str, inputs: Sequence[ArtifactRef]) -> None:
    artifact_ids = Counter(item.artifact_id for item in inputs)
    duplicates = sorted(
        artifact_id for artifact_id, count in artifact_ids.items() if count > 1
    )
    if duplicates:
        raise ValueError(
            f"{task_type} received duplicate upstream artifact_id values: {duplicates}"
        )


def require_exact_input_roles(
    task_type: str,
    inputs: Sequence[ArtifactRef],
    required_roles: Sequence[str],
) -> None:
    """Require the exact role multiset, rejecting missing, duplicate, or extra edges."""
    _require_unique_artifact_ids(task_type, inputs)
    actual = Counter(item.role for item in inputs)
    required = Counter(required_roles)
    if actual != required:
        raise ValueError(
            f"{task_type} requires exact input roles {sorted(required.elements())}; "
            f"got {sorted(actual.elements())}"
        )


def require_balanced_input_roles(
    task_type: str,
    inputs: Sequence[ArtifactRef],
    grouped_roles: Sequence[str],
) -> int:
    """Require one artifact of every role per conformer, with no extra roles.

    Artifact metadata does not exist yet, so this only checks cardinality.  The
    execution backend must still match each triplet by case/state/conformer,
    geometry, method, phase, and checksum before consuming it.
    """
    _require_unique_artifact_ids(task_type, inputs)
    expected = set(grouped_roles)
    actual = Counter(item.role for item in inputs)
    if set(actual) != expected:
        raise ValueError(
            f"{task_type} accepts only grouped input roles {sorted(expected)}; "
            f"got {sorted(actual)}"
        )
    counts = {actual[role] for role in grouped_roles}
    if len(counts) != 1 or not counts or next(iter(counts)) < 1:
        raise ValueError(
            f"{task_type} requires equal positive counts for roles {sorted(expected)}; "
            f"got {dict(actual)}"
        )
    return next(iter(counts))


def build_task_spec(
    task_type: str,
    identity: Mapping[str, Any],
    scientific_config: Mapping[str, Any],
    inputs: Sequence[ArtifactRef] = (),
    *,
    required_identity_fields: Sequence[str],
) -> TaskSpec:
    for field in required_identity_fields:
        value = identity.get(field)
        if value is None or value == "":
            raise ValueError(f"{task_type} requires identity.{field}")
    if not scientific_config:
        raise ValueError(f"{task_type} requires an explicit scientific_config")
    return TaskSpec(
        task_type=task_type,
        identity=dict(identity),
        scientific_config=dict(scientific_config),
        inputs=tuple(inputs),
    )


def execution_not_implemented(
    task_type: str,
    *,
    missing_gates: Sequence[str] = (),
) -> None:
    detail = ""
    if missing_gates:
        detail = "; blocked until execution validates " + ", ".join(missing_gates)
    raise TaskBackendNotImplemented(
        f"{task_type} backend is not implemented; no scientific result was produced{detail}"
    )
