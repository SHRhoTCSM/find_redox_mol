"""Serializable task and artifact identity models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .provenance import canonical_sha256


@dataclass(frozen=True)
class ArtifactRef:
    """Identity-only upstream edge; not an execution compatibility record.

    Runtime execution remains blocked until loaded result metadata can prove
    case/state/conformer, geometry, method/phase, schema, and checksum gates.
    """

    role: str
    artifact_id: str
    sha256: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "artifact_id": self.artifact_id, "sha256": self.sha256}


@dataclass(frozen=True)
class TaskSpec:
    task_type: str
    identity: Mapping[str, Any]
    scientific_config: Mapping[str, Any]
    inputs: Sequence[ArtifactRef] = field(default_factory=tuple)

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type,
            "identity": dict(self.identity),
            "scientific_config": dict(self.scientific_config),
            "inputs": [
                item.as_dict()
                for item in sorted(
                    self.inputs,
                    key=lambda value: (value.role, value.artifact_id, value.sha256),
                )
            ],
        }

    @property
    def task_id(self) -> str:
        return f"sha256:{canonical_sha256(self.canonical_payload())}"


def artifact_id_for_result(result_without_artifact_id: Mapping[str, Any]) -> str:
    if "artifact_id" in result_without_artifact_id:
        raise ValueError("artifact_id must be excluded from the canonical result payload")
    return f"sha256:{canonical_sha256(dict(result_without_artifact_id))}"
