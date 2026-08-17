"""RRHO/qRRHO post-processing task contract consuming a raw frequency artifact."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..models import ArtifactRef, TaskSpec
from ._base import build_task_spec, execution_not_implemented, require_exact_input_roles

TASK_TYPE = "thermo"


def build_task(identity: Mapping[str, Any], config: Mapping[str, Any], inputs: Sequence[ArtifactRef]) -> TaskSpec:
    require_exact_input_roles(TASK_TYPE, inputs, ("gas_frequency",))
    return build_task_spec(
        TASK_TYPE,
        identity,
        config,
        inputs,
        required_identity_fields=("case_id", "state_id", "conformer_id", "thermo_model_id"),
    )


def execute(_: TaskSpec) -> None:
    execution_not_implemented(TASK_TYPE)
