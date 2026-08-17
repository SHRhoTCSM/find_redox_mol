"""Final component-ledger and redox-potential assembly task contract."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..models import ArtifactRef, TaskSpec
from ._base import build_task_spec, execution_not_implemented, require_exact_input_roles

TASK_TYPE = "cycle"


def build_task(identity: Mapping[str, Any], config: Mapping[str, Any], inputs: Sequence[ArtifactRef]) -> TaskSpec:
    require_exact_input_roles(
        TASK_TYPE,
        inputs,
        ("oxidized_ensemble", "reduced_ensemble", "calibration"),
    )
    return build_task_spec(
        TASK_TYPE,
        identity,
        config,
        inputs,
        required_identity_fields=("case_id", "transition_id"),
    )


def execute(_: TaskSpec) -> None:
    execution_not_implemented(
        TASK_TYPE,
        missing_gates=(
            "oxidized/reduced ensemble case and state identity",
            "matching temperature, standard state, thermo model, and method family",
            "calibration mode/reference scale/equation compatibility",
            "component units, coefficients, artifact schemas, and checksums",
        ),
    )
