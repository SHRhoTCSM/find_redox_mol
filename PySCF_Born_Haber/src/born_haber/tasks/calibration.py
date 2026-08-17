"""Reference-electrode calibration artifact task contract."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..models import ArtifactRef, TaskSpec
from ._base import build_task_spec, execution_not_implemented, require_exact_input_roles

TASK_TYPE = "calibration"


def build_task(identity: Mapping[str, Any], config: Mapping[str, Any], inputs: Sequence[ArtifactRef] = ()) -> TaskSpec:
    mode = config.get("mode")
    if mode == "computed_reference_cycle":
        require_exact_input_roles(
            TASK_TYPE,
            inputs,
            ("reference_oxidized_ensemble", "reference_reduced_ensemble"),
        )
    elif mode == "experimental_reference":
        require_exact_input_roles(TASK_TYPE, inputs, ())
    else:
        raise ValueError(
            "calibration requires scientific_config.mode to be "
            "'computed_reference_cycle' or 'experimental_reference'"
        )
    return build_task_spec(
        TASK_TYPE,
        identity,
        config,
        inputs,
        required_identity_fields=("calibration_id", "reference_scale"),
    )


def execute(_: TaskSpec) -> None:
    execution_not_implemented(
        TASK_TYPE,
        missing_gates=(
            "reference ensemble identity and completeness for computed_reference_cycle",
            "reference experimental potential/electron count/source citation",
            "reference scale and calibration equation",
            "input artifact schemas and checksums",
        ),
    )
