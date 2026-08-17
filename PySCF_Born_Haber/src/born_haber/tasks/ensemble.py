"""State-specific conformer free-energy ensemble task contract."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..models import ArtifactRef, TaskSpec
from ._base import build_task_spec, execution_not_implemented, require_balanced_input_roles

TASK_TYPE = "ensemble"


def build_task(identity: Mapping[str, Any], config: Mapping[str, Any], inputs: Sequence[ArtifactRef]) -> TaskSpec:
    require_balanced_input_roles(
        TASK_TYPE, inputs, ("thermo", "gas_sp", "solvation_pair")
    )
    return build_task_spec(
        TASK_TYPE,
        identity,
        config,
        inputs,
        required_identity_fields=("case_id", "state_id"),
    )


def execute(_: TaskSpec) -> None:
    execution_not_implemented(
        TASK_TYPE,
        missing_gates=(
            "one matched thermo/gas_sp/solvation_pair triplet per retained conformer",
            "same case/state/conformer and geometry checksums within each triplet",
            "same thermal model, temperature, standard state, and electronic signatures",
            "retained/excluded conformer provenance and degeneracy",
        ),
    )
