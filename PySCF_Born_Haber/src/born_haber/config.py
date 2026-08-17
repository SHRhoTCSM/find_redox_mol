"""Strict scientific configuration validation.

No scientific setting is inferred here.  Every value that changes a
Hamiltonian, thermochemistry model, conformer ensemble, or reference scale is
required explicitly and a missing/null value is a hard failure.
"""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence


class ConfigError(ValueError):
    """Raised when a required scientific choice is absent or inconsistent."""


_METHOD_FIELDS = (
    "xc",
    "basis",
    "dispersion",
    "grid_level",
    "scf_conv_tol",
    "scf_max_cycle",
    "density_fitting",
    "auxbasis",
)


def _get_path(config: Mapping[str, Any], path: str) -> Any:
    value: Any = config
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ConfigError(f"missing required configuration field: {path}")
        value = value[part]
    if value is None or value == "" or (
        isinstance(value, str) and "__REQUIRED__" in value
    ):
        raise ConfigError(f"configuration field requires an explicit value: {path}")
    return value


def _require_object(config: Mapping[str, Any], path: str) -> Mapping[str, Any]:
    value = _get_path(config, path)
    if not isinstance(value, Mapping):
        raise ConfigError(f"configuration field must be an object: {path}")
    return value


def _require_string(config: Mapping[str, Any], path: str) -> str:
    value = _get_path(config, path)
    if not isinstance(value, str):
        raise ConfigError(f"configuration field must be a string: {path}")
    return value


def _require_integer(
    config: Mapping[str, Any], path: str, *, minimum: int | None = None
) -> int:
    value = _get_path(config, path)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"configuration field must be an integer: {path}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"configuration field must be >= {minimum}: {path}")
    return value


def _require_bool(config: Mapping[str, Any], path: str) -> bool:
    value = _get_path(config, path)
    if not isinstance(value, bool):
        raise ConfigError(f"configuration field must be boolean: {path}")
    return value


def _reject_unknown_fields(
    value: Mapping[str, Any], path: str, allowed: Sequence[str]
) -> None:
    unknown = set(value) - set(allowed)
    if unknown:
        raise ConfigError(f"unknown configuration fields at {path}: {sorted(unknown)}")


def _require_finite_number(config: Mapping[str, Any], path: str, *, positive: bool = False) -> float:
    value = _get_path(config, path)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"configuration field must be numeric: {path}")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"configuration field must be finite: {path}")
    if positive and number <= 0:
        raise ConfigError(f"configuration field must be positive: {path}")
    return number


def _require_choice(config: Mapping[str, Any], path: str, choices: Sequence[str]) -> str:
    value = _require_string(config, path).lower()
    if value not in choices:
        raise ConfigError(f"{path} must be one of {sorted(choices)}, got {value!r}")
    return value


def _validate_method(config: Mapping[str, Any], method_name: str) -> None:
    method_path = f"methods.{method_name}"
    method = _require_object(config, method_path)
    _reject_unknown_fields(method, method_path, _METHOD_FIELDS)
    for field in _METHOD_FIELDS:
        _get_path(config, f"{method_path}.{field}")
    for field in ("xc", "basis", "dispersion", "auxbasis"):
        _require_string(config, f"{method_path}.{field}")
    _require_integer(config, f"{method_path}.grid_level", minimum=0)
    _require_finite_number(config, f"methods.{method_name}.scf_conv_tol", positive=True)
    _require_integer(config, f"{method_path}.scf_max_cycle", minimum=1)
    _require_bool(config, f"{method_path}.density_fitting")


def validate_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return a detached configuration dictionary.

    This is deliberately stricter than a convenience CLI: no default solvent,
    dielectric, qRRHO model, conformer policy, or electrode reference is added.
    """

    if not isinstance(raw, Mapping):
        raise ConfigError("configuration root must be an object")
    config = deepcopy(dict(raw))

    _reject_unknown_fields(
        config,
        "$",
        (
            "schema_name",
            "schema_version",
            "run_id",
            "case",
            "methods",
            "phases",
            "conformers",
            "thermochemistry",
            "calibration",
            "execution",
        ),
    )

    if _require_string(config, "schema_name") != "born_haber.run_config":
        raise ConfigError("schema_name must be born_haber.run_config")
    _require_string(config, "schema_version")
    _require_string(config, "run_id")
    case = _require_object(config, "case")
    _reject_unknown_fields(
        case,
        "case",
        ("case_id", "structure_id", "states", "transition", "structure_provenance"),
    )
    _require_string(config, "case.case_id")
    structure_id = _require_string(config, "case.structure_id")
    if re.fullmatch(r"sha256:[0-9a-fA-F]{64}", structure_id) is None:
        raise ConfigError("case.structure_id must be sha256:<64 hexadecimal characters>")
    structure_status = _require_choice(
        config,
        "case.structure_provenance.status",
        ("source_exact", "seed_from_source", "reconstructed", "unavailable"),
    )
    if structure_status == "unavailable":
        raise ConfigError("an executable run config cannot use an unavailable structure")
    provenance = _require_object(config, "case.structure_provenance")
    _reject_unknown_fields(
        provenance,
        "case.structure_provenance",
        ("status", "source_record", "source_sha256"),
    )
    _require_string(config, "case.structure_provenance.source_record")
    source_sha256 = _require_string(config, "case.structure_provenance.source_sha256")
    if re.fullmatch(r"sha256:[0-9a-fA-F]{64}", source_sha256) is None:
        raise ConfigError("case.structure_provenance.source_sha256 must be sha256:<64 hexadecimal characters>")
    _require_choice(config, "case.transition.direction", ("reduction",))
    transition = _require_object(config, "case.transition")
    _reject_unknown_fields(transition, "case.transition", ("direction", "n_electrons"))
    _require_integer(config, "case.transition.n_electrons", minimum=1)

    states = _require_object(config, "case.states")
    _reject_unknown_fields(states, "case.states", ("oxidized", "reduced"))
    for state_name in ("oxidized", "reduced"):
        state_path = f"case.states.{state_name}"
        state = _require_object(config, state_path)
        _reject_unknown_fields(state, state_path, ("charge", "spin_2s"))
        _require_integer(config, f"{state_path}.charge")
        _require_integer(config, f"{state_path}.spin_2s", minimum=0)

    methods = _require_object(config, "methods")
    _reject_unknown_fields(methods, "methods", ("geometry", "frequency", "energy"))
    for method_name in ("geometry", "frequency", "energy"):
        _validate_method(config, method_name)

    method_xcs = {str(config["methods"][name]["xc"]).lower() for name in ("geometry", "frequency", "energy")}
    if len(method_xcs) != 1:
        raise ConfigError("geometry, frequency, and energy must use one explicit XC family")
    xc = next(iter(method_xcs))
    if xc not in {"wb97x-d3bj", "b3lyp"}:
        raise ConfigError("only wb97x-d3bj and b3lyp method families are in project scope")
    bases = {name: str(config["methods"][name]["basis"]).lower() for name in ("geometry", "frequency", "energy")}
    if xc == "wb97x-d3bj":
        if any("d3bj" not in str(config["methods"][name]["dispersion"]).lower() for name in bases):
            raise ConfigError("wb97x-d3bj requires an explicit d3bj dispersion declaration at every method level")
        if bases["geometry"] not in {"def2-svpd", "def2-tzvpd"}:
            raise ConfigError("wb97x-d3bj geometry basis must be def2-svpd or def2-tzvpd")
        if bases["frequency"] != bases["geometry"]:
            raise ConfigError("wb97x-d3bj frequency basis must match the geometry basis")
        if bases["energy"] != "def2-tzvpd":
            raise ConfigError("wb97x-d3bj energy basis must be def2-tzvpd")
    else:
        if any(value != "6-311++g(d,p)" for value in bases.values()):
            raise ConfigError("b3lyp geometry, frequency, and energy basis must be 6-311++G(d,p)")
        if any(str(config["methods"][name]["dispersion"]).lower() != "none" for name in bases):
            raise ConfigError("the scoped B3LYP/6-311++G(d,p) profile requires dispersion='none'")

    if _require_choice(config, "phases.gas.kind", ("gas",)) != "gas":  # pragma: no cover
        raise ConfigError("phases.gas.kind must be gas")
    phases = _require_object(config, "phases")
    _reject_unknown_fields(phases, "phases", ("gas", "solution"))
    gas = _require_object(config, "phases.gas")
    if set(gas) != {"kind"}:
        raise ConfigError("phases.gas cannot contain solvent parameters")
    solution = _require_object(config, "phases.solution")
    _reject_unknown_fields(solution, "phases.solution", ("kind", "parameters"))
    solution_kind = _require_choice(config, "phases.solution.kind", ("smd", "pcm"))
    parameters = _require_object(config, "phases.solution.parameters")
    if solution_kind == "smd":
        _reject_unknown_fields(
            parameters,
            "phases.solution.parameters",
            (
                "solvent_name",
                "solvent_descriptors",
                "lebedev_order",
                "cavity_radii_set",
                "surface_discretization",
            ),
        )
        for field in ("solvent_name", "lebedev_order", "cavity_radii_set", "surface_discretization"):
            _get_path(config, f"phases.solution.parameters.{field}")
        for field in ("solvent_name", "cavity_radii_set", "surface_discretization"):
            _require_string(config, f"phases.solution.parameters.{field}")
        _require_integer(config, "phases.solution.parameters.lebedev_order", minimum=1)
        descriptors = _get_path(config, "phases.solution.parameters.solvent_descriptors")
        if not isinstance(descriptors, list) or len(descriptors) != 8:
            raise ConfigError("SMD solvent_descriptors must contain exactly 8 explicit values")
        for index, value in enumerate(descriptors):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ConfigError(f"SMD solvent_descriptors[{index}] must be finite numeric")
    else:
        _reject_unknown_fields(
            parameters,
            "phases.solution.parameters",
            ("method", "epsilon", "lebedev_order", "cavity_radii_set", "surface_discretization"),
        )
        _require_string(config, "phases.solution.parameters.method")
        _require_finite_number(config, "phases.solution.parameters.epsilon", positive=True)
        _require_integer(config, "phases.solution.parameters.lebedev_order", minimum=1)
        _require_string(config, "phases.solution.parameters.cavity_radii_set")
        _require_string(config, "phases.solution.parameters.surface_discretization")

    conformers = _require_object(config, "conformers")
    _reject_unknown_fields(
        conformers,
        "conformers",
        ("mode", "sampling_phase", "energy_window_kcal_mol", "dedup_rmsd_angstrom", "minimum_retained"),
    )
    _require_choice(config, "conformers.mode", ("provided", "crest"))
    _require_string(config, "conformers.sampling_phase")
    _require_finite_number(config, "conformers.energy_window_kcal_mol", positive=True)
    _require_finite_number(config, "conformers.dedup_rmsd_angstrom", positive=True)
    _require_integer(config, "conformers.minimum_retained", minimum=1)

    thermo = _require_object(config, "thermochemistry")
    _reject_unknown_fields(
        thermo,
        "thermochemistry",
        (
            "temperature_K",
            "pressure_Pa",
            "primary_model",
            "qrrho_implementation",
            "qrrho_damping_exponent",
            "qrrho_rotor_inertia_kg_m2",
            "frequency_scale",
            "numerical_cutoff_cm1",
            "qrrho_reference_frequencies_cm1",
            "standard_state",
        ),
    )
    _require_finite_number(config, "thermochemistry.temperature_K", positive=True)
    _require_finite_number(config, "thermochemistry.pressure_Pa", positive=True)
    _require_choice(config, "thermochemistry.primary_model", ("rrho", "qrrho"))
    _require_string(config, "thermochemistry.qrrho_implementation")
    _require_finite_number(config, "thermochemistry.qrrho_damping_exponent", positive=True)
    _require_finite_number(config, "thermochemistry.qrrho_rotor_inertia_kg_m2", positive=True)
    _require_finite_number(config, "thermochemistry.frequency_scale", positive=True)
    _require_finite_number(config, "thermochemistry.numerical_cutoff_cm1", positive=True)
    refs = _get_path(config, "thermochemistry.qrrho_reference_frequencies_cm1")
    if not isinstance(refs, list) or not refs:
        raise ConfigError("thermochemistry.qrrho_reference_frequencies_cm1 must be a non-empty list")
    for index, value in enumerate(refs):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0
        ):
            raise ConfigError(f"qRRHO reference frequency {index} must be positive numeric")
    _require_choice(config, "thermochemistry.standard_state", ("1atm", "1m"))

    calibration_mode = _require_choice(
        config, "calibration.mode", ("computed_reference_cycle", "experimental_reference")
    )
    calibration = _require_object(config, "calibration")
    common_calibration = ("mode", "reference_scale", "source_citation", "equation_id")
    _require_string(config, "calibration.reference_scale")
    _require_string(config, "calibration.source_citation")
    _require_string(config, "calibration.equation_id")
    if calibration_mode == "computed_reference_cycle":
        _reject_unknown_fields(
            calibration,
            "calibration",
            (*common_calibration, "reference_case_id", "reference_experimental_potential_V", "reference_n_electrons"),
        )
        _require_string(config, "calibration.reference_case_id")
        _require_finite_number(config, "calibration.reference_experimental_potential_V")
        _require_integer(config, "calibration.reference_n_electrons", minimum=1)
    else:
        _reject_unknown_fields(
            calibration,
            "calibration",
            (*common_calibration, "offset_V", "offset_definition"),
        )
        _require_finite_number(config, "calibration.offset_V")
        _require_string(config, "calibration.offset_definition")

    execution = _require_object(config, "execution")
    derivative_mode = _require_choice(
        config,
        "execution.frequency_derivative_mode",
        ("analytic", "finite_difference_gradient", "finite_difference_energy"),
    )
    execution_fields = (
        "backend",
        "environment_reuse_policy",
        "frequency_derivative_mode",
    )
    if derivative_mode == "analytic":
        _reject_unknown_fields(execution, "execution", execution_fields)
    else:
        _reject_unknown_fields(
            execution,
            "execution",
            (*execution_fields, "finite_difference_step_bohr"),
        )
        _require_finite_number(
            config, "execution.finite_difference_step_bohr", positive=True
        )
    _require_choice(config, "execution.backend", ("cpu", "gpu"))
    _require_choice(config, "execution.environment_reuse_policy", ("exact", "approved_matrix"))
    return config


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot load configuration {config_path}: {exc}") from exc
    return validate_config(payload)
