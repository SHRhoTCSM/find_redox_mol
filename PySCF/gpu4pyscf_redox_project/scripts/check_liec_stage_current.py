#!/usr/bin/env python3
"""Fail-closed resume validator for ``run_liec_n_pcm.sh`` stage artifacts.

Exit status 0 means that the requested successful result belongs to the exact
current upstream files and run settings.  Any missing, malformed, stale, or
unknown contract exits nonzero so the shell runner recomputes the stage.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.metadata
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


STAGE_NAMES = {
    "stage1": (1, "stage1_optimize_reference_q"),
    "stage2": (1, "stage2_frontier_screen_q"),
    "stage4": (2, "stage4_adiabatic_relaxation"),
    "stage5": (2, "stage5_direct_solution_thermochemistry"),
}
SOFTWARE_PACKAGES = (
    "pyscf",
    "gpu4pyscf",
    "numpy",
    "cupy",
    "geometric",
    "pyscf_dispersion",
    "dftd3",
    "dftd4",
)


class StageCurrentError(RuntimeError):
    """Raised when a result cannot safely be reused."""


@dataclass(frozen=True)
class ExpectedRun:
    device: str
    opt_xc: str
    opt_basis: str
    final_xc: str
    final_basis: str
    pcm_method: str
    pcm_eps: float
    pcm_lebedev_order: int
    initial_maxsteps: int
    frontier_window: int = 3
    thermal_model: str = "both"
    thermal_phase: str = "pcm"
    temperature_K: float = 298.15
    pressure_Pa: float = 101325.0
    max_center_gradient_au: float = 3.0e-4
    max_hessian_antisymmetry: float = 1.0e-5


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def settings_signature(settings: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(settings), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _distribution_version(import_name: str) -> Dict[str, Optional[str]]:
    candidates = sorted(
        importlib.metadata.packages_distributions().get(import_name, [])
    )
    if import_name == "gpu4pyscf":
        candidates.extend(
            (
                "gpu4pyscf",
                "gpu4pyscf-cuda13x",
                "gpu4pyscf-cuda12x",
                "gpu4pyscf-cuda11x",
            )
        )
    else:
        candidates.append(import_name)
    seen = set()
    for distribution in candidates:
        normalized = str(distribution)
        if normalized.lower() in seen:
            continue
        seen.add(normalized.lower())
        try:
            return {
                "distribution": normalized,
                "version": importlib.metadata.version(normalized),
            }
        except importlib.metadata.PackageNotFoundError:
            continue
    return {"distribution": None, "version": None}


def current_software_versions() -> Dict[str, Dict[str, Optional[str]]]:
    return {name: _distribution_version(name) for name in SOFTWARE_PACKAGES}


def _load_object(path: Path, label: str) -> Dict[str, Any]:
    if not path.is_file():
        raise StageCurrentError(f"{label} does not exist: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise StageCurrentError(f"Cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise StageCurrentError(f"{label} root is not a JSON object: {path}")
    return value


def _resolved_path(raw: Any, owner_path: Path, label: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise StageCurrentError(f"{label} path is missing or malformed")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = owner_path.parent / path
    return path.resolve()


def _expect_exact_path(
    raw: Any, owner_path: Path, expected_path: Path, label: str
) -> Path:
    actual = _resolved_path(raw, owner_path, label)
    expected = expected_path.expanduser().resolve()
    if actual != expected:
        raise StageCurrentError(f"{label} path mismatch: {actual} != {expected}")
    return actual


def _expect_hashed_file(
    owner: Mapping[str, Any],
    owner_path: Path,
    *,
    path_key: str,
    sha_key: str,
    label: str,
    expected_path: Optional[Path] = None,
) -> Path:
    path = _resolved_path(owner.get(path_key), owner_path, label)
    if expected_path is not None and path != expected_path.expanduser().resolve():
        raise StageCurrentError(
            f"{label} path mismatch: {path} != {expected_path.expanduser().resolve()}"
        )
    expected_sha = owner.get(sha_key)
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise StageCurrentError(f"{label} lacks a valid {sha_key}")
    if not path.is_file():
        raise StageCurrentError(f"{label} does not exist: {path}")
    actual_sha = file_sha256(path)
    if actual_sha != expected_sha:
        raise StageCurrentError(
            f"{label} SHA256 mismatch: stored={expected_sha}, actual={actual_sha}"
        )
    return path


def _expect_result_identity(
    data: Mapping[str, Any], stage: str, tag: str, direction: Optional[str]
) -> None:
    if stage not in STAGE_NAMES:
        raise StageCurrentError(f"Unknown stage selector: {stage!r}")
    schema, stage_name = STAGE_NAMES[stage]
    if data.get("schema_version") != schema:
        raise StageCurrentError(
            f"{stage} schema_version={data.get('schema_version')!r}, expected {schema}"
        )
    if data.get("status") != "success":
        raise StageCurrentError(f"{stage} status is not success")
    if data.get("stage") != stage_name:
        raise StageCurrentError(
            f"{stage} identity mismatch: {data.get('stage')!r} != {stage_name!r}"
        )
    if data.get("tag") != tag:
        raise StageCurrentError(
            f"{stage} tag mismatch: {data.get('tag')!r} != {tag!r}"
        )
    if stage in {"stage4", "stage5"}:
        if direction not in {"reduction", "oxidation"}:
            raise StageCurrentError(f"{stage} requires an expected direction")
        if data.get("direction") != direction:
            raise StageCurrentError(
                f"{stage} direction mismatch: {data.get('direction')!r} != {direction!r}"
            )


def _expect_runtime(data: Mapping[str, Any], expected: ExpectedRun, label: str) -> None:
    if data.get("device") != expected.device:
        raise StageCurrentError(
            f"{label} device mismatch: {data.get('device')!r} != {expected.device!r}"
        )
    versions = data.get("software_versions")
    current = current_software_versions()
    if not isinstance(versions, Mapping) or dict(versions) != current:
        raise StageCurrentError(f"{label} software_versions differ from this runtime")


def _expect_number(actual: Any, expected: float, label: str) -> None:
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        raise StageCurrentError(f"{label} is not numeric")
    value = float(actual)
    if not math.isfinite(value) or not math.isclose(
        value, float(expected), rel_tol=0.0, abs_tol=1.0e-12
    ):
        raise StageCurrentError(f"{label} mismatch: {actual!r} != {expected!r}")


@functools.lru_cache(maxsize=8)
def _expected_method_payloads(
    expected: ExpectedRun,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Resolve the exact stage methods from the same code used by the stages.

    Importing here (rather than at module import) keeps missing-result checks
    lightweight.  A successful cache candidate must, however, match every
    current grid/SCF/DF/provenance field, not merely XC/basis/PCM labels.
    """
    try:
        from redox_common import OPT_SETTINGS, resolved_method_settings
        from stage2_frontier_screen_q import FRONTIER_SETTINGS
    except Exception as exc:
        raise StageCurrentError(
            f"Cannot resolve current method contracts: {type(exc).__name__}: {exc}"
        ) from exc

    opt_settings = dict(OPT_SETTINGS)
    opt_settings.update(
        {
            "xc": expected.opt_xc,
            "basis": expected.opt_basis,
            "max_geometry_steps": expected.initial_maxsteps,
        }
    )
    final_settings = dict(FRONTIER_SETTINGS)
    final_settings.update({"xc": expected.final_xc, "basis": expected.final_basis})
    solvent = {
        "solvent_model": "pcm",
        "pcm_method": expected.pcm_method,
        "pcm_eps": expected.pcm_eps,
        "pcm_lebedev_order": expected.pcm_lebedev_order,
    }
    return (
        resolved_method_settings(opt_settings, **solvent),
        resolved_method_settings(final_settings, **solvent),
    )


@functools.lru_cache(maxsize=1)
def _expected_thermal_constants() -> Tuple[Dict[str, Any], str]:
    try:
        from redox_frequency import HESSIAN_CAPABILITY_POLICY
        from redox_thermo import QRRHO_IMPLEMENTATION_ID
    except Exception as exc:
        raise StageCurrentError(
            f"Cannot resolve current thermal contracts: {type(exc).__name__}: {exc}"
        ) from exc
    return dict(HESSIAN_CAPABILITY_POLICY), str(QRRHO_IMPLEMENTATION_ID)


@functools.lru_cache(maxsize=1)
def _expected_geometry_thresholds() -> Dict[str, float]:
    try:
        from redox_common import GEOMETRIC_CONVERGENCE_THRESHOLDS
    except Exception as exc:
        raise StageCurrentError(
            f"Cannot resolve current geometry thresholds: {type(exc).__name__}: {exc}"
        ) from exc
    return dict(GEOMETRIC_CONVERGENCE_THRESHOLDS)


def _normalized_reference_profile(
    path: Path, expected: ExpectedRun
) -> Tuple[Dict[str, Any], str]:
    try:
        from redox_reference import load_reference_profile, reference_profile_signature

        profile = load_reference_profile(
            path,
            temperature_K=expected.temperature_K,
            pressure_Pa=expected.pressure_Pa,
            phase="implicit_solution",
            solvent_model="pcm",
            pcm_method=expected.pcm_method,
            pcm_eps=expected.pcm_eps,
            pcm_lebedev_order=expected.pcm_lebedev_order,
        )
        return profile, reference_profile_signature(profile)
    except Exception as exc:
        raise StageCurrentError(
            f"Reference profile is not valid for the current run: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _expect_geometry_optimization_contract(data: Any, label: str) -> None:
    if not isinstance(data, Mapping):
        raise StageCurrentError(f"{label} geometry optimization record is malformed")
    if data.get("converged") is not True:
        raise StageCurrentError(f"{label} geometry optimization is not marked converged")
    thresholds = data.get("convergence_thresholds")
    if (
        not isinstance(thresholds, Mapping)
        or dict(thresholds) != _expected_geometry_thresholds()
    ):
        raise StageCurrentError(
            f"{label} geometry convergence thresholds differ from the current contract"
        )
    gate = data.get("scf_convergence_gate")
    if not isinstance(gate, Mapping):
        raise StageCurrentError(f"{label} SCF convergence gate evidence is missing")
    if gate.get("enabled") is not True:
        raise StageCurrentError(f"{label} SCF convergence gate is not enabled")
    if gate.get("all_returned_gradients_scf_converged") is not True:
        raise StageCurrentError(
            f"{label} has a returned geometry gradient without converged SCF evidence"
        )
    geometry_evaluations = gate.get("geometry_evaluations")
    if (
        isinstance(geometry_evaluations, bool)
        or not isinstance(geometry_evaluations, int)
        or geometry_evaluations < 1
    ):
        raise StageCurrentError(
            f"{label} SCF gate geometry_evaluations must be an integer >= 1"
        )
    evaluations = gate.get("evaluations")
    if not isinstance(evaluations, list) or len(evaluations) != geometry_evaluations:
        raise StageCurrentError(
            f"{label} SCF gate evaluations length does not match geometry_evaluations"
        )
    computed_retry_attempts = 0
    for index, entry in enumerate(evaluations):
        if not isinstance(entry, Mapping):
            raise StageCurrentError(
                f"{label} SCF gate evaluation {index} is malformed"
            )
        if entry.get("scf_converged") is not True:
            raise StageCurrentError(
                f"{label} SCF gate evaluation {index} is not SCF-converged"
            )
        if entry.get("gradient_evaluated") is not True:
            raise StageCurrentError(
                f"{label} SCF gate evaluation {index} did not evaluate a gradient"
            )
        attempts = entry.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            raise StageCurrentError(
                f"{label} SCF gate evaluation {index} has no SCF attempts"
            )
        computed_retry_attempts += max(0, len(attempts) - 1)
    recorded_retry_attempts = gate.get("scf_retry_attempts")
    if (
        isinstance(recorded_retry_attempts, bool)
        or not isinstance(recorded_retry_attempts, int)
        or recorded_retry_attempts != computed_retry_attempts
    ):
        raise StageCurrentError(
            f"{label} SCF gate scf_retry_attempts is inconsistent with evaluations"
        )


def _expect_method(
    method: Any,
    signature: Any,
    *,
    label: str,
    xc: str,
    basis: str,
    expected: ExpectedRun,
    require_initial_maxsteps: bool,
) -> Mapping[str, Any]:
    if not isinstance(method, Mapping):
        raise StageCurrentError(f"{label} is not an object")
    if not isinstance(signature, str) or settings_signature(method) != signature:
        raise StageCurrentError(f"{label} signature is missing or inconsistent")
    required = {
        "xc": xc,
        "basis": basis,
        "solvent_model": "pcm",
        "phase": "implicit_solution",
        "pcm_method": expected.pcm_method,
    }
    for key, value in required.items():
        if method.get(key) != value:
            raise StageCurrentError(
                f"{label}.{key} mismatch: {method.get(key)!r} != {value!r}"
            )
    _expect_number(method.get("pcm_eps"), expected.pcm_eps, f"{label}.pcm_eps")
    if method.get("pcm_lebedev_order") != expected.pcm_lebedev_order:
        raise StageCurrentError(
            f"{label}.pcm_lebedev_order mismatch: "
            f"{method.get('pcm_lebedev_order')!r} != {expected.pcm_lebedev_order!r}"
        )
    if require_initial_maxsteps and method.get("max_geometry_steps") != expected.initial_maxsteps:
        raise StageCurrentError(
            f"{label}.max_geometry_steps mismatch: "
            f"{method.get('max_geometry_steps')!r} != {expected.initial_maxsteps!r}"
        )
    opt_method, final_method = _expected_method_payloads(expected)
    exact_expected = opt_method if require_initial_maxsteps else final_method
    if dict(method) != exact_expected:
        differing = sorted(
            key
            for key in set(method) | set(exact_expected)
            if method.get(key) != exact_expected.get(key)
        )
        raise StageCurrentError(
            f"{label} differs from the current fully resolved method; "
            f"differing keys={differing}"
        )
    return method


def _read_xyz(path: Path) -> Tuple[Sequence[str], Sequence[Sequence[float]]]:
    if not path.is_file():
        raise StageCurrentError(f"XYZ artifact does not exist: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        natm = int(lines[0].strip())
        if natm <= 0 or len(lines) < natm + 2:
            raise ValueError("invalid atom count or truncated file")
        elements = []
        coordinates = []
        for line in lines[2 : 2 + natm]:
            fields = line.split()
            if len(fields) < 4:
                raise ValueError("truncated atom record")
            xyz = [float(value) for value in fields[1:4]]
            if not all(math.isfinite(value) for value in xyz):
                raise ValueError("non-finite coordinate")
            elements.append(fields[0])
            coordinates.append(xyz)
    except (OSError, UnicodeError, ValueError, IndexError) as exc:
        raise StageCurrentError(f"Cannot parse XYZ artifact {path}: {exc}") from exc
    return elements, coordinates


def geometry_sha256(path: Path) -> str:
    elements, coordinates = _read_xyz(path)
    payload = {
        "elements": list(elements),
        "xyz_angstrom": [
            [round(float(value), 10) for value in coordinate]
            for coordinate in coordinates
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _expect_geometry(
    owner: Mapping[str, Any],
    owner_path: Path,
    *,
    path_key: str,
    hash_key: str,
    label: str,
    expected_path: Optional[Path] = None,
) -> Path:
    path = _resolved_path(owner.get(path_key), owner_path, label)
    if expected_path is not None and path != expected_path.expanduser().resolve():
        raise StageCurrentError(
            f"{label} path mismatch: {path} != {expected_path.expanduser().resolve()}"
        )
    stored_hash = owner.get(hash_key)
    if not isinstance(stored_hash, str) or len(stored_hash) != 64:
        raise StageCurrentError(f"{label} lacks a valid {hash_key}")
    actual_hash = geometry_sha256(path)
    if actual_hash != stored_hash:
        raise StageCurrentError(
            f"{label} geometry hash mismatch: stored={stored_hash}, actual={actual_hash}"
        )
    return path


def _metadata_xyz_path(metadata: Mapping[str, Any], metadata_path: Path) -> Path:
    raw = metadata.get("xyz_path")
    return _resolved_path(raw, metadata_path, "metadata input XYZ")


def _validate_stage1(
    data: Mapping[str, Any],
    result_path: Path,
    metadata_path: Path,
    expected: ExpectedRun,
) -> None:
    metadata_path = metadata_path.expanduser().resolve()
    metadata = _load_object(metadata_path, "prepared metadata JSON")
    if metadata.get("tag") != data.get("tag"):
        raise StageCurrentError("Prepared metadata tag does not match stage1")
    _expect_hashed_file(
        data,
        result_path,
        path_key="input_metadata_json",
        sha_key="input_metadata_sha256",
        label="stage1 metadata input",
        expected_path=metadata_path,
    )
    expected_xyz = _metadata_xyz_path(metadata, metadata_path)
    _expect_hashed_file(
        data,
        result_path,
        path_key="input_xyz_path",
        sha_key="input_xyz_sha256",
        label="stage1 input XYZ",
        expected_path=expected_xyz,
    )
    _expect_geometry(
        data,
        result_path,
        path_key="optimized_xyz_path",
        hash_key="geometry_sha256",
        label="stage1 optimized XYZ",
    )
    _expect_geometry_optimization_contract(
        data.get("geometry_optimization"), "stage1"
    )
    _expect_runtime(data, expected, "stage1")
    _expect_method(
        data.get("method"),
        data.get("method_signature"),
        label="stage1.method",
        xc=expected.opt_xc,
        basis=expected.opt_basis,
        expected=expected,
        require_initial_maxsteps=True,
    )


def _validate_stage2(
    data: Mapping[str, Any],
    result_path: Path,
    stage1_path: Path,
    expected: ExpectedRun,
) -> None:
    stage1_path = stage1_path.expanduser().resolve()
    actual_stage1 = _expect_hashed_file(
        data,
        result_path,
        path_key="input_opt_json",
        sha_key="input_opt_json_sha256",
        label="stage2 stage1 input",
        expected_path=stage1_path,
    )
    stage1 = _load_object(actual_stage1, "stage1 JSON")
    _expect_result_identity(stage1, "stage1", str(data.get("tag")), None)
    stage1_xyz = _resolved_path(
        stage1.get("optimized_xyz_path"), actual_stage1, "stage1 optimized XYZ"
    )
    stage2_xyz = _expect_geometry(
        data,
        result_path,
        path_key="optimized_xyz_path",
        hash_key="geometry_sha256",
        label="stage2 optimized XYZ",
        expected_path=stage1_xyz,
    )
    if data.get("geometry_sha256") != stage1.get("geometry_sha256"):
        raise StageCurrentError("stage2/stage1 geometry hashes differ")
    if stage2_xyz != stage1_xyz:
        raise StageCurrentError("stage2/stage1 optimized XYZ paths differ")
    if data.get("reference_state") != stage1.get("reference_state"):
        raise StageCurrentError("stage2 reference state differs from stage1")
    if data.get("states") != stage1.get("states"):
        raise StageCurrentError("stage2 charge-state definitions differ from stage1")
    frontier = data.get("frontier")
    if not isinstance(frontier, Mapping) or frontier.get("window") != expected.frontier_window:
        raise StageCurrentError(
            "stage2 frontier window differs from the current runner default"
        )
    _expect_runtime(data, expected, "stage2")
    _expect_method(
        data.get("reference_energy_method"),
        data.get("reference_energy_method_signature"),
        label="stage2.reference_energy_method",
        xc=expected.final_xc,
        basis=expected.final_basis,
        expected=expected,
        require_initial_maxsteps=False,
    )


def _validate_stage4(
    data: Mapping[str, Any],
    result_path: Path,
    stage2_path: Path,
    expected: ExpectedRun,
) -> None:
    stage2_path = stage2_path.expanduser().resolve()
    actual_stage2 = _expect_hashed_file(
        data,
        result_path,
        path_key="input_frontier_json",
        sha_key="input_frontier_json_sha256",
        label="stage4 stage2 input",
        expected_path=stage2_path,
    )
    stage2 = _load_object(actual_stage2, "stage2 JSON")
    _expect_result_identity(stage2, "stage2", str(data.get("tag")), None)
    reference_xyz = _resolved_path(
        stage2.get("optimized_xyz_path"), actual_stage2, "stage2 optimized XYZ"
    )
    _expect_geometry(
        stage2,
        actual_stage2,
        path_key="optimized_xyz_path",
        hash_key="geometry_sha256",
        label="stage2 optimized XYZ",
    )
    _expect_exact_path(
        data.get("reference_xyz_path"), result_path, reference_xyz, "stage4 reference XYZ"
    )
    if data.get("reference_geometry_sha256") != stage2.get("geometry_sha256"):
        raise StageCurrentError("stage4 reference geometry hash differs from stage2")
    _expect_geometry(
        data,
        result_path,
        path_key="relaxed_xyz_path",
        hash_key="relaxed_geometry_sha256",
        label="stage4 relaxed XYZ",
    )
    _expect_geometry_optimization_contract(
        data.get("geometry_optimization"), "stage4"
    )
    if data.get("initial_geometry_source") != "stage1_optimized":
        raise StageCurrentError("stage4 initial geometry source is not stage1_optimized")
    direction = str(data.get("direction"))
    state_key = (
        "reduction_q_minus_1" if direction == "reduction" else "oxidation_q_plus_1"
    )
    states = stage2.get("states")
    if not isinstance(states, Mapping) or data.get("target_state") != states.get(state_key):
        raise StageCurrentError("stage4 target state differs from the stage2 direction state")
    if data.get("reference_state") != stage2.get("reference_state"):
        raise StageCurrentError("stage4 reference state differs from stage2")
    if data.get("reference_energy_reused_from_stage2") is not True:
        raise StageCurrentError("stage4 does not attest stage2 reference-energy reuse")
    if data.get("reference_energy_hartree") != stage2.get("reference_energy_hartree"):
        raise StageCurrentError("stage4 reference energy differs from stage2")
    _expect_runtime(data, expected, "stage4")
    _expect_method(
        data.get("geometry_optimization_method"),
        data.get("geometry_optimization_method_signature"),
        label="stage4.geometry_optimization_method",
        xc=expected.opt_xc,
        basis=expected.opt_basis,
        expected=expected,
        require_initial_maxsteps=True,
    )
    _expect_method(
        data.get("final_energy_method"),
        data.get("final_energy_method_signature"),
        label="stage4.final_energy_method",
        xc=expected.final_xc,
        basis=expected.final_basis,
        expected=expected,
        require_initial_maxsteps=False,
    )
    if data.get("final_energy_method_signature") != stage2.get(
        "reference_energy_method_signature"
    ):
        raise StageCurrentError("stage4 final method differs from stage2")


def _validate_state_artifact(
    top: Mapping[str, Any],
    top_path: Path,
    *,
    prefix: str,
    expected_label: str,
    expected_state: Mapping[str, Any],
    expected_xyz_path: Path,
    expected_geometry_hash: str,
    tag: str,
    expected: ExpectedRun,
) -> Dict[str, Any]:
    state_path = _expect_hashed_file(
        top,
        top_path,
        path_key=f"{prefix}_state_thermochemistry_json",
        sha_key=f"{prefix}_state_thermochemistry_json_sha256",
        label=f"stage5 {prefix} state JSON",
    )
    state = _load_object(state_path, f"stage5 {prefix} state JSON")
    required = {
        "schema_version": 2,
        "stage": "stage5_direct_solution_state_thermochemistry",
        "status": "success",
        "tag": tag,
        "state_label": expected_label,
        "thermal_phase": expected.thermal_phase,
        "device": expected.device,
    }
    for key, value in required.items():
        if state.get(key) != value:
            raise StageCurrentError(
                f"stage5 {prefix} state {key} mismatch: {state.get(key)!r} != {value!r}"
            )
    if state.get("thermochemistry_json_path") != str(state_path):
        raise StageCurrentError(f"stage5 {prefix} state self path is stale")
    if top.get(f"{prefix}_state_artifact_id") != state.get("artifact_id"):
        raise StageCurrentError(f"stage5 {prefix} artifact ID mismatch")
    if top.get(f"{prefix}_thermal_signature") != state.get("thermal_signature"):
        raise StageCurrentError(f"stage5 {prefix} thermal signature mismatch")
    if state.get("state") != dict(expected_state):
        raise StageCurrentError(f"stage5 {prefix} electronic state differs from upstream")
    state_xyz = _expect_geometry(
        state,
        state_path,
        path_key="xyz_path",
        hash_key="geometry_sha256",
        label=f"stage5 {prefix} state geometry",
        expected_path=expected_xyz_path,
    )
    if state_xyz != expected_xyz_path.resolve() or state.get(
        "geometry_sha256"
    ) != expected_geometry_hash:
        raise StageCurrentError(f"stage5 {prefix} state geometry differs from upstream")
    _expect_runtime(state, expected, f"stage5 {prefix} state")
    _expect_method(
        state.get("method"),
        state.get("method_signature"),
        label=f"stage5.{prefix}_state.method",
        xc=expected.opt_xc,
        basis=expected.opt_basis,
        expected=expected,
        require_initial_maxsteps=True,
    )
    thermal_protocol = state.get("thermal_protocol")
    thermal_signature = state.get("thermal_signature")
    if (
        not isinstance(thermal_protocol, Mapping)
        or not isinstance(thermal_signature, str)
        or settings_signature(thermal_protocol) != thermal_signature
    ):
        raise StageCurrentError(f"stage5 {prefix} thermal protocol/signature is invalid")
    if thermal_protocol.get("method") != state.get("method"):
        raise StageCurrentError(f"stage5 {prefix} thermal protocol method differs")
    identity = state.get("artifact_identity")
    expected_identity = {
        "schema_version": 2,
        "stage": "stage5_direct_solution_state_thermochemistry",
        "tag": tag,
        "state_label": expected_label,
        "state": {
            "charge": int(expected_state["charge"]),
            "spin": int(expected_state["spin"]),
        },
        "thermal_phase": expected.thermal_phase,
        "geometry_sha256": expected_geometry_hash,
        "method_signature": state.get("method_signature"),
        "thermal_signature": thermal_signature,
        "device": expected.device,
        "software_versions": current_software_versions(),
    }
    if not isinstance(identity, Mapping) or dict(identity) != expected_identity:
        raise StageCurrentError(f"stage5 {prefix} artifact identity differs from upstream")
    if state.get("artifact_id") != settings_signature(expected_identity):
        raise StageCurrentError(f"stage5 {prefix} artifact ID is invalid")
    _expect_hashed_file(
        state,
        state_path,
        path_key="frequency_artifact_npz",
        sha_key="frequency_artifact_npz_sha256",
        label=f"stage5 {prefix} frequency artifact",
    )
    return state


def _validate_stage5(
    data: Mapping[str, Any],
    result_path: Path,
    stage2_path: Path,
    stage4_path: Path,
    profile_path: Path,
    direction: str,
    expected: ExpectedRun,
) -> None:
    stage2_path = stage2_path.expanduser().resolve()
    stage4_path = stage4_path.expanduser().resolve()
    profile_path = profile_path.expanduser().resolve()
    actual_stage2 = _expect_hashed_file(
        data,
        result_path,
        path_key="input_frontier_json",
        sha_key="input_frontier_json_sha256",
        label="stage5 stage2 input",
        expected_path=stage2_path,
    )
    actual_stage4 = _expect_hashed_file(
        data,
        result_path,
        path_key="input_adiabatic_json",
        sha_key="input_adiabatic_json_sha256",
        label="stage5 stage4 input",
        expected_path=stage4_path,
    )
    stage2 = _load_object(actual_stage2, "stage2 JSON")
    stage4 = _load_object(actual_stage4, "stage4 JSON")
    tag = str(data.get("tag"))
    _expect_result_identity(stage2, "stage2", tag, None)
    _expect_result_identity(stage4, "stage4", tag, direction)
    if _resolved_path(
        stage4.get("input_frontier_json"), actual_stage4, "stage4 stage2 input"
    ) != actual_stage2:
        raise StageCurrentError("stage4 and stage5 reference different stage2 paths")
    if stage4.get("input_frontier_json_sha256") != file_sha256(actual_stage2):
        raise StageCurrentError("stage4 stage2 SHA256 is stale")
    stage1_path = _expect_hashed_file(
        stage2,
        actual_stage2,
        path_key="input_opt_json",
        sha_key="input_opt_json_sha256",
        label="stage5 transitive stage1 input",
    )
    stage1 = _load_object(stage1_path, "stage1 JSON")
    _expect_result_identity(stage1, "stage1", tag, None)
    _validate_stage2(stage2, actual_stage2, stage1_path, expected)
    _validate_stage4(stage4, actual_stage4, actual_stage2, expected)
    actual_profile = _expect_hashed_file(
        data,
        result_path,
        path_key="input_reference_profile_json",
        sha_key="input_reference_profile_json_sha256",
        label="stage5 reference profile",
        expected_path=profile_path,
    )
    profile, profile_signature = _normalized_reference_profile(actual_profile, expected)
    embedded_profile = data.get("reference_profile")
    if not isinstance(embedded_profile, Mapping) or embedded_profile != profile:
        raise StageCurrentError("stage5 embedded reference profile differs from its file")
    if data.get("reference_profile_signature") != profile_signature:
        raise StageCurrentError("stage5 reference profile signature differs from its file")
    profile_qrrho = embedded_profile.get("thermal_qrrho")
    if not isinstance(profile_qrrho, Mapping) or data.get("thermal_qrrho") != profile_qrrho:
        raise StageCurrentError("stage5 qRRHO settings differ from the reference profile")
    if data.get("thermal_model") != expected.thermal_model:
        raise StageCurrentError("stage5 thermal_model differs from the current request")
    if data.get("thermal_phase") != expected.thermal_phase:
        raise StageCurrentError("stage5 thermal_phase differs from the current request")
    for key, value in (
        ("temperature_K", expected.temperature_K),
        ("pressure_Pa", expected.pressure_Pa),
        ("max_center_gradient_au", expected.max_center_gradient_au),
        ("max_hessian_antisymmetry", expected.max_hessian_antisymmetry),
    ):
        _expect_number(data.get(key), value, f"stage5.{key}")
    if data.get("frequency_scale_factor") != profile_qrrho.get(
        "frequency_scale_factor"
    ):
        raise StageCurrentError("stage5 frequency scale differs from the reference profile")
    hessian_policy, qrrho_implementation_id = _expected_thermal_constants()
    required_policy = {
        "hessian_mode": "mf_hessian_backend_component_fd_allowed",
        "hessian_policy_id": hessian_policy["policy_id"],
        "project_numerical_hessian_allowed": False,
        "backend_internal_component_finite_difference_allowed": True,
        "fragmented_target_override_used": False,
    }
    for key, value in required_policy.items():
        if data.get(key) != value:
            raise StageCurrentError(f"stage5 {key} differs from the current runner contract")
    if data.get("reference_geometry_sha256") != stage2.get("geometry_sha256"):
        raise StageCurrentError("stage5 reference geometry differs from stage2")
    if data.get("target_geometry_sha256") != stage4.get("relaxed_geometry_sha256"):
        raise StageCurrentError("stage5 target geometry differs from stage4")
    _expect_runtime(data, expected, "stage5")
    _expect_method(
        data.get("high_level_method"),
        data.get("high_level_method_signature"),
        label="stage5.high_level_method",
        xc=expected.final_xc,
        basis=expected.final_basis,
        expected=expected,
        require_initial_maxsteps=False,
    )
    _expect_method(
        data.get("thermal_method"),
        data.get("thermal_method_signature"),
        label="stage5.thermal_method",
        xc=expected.opt_xc,
        basis=expected.opt_basis,
        expected=expected,
        require_initial_maxsteps=True,
    )
    if data.get("high_level_method_signature") != stage2.get(
        "reference_energy_method_signature"
    ) or data.get("high_level_method_signature") != stage4.get(
        "final_energy_method_signature"
    ):
        raise StageCurrentError("stage5 high-level method differs from stage2/stage4")
    if data.get("thermal_method_signature") != stage1.get(
        "method_signature"
    ) or data.get("thermal_method_signature") != stage4.get(
        "geometry_optimization_method_signature"
    ):
        raise StageCurrentError("stage5 thermal method differs from stage1/stage4")
    reference_xyz = _resolved_path(
        stage2.get("optimized_xyz_path"), actual_stage2, "stage5 reference XYZ"
    )
    target_xyz = _resolved_path(
        stage4.get("relaxed_xyz_path"), actual_stage4, "stage5 target XYZ"
    )
    reference_state = stage2.get("reference_state")
    target_state = stage4.get("target_state")
    if not isinstance(reference_state, Mapping) or not isinstance(target_state, Mapping):
        raise StageCurrentError("stage5 upstream electronic states are malformed")
    reference = _validate_state_artifact(
        data,
        result_path,
        prefix="reference",
        expected_label="reference_q",
        expected_state=reference_state,
        expected_xyz_path=reference_xyz,
        expected_geometry_hash=str(stage2.get("geometry_sha256")),
        tag=tag,
        expected=expected,
    )
    target_label = (
        "reduction_q_minus_1" if direction == "reduction" else "oxidation_q_plus_1"
    )
    target = _validate_state_artifact(
        data,
        result_path,
        prefix="target",
        expected_label=target_label,
        expected_state=target_state,
        expected_xyz_path=target_xyz,
        expected_geometry_hash=str(stage4.get("relaxed_geometry_sha256")),
        tag=tag,
        expected=expected,
    )
    if reference.get("thermal_protocol") != target.get("thermal_protocol"):
        raise StageCurrentError("stage5 reference/target thermal protocols differ")
    protocol = reference.get("thermal_protocol")
    assert isinstance(protocol, Mapping)
    protocol_expected = {
        "schema_version": 2,
        "thermal_phase": expected.thermal_phase,
        "method": data.get("thermal_method"),
        "thermal_model": expected.thermal_model,
        "hessian_mode": "mf_hessian_backend_component_fd_allowed",
        "temperature_K": expected.temperature_K,
        "pressure_Pa": expected.pressure_Pa,
        "frequency_scale_factor": profile_qrrho.get("frequency_scale_factor"),
        "max_center_gradient_au": expected.max_center_gradient_au,
        "max_hessian_antisymmetry": expected.max_hessian_antisymmetry,
        "qrrho_settings": dict(profile_qrrho),
        "qrrho_implementation_id": qrrho_implementation_id,
        "hessian_policy_id": hessian_policy["policy_id"],
        "hessian_capability_policy": hessian_policy,
        "project_numerical_hessian_allowed": False,
        "backend_internal_component_finite_difference_allowed": True,
        "imaginary_frequency_policy": {
            "diagnostic_classifier_thresholds_cm1": [20.0, 50.0],
            "thermochemistry_hard_gate": "fail_on_any_nonpositive_frequency",
            "nonpositive_mode_abs_or_drop_allowed": False,
        },
    }
    if dict(protocol) != protocol_expected:
        raise StageCurrentError("stage5 thermal protocol differs from the current contract")
    if reference.get("method_signature") != data.get("thermal_method_signature"):
        raise StageCurrentError("stage5 reference state method differs from top-level thermal method")
    if target.get("method_signature") != data.get("thermal_method_signature"):
        raise StageCurrentError("stage5 target state method differs from top-level thermal method")


def validate_stage_current(
    *,
    stage: str,
    result_json: Path,
    tag: str,
    expected: ExpectedRun,
    direction: Optional[str] = None,
    metadata_json: Optional[Path] = None,
    stage1_json: Optional[Path] = None,
    stage2_json: Optional[Path] = None,
    stage4_json: Optional[Path] = None,
    reference_profile_json: Optional[Path] = None,
) -> None:
    result_path = result_json.expanduser().resolve()
    data = _load_object(result_path, f"{stage} result JSON")
    _expect_result_identity(data, stage, tag, direction)
    if stage == "stage1":
        if metadata_json is None:
            raise StageCurrentError("stage1 validation requires --metadata-json")
        _validate_stage1(data, result_path, metadata_json, expected)
    elif stage == "stage2":
        if stage1_json is None:
            raise StageCurrentError("stage2 validation requires --stage1-json")
        _validate_stage2(data, result_path, stage1_json, expected)
    elif stage == "stage4":
        if stage2_json is None:
            raise StageCurrentError("stage4 validation requires --stage2-json")
        _validate_stage4(data, result_path, stage2_json, expected)
    elif stage == "stage5":
        if stage2_json is None or stage4_json is None or reference_profile_json is None:
            raise StageCurrentError(
                "stage5 validation requires --stage2-json, --stage4-json, and "
                "--reference-profile-json"
            )
        assert direction is not None
        _validate_stage5(
            data,
            result_path,
            stage2_json,
            stage4_json,
            reference_profile_json,
            direction,
            expected,
        )
    else:
        raise StageCurrentError(f"Unknown stage selector: {stage!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=sorted(STAGE_NAMES), required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--expected-tag", required=True)
    parser.add_argument("--expected-direction", choices=("reduction", "oxidation"))
    parser.add_argument("--metadata-json", type=Path)
    parser.add_argument("--stage1-json", type=Path)
    parser.add_argument("--stage2-json", type=Path)
    parser.add_argument("--stage4-json", type=Path)
    parser.add_argument("--reference-profile-json", type=Path)
    parser.add_argument("--expected-device", choices=("gpu", "cpu"), required=True)
    parser.add_argument("--expected-opt-xc", required=True)
    parser.add_argument("--expected-opt-basis", required=True)
    parser.add_argument("--expected-final-xc", required=True)
    parser.add_argument("--expected-final-basis", required=True)
    parser.add_argument("--expected-pcm-method", required=True)
    parser.add_argument("--expected-pcm-eps", type=float, required=True)
    parser.add_argument("--expected-pcm-lebedev-order", type=int, required=True)
    parser.add_argument("--expected-initial-maxsteps", type=int, required=True)
    parser.add_argument("--expected-thermal-model", choices=("rrho", "qrrho", "both"), default="both")
    parser.add_argument("--expected-thermal-phase", choices=("pcm",), default="pcm")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    expected = ExpectedRun(
        device=args.expected_device,
        opt_xc=args.expected_opt_xc,
        opt_basis=args.expected_opt_basis,
        final_xc=args.expected_final_xc,
        final_basis=args.expected_final_basis,
        pcm_method=args.expected_pcm_method,
        pcm_eps=args.expected_pcm_eps,
        pcm_lebedev_order=args.expected_pcm_lebedev_order,
        initial_maxsteps=args.expected_initial_maxsteps,
        thermal_model=args.expected_thermal_model,
        thermal_phase=args.expected_thermal_phase,
    )
    try:
        validate_stage_current(
            stage=args.stage,
            result_json=args.result_json,
            tag=args.expected_tag,
            expected=expected,
            direction=args.expected_direction,
            metadata_json=args.metadata_json,
            stage1_json=args.stage1_json,
            stage2_json=args.stage2_json,
            stage4_json=args.stage4_json,
            reference_profile_json=args.reference_profile_json,
        )
    except Exception as exc:
        print(f"stale {args.stage}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
