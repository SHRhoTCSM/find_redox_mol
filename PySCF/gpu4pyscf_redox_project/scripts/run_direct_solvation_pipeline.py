#!/usr/bin/env python3
"""Composition-independent direct-solution pipeline with typed auto-retry.

The stage programs remain the sole owners of quantum-chemistry calculations.
This coordinator provides MISPR/Custodian-style error detection, one correction
per immutable attempt, FORCE generation semantics, parallel admission control,
and state-specific frequency-flattening reroutes.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from check_liec_stage_current import ExpectedRun, validate_stage_current
from direct_solvation_metadata import WorkflowJob, load_workflow_manifest
from direct_solvation_retry import (
    ArtifactIssue,
    ArtifactRecord,
    Attempt,
    AttemptCompletion,
    CorrectionAction,
    CorrectionRecord,
    FrozenDict,
    RetryEngine,
    RetryPolicy,
    RetryStateStore,
    StageEvidence,
    file_sha256,
)
from scf_recovery import (
    FRESH_GUESS_CANDIDATES,
    SCF_RECOVERY_POLICY_VERSION,
    SUPPORTED_FRESH_GUESSES,
)
from redox_reference import reference_profile_signature


SCRIPT_DIR = Path(__file__).resolve().parent
STAGE_SCRIPT = {
    1: SCRIPT_DIR / "stage1_optimize_reference_q.py",
    2: SCRIPT_DIR / "stage2_frontier_screen_q.py",
    3: SCRIPT_DIR / "stage3_fixed_geometry_redox.py",
    4: SCRIPT_DIR / "stage4_adiabatic_relaxation.py",
    5: SCRIPT_DIR / "stage5_direct_solution_thermochemistry.py",
}
STAGE_NAME = {
    1: "stage1_optimize_reference_q",
    2: "stage2_frontier_screen_q",
    3: "stage3_fixed_geometry_redox",
    4: "stage4_adiabatic_relaxation",
    5: "stage5_direct_solution_thermochemistry",
}
FREQUENCY_RECOVERY_POLICY_VERSION = (
    "frequency-recovery-v3-libe-linked-exact-hessian-cycles"
)
PENDING_COMMON_REFERENCE_POLICY_VERSION = (
    "pending-common-reference-v1-authenticated-sequential-state-recovery"
)
SUPPORTED_REDOX_DIRECTIONS = ("reduction", "oxidation")
EXACT_INITIAL_HESSIAN_MODE = "fresh_same_method_exact_hessian"
EXACT_INITIAL_HESSIAN_POLICY_VERSION = "exact-initial-hessian-v1"
LINKED_INITIAL_HESSIAN_MODE = "linked_stage5_exact_hessian"
LINKED_INITIAL_HESSIAN_POLICY_VERSION = "linked-exact-initial-hessian-v1"
FREQUENCY_POINTER_SAFETY_KEYS = (
    "frequency_recovery_session_id",
    "frequency_recovery_source_attempt_id",
    "frequency_recovery_action_id",
    "frequency_recovery_diagnostic_sha256",
    "selected_mode_index_zero_based",
    "selected_sign",
    "selection_thermal_model",
    "selected_state_gibbs_hartree",
    "frequency_recovery_round",
    "max_frequency_recovery_rounds",
    "frequency_tree_correction_budget",
    "frequency_tree_corrections_used",
    "exact_hessian_correction_budget",
    "exact_hessian_corrections_used",
    "exact_hessian_status",
    "exact_hessian_endpoint_id",
    "exact_hessian_seed_sha256",
    "exact_hessian_seed_geometry_sha256",
    "exact_hessian_endpoint_rank",
    "exact_hessian_seed_orientation",
    "exact_hessian_source_direction",
    "exact_hessian_endpoint",
    "exact_hessian_proof",
    "exact_hessian_recoveries",
    "linked_hessian_cycle_limit",
    "linked_hessian_cycles_used",
    "linked_hessian_cycle_records",
    "minimum_validated",
    "both_signs_succeeded",
    "sign_sampling_policy",
    "partial_sign_success",
    "minimum_not_guaranteed",
    "selected_candidate_nested_frequency_recovery_safety",
    "frequency_recovery_lineage",
    "sign_outcomes",
)


def _frequency_pointer_safety(payload: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        key: payload[key]
        for key in FREQUENCY_POINTER_SAFETY_KEYS
        if key in payload
    }


def _merge_frequency_pointer_safety(
    primary: Mapping[str, Any], inherited_reference: Mapping[str, Any]
) -> Dict[str, Any]:
    """Conservatively combine target/direction and shared-reference warnings."""

    current = _frequency_pointer_safety(primary)
    inherited = _frequency_pointer_safety(inherited_reference)
    exact_recoveries: Dict[str, Any] = {}
    for source in (inherited, current):
        raw_recoveries = source.get("exact_hessian_recoveries")
        if isinstance(raw_recoveries, Mapping):
            for stage, record in raw_recoveries.items():
                if str(stage) in {"1", "4"} and isinstance(record, Mapping):
                    exact_recoveries[str(stage)] = dict(record)
    if not inherited:
        if exact_recoveries:
            current["exact_hessian_recoveries"] = exact_recoveries
        return current
    if not current:
        combined = {
            **inherited,
            "frequency_recovery_lineage": {"shared_reference": dict(inherited)},
        }
        if exact_recoveries:
            combined["exact_hessian_recoveries"] = exact_recoveries
        return combined
    if (
        current.get("frequency_recovery_session_id") is not None
        and current.get("frequency_recovery_session_id")
        == inherited.get("frequency_recovery_session_id")
    ):
        return current

    sources = (current, inherited)
    incomplete = any(
        not (
            source.get("minimum_validated") is True
            and source.get("exact_hessian_status") == "success"
        )
        and (
            source.get("minimum_not_guaranteed") is True
            or source.get("partial_sign_success") is True
            or (
                "both_signs_succeeded" in source
                and source.get("both_signs_succeeded") is not True
            )
        )
        for source in sources
    )
    combined = dict(current)
    combined["minimum_not_guaranteed"] = incomplete
    combined["partial_sign_success"] = incomplete
    combined["both_signs_succeeded"] = bool(
        not incomplete
        and all(source.get("both_signs_succeeded") is True for source in sources)
    )
    combined["frequency_recovery_lineage"] = {
        "current_direction": dict(current),
        "shared_reference": dict(inherited),
    }
    combined["sign_outcomes"] = {
        "current_direction": current.get("sign_outcomes"),
        "shared_reference": inherited.get("sign_outcomes"),
    }
    if exact_recoveries:
        combined["exact_hessian_recoveries"] = exact_recoveries
    return combined


def _authenticated_reference_safety_for_paths(
    *,
    job_root: Path,
    job: WorkflowJob,
    direction: str,
    protocol: Protocol,
    expected_paths: Mapping[int, Path],
) -> Dict[str, Any]:
    """Preserve a selected common-reference proof across pointer publication.

    Frequency recovery publishes its pointer before the surrounding direction
    record is finalized.  Re-authenticating the old pointer here closes the
    crash window in which a target recovery could otherwise overwrite the
    inherited Stage-1 exact-Hessian proof.
    """

    pointer_path = job_root / "pipeline" / f"active_paths.{direction}.json"
    pointer = _safe_load(pointer_path)
    if not pointer:
        return {}
    selected = _validated_active_paths(
        job=job,
        job_root=job_root,
        direction=direction,
        protocol=protocol,
        force=0,
        run_id="reference-safety-pointer-publication",
        mutate=False,
    )
    if any(
        selected[number].expanduser().resolve()
        != Path(expected_paths[number]).expanduser().resolve()
        for number in (1, 2)
    ):
        return {}
    pending_common_reference = (
        pointer.get("selection_policy")
        == "new_common_reference_pending_direction_recompute"
    )
    if not _top_level_exact_hessian_proof_valid(
        pointer,
        selected=selected,
        job_root=job_root,
        job=job,
        direction=direction,
        protocol=protocol,
        allowed_stages=(1,) if pending_common_reference else (1, 4),
    ):
        return {}
    if not _exact_hessian_recoveries_valid(
        pointer,
        selected=selected,
        job_root=job_root,
        job=job,
        direction=direction,
        protocol=protocol,
    ):
        return {}
    if pointer.get("pending_common_reference_policy_version") is not None and not (
        pointer.get("pending_common_reference_policy_version")
        == PENDING_COMMON_REFERENCE_POLICY_VERSION
        and _pending_common_reference_proof_valid(
            pointer,
            selected=selected,
            job_root=job_root,
            job=job,
            protocol=protocol,
        )
    ):
        return {}
    if pointer.get("state_label") == "reference_q":
        safety = _frequency_pointer_safety(pointer)
        recoveries = safety.get("exact_hessian_recoveries")
        endpoint = pointer.get("exact_hessian_endpoint")
        proof = pointer.get("exact_hessian_proof")
        if (
            not isinstance(recoveries, Mapping)
            and pointer.get("exact_hessian_status") == "success"
            and isinstance(endpoint, Mapping)
            and endpoint.get("affected_stage") == 1
            and isinstance(proof, Mapping)
        ):
            source_direction = pointer.get("exact_hessian_source_direction")
            if source_direction not in {"reduction", "oxidation"}:
                source_direction = pointer.get("direction")
            safety["exact_hessian_recoveries"] = {
                "1": {
                    "status": "success",
                    "minimum_validated": True,
                    "affected_stage": 1,
                    "source_direction": source_direction,
                    "endpoint_id": pointer.get("exact_hessian_endpoint_id"),
                    "seed_sha256": pointer.get("exact_hessian_seed_sha256"),
                    "seed_geometry_sha256": pointer.get(
                        "exact_hessian_seed_geometry_sha256"
                    ),
                    "seed_orientation": pointer.get(
                        "exact_hessian_seed_orientation"
                    ),
                    "endpoint_rank": pointer.get("exact_hessian_endpoint_rank"),
                    "endpoint": dict(endpoint),
                    "proof": dict(proof),
                }
            }
        return safety
    lineage = pointer.get("frequency_recovery_lineage")
    shared = lineage.get("shared_reference") if isinstance(lineage, Mapping) else None
    safety = _frequency_pointer_safety(shared) if isinstance(shared, Mapping) else {}
    recoveries = pointer.get("exact_hessian_recoveries")
    if isinstance(recoveries, Mapping) and isinstance(recoveries.get("1"), Mapping):
        safety["exact_hessian_recoveries"] = {"1": dict(recoveries["1"])}
    return safety


def _json_default(value: Any) -> Any:
    """Serialize only the retry engine's validated immutable JSON wrapper."""

    if isinstance(value, FrozenDict):
        return value.to_dict()
    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable"
    )


def _plain_json_mapping(value: Any) -> Dict[str, Any]:
    """Return retry metadata without leaving nested ``FrozenDict`` values."""

    if isinstance(value, Mapping):
        return FrozenDict(value).to_dict()
    return {}


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(
            dict(value),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _xyz_geometry_identity(path: Path) -> Tuple[str, int]:
    """Return the Stage-1/4 geometry hash and atom count for one XYZ seed."""

    with path.open("r", encoding="utf-8") as handle:
        first = handle.readline().strip()
        if not first:
            raise ValueError("empty XYZ seed")
        natm = int(first)
        if natm <= 0:
            raise ValueError("XYZ seed must contain at least one atom")
        handle.readline()
        elements: List[str] = []
        coordinates: List[List[float]] = []
        for _ in range(natm):
            tokens = handle.readline().split()
            if len(tokens) < 4:
                raise ValueError("malformed XYZ seed")
            row = [float(tokens[index]) for index in (1, 2, 3)]
            if not all(math.isfinite(value) for value in row):
                raise ValueError("non-finite XYZ seed coordinate")
            elements.append(str(tokens[0]))
            coordinates.append([round(value, 10) for value in row])
    payload = {"elements": elements, "xyz_angstrom": coordinates}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest(), natm


def _settings_signature(settings: Mapping[str, Any]) -> str:
    """Mirror redox_common.settings_signature without importing PySCF here."""

    encoded = json.dumps(
        dict(settings), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _artifact(path: Path, role: str, *, required: bool = True) -> ArtifactRecord:
    resolved = path.expanduser().resolve()
    return ArtifactRecord(
        role=role,
        path=str(resolved),
        sha256=file_sha256(resolved) if resolved.is_file() else None,
        size_bytes=resolved.stat().st_size if resolved.is_file() else None,
        required=required,
    )


def _require_coordinator_stage_python_match(stage_python: str) -> None:
    """Keep software-version/current-result checks in the stage environment."""

    resolved_stage = shutil.which(stage_python)
    if resolved_stage is None:
        candidate = Path(stage_python).expanduser()
        resolved_stage = str(candidate) if candidate.is_file() else None
    if resolved_stage is None:
        raise ValueError(f"--python executable was not found: {stage_python!r}")
    coordinator = os.path.normcase(str(Path(sys.executable).resolve()))
    selected = os.path.normcase(str(Path(resolved_stage).resolve()))
    if selected != coordinator:
        raise ValueError(
            "--python must resolve to the coordinator interpreter so software-version "
            "and Stage-current validation use the same environment; launch this runner "
            f"with {selected!r} instead of mixing it with {coordinator!r}"
        )


def _safe_load(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, Mapping) else {}


def _load_result(path: Path) -> Tuple[Mapping[str, Any], Tuple[str, ...]]:
    """Load a stage result without hiding a malformed/missing JSON artifact."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {}, (f"cannot parse result JSON: {type(exc).__name__}: {exc}",)
    if not isinstance(value, Mapping):
        return {}, ("cannot parse result JSON: top-level value is not an object",)
    return value, ()


def _artifacts_intact(records: Sequence[ArtifactRecord]) -> bool:
    """Require every runner-bound input to retain its recorded size and hash."""

    if not records:
        return False
    for record in records:
        path = Path(record.path).expanduser()
        try:
            is_file = path.is_file()
            if not is_file:
                if record.required:
                    return False
                continue
            if record.sha256 is None or file_sha256(path) != record.sha256:
                return False
            if record.size_bytes is not None and path.stat().st_size != record.size_bytes:
                return False
        except OSError:
            return False
    return True


def _artifact_sources_available(records: Sequence[ArtifactRecord]) -> bool:
    """Whether declared sources can be rebound, independent of old hashes."""

    if not records:
        return False
    for record in records:
        try:
            if record.required and not Path(record.path).expanduser().is_file():
                return False
        except OSError:
            return False
    return True


def _refresh_input_artifacts(
    records: Sequence[ArtifactRecord],
) -> Tuple[ArtifactRecord, ...]:
    refreshed = tuple(
        _artifact(Path(record.path), record.role, required=record.required)
        for record in records
    )
    if not _artifacts_intact(refreshed):
        raise ActionExecutionError(
            "trusted pristine/upstream inputs are missing or cannot be hash-bound"
        )
    return refreshed


@dataclass(frozen=True)
class Protocol:
    python: str
    device: str
    opt_xc: str
    opt_basis: str
    final_xc: str
    final_basis: str
    pcm_method: str
    pcm_eps: float
    pcm_lebedev_order: int
    maxsteps: int
    geometry_retry_steps: int
    geometry_retry_max: int
    geometry_trend_window: int
    geometry_retry_trust: float
    geometry_retry_tmax: float
    frontier_window: int
    thermal_model: str
    reference_profile_json: Path
    run_stage3: bool
    run_stage5: bool
    radical_analysis: bool
    cube_resolution_bohr: float
    cube_margin_bohr: float
    radical_localization_threshold: float
    radical_localization_margin: float
    allow_extreme_charge: bool
    max_center_gradient_au: float
    max_hessian_antisymmetry: float
    scf_recovery_fresh_guesses: Tuple[str, ...] = FRESH_GUESS_CANDIDATES
    scf_recovery_seed_basis: Optional[str] = "def2-svp"
    scf_recovery_final_seed_basis: Optional[str] = "def2-tzvp"
    scf_recovery_newton: bool = True
    frequency_exact_hessian_max: int = 10

    def identity(self) -> Dict[str, Any]:
        return {
            "device": self.device,
            "opt_xc": self.opt_xc,
            "opt_basis": self.opt_basis,
            "final_xc": self.final_xc,
            "final_basis": self.final_basis,
            "pcm_method": self.pcm_method,
            "pcm_eps": self.pcm_eps,
            "pcm_lebedev_order": self.pcm_lebedev_order,
            "maxsteps": self.maxsteps,
            "geometry_retry_steps": self.geometry_retry_steps,
            "geometry_retry_max": self.geometry_retry_max,
            "geometry_trend_window": self.geometry_trend_window,
            "geometry_retry_trust": self.geometry_retry_trust,
            "geometry_retry_tmax": self.geometry_retry_tmax,
            "frontier_window": self.frontier_window,
            "thermal_model": self.thermal_model,
            "reference_profile_json": str(self.reference_profile_json),
            "reference_profile_sha256": (
                file_sha256(self.reference_profile_json)
                if self.reference_profile_json.is_file()
                else None
            ),
            "max_center_gradient_au": self.max_center_gradient_au,
            "max_hessian_antisymmetry": self.max_hessian_antisymmetry,
            "scf_recovery_policy_version": SCF_RECOVERY_POLICY_VERSION,
            "scf_recovery_fresh_guesses": list(self.scf_recovery_fresh_guesses),
            "scf_recovery_seed_basis": self.scf_recovery_seed_basis,
            "scf_recovery_final_seed_basis": self.scf_recovery_final_seed_basis,
            "scf_recovery_newton": self.scf_recovery_newton,
            "frequency_exact_hessian_max": self.frequency_exact_hessian_max,
            "run_stage3": self.run_stage3,
            "run_stage5": self.run_stage5,
            "radical_analysis": self.radical_analysis,
            "cube_resolution_bohr": self.cube_resolution_bohr,
            "cube_margin_bohr": self.cube_margin_bohr,
            "radical_localization_threshold": self.radical_localization_threshold,
            "radical_localization_margin": self.radical_localization_margin,
            "allow_extreme_charge": self.allow_extreme_charge,
        }

    def expected_run(self) -> ExpectedRun:
        return ExpectedRun(
            device=self.device,
            opt_xc=self.opt_xc,
            opt_basis=self.opt_basis,
            final_xc=self.final_xc,
            final_basis=self.final_basis,
            pcm_method=self.pcm_method,
            pcm_eps=self.pcm_eps,
            pcm_lebedev_order=self.pcm_lebedev_order,
            initial_maxsteps=self.maxsteps,
            frontier_window=self.frontier_window,
            thermal_model=self.thermal_model,
            thermal_phase="pcm",
            max_center_gradient_au=self.max_center_gradient_au,
            max_hessian_antisymmetry=self.max_hessian_antisymmetry,
        )

    def retry_identity(
        self,
        stage: int,
        *,
        direction: Optional[str],
        electronic_state_policy: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Return only protocol fields that can affect this stage lineage."""

        common = {
            "device": self.device,
            "pcm_method": self.pcm_method,
            "pcm_eps": self.pcm_eps,
            "pcm_lebedev_order": self.pcm_lebedev_order,
        }
        if stage == 1:
            return {
                **common,
                "opt_xc": self.opt_xc,
                "opt_basis": self.opt_basis,
                "initial_maxsteps": self.maxsteps,
            }
        if stage == 2:
            return {
                **common,
                "final_xc": self.final_xc,
                "final_basis": self.final_basis,
                "frontier_window": self.frontier_window,
            }
        if stage == 3:
            return {**common, "direction": direction}
        if stage == 4:
            return {
                **common,
                "direction": direction,
                "opt_xc": self.opt_xc,
                "opt_basis": self.opt_basis,
                "final_xc": self.final_xc,
                "final_basis": self.final_basis,
                "initial_maxsteps": self.maxsteps,
                "electronic_state_policy": dict(electronic_state_policy),
                "radical_analysis": self.radical_analysis,
                "cube_resolution_bohr": self.cube_resolution_bohr,
                "cube_margin_bohr": self.cube_margin_bohr,
                "radical_localization_threshold": self.radical_localization_threshold,
                "radical_localization_margin": self.radical_localization_margin,
            }
        return {
            "device": self.device,
            "direction": direction,
            "thermal_model": self.thermal_model,
            "reference_profile_json": str(self.reference_profile_json),
            "reference_profile_sha256": (
                file_sha256(self.reference_profile_json)
                if self.reference_profile_json.is_file()
                else None
            ),
            "max_center_gradient_au": self.max_center_gradient_au,
            "max_hessian_antisymmetry": self.max_hessian_antisymmetry,
        }


@dataclass
class StageRequest:
    number: int
    direction: Optional[str]
    state_id: str
    result_json: Path
    output_dir: Path
    log_path: Path
    command: List[str]
    input_artifacts: Tuple[ArtifactRecord, ...]
    trajectory_xyz: Optional[Path] = None
    electronic_state_policy: Mapping[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return STAGE_NAME[self.number]


@dataclass
class StageOutcome:
    status: str
    request: StageRequest
    result: Mapping[str, Any]
    decision: Optional[Mapping[str, Any]] = None
    action: Optional[CorrectionAction] = None
    exclusive_retry_requested: bool = False


@dataclass(frozen=True)
class ActionPlan:
    """One runner-supported realization of a declarative correction."""

    command_args: Tuple[str, ...] = ()
    environment: Mapping[str, str] = field(default_factory=dict)
    input_artifacts: Tuple[ArtifactRecord, ...] = ()
    pristine_input_artifacts: Optional[Tuple[ArtifactRecord, ...]] = None
    restart_mode: str = "pristine"
    exclusive: bool = False
    restart_pristine_generation: bool = False


@dataclass
class FrequencyCorrectionLedger:
    """One thread-safe correction budget shared by a recovery branch tree."""

    limit: int
    used: int = 0
    state_path: Optional[Path] = None
    session_id: Optional[str] = None
    state_label: Optional[str] = None
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if isinstance(self.limit, bool) or int(self.limit) < 1:
            raise ValueError("frequency correction ledger limit must be positive")
        if isinstance(self.used, bool) or not 0 <= int(self.used) <= int(self.limit):
            raise ValueError("frequency correction ledger used count is invalid")
        self.limit = int(self.limit)
        self.used = int(self.used)
        if self.state_path is not None:
            self.state_path = Path(self.state_path).expanduser().resolve()
        if (self.state_path is None) != (self.session_id is None):
            raise ValueError(
                "frequency correction ledger state_path and session_id must be paired"
            )

    def owns_state(self, state_label: Optional[str]) -> bool:
        """Whether a frequency failure belongs to this state-specific budget."""

        return (
            self.state_label is None
            or state_label is None
            or state_label == self.state_label
        )

    def try_consume(self, *, state_label: Optional[str] = None) -> bool:
        with self._lock:
            if not self.owns_state(state_label):
                # A reference-state recovery may first expose an independent
                # target-state imaginary mode in Stage 5.  That is progress,
                # not another charge against the reference-state tree.
                return True
            if self.used >= self.limit:
                return False
            self.used += 1
            if self.state_path is not None:
                payload = _safe_load(self.state_path)
                if (
                    payload.get("schema_version") != 1
                    or payload.get("frequency_recovery_session_id") != self.session_id
                    or payload.get("status") != "running"
                ):
                    self.used -= 1
                    return False
                try:
                    _atomic_json(
                        self.state_path,
                        {
                            **dict(payload),
                            "frequency_tree_corrections_used": self.used,
                            "updated_at": time.time(),
                        },
                    )
                except OSError:
                    self.used -= 1
                    return False
            return True


@dataclass(frozen=True)
class FrequencyEscalationEndpoint:
    """Hash-bound nonminimum and its authenticated next-OPT seed.

    V3 endpoints use the Stage-5 Hessian center (``seed_sign='center'``).
    ``plus`` remains readable solely for successful v2 pointer compatibility.
    """

    endpoint_id: str
    state_label: str
    affected_stage: int
    diagnostic_path: Path
    diagnostic_sha256: str
    parent_path: Path
    parent_sha256: str
    seed_path: Path
    seed_sha256: str
    seed_geometry_sha256: str
    seed_sign: str
    mode_index_zero_based: int
    least_frequency_cm1: float
    center_energy_hartree: float
    stage5_provenance_mode: str
    stage_paths: Mapping[int, Path]
    stage_sha256: Mapping[int, str]

    def rank(self) -> Tuple[int, float, float, str]:
        # Preserve downstream progress first: a target-state Stage-4 endpoint
        # has already passed the common-reference gate, whereas a Stage-1
        # endpoint invalidates and recomputes the target lane.  The leading
        # key also prevents absolute electronic energies of different charge
        # states from ever being compared.  Frequency, energy, then immutable
        # identity are used only within one state/progress group.
        return (
            0 if self.affected_stage == 4 else 1,
            abs(float(self.least_frequency_cm1)),
            float(self.center_energy_hartree),
            self.endpoint_id,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "endpoint_id": self.endpoint_id,
            "state_label": self.state_label,
            "affected_stage": self.affected_stage,
            "diagnostic_path": str(self.diagnostic_path),
            "diagnostic_sha256": self.diagnostic_sha256,
            "parent_path": str(self.parent_path),
            "parent_sha256": self.parent_sha256,
            "seed_path": str(self.seed_path),
            "seed_sha256": self.seed_sha256,
            "seed_geometry_sha256": self.seed_geometry_sha256,
            "seed_sign": self.seed_sign,
            "mode_index_zero_based": self.mode_index_zero_based,
            "least_frequency_cm1": self.least_frequency_cm1,
            "center_energy_hartree": self.center_energy_hartree,
            "stage5_provenance_mode": self.stage5_provenance_mode,
            "stage_paths": {
                str(number): str(path) for number, path in self.stage_paths.items()
            },
            "stage_sha256": {
                str(number): digest for number, digest in self.stage_sha256.items()
            },
        }


def _select_frequency_endpoint(
    endpoints: Sequence[FrequencyEscalationEndpoint],
) -> Tuple[FrequencyEscalationEndpoint, Dict[str, Any]]:
    """Select deterministically without comparing energies across charge states."""

    if not endpoints:
        raise ValueError("at least one authenticated endpoint is required")
    by_state: Dict[str, List[FrequencyEscalationEndpoint]] = {}
    for endpoint in endpoints:
        by_state.setdefault(endpoint.state_label, []).append(endpoint)
    ranked: List[FrequencyEscalationEndpoint] = []
    # A target-state endpoint preserves the already validated common reference
    # and therefore takes precedence over starting the shared lane over.
    ordered_states = sorted(
        by_state,
        key=lambda label: (
            0 if any(item.affected_stage == 4 for item in by_state[label]) else 1,
            label,
        ),
    )
    records: List[Dict[str, Any]] = []
    for state_label in ordered_states:
        state_ranked = sorted(
            by_state[state_label],
            key=lambda item: (
                abs(float(item.least_frequency_cm1)),
                float(item.center_energy_hartree),
                item.endpoint_id,
            ),
        )
        for within_state_rank, endpoint in enumerate(state_ranked):
            ranked.append(endpoint)
            records.append(
                {
                    "endpoint_id": endpoint.endpoint_id,
                    "state_label": endpoint.state_label,
                    "affected_stage": endpoint.affected_stage,
                    "progress_priority": (
                        "target_state_preserves_validated_reference"
                        if endpoint.affected_stage == 4
                        else "reference_state_requires_downstream_recompute"
                    ),
                    "within_state_rank_zero_based": within_state_rank,
                    "least_frequency_cm1": endpoint.least_frequency_cm1,
                    "center_energy_hartree": endpoint.center_energy_hartree,
                    "seed_orientation": endpoint.seed_sign,
                    "normal_mode_sign_semantics": "arbitrary_orientation",
                }
            )
    return ranked[0], {
        "policy": (
            "target_progress_first_then_within_same_state_least_absolute_"
            "nonpositive_frequency_then_energy_then_endpoint_id"
        ),
        "cross_charge_energy_comparison": False,
        "selected_endpoint_id": ranked[0].endpoint_id,
        "ranked_endpoints": records,
    }


class ActionExecutionError(RuntimeError):
    """Raised when the runner cannot faithfully execute a selected action."""


_STAGE4_SCF_RECOVERY_OPTIONS = frozenset(
    {
        "--target-initial-guess",
        "--target-density-seed-basis",
        "--target-final-density-seed-basis",
        "--target-scf-solver",
        "--target-scf-recovery-phase",
    }
)


def _stage4_scf_recovery_args(arguments: Sequence[str]) -> Tuple[str, ...]:
    """Extract the numerical/root seed options that a resource retry must retain.

    OOM and scheduler-preemption corrections change admission/resources, not
    the SCF remedy being evaluated.  Reconstructing such a child from the base
    Stage-4 command would silently consume an atom/Hueckel/projection/Newton
    correction without actually completing it.
    """

    selected: List[str] = []
    index = 0
    values = tuple(arguments)
    while index < len(values):
        option = values[index]
        if option in _STAGE4_SCF_RECOVERY_OPTIONS:
            if index + 1 >= len(values) or values[index + 1].startswith("--"):
                raise ActionExecutionError(
                    f"Stage-4 SCF recovery option lacks its value: {option}"
                )
            selected.extend((option, values[index + 1]))
            index += 2
            continue
        index += 1
    return tuple(selected)


def _preserve_scf_recovery_for_resource_retry(
    plan: ActionPlan,
    *,
    request: StageRequest,
    action: CorrectionAction,
    previous_command_args: Sequence[str],
    previous_environment: Mapping[str, str],
    previous_exclusive: bool = False,
) -> ActionPlan:
    """Layer an OOM/preemption resource action over the active SCF remedy."""

    if request.number != 4 or action.handler not in {
        "OOMHandler",
        "WalltimePreemptionHandler",
    }:
        return plan
    recovery_args = _stage4_scf_recovery_args(previous_command_args)
    if not recovery_args:
        return plan
    environment: Dict[str, str] = {}
    retry_profile = previous_environment.get(
        "DIRECT_SOLVATION_SCF_RETRY_PROFILE"
    )
    if isinstance(retry_profile, str) and retry_profile:
        environment["DIRECT_SOLVATION_SCF_RETRY_PROFILE"] = retry_profile
    environment.update(dict(plan.environment))
    effective_exclusive = bool(previous_exclusive or plan.exclusive)
    if effective_exclusive:
        environment["DIRECT_SOLVATION_EXCLUSIVE_GPU"] = "1"
    else:
        environment.pop("DIRECT_SOLVATION_EXCLUSIVE_GPU", None)
    return ActionPlan(
        command_args=recovery_args + tuple(plan.command_args),
        environment=environment,
        input_artifacts=tuple(plan.input_artifacts),
        pristine_input_artifacts=plan.pristine_input_artifacts,
        restart_mode=plan.restart_mode,
        exclusive=effective_exclusive,
        restart_pristine_generation=plan.restart_pristine_generation,
    )


def _attempt_directory(state_root: Path, attempt: Attempt) -> Path:
    """Return the immutable directory owned by one retry-engine attempt."""

    return (
        state_root
        / "generations"
        / f"generation-{attempt.generation:03d}"
        / "attempts"
        / f"attempt-{attempt.attempt_index:03d}"
    )


def _write_applied_action_plan(
    *,
    state_root: Path,
    attempt: Attempt,
    action: CorrectionAction,
    plan: ActionPlan,
) -> Path:
    """Durably bind an applied correction to its exact executable adapter plan.

    The correction record consumes retry budgets.  This companion record makes
    the small crash window between recording that correction and creating its
    child attempt recoverable without selecting (and charging for) a second
    correction or silently dropping command/environment/checkpoint overrides.
    """

    target = _attempt_directory(state_root, attempt) / "applied_action_plan.json"
    payload = {
        "schema_version": 1,
        "status": "ready",
        "source_attempt_id": attempt.attempt_id,
        "action_id": action.action_id,
        "command_args": list(plan.command_args),
        "environment": dict(plan.environment),
        "input_artifacts": [item.to_dict() for item in plan.input_artifacts],
        "pristine_input_artifacts": (
            [item.to_dict() for item in plan.pristine_input_artifacts]
            if plan.pristine_input_artifacts is not None
            else None
        ),
        "restart_mode": plan.restart_mode,
        "exclusive": plan.exclusive,
        "restart_pristine_generation": plan.restart_pristine_generation,
    }
    if target.is_file():
        existing = _safe_load(target)
        if dict(existing) != payload:
            raise ActionExecutionError(
                f"applied correction plan is immutable and differs: {target}"
            )
        return target
    _atomic_json(target, payload)
    return target


def _load_applied_action_plan(
    *,
    state_root: Path,
    source_attempt: Attempt,
    correction: CorrectionRecord,
) -> ActionPlan:
    """Load and authenticate the exact adapter plan for a charged correction."""

    path = _attempt_directory(state_root, source_attempt) / "applied_action_plan.json"
    value = _safe_load(path)
    if (
        value.get("schema_version") != 1
        or value.get("status") != "ready"
        or value.get("source_attempt_id") != source_attempt.attempt_id
        or value.get("action_id") != correction.action.action_id
    ):
        raise ActionExecutionError(
            "terminal retry has no matching immutable applied-action plan"
        )

    raw_args = value.get("command_args")
    raw_environment = value.get("environment")
    raw_inputs = value.get("input_artifacts")
    raw_pristine = value.get("pristine_input_artifacts")
    restart_mode = value.get("restart_mode")
    exclusive = value.get("exclusive")
    restart_pristine = value.get("restart_pristine_generation")
    if (
        not isinstance(raw_args, list)
        or any(not isinstance(item, str) for item in raw_args)
        or not isinstance(raw_environment, Mapping)
        or any(
            not isinstance(key, str) or not isinstance(item, str)
            for key, item in raw_environment.items()
        )
        or not isinstance(raw_inputs, list)
        or any(not isinstance(item, Mapping) for item in raw_inputs)
        or restart_mode not in {"pristine", "checkpoint"}
        or not isinstance(exclusive, bool)
        or not isinstance(restart_pristine, bool)
    ):
        raise ActionExecutionError("applied-action plan has invalid typed fields")
    try:
        inputs = tuple(ArtifactRecord.from_dict(item) for item in raw_inputs)
        pristine = (
            None
            if raw_pristine is None
            else tuple(ArtifactRecord.from_dict(item) for item in raw_pristine)
            if isinstance(raw_pristine, list)
            and all(isinstance(item, Mapping) for item in raw_pristine)
            else None
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ActionExecutionError(
            f"applied-action plan artifact records are invalid: {exc}"
        ) from exc
    if raw_pristine is not None and pristine is None:
        raise ActionExecutionError(
            "applied-action plan pristine artifacts have invalid typed fields"
        )
    if not inputs or not _artifacts_intact(inputs):
        raise ActionExecutionError(
            "applied-action plan inputs are missing, changed, or unauthenticated"
        )
    if pristine is not None and (not pristine or not _artifacts_intact(pristine)):
        raise ActionExecutionError(
            "applied-action plan pristine inputs are missing or changed"
        )
    if restart_mode == "checkpoint" and not {
        "geometry_retry_seed",
        "geometry_retry_checkpoint",
    }.issubset({record.role for record in inputs}):
        raise ActionExecutionError(
            "checkpoint action plan lacks its authenticated restart artifacts"
        )
    return ActionPlan(
        command_args=tuple(raw_args),
        environment=dict(raw_environment),
        input_artifacts=inputs,
        pristine_input_artifacts=pristine,
        restart_mode=restart_mode,
        exclusive=exclusive,
        restart_pristine_generation=restart_pristine,
    )


class GpuAdmissionController:
    """Admit normal attempts concurrently and an OOM retry exclusively."""

    def __init__(
        self,
        max_parallel: int,
        utilization_threshold: Optional[float],
        poll_seconds: float,
    ) -> None:
        if int(max_parallel) < 1:
            raise ValueError("max_parallel must be positive")
        if float(poll_seconds) <= 0.0:
            raise ValueError("poll_seconds must be positive")
        self.max_parallel = int(max_parallel)
        self.utilization_threshold = utilization_threshold
        self.poll_seconds = float(poll_seconds)
        self._condition = threading.Condition()
        self._normal_active = 0
        self._exclusive_active = False
        self._exclusive_waiters = 0
        self._utilization_probe_active = False
        self._next_normal_probe_at = 0.0

    def _gpu_utilization(self) -> Optional[float]:
        if self.utilization_threshold is None:
            return None
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            timeout=15,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "GPU-utilization admission was requested but nvidia-smi failed: "
                + completed.stderr[-1000:]
            )
        values = [float(line.strip()) for line in completed.stdout.splitlines() if line.strip()]
        if not values:
            raise RuntimeError("nvidia-smi returned no GPU utilization values")
        return max(values)

    def _wait_for_utilization(self) -> None:
        while True:
            utilization = self._gpu_utilization()
            if utilization is None or utilization <= float(self.utilization_threshold):
                return
            time.sleep(self.poll_seconds)

    @contextlib.contextmanager
    def normal(self) -> Iterable["GpuAdmissionController"]:
        """Reserve one ordinary slot, yielding to queued exclusive retries.

        When a utilization threshold is configured, probes and launch grants
        are serialized and separated by at least one poll interval.  Otherwise
        several idle-GPU observations made concurrently could admit a burst of
        jobs before the utilization from the first launch becomes visible.
        """

        admitted = False
        while not admitted:
            probe_required = False
            with self._condition:
                while True:
                    ordinary_slot_available = (
                        not self._exclusive_active
                        and self._exclusive_waiters == 0
                        and self._normal_active < self.max_parallel
                    )
                    if not ordinary_slot_available:
                        self._condition.wait()
                        continue
                    if self.utilization_threshold is None:
                        self._normal_active += 1
                        admitted = True
                        break
                    if self._utilization_probe_active:
                        self._condition.wait()
                        continue
                    delay = self._next_normal_probe_at - time.monotonic()
                    if delay > 0.0:
                        self._condition.wait(timeout=delay)
                        continue
                    self._utilization_probe_active = True
                    probe_required = True
                    break
            if admitted:
                break
            if not probe_required:
                raise AssertionError("normal admission left its condition without a probe")
            try:
                utilization = self._gpu_utilization()
                if utilization is None:
                    raise RuntimeError(
                        "GPU-utilization admission probe returned no utilization value"
                    )
            except BaseException:
                with self._condition:
                    self._utilization_probe_active = False
                    self._condition.notify_all()
                raise
            with self._condition:
                self._utilization_probe_active = False
                self._next_normal_probe_at = time.monotonic() + self.poll_seconds
                ordinary_slot_available = (
                    not self._exclusive_active
                    and self._exclusive_waiters == 0
                    and self._normal_active < self.max_parallel
                )
                if (
                    ordinary_slot_available
                    and utilization <= float(self.utilization_threshold)
                ):
                    self._normal_active += 1
                    admitted = True
                self._condition.notify_all()
        try:
            yield self
        finally:
            with self._condition:
                self._normal_active -= 1
                self._condition.notify_all()

    @contextlib.contextmanager
    def exclusive(self) -> Iterable["GpuAdmissionController"]:
        """Drain normal attempts and reserve the runner's accelerator alone."""

        with self._condition:
            self._exclusive_waiters += 1
            try:
                self._condition.wait_for(
                    lambda: not self._exclusive_active and self._normal_active == 0
                )
                self._exclusive_active = True
            finally:
                self._exclusive_waiters -= 1
        try:
            self._wait_for_utilization()
            yield self
        finally:
            with self._condition:
                self._exclusive_active = False
                self._condition.notify_all()

    def __enter__(self) -> "GpuAdmissionController":
        # Backward-compatible normal admission for small embedding callers.
        self._legacy_context = self.normal()
        return self._legacy_context.__enter__()

    def __exit__(self, exc_type, exc, tb) -> None:
        self._legacy_context.__exit__(exc_type, exc, tb)


@contextlib.contextmanager
def _job_execution_lock(job_root: Path, run_id: str) -> Iterable[int]:
    """Hold one OS advisory lock for the full lifetime of a job coordinator."""

    lock_path = job_root / "pipeline" / "direct_solvation_runner.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"\0")
        handle.flush()
    handle.seek(0)
    windows_locking = os.name == "nt"
    try:
        if windows_locking:
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, ImportError) as exc:
        try:
            handle.seek(0)
            owner = handle.read(4096).decode("utf-8", errors="replace").strip("\0\r\n ")
        except OSError:
            owner = ""
        handle.close()
        suffix = f"; current owner metadata={owner}" if owner else ""
        raise RuntimeError(
            f"another coordinator already holds the job lock {lock_path}{suffix}"
        ) from exc
    try:
        owner_payload = json.dumps(
            {
                "run_id": run_id,
                "pid": os.getpid(),
                "acquired_at": time.time(),
            },
            sort_keys=True,
        ).encode("utf-8")
        handle.seek(0)
        handle.truncate()
        handle.write(owner_payload)
        handle.flush()
        os.fsync(handle.fileno())
        # POSIX stage children inherit this exact locked file description via
        # pass_fds.  If the coordinator is SIGKILLed, the kernel therefore
        # keeps the job lock held until the orphan stage exits, preventing a
        # replacement coordinator from writing the same canonical artifacts.
        yield handle.fileno()
    finally:
        handle.seek(0)
        if windows_locking:
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _job_lock_subprocess_kwargs(
    lock_fd: Optional[int], *, platform_name: Optional[str] = None
) -> Dict[str, Any]:
    """Return the narrow subprocess inheritance contract for a job lock."""

    platform = os.name if platform_name is None else platform_name
    if lock_fd is None or platform == "nt":
        return {}
    if isinstance(lock_fd, bool) or not isinstance(lock_fd, int) or lock_fd < 0:
        raise ValueError("job lock fd must be a non-negative integer")
    return {"pass_fds": (lock_fd,)}


def _canonical_paths(root: Path, tag: str, direction: str) -> Dict[int, Path]:
    return {
        1: root / "results_stage1" / "json" / f"{tag}.opt_q.json",
        2: root / "results_stage2" / "json" / f"{tag}.frontier_q.json",
        3: root
        / "results_stage3"
        / direction
        / "json"
        / f"{tag}.fixed_geometry_{direction}.json",
        4: root
        / "results_stage4"
        / direction
        / "json"
        / f"{tag}.adiabatic_{direction}.json",
        5: root
        / "results_stage5"
        / direction
        / "json"
        / f"{tag}.direct_solution_{direction}.json",
    }


def _retire_active_paths_pointer(
    job_root: Path,
    *,
    tag: str,
    direction: str,
    run_id: str,
    reason: str,
) -> Optional[Path]:
    """Atomically retire executable branch state and publish a tombstone."""

    pointer = job_root / "pipeline" / f"active_paths.{direction}.json"
    if not pointer.is_file():
        return None
    digest = file_sha256(pointer)
    history = job_root / "pipeline" / "active_paths_history" / direction
    history.mkdir(parents=True, exist_ok=True)
    archive = history / (
        f"active_paths.{digest[:16]}.{uuid.uuid4().hex}.retired.json"
    )
    os.replace(pointer, archive)
    if file_sha256(archive) != digest:
        raise RuntimeError("retired active-path pointer hash changed during atomic move")
    _atomic_json(
        pointer,
        {
            "schema_version": 1,
            "status": "canonical_reset",
            "tag": tag,
            "direction": direction,
            "reason": reason,
            "run_id": run_id,
            "retired_pointer_path": str(archive.resolve()),
            "retired_pointer_sha256": digest,
            "retired_at": time.time(),
        },
    )
    return archive


def _archive_active_paths_pointer_copy(
    job_root: Path,
    *,
    direction: str,
) -> Optional[Path]:
    """Archive a pointer without creating a move/write crash window."""

    pointer = job_root / "pipeline" / f"active_paths.{direction}.json"
    if not pointer.is_file():
        return None
    digest = file_sha256(pointer)
    history = job_root / "pipeline" / "active_paths_history" / direction
    history.mkdir(parents=True, exist_ok=True)
    archive = history / (
        f"active_paths.{digest[:16]}.{uuid.uuid4().hex}.archived.json"
    )
    temporary = archive.with_name(f".{archive.name}.{uuid.uuid4().hex}.tmp")
    shutil.copy2(pointer, temporary)
    try:
        if file_sha256(temporary) != digest or file_sha256(pointer) != digest:
            raise RuntimeError("active-path pointer changed during copy archival")
        os.replace(temporary, archive)
    finally:
        if temporary.exists():
            temporary.unlink()
    return archive


def _top_level_exact_hessian_proof_valid(
    payload: Mapping[str, Any],
    *,
    selected: Mapping[int, Path],
    job_root: Path,
    job: Optional[WorkflowJob],
    direction: str,
    protocol: Optional[Protocol],
    allowed_stages: Sequence[int] = (1, 4),
) -> bool:
    """Authenticate a legacy/pre-ledger top-level exact-Hessian success.

    New pointers also carry the per-stage recovery ledger, but older pointers
    record one exact-Hessian endpoint/proof only at top level.  Any consumer
    that preserves or executes such a pointer must rebind the endpoint to the
    current job and recompute its proof from the selected stage artifact.
    """

    if payload.get("exact_hessian_status") != "success":
        return True
    raw_endpoint = payload.get("exact_hessian_endpoint")
    if job is None or protocol is None or not isinstance(raw_endpoint, Mapping):
        return False
    exact_source_direction = payload.get("exact_hessian_source_direction")
    if exact_source_direction not in {"reduction", "oxidation"}:
        # Backward compatibility for direct v2 pointers written before the
        # source direction became explicit.
        exact_source_direction = direction
    endpoint = _frequency_endpoint_from_record(
        raw_endpoint,
        trusted_job_root=job_root,
        job=job,
        direction=str(exact_source_direction),
    )
    allowed = {int(stage) for stage in allowed_stages}
    if (
        endpoint is None
        or endpoint.affected_stage not in allowed
        or endpoint.affected_stage not in selected
        or (
            endpoint.affected_stage == 4
            and exact_source_direction != direction
        )
        or endpoint.endpoint_id != payload.get("exact_hessian_endpoint_id")
        or endpoint.seed_sha256 != payload.get("exact_hessian_seed_sha256")
        or endpoint.seed_geometry_sha256
        != payload.get("exact_hessian_seed_geometry_sha256")
        or endpoint.seed_sign != payload.get("exact_hessian_seed_orientation")
        or list(endpoint.rank()) != payload.get("exact_hessian_endpoint_rank")
    ):
        return False
    result_path = Path(selected[endpoint.affected_stage]).expanduser().resolve()
    trusted_root = job_root.expanduser().resolve()
    try:
        result_path.relative_to(trusted_root)
    except ValueError:
        return False
    proof = _exact_hessian_proof(
        result_path,
        output_dir=_output_dir_for_result(
            result_path, endpoint.affected_stage, direction
        ),
        endpoint=endpoint,
        protocol=protocol,
    )
    recorded_proof = payload.get("exact_hessian_proof")
    return bool(
        proof is not None
        and isinstance(recorded_proof, Mapping)
        and proof == dict(recorded_proof)
    )


def _active_paths(
    job_root: Path,
    tag: str,
    direction: str,
    *,
    force: int,
    job: Optional[WorkflowJob] = None,
    protocol: Optional[Protocol] = None,
) -> Dict[int, Path]:
    canonical = _canonical_paths(job_root, tag, direction)
    pointer = job_root / "pipeline" / f"active_paths.{direction}.json"
    if force == 1 or not pointer.is_file():
        return canonical
    payload = _safe_load(pointer)
    if (
        payload.get("status") != "selected_frequency_recovery"
        or payload.get("tag") != tag
        or payload.get("direction") != direction
    ):
        return canonical
    paths = payload.get("stage_result_paths")
    hashes = payload.get("stage_result_sha256")
    if not isinstance(paths, Mapping) or not isinstance(hashes, Mapping):
        return canonical
    selected = dict(canonical)
    trusted_root = job_root.expanduser().resolve()
    # A selected frequency branch is one dependency chain, not five
    # independently reusable files.  Validate every required result before
    # exposing any branch path so a stale Stage 4 cannot be mixed with a branch
    # Stage 1/2 or overwritten in place by StageExecutor.
    for number in (1, 2, 4, 5):
        raw = paths.get(str(number))
        if not isinstance(raw, str):
            return canonical
        candidate = Path(raw).expanduser().resolve()
        try:
            candidate.relative_to(trusted_root)
        except ValueError:
            # An active pointer is executable state.  Never allow it to make
            # the runner read or overwrite an arbitrary path outside this job.
            return canonical
        expected_sha = hashes.get(str(number))
        if not (
            candidate.is_file()
            and candidate.name == canonical[number].name
            and isinstance(expected_sha, str)
            and file_sha256(candidate) == expected_sha
        ):
            return canonical
        selected[number] = candidate
    if not _top_level_exact_hessian_proof_valid(
        payload,
        selected=selected,
        job_root=job_root,
        job=job,
        direction=direction,
        protocol=protocol,
    ):
        return canonical
    if not _exact_hessian_recoveries_valid(
        payload,
        selected=selected,
        job_root=job_root,
        job=job,
        direction=direction,
        protocol=protocol,
    ):
        return canonical
    # Stage 3 is diagnostic/nonblocking.  Select it only when authenticated;
    # otherwise leave its canonical path without invalidating the required
    # 1->2->4->5 branch chain.
    raw_stage3 = paths.get("3")
    expected_stage3_sha = hashes.get("3")
    if isinstance(raw_stage3, str) and isinstance(expected_stage3_sha, str):
        candidate = Path(raw_stage3).expanduser().resolve()
        try:
            candidate.relative_to(trusted_root)
        except ValueError:
            candidate = canonical[3]
        if (
            candidate.is_file()
            and candidate.name == canonical[3].name
            and file_sha256(candidate) == expected_stage3_sha
        ):
            selected[3] = candidate
    return selected


def _exact_hessian_recoveries_valid(
    payload: Mapping[str, Any],
    *,
    selected: Mapping[int, Path],
    job_root: Path,
    job: Optional[WorkflowJob],
    direction: str,
    protocol: Optional[Protocol],
) -> bool:
    """Authenticate every exact-Hessian-recovered stage selected by a pointer.

    A common-reference recovery and a target-state recovery can coexist in one
    direction pointer.  Top-level legacy fields describe only one of them, so
    the per-stage ledger is authoritative whenever present.
    """

    def lineage_exact_stages(value: Any) -> Tuple[set[int], bool]:
        stages: set[int] = set()
        invalid = False
        if isinstance(value, Mapping):
            if value.get("exact_hessian_status") == "success":
                endpoint = value.get("exact_hessian_endpoint")
                stage = (
                    endpoint.get("affected_stage")
                    if isinstance(endpoint, Mapping)
                    else None
                )
                if stage in {1, 4}:
                    stages.add(int(stage))
                else:
                    invalid = True
            for item in value.values():
                child_stages, child_invalid = lineage_exact_stages(item)
                stages.update(child_stages)
                invalid = invalid or child_invalid
        elif isinstance(value, (list, tuple)):
            for item in value:
                child_stages, child_invalid = lineage_exact_stages(item)
                stages.update(child_stages)
                invalid = invalid or child_invalid
        return stages, invalid

    lineage_stages, invalid_lineage = lineage_exact_stages(
        payload.get("frequency_recovery_lineage")
    )
    raw_recoveries = payload.get("exact_hessian_recoveries")
    if raw_recoveries is None:
        # A pre-ledger combined pointer cannot prove every selected exact
        # recovery independently.  Retire it instead of accepting a nested
        # shared-reference success from warning metadata alone.
        if invalid_lineage or lineage_stages:
            return False
        return True
    if (
        job is None
        or protocol is None
        or not isinstance(raw_recoveries, Mapping)
        or not raw_recoveries
    ):
        return False
    if invalid_lineage or not lineage_stages.issubset(
        {int(stage) for stage in raw_recoveries if str(stage) in {"1", "4"}}
    ):
        return False
    trusted_root = job_root.expanduser().resolve()
    for raw_stage, raw_record in raw_recoveries.items():
        if str(raw_stage) not in {"1", "4"} or not isinstance(raw_record, Mapping):
            return False
        stage = int(raw_stage)
        source_direction = raw_record.get("source_direction")
        raw_endpoint = raw_record.get("endpoint")
        recorded_proof = raw_record.get("proof")
        if (
            raw_record.get("status") != "success"
            or raw_record.get("minimum_validated") is not True
            or source_direction not in {"reduction", "oxidation"}
            or not isinstance(raw_endpoint, Mapping)
            or not isinstance(recorded_proof, Mapping)
            or stage not in selected
            or (stage == 4 and source_direction != direction)
        ):
            return False
        endpoint = _frequency_endpoint_from_record(
            raw_endpoint,
            trusted_job_root=trusted_root,
            job=job,
            direction=str(source_direction),
        )
        if (
            endpoint is None
            or endpoint.affected_stage != stage
            or endpoint.endpoint_id != raw_record.get("endpoint_id")
            or endpoint.seed_sha256 != raw_record.get("seed_sha256")
            or endpoint.seed_geometry_sha256
            != raw_record.get("seed_geometry_sha256")
            or endpoint.seed_sign != raw_record.get("seed_orientation")
            or list(endpoint.rank()) != raw_record.get("endpoint_rank")
        ):
            return False
        result_path = Path(selected[stage]).expanduser().resolve()
        try:
            result_path.relative_to(trusted_root)
        except ValueError:
            return False
        proof = _exact_hessian_proof(
            result_path,
            output_dir=_output_dir_for_result(result_path, stage, direction),
            endpoint=endpoint,
            protocol=protocol,
        )
        if proof is None or proof != dict(recorded_proof):
            return False
    return True


def _output_dir_for_result(result: Path, stage: int, direction: Optional[str]) -> Path:
    # .../<root>/json/file for stages 1/2 and .../<root>/<direction>/json/file
    return result.parent.parent if stage in {1, 2} else result.parent.parent.parent


def _solvent_args(protocol: Protocol) -> List[str]:
    return [
        "--solvent-model",
        "pcm",
        "--pcm-method",
        protocol.pcm_method,
        "--pcm-eps",
        str(protocol.pcm_eps),
        "--pcm-lebedev-order",
        str(protocol.pcm_lebedev_order),
    ]


def _stage_request(
    *,
    job: WorkflowJob,
    job_root: Path,
    paths: Mapping[int, Path],
    stage: int,
    direction: str,
    protocol: Protocol,
    extra_args: Sequence[str] = (),
    extra_input_artifacts: Sequence[ArtifactRecord] = (),
) -> StageRequest:
    output = paths[stage]
    output_dir = _output_dir_for_result(output, stage, direction)
    state_id = {
        1: "reference_q",
        2: "reference_q_final_energy",
        3: f"{direction}_fixed_geometry",
        4: f"{direction}_target",
        5: f"{direction}_thermochemistry",
    }[stage]
    common_solvent = _solvent_args(protocol)
    if stage == 1:
        command = [
            protocol.python,
            str(STAGE_SCRIPT[1]),
            str(job.metadata_json),
            "--output-dir",
            str(output_dir),
            "--device",
            protocol.device,
            "--maxsteps",
            str(protocol.maxsteps),
            "--xc",
            protocol.opt_xc,
            "--basis",
            protocol.opt_basis,
            *common_solvent,
        ]
        inputs = (
            _artifact(job.metadata_json, "input_metadata"),
            _artifact(job.xyz_path, "input_xyz"),
        )
        trajectory = output_dir / "xyz" / f"{job.tag}.q_opt_trajectory.xyz"
    elif stage == 2:
        command = [
            protocol.python,
            str(STAGE_SCRIPT[2]),
            str(paths[1]),
            "--output-dir",
            str(output_dir),
            "--device",
            protocol.device,
            "--window",
            str(protocol.frontier_window),
            "--xc",
            protocol.final_xc,
            "--basis",
            protocol.final_basis,
            *common_solvent,
        ]
        inputs = (_artifact(paths[1], "upstream_stage1"),)
        trajectory = None
    elif stage == 3:
        command = [
            protocol.python,
            str(STAGE_SCRIPT[3]),
            str(paths[2]),
            "--direction",
            direction,
            "--output-dir",
            str(output_dir),
            "--device",
            protocol.device,
            *common_solvent,
        ]
        if protocol.allow_extreme_charge:
            command.append("--allow-extreme-charge")
        inputs = (_artifact(paths[2], "upstream_stage2"),)
        trajectory = None
    elif stage == 4:
        command = [
            protocol.python,
            str(STAGE_SCRIPT[4]),
            str(paths[2]),
            "--direction",
            direction,
            "--output-dir",
            str(output_dir),
            "--device",
            protocol.device,
            "--opt-level",
            "low",
            "--maxsteps",
            str(protocol.maxsteps),
            "--xc",
            protocol.opt_xc,
            "--basis",
            protocol.opt_basis,
            *common_solvent,
        ]
        if protocol.allow_extreme_charge:
            command.append("--allow-extreme-charge")
        if protocol.radical_analysis:
            command.extend(
                [
                    "--save-radical-analysis",
                    "--radical-output-dir",
                    str(output_dir / direction / "radical_analysis"),
                    "--radical-cube-resolution-bohr",
                    str(protocol.cube_resolution_bohr),
                    "--radical-cube-margin-bohr",
                    str(protocol.cube_margin_bohr),
                    "--radical-localization-threshold",
                    str(protocol.radical_localization_threshold),
                    "--radical-localization-margin",
                    str(protocol.radical_localization_margin),
                ]
            )
        inputs = (_artifact(paths[2], "upstream_stage2"),)
        trajectory = (
            output_dir
            / direction
            / "xyz"
            / f"{job.tag}.{direction}_relaxed_trajectory.xyz"
        )
    else:
        command = [
            protocol.python,
            str(STAGE_SCRIPT[5]),
            str(paths[2]),
            str(paths[4]),
            "--direction",
            direction,
            "--thermal-model",
            protocol.thermal_model,
            "--thermal-phase",
            "pcm",
            "--reference-profile-json",
            str(protocol.reference_profile_json),
            "--output-dir",
            str(output_dir),
            "--device",
            protocol.device,
            "--max-center-gradient-au",
            str(protocol.max_center_gradient_au),
            "--max-hessian-antisymmetry",
            str(protocol.max_hessian_antisymmetry),
        ]
        inputs = (
            _artifact(paths[2], "upstream_stage2"),
            _artifact(paths[4], "upstream_stage4"),
            _artifact(protocol.reference_profile_json, "reference_profile"),
        )
        trajectory = None
    command.extend(str(value) for value in extra_args)
    inputs = tuple(inputs) + tuple(extra_input_artifacts)
    log_path = job_root / "pipeline" / "logs" / f"{stage:02d}_{direction}.{job.tag}.log"
    state_policy = job.electronic_state_policy.get(direction, {})
    return StageRequest(
        number=stage,
        direction=direction if stage >= 3 else None,
        state_id=state_id,
        result_json=output,
        output_dir=output_dir,
        log_path=log_path,
        command=command,
        input_artifacts=inputs,
        trajectory_xyz=trajectory,
        electronic_state_policy=(state_policy if isinstance(state_policy, Mapping) else {}),
    )


def _radical_artifacts_current(
    request: StageRequest,
    result: Mapping[str, Any],
    protocol: Protocol,
) -> bool:
    if request.number != 4 or not protocol.radical_analysis:
        return True
    target_state = result.get("target_state")
    if not isinstance(target_state, Mapping):
        return False
    try:
        open_shell = int(target_state.get("spin", 0)) != 0
    except (TypeError, ValueError):
        return False
    if not open_shell:
        return True
    summary = result.get("radical_analysis")
    if (
        result.get("radical_analysis_requested") is not True
        or not isinstance(summary, Mapping)
        or summary.get("status") != "success"
    ):
        return False
    raw_path = summary.get("analysis_json_path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return False
    analysis_path = Path(raw_path).expanduser().resolve()
    try:
        analysis_path.relative_to(request.output_dir.expanduser().resolve())
    except ValueError:
        return False
    analysis = _safe_load(analysis_path)
    if (
        analysis.get("stage") != "radical_fragment_analysis"
        or analysis.get("status") != "success"
        or analysis.get("tag") != result.get("tag")
        or analysis.get("direction") != request.direction
    ):
        return False
    try:
        if not math.isclose(
            float(analysis.get("cube_resolution_bohr")),
            protocol.cube_resolution_bohr,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ) or not math.isclose(
            float(analysis.get("cube_margin_bohr")),
            protocol.cube_margin_bohr,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            return False
        assignment = analysis.get("standard_lowdin_primary_assignment")
        thresholds = assignment.get("thresholds") if isinstance(assignment, Mapping) else None
        if not isinstance(thresholds, Mapping):
            return False
        if not math.isclose(
            float(thresholds.get("per_metric_localization_fraction")),
            protocol.radical_localization_threshold,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ) or not math.isclose(
            float(thresholds.get("combined_score_margin")),
            protocol.radical_localization_margin,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            return False
    except (TypeError, ValueError):
        return False
    provenance = analysis.get("provenance")
    if not isinstance(provenance, Mapping) or (
        provenance.get("method_signature") != result.get("final_energy_method_signature")
        or provenance.get("relaxed_geometry_sha256")
        != result.get("relaxed_geometry_sha256")
    ):
        return False
    spin_cube = analysis.get("spin_density_cube")
    somo_cubes = analysis.get("somo_cubes")
    if not isinstance(spin_cube, Mapping) or spin_cube.get("status") != "written":
        return False
    cube_paths = [spin_cube.get("path")]
    if not isinstance(somo_cubes, list) or not somo_cubes:
        return False
    cube_paths.extend(
        item.get("path") for item in somo_cubes if isinstance(item, Mapping)
    )
    return len(cube_paths) == 1 + len(somo_cubes) and all(
        isinstance(path, str) and Path(path).expanduser().is_file()
        for path in cube_paths
    )


def _is_current(
    request: StageRequest,
    job: WorkflowJob,
    paths: Mapping[int, Path],
    protocol: Protocol,
) -> bool:
    if not request.result_json.is_file():
        return False
    try:
        kwargs: Dict[str, Any] = {
            "stage": f"stage{request.number}",
            "result_json": request.result_json,
            "tag": job.tag,
            "expected": protocol.expected_run(),
            "direction": request.direction,
        }
        if request.number == 1:
            kwargs["metadata_json"] = job.metadata_json
        elif request.number == 2:
            kwargs["stage1_json"] = paths[1]
        elif request.number == 4:
            kwargs["stage2_json"] = paths[2]
        elif request.number == 5:
            kwargs.update(
                stage2_json=paths[2],
                stage4_json=paths[4],
                reference_profile_json=protocol.reference_profile_json,
            )
        else:
            data = _safe_load(request.result_json)
            return (
                data.get("status") == "success"
                and data.get("stage") == request.name
                and data.get("direction") == request.direction
            )
        validate_stage_current(**kwargs)
        if request.number == 4:
            data = _safe_load(request.result_json)
            if not _radical_artifacts_current(request, data, protocol):
                return False
        return True
    except Exception:
        return False


def _validated_active_paths(
    *,
    job: WorkflowJob,
    job_root: Path,
    direction: str,
    protocol: Protocol,
    force: int,
    run_id: str,
    mutate: bool = True,
) -> Dict[int, Path]:
    """Return a fully current selected branch or retire it before execution.

    ``mutate=False`` is the dry-run contract: stale pointers are treated as
    canonical inputs, but planning must not archive, sanitize, or tombstone
    executable state.
    """

    canonical = _canonical_paths(job_root, job.tag, direction)
    if force == 1:
        return canonical
    pointer = job_root / "pipeline" / f"active_paths.{direction}.json"
    payload = _safe_load(pointer)
    selected_pointer = bool(
        payload.get("status") == "selected_frequency_recovery"
        and payload.get("tag") == job.tag
        and payload.get("direction") == direction
    )
    if not selected_pointer:
        return canonical
    if payload.get("selection_policy") == "new_common_reference_pending_direction_recompute":
        raw_paths = payload.get("stage_result_paths")
        raw_hashes = payload.get("stage_result_sha256")
        selected = dict(canonical)
        trusted_root = job_root.expanduser().resolve()
        valid_reference = isinstance(raw_paths, Mapping) and isinstance(
            raw_hashes, Mapping
        )
        if valid_reference:
            for number in (1, 2):
                raw = raw_paths.get(str(number))
                expected_sha = raw_hashes.get(str(number))
                if not isinstance(raw, str) or not isinstance(expected_sha, str):
                    valid_reference = False
                    break
                candidate = Path(raw).expanduser().resolve()
                try:
                    candidate.relative_to(trusted_root)
                except ValueError:
                    valid_reference = False
                    break
                if not (
                    candidate.is_file()
                    and candidate.name == canonical[number].name
                    and file_sha256(candidate) == expected_sha
                ):
                    valid_reference = False
                    break
                selected[number] = candidate
        if valid_reference:
            for number in (1, 2):
                request = _stage_request(
                    job=job,
                    job_root=job_root,
                    paths=selected,
                    stage=number,
                    direction=direction,
                    protocol=protocol,
                )
                if not _is_current(request, job, selected, protocol):
                    valid_reference = False
                    break
        if valid_reference and not _top_level_exact_hessian_proof_valid(
            payload,
            selected=selected,
            job_root=job_root,
            job=job,
            direction=direction,
            protocol=protocol,
            allowed_stages=(1,),
        ):
            valid_reference = False
        if valid_reference and not _exact_hessian_recoveries_valid(
            payload,
            selected=selected,
            job_root=job_root,
            job=job,
            direction=direction,
            protocol=protocol,
        ):
            valid_reference = False
        sequential_policy = payload.get("pending_common_reference_policy_version")
        if sequential_policy is not None:
            if (
                sequential_policy != PENDING_COMMON_REFERENCE_POLICY_VERSION
                or not _pending_common_reference_proof_valid(
                    payload,
                    selected=selected,
                    job_root=job_root,
                    job=job,
                    protocol=protocol,
                )
            ):
                valid_reference = False
        if valid_reference:
            # Stage 4/5 in a pending pointer are intentionally stale.  Preserve
            # the authenticated recovered common reference, but route the
            # direction-specific recomputation to canonical outputs so the old
            # immutable branch is never overwritten.
            if mutate and payload.get("downstream_paths_sanitized") is not True:
                retired_pending = _archive_active_paths_pointer_copy(
                    job_root,
                    direction=direction,
                )
                _atomic_json(
                    pointer,
                    {
                        **dict(payload),
                        "downstream_paths_sanitized": True,
                        "retired_pending_pointer_path": (
                            str(retired_pending.resolve())
                            if retired_pending is not None
                            else None
                        ),
                        "retired_pending_pointer_sha256": (
                            file_sha256(retired_pending)
                            if retired_pending is not None
                            else None
                        ),
                        "stage_result_paths": {
                            str(number): str(path) for number, path in selected.items()
                        },
                        "stage_result_sha256": {
                            str(number): file_sha256(selected[number])
                            for number in (1, 2)
                        },
                    },
                )
            return selected
        if mutate:
            _retire_active_paths_pointer(
                job_root,
                tag=job.tag,
                direction=direction,
                run_id=run_id,
                reason="pending_common_reference_artifact_or_method_validation_failed",
            )
        return canonical
    paths = _active_paths(
        job_root,
        job.tag,
        direction,
        force=force,
        job=job,
        protocol=protocol,
    )
    if all(paths[number] == canonical[number] for number in (1, 2, 4, 5)):
        if mutate:
            _retire_active_paths_pointer(
                job_root,
                tag=job.tag,
                direction=direction,
                run_id=run_id,
                reason="selected_frequency_branch_artifact_validation_failed",
            )
        return canonical
    for number in (1, 2, 4, 5):
        request = _stage_request(
            job=job,
            job_root=job_root,
            paths=paths,
            stage=number,
            direction=direction,
            protocol=protocol,
        )
        if not _is_current(request, job, paths, protocol):
            if mutate:
                _retire_active_paths_pointer(
                    job_root,
                    tag=job.tag,
                    direction=direction,
                    run_id=run_id,
                    reason=f"selected_frequency_branch_stage{number}_is_stale",
                )
            return canonical
    return paths


def _electronic_state_validation(
    result: Mapping[str, Any], policy: Mapping[str, Any]
) -> Dict[str, Any]:
    if not policy:
        return {"status": "not_requested"}
    radical = result.get("radical_analysis")
    reasons: List[str] = []
    if not isinstance(radical, Mapping) or radical.get("status") != "success":
        reasons.append("required radical analysis is unavailable")
        classification = None
        dominant_id = None
    else:
        classification = radical.get("classification")
        dominant = radical.get("dominant_radical_fragment")
        dominant_id = dominant.get("fragment_id") if isinstance(dominant, Mapping) else None
        allowed_classes = policy.get("allowed_classifications", ["localized"])
        if isinstance(allowed_classes, list) and classification not in allowed_classes:
            reasons.append(f"classification {classification!r} is not allowed")
        allowed = policy.get("allowed_dominant_fragment_ids")
        if isinstance(allowed, list) and allowed and dominant_id not in allowed:
            reasons.append(f"dominant fragment {dominant_id!r} is not in allowed list")
        forbidden = policy.get("forbidden_dominant_fragment_ids")
        if isinstance(forbidden, list) and dominant_id in forbidden:
            reasons.append(f"dominant fragment {dominant_id!r} is forbidden")
    return {
        "status": "failed" if reasons else "success",
        "classification": classification,
        "dominant_fragment_id": dominant_id,
        "criteria": dict(policy),
        "reasons": reasons,
    }


def _trajectory_summary(path: Optional[Path], window: int) -> Dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        from prepare_geometry_retry import analyze_recent_progress, read_xyz_trajectory

        return analyze_recent_progress(read_xyz_trajectory(path), window)
    except Exception as exc:
        return {"classification": "unavailable", "error": f"{type(exc).__name__}: {exc}"}


def _runtime_reason(returncode: int, log_path: Path) -> str:
    text = ""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")[-65536:].lower()
    except OSError:
        pass
    if returncode in {-9, 9, 137} or "killed process" in text:
        return "sigkill_or_oom_kill"
    if returncode in {-15, 15, 143} or "time limit" in text or "preempt" in text:
        return "walltime_or_preemption"
    return f"exit_code_{returncode}"


def _mark_running(request: StageRequest, attempt: Attempt, attempt_dir: Path) -> None:
    if request.result_json.exists():
        archive = attempt_dir / "preexisting_result.json"
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(request.result_json, archive)
    _atomic_json(
        request.result_json,
        {
            "schema_version": 2 if request.number >= 3 else 1,
            "stage": request.name,
            "tag": attempt.metadata.get("tag"),
            "status": "running",
            "direction": request.direction,
            "retry_engine_attempt_id": attempt.attempt_id,
            "retry_engine_generation": attempt.generation,
            "started_at": time.time(),
        },
    )


def _prepare_geometry_checkpoint(
    request: StageRequest,
    attempt: Attempt,
    protocol: Protocol,
    state_root: Path,
    *,
    force_mode_override: Optional[int] = None,
    job_lock_fd: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    if request.number not in {1, 4} or request.trajectory_xyz is None:
        return None
    data = _safe_load(request.result_json)
    stage_attempt_id = data.get("geometry_attempt_id")
    stage_generation_id = data.get("retry_generation_id")
    if not isinstance(stage_attempt_id, str) or not isinstance(stage_generation_id, str):
        return None
    expected_generation_id = attempt.metadata.get("retry_generation_id")
    if (
        stage_attempt_id != attempt.attempt_id
        or not isinstance(expected_generation_id, str)
        or stage_generation_id != expected_generation_id
    ):
        return None
    effective_force_mode = (
        attempt.force_mode
        if force_mode_override is None
        else int(force_mode_override)
    )
    if effective_force_mode not in {0, 1}:
        return None
    command = [
        protocol.python,
        str(SCRIPT_DIR / "prepare_geometry_retry.py"),
        "--failed-json",
        str(request.result_json),
        "--trajectory-xyz",
        str(request.trajectory_xyz),
        "--checkpoint-dir",
        str(state_root / "geometry_checkpoints"),
        "--expected-stage",
        request.name,
        "--expected-tag",
        str(data.get("tag")),
        "--progress-window",
        str(protocol.geometry_trend_window),
        "--force-mode",
        str(effective_force_mode),
        "--expected-attempt-id",
        stage_attempt_id,
        "--retry-generation-id",
        stage_generation_id,
        "--max-retries",
        str(protocol.geometry_retry_max),
    ]
    if request.direction is not None:
        command.extend(["--expected-direction", request.direction])
    completed = subprocess.run(
        command,
        cwd=str(SCRIPT_DIR.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
        **_job_lock_subprocess_kwargs(job_lock_fd),
    )
    if completed.returncode != 0:
        return None
    try:
        value = json.loads(completed.stdout.splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return None
    if not isinstance(value, Mapping):
        return None
    xyz_raw = value.get("checkpoint_xyz_path")
    manifest_raw = value.get("attempt_checkpoint_json")
    expected_xyz_sha = value.get("checkpoint_xyz_sha256")
    if not isinstance(xyz_raw, str) or not isinstance(manifest_raw, str):
        return None
    xyz_path = Path(xyz_raw).expanduser().resolve()
    manifest_path = Path(manifest_raw).expanduser().resolve()
    if not xyz_path.is_file() or not manifest_path.is_file():
        return None
    if not isinstance(expected_xyz_sha, str) or file_sha256(xyz_path) != expected_xyz_sha:
        return None
    immutable = _safe_load(manifest_path)
    if dict(immutable) != dict(value):
        return None
    return dict(value)


def _geometry_checkpoint_plan(
    request: StageRequest,
    attempt: Attempt,
    protocol: Protocol,
    state_root: Path,
    *,
    required: bool,
    force_mode_override: Optional[int] = None,
    job_lock_fd: Optional[int] = None,
) -> Tuple[List[str], Tuple[ArtifactRecord, ...]]:
    if "--optimizer-exact-initial-hessian" in request.command:
        # A v3 branch is cryptographically bound to the Stage-5 center geometry
        # and its already-computed exact Hessian.  Combining that artifact set
        # with a later geometry checkpoint is both rejected by Stage 1/4 and
        # scientifically invalid.  Optional SCF/resource retries therefore
        # replay the authenticated center/Hessian inputs; geometry actions that
        # require a checkpoint fail closed instead of dropping provenance.
        if required:
            raise ActionExecutionError(
                "exact-initial-Hessian recovery cannot use a geometry checkpoint; "
                "a fresh authenticated seed/Hessian branch is required"
            )
        return [], ()
    checkpoint = _prepare_geometry_checkpoint(
        request,
        attempt,
        protocol,
        state_root,
        force_mode_override=force_mode_override,
        job_lock_fd=job_lock_fd,
    )
    if checkpoint is None:
        # OOM/preemption may kill the process before it can write a structured
        # failed result.  In that case, reuse only a checkpoint that was
        # already an authenticated input to this immutable attempt.
        by_role = {record.role: record for record in attempt.input_artifacts}
        seed_record = by_role.get("geometry_retry_seed")
        manifest_record = by_role.get("geometry_retry_checkpoint")
        if (
            seed_record is not None
            and manifest_record is not None
            and _artifacts_intact((seed_record, manifest_record))
        ):
            immutable = _safe_load(Path(manifest_record.path))
            if (
                immutable.get("stage") == "geometry_retry_checkpoint"
                and immutable.get("status") == "ready"
                and immutable.get("source_stage") == request.name
                and immutable.get("tag") == attempt.metadata.get("tag")
                and immutable.get("direction") == request.direction
                and Path(str(immutable.get("checkpoint_xyz_path", ""))).resolve()
                == Path(seed_record.path).resolve()
                and immutable.get("checkpoint_xyz_sha256") == seed_record.sha256
                and Path(str(immutable.get("attempt_checkpoint_json", ""))).resolve()
                == Path(manifest_record.path).resolve()
            ):
                checkpoint = immutable
    if checkpoint is None:
        if required:
            raise ActionExecutionError(
                "selected geometry correction has no authenticated safe checkpoint"
            )
        return [], ()
    xyz = Path(str(checkpoint["checkpoint_xyz_path"])).resolve()
    manifest = Path(str(checkpoint["attempt_checkpoint_json"])).resolve()
    return (
        [
            "--restart-xyz",
            str(xyz),
            "--restart-checkpoint-json",
            str(manifest),
            "--maxsteps",
            str(protocol.geometry_retry_steps),
            "--protocol-initial-maxsteps",
            str(protocol.maxsteps),
        ],
        (
            _artifact(xyz, "geometry_retry_seed"),
            _artifact(manifest, "geometry_retry_checkpoint"),
        ),
    )


def _quarantine_corrupt_artifacts(
    *,
    evidence: StageEvidence,
    request: StageRequest,
    attempt: Attempt,
    attempt_dir: Path,
) -> Path:
    """Move only identified, stage-owned corrupt files into immutable custody."""

    by_path: Dict[Path, List[ArtifactIssue]] = {}
    for issue in evidence.artifact_issues:
        path = Path(issue.path).expanduser().resolve()
        by_path.setdefault(path, []).append(issue)
    if evidence.parse_errors:
        by_path.setdefault(request.result_json.resolve(), [])
    if not by_path:
        raise ActionExecutionError(
            "artifact corruption was classified, but no exact artifact path was identified"
        )

    output_root = request.output_dir.expanduser().resolve()
    protected = {
        Path(record.path).expanduser().resolve() for record in request.input_artifacts
    }
    quarantine_root = attempt_dir / "quarantine"
    quarantine_root.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    for index, (source, issues) in enumerate(sorted(by_path.items(), key=lambda item: str(item[0]))):
        if source in protected:
            raise ActionExecutionError(
                f"refusing to quarantine a pristine/upstream input artifact: {source}"
            )
        try:
            source.relative_to(output_root)
        except ValueError as exc:
            raise ActionExecutionError(
                f"refusing to quarantine an artifact outside the stage output root: {source}"
            ) from exc
        if source.exists() and not source.is_file():
            raise ActionExecutionError(
                f"refusing to quarantine a non-file artifact: {source}"
            )
        observed_sha = file_sha256(source) if source.is_file() else None
        observed_size = source.stat().st_size if source.is_file() else None
        destination: Optional[Path] = None
        if source.is_file():
            destination = quarantine_root / (
                f"{index:03d}.{source.name}.{uuid.uuid4().hex}.quarantined"
            )
            os.replace(source, destination)
        records.append(
            {
                "original_path": str(source),
                "quarantined_path": str(destination.resolve()) if destination else None,
                "observed_sha256": observed_sha,
                "observed_size_bytes": observed_size,
                "issues": [issue.to_dict() for issue in issues],
                "was_present": destination is not None,
            }
        )
    manifest = quarantine_root / "quarantine_manifest.json"
    _atomic_json(
        manifest,
        {
            "schema_version": 1,
            "status": "quarantined",
            "attempt_id": attempt.attempt_id,
            "stage": request.name,
            "state_id": request.state_id,
            "artifacts": records,
        },
    )
    return manifest


def _action_plan(
    action: CorrectionAction,
    request: StageRequest,
    attempt: Attempt,
    protocol: Protocol,
    state_root: Path,
    evidence: StageEvidence,
    attempt_dir: Path,
    pristine_input_artifacts: Optional[Sequence[ArtifactRecord]] = None,
    job_lock_fd: Optional[int] = None,
) -> ActionPlan:
    """Translate one core action or reject it without an ineffective retry."""

    action_type = action.action_type
    pristine_inputs = tuple(pristine_input_artifacts or request.input_artifacts)
    bound_inputs = tuple(attempt.input_artifacts or pristine_inputs)
    input_rebinding_actions = {
        "rebuild_input_and_provenance_manifest",
        "restart_generation_from_pristine_input",
    }
    if (
        action_type not in input_rebinding_actions
        and not _artifacts_intact(bound_inputs)
    ):
        raise ActionExecutionError(
            "stage inputs changed or disappeared after the failed attempt"
        )
    inputs = bound_inputs
    args: List[str] = []
    env: Dict[str, str] = {}
    extra_inputs: Tuple[ArtifactRecord, ...] = ()

    def _stage4_scf_phase() -> str:
        raw_phase = action.parameters.get("apply_to_phase", "both")
        phase = str(raw_phase).strip().lower()
        if phase not in {"geometry", "final_sp", "both"}:
            raise ActionExecutionError(
                f"unsupported Stage-4 SCF recovery phase: {raw_phase!r}"
            )
        return phase

    def _stage4_scf_phase_args() -> List[str]:
        phase = _stage4_scf_phase()
        return ["--target-scf-recovery-phase", phase]

    if action_type in {"rebuild_input_and_provenance_manifest"}:
        refreshed = _refresh_input_artifacts(pristine_inputs)
        return ActionPlan(
            input_artifacts=refreshed,
            pristine_input_artifacts=refreshed,
        )
    elif action_type == "restart_generation_from_pristine_input":
        refreshed = _refresh_input_artifacts(pristine_inputs)
        return ActionPlan(
            input_artifacts=refreshed,
            pristine_input_artifacts=refreshed,
            restart_pristine_generation=True,
        )
    elif action_type == "quarantine_and_regenerate_artifacts":
        _quarantine_corrupt_artifacts(
            evidence=evidence,
            request=request,
            attempt=attempt,
            attempt_dir=attempt_dir,
        )
    elif action_type == "increase_scf_iterations":
        # redox_common consumes this profile and still requires a final
        # zero-shift/zero-damping target-Hamiltonian SCF.
        env["DIRECT_SOLVATION_SCF_RETRY_PROFILE"] = "extended"
        if request.number in {1, 4}:
            checkpoint_args, checkpoint_inputs = _geometry_checkpoint_plan(
                request,
                attempt,
                protocol,
                state_root,
                required=False,
                job_lock_fd=job_lock_fd,
            )
            args.extend(checkpoint_args)
            extra_inputs += checkpoint_inputs
    elif action_type == "restart_with_fresh_density_guess":
        if request.number != 4:
            raise ActionExecutionError(
                "fresh density recovery is implemented only for Stage 4"
            )
        guess = action.parameters.get("guess")
        if not isinstance(guess, str) or guess not in SUPPORTED_FRESH_GUESSES:
            raise ActionExecutionError(
                f"unsupported bounded Stage-4 density guess: {guess!r}"
            )
        args.extend(["--target-initial-guess", guess])
        args.extend(_stage4_scf_phase_args())
        env["DIRECT_SOLVATION_SCF_RETRY_PROFILE"] = "standard"
        checkpoint_args, checkpoint_inputs = _geometry_checkpoint_plan(
            request,
            attempt,
            protocol,
            state_root,
            required=False,
            job_lock_fd=job_lock_fd,
        )
        args.extend(checkpoint_args)
        extra_inputs += checkpoint_inputs
    elif action_type == "lower_level_density_guess_then_target_cleanup":
        if request.number != 4:
            raise ActionExecutionError(
                "lower-basis density recovery is implemented only for Stage 4"
            )
        seed_basis = action.parameters.get("seed_basis")
        final_seed_basis = action.parameters.get("final_seed_basis")
        recovery_phase = _stage4_scf_phase()
        has_geometry_seed = isinstance(seed_basis, str) and bool(seed_basis.strip())
        has_final_seed = (
            isinstance(final_seed_basis, str) and bool(final_seed_basis.strip())
        ) or has_geometry_seed
        if (
            recovery_phase in {"geometry", "both"} and not has_geometry_seed
        ) or (
            recovery_phase == "final_sp" and not has_final_seed
        ):
            raise ActionExecutionError(
                f"no lower-basis density seed is configured for {recovery_phase}"
            )
        if has_geometry_seed:
            args.extend(["--target-density-seed-basis", seed_basis])
        if isinstance(final_seed_basis, str) and final_seed_basis.strip():
            args.extend(
                ["--target-final-density-seed-basis", final_seed_basis]
            )
        args.extend(_stage4_scf_phase_args())
        env["DIRECT_SOLVATION_SCF_RETRY_PROFILE"] = "standard"
        checkpoint_args, checkpoint_inputs = _geometry_checkpoint_plan(
            request,
            attempt,
            protocol,
            state_root,
            required=False,
            job_lock_fd=job_lock_fd,
        )
        args.extend(checkpoint_args)
        extra_inputs += checkpoint_inputs
    elif action_type == "use_alternate_scf_solver":
        if request.number != 4 or action.parameters.get("solver") != "newton":
            raise ActionExecutionError(
                "only the bounded Stage-4 Newton/CIAH seed is implemented"
            )
        args.extend(["--target-scf-solver", "newton"])
        args.extend(_stage4_scf_phase_args())
        env["DIRECT_SOLVATION_SCF_RETRY_PROFILE"] = "standard"
        checkpoint_args, checkpoint_inputs = _geometry_checkpoint_plan(
            request,
            attempt,
            protocol,
            state_root,
            required=False,
            job_lock_fd=job_lock_fd,
        )
        args.extend(checkpoint_args)
        extra_inputs += checkpoint_inputs
    elif action_type == "reinitialize_pcm_backend":
        # Every attempt is a new process, so all geometry-dependent PCM state
        # and caches are rebuilt without changing the physical PCM contract.
        pass
    elif action_type == "switch_optimizer_to_cartesian_coordinates":
        if request.number not in {1, 4}:
            raise ActionExecutionError("Cartesian optimization is unavailable for this stage")
        args.extend(["--optimizer-coordinate-system", "cart"])
    elif action_type in {
        "continue_from_safe_geometry_checkpoint",
        "continue_with_reduced_trust",
        "reduce_optimizer_trust_radius",
        "rebuild_internal_coordinates",
        "rebuild_initial_hessian",
    }:
        checkpoint_args, checkpoint_inputs = _geometry_checkpoint_plan(
            request,
            attempt,
            protocol,
            state_root,
            required=True,
            job_lock_fd=job_lock_fd,
        )
        args.extend(checkpoint_args)
        extra_inputs += checkpoint_inputs
        if action_type in {"continue_with_reduced_trust", "reduce_optimizer_trust_radius"}:
            args.extend(
                [
                    "--optimizer-trust",
                    str(protocol.geometry_retry_trust),
                    "--optimizer-tmax",
                    str(protocol.geometry_retry_tmax),
                ]
            )
    elif action_type == "alternate_configured_electronic_guess":
        if request.number != 4:
            raise ActionExecutionError("electronic guess registry is supported only by Stage 4")
        guesses = request.electronic_state_policy.get("electronic_guesses", ())
        if isinstance(guesses, str) or not isinstance(guesses, Sequence) or not guesses:
            raise ActionExecutionError("no bounded electronic guess registry is configured")
        raw_guess_index = action.parameters.get("guess_index")
        if raw_guess_index is None:
            # Backward-compatible decoding for pre-indexed correction records.
            guess_index = attempt.attempt_index
        elif isinstance(raw_guess_index, bool) or not isinstance(raw_guess_index, int):
            raise ActionExecutionError("electronic guess_index must be an integer")
        else:
            guess_index = raw_guess_index
        if not 0 <= guess_index < len(guesses):
            raise ActionExecutionError(
                f"electronic guess_index {guess_index} exceeds the configured registry"
            )
        guess = str(guesses[guess_index])
        if guess not in {
            "minao",
            "atom",
            "huckel",
            "hcore",
            "1e",
            "sap",
            "vsap",
        }:
            raise ActionExecutionError(
                f"configured Stage 4 electronic guess is unsupported: {guess!r}"
            )
        args.extend(["--target-initial-guess", guess])
    elif action_type == "reschedule_exclusive_accelerator":
        if request.number in {1, 4}:
            checkpoint_args, checkpoint_inputs = _geometry_checkpoint_plan(
                request,
                attempt,
                protocol,
                state_root,
                required=False,
                job_lock_fd=job_lock_fd,
            )
            args.extend(checkpoint_args)
            extra_inputs += checkpoint_inputs
        env["DIRECT_SOLVATION_EXCLUSIVE_GPU"] = "1"
        return ActionPlan(
            command_args=tuple(args),
            environment=env,
            input_artifacts=inputs + extra_inputs,
            restart_mode="checkpoint" if extra_inputs else "pristine",
            exclusive=True,
        )
    elif action_type == "resume_after_preemption":
        if request.number in {1, 4}:
            checkpoint_args, checkpoint_inputs = _geometry_checkpoint_plan(
                request,
                attempt,
                protocol,
                state_root,
                required=False,
                job_lock_fd=job_lock_fd,
            )
            args.extend(checkpoint_args)
            extra_inputs += checkpoint_inputs
    elif action_type in {
        "reduce_backend_memory_footprint",
        "request_longer_walltime",
        "tighten_pcm_numerics",
        "restart_hessian_backend",
        "select_profile_compatible_hessian_backend",
        "stabilize_scf_and_deshift",
        "stability_analysis_and_restart",
        "state_following_from_last_valid_checkpoint",
        "configured_lower_level_preoptimization",
        "frequency_flatten_with_exact_hessian",
        "frequency_flatten_from_mode_displacements",
    }:
        raise ActionExecutionError(
            f"runner/backend has no faithful implementation for action {action_type!r}"
        )
    else:
        raise ActionExecutionError(f"unknown correction action {action_type!r}")

    return ActionPlan(
        command_args=tuple(args),
        environment=env,
        input_artifacts=inputs + extra_inputs,
        restart_mode="checkpoint" if extra_inputs else "pristine",
    )


def _reconcile_orphan_child_success(
    *,
    store: RetryStateStore,
    attempt: Attempt,
    request: StageRequest,
    reason: str = "orphan_child_current_result_reconciled",
) -> Mapping[str, Any]:
    """Bind a child-produced current result to its unfinished attempt.

    POSIX stage children inherit the job lock.  If the coordinator is killed,
    the replacement coordinator cannot enter until that child exits, so an
    exact current result can safely close the still-unfinished immutable
    attempt instead of being skipped forever.
    """

    result, parse_errors = _load_result(request.result_json)
    if parse_errors or result.get("status") != "success":
        raise RuntimeError(
            "cannot reconcile unfinished attempt without a parseable success result"
        )
    attempt_path = store._find_attempt_path(attempt.attempt_id)
    source_sha = file_sha256(request.result_json)
    snapshot = attempt_path / f"stage_result.reconciled.{uuid.uuid4().hex}.json"
    temporary = attempt_path / f".{snapshot.name}.{uuid.uuid4().hex}.tmp"
    shutil.copy2(request.result_json, temporary)
    try:
        if file_sha256(temporary) != source_sha:
            raise RuntimeError("orphan result changed while creating immutable snapshot")
        os.replace(temporary, snapshot)
    finally:
        if temporary.exists():
            temporary.unlink()
    if file_sha256(request.result_json) != source_sha or file_sha256(snapshot) != source_sha:
        raise RuntimeError("orphan result changed during immutable completion binding")
    result_record = _artifact(snapshot, "stage_result")
    store.complete_attempt(
        AttemptCompletion(
            attempt_id=attempt.attempt_id,
            status="success",
            result_artifacts=(result_record,),
            summary={
                "reason": reason,
                "canonical_result_sha256": source_sha,
            },
        )
    )
    return result


class StageExecutor:
    def __init__(
        self,
        *,
        job: WorkflowJob,
        job_root: Path,
        protocol: Protocol,
        force: int,
        run_id: str,
        retry_policy: RetryPolicy,
        dry_run: bool,
        admission: Optional[GpuAdmissionController] = None,
        frequency_correction_ledger: Optional[FrequencyCorrectionLedger] = None,
        frequency_root_sign_context: Optional[str] = None,
        job_lock_fd: Optional[int] = None,
    ) -> None:
        self.job = job
        self.job_root = job_root
        self.protocol = protocol
        self.force = force
        self.run_id = run_id
        self.engine = RetryEngine(policy=retry_policy)
        self.dry_run = dry_run
        self.admission = admission
        self.frequency_correction_ledger = frequency_correction_ledger
        self.frequency_root_sign_context = frequency_root_sign_context
        self.job_lock_fd = job_lock_fd

    def _recovery_policy_identity(self, request: StageRequest) -> Dict[str, Any]:
        """Return retry-adapter identity without changing scientific cache identity."""

        return {
            "adapter_revision": SCF_RECOVERY_POLICY_VERSION,
            "stage": request.name,
            "ordered_stage4_scf_actions": [
                *(
                    f"fresh_guess:{guess}"
                    for guess in self.protocol.scf_recovery_fresh_guesses
                ),
                *(
                    [
                        "lower_basis_density:"
                        f"geometry={self.protocol.scf_recovery_seed_basis}:"
                        f"final_sp={self.protocol.scf_recovery_final_seed_basis}"
                    ]
                    if self.protocol.scf_recovery_seed_basis
                    or self.protocol.scf_recovery_final_seed_basis
                    else []
                ),
                *(["newton_ciah_seed"] if self.protocol.scf_recovery_newton else []),
            ] if request.number == 4 else [],
            "geometry_retry": {
                "max": self.protocol.geometry_retry_max,
                "steps": self.protocol.geometry_retry_steps,
                "trend_window": self.protocol.geometry_trend_window,
                "trust": self.protocol.geometry_retry_trust,
                "tmax": self.protocol.geometry_retry_tmax,
            },
            "budgets": {
                "max_total_corrections": self.engine.policy.max_total_corrections,
                "max_same_failure": self.engine.policy.max_same_failure,
                "handler_budgets": self.engine.policy.handler_budgets.to_dict(),
                "action_budgets": self.engine.policy.action_budgets.to_dict(),
            },
        }

    def run(self, request: StageRequest, paths: Mapping[int, Path]) -> StageOutcome:
        current = _is_current(request, self.job, paths, self.protocol)
        state_validation = {"status": "not_requested"}
        if self.force == 0 and current:
            result = _safe_load(request.result_json)
            state_validation = _electronic_state_validation(
                result, request.electronic_state_policy
            ) if request.number == 4 else {"status": "not_requested"}
        effective_current = current and state_validation.get("status") != "failed"

        if self.dry_run:
            if self.force == 0 and effective_current:
                return StageOutcome(
                    "skipped_current", request, _safe_load(request.result_json)
                )
            # A dry run is read-only planning, not a synthetic successful retry
            # attempt.  In particular, never create a generation/completion
            # without a bound result artifact: collectors correctly treat such
            # durable state as corrupt.  Attempt/generation IDs do not exist in
            # read-only mode, so show explicit placeholders in geometry plans.
            command = list(request.command)
            if request.number in {1, 4}:
                command.extend(
                    [
                        "--geometry-attempt-id",
                        "<dry-run-attempt-id>",
                        "--retry-generation-id",
                        "<dry-run-generation-id>",
                    ]
                )
            if request.number == 5 and self.force == 1:
                command.append("--force-state-recompute")
            return StageOutcome(
                "dry_run",
                request,
                {
                    "dry_run": True,
                    "command": command,
                    "environment": {},
                    "input_artifacts": [
                        artifact.to_dict() for artifact in request.input_artifacts
                    ],
                    "restart_mode": "pristine",
                    "would_replace_current": bool(self.force == 1 and effective_current),
                },
            )

        state_root = (
            self.job_root
            / "retry_engine"
            / request.name
            / request.state_id.replace(":", "_")
        )
        store = RetryStateStore(state_root)
        if self.force == 0 and effective_current and not state_root.exists():
            # Preserve the zero-write fast path for legacy/direct successful
            # results that have no retry lineage at all.
            return StageOutcome(
                "skipped_current", request, _safe_load(request.result_json)
            )
        identity_metadata = {
            "tag": self.job.tag,
            "case_id": self.job.case_id,
            "conformer_id": self.job.conformer_id,
            "direction": request.direction,
            "protocol": self.protocol.retry_identity(
                request.number,
                direction=request.direction,
                electronic_state_policy=request.electronic_state_policy,
            ),
        }
        selection = store.select(
            force_mode=self.force,
            run_id=self.run_id,
            case_id=self.job.case_id,
            stage=request.name,
            state_id=request.state_id,
            pristine_inputs=request.input_artifacts,
            metadata=identity_metadata,
            current_result_valid=effective_current,
        )
        if selection.mode == "complete" and effective_current:
            return StageOutcome("skipped_current", request, _safe_load(request.result_json))
        recovered_unfinished_attempt: Optional[Attempt] = None
        if selection.mode == "resume_existing":
            existing = selection.existing_attempt
            assert existing is not None
            if self.force == 0 and effective_current:
                reconciled = _reconcile_orphan_child_success(
                    store=store,
                    attempt=existing,
                    request=request,
                )
                return StageOutcome(
                    "skipped_current",
                    request,
                    reconciled,
                    decision={
                        "status": "success",
                        "reason": "orphan_child_current_result_reconciled",
                    },
                )
            recovered_unfinished_attempt = existing
            store.complete_attempt(
                AttemptCompletion(
                    attempt_id=existing.attempt_id,
                    status="interrupted",
                    summary={"reason": "coordinator_recovered_unfinished_attempt"},
                )
            )
            selection = store.select(
                force_mode=self.force,
                run_id=self.run_id,
                case_id=self.job.case_id,
                stage=request.name,
                state_id=request.state_id,
                pristine_inputs=request.input_artifacts,
                metadata=identity_metadata,
                current_result_valid=False,
            )

        if self.force == 0 and effective_current:
            # A fully authenticated canonical success remains authoritative even
            # if an older retry lineage ended in failure (for example after a
            # crash-window restore).  Bind it to a new immutable completion so
            # collectors do not continue to prioritize the stale failure, and
            # do not launch another QC subprocess.
            reconciliation_attempt = store.create_attempt(
                selection,
                input_artifacts=request.input_artifacts,
                metadata={"reconciliation": "authenticated_current_success"},
                restart_mode="pristine",
            )
            reconciled = _reconcile_orphan_child_success(
                store=store,
                attempt=reconciliation_attempt,
                request=request,
                reason="authenticated_current_success_reconciled",
            )
            return StageOutcome(
                "skipped_current",
                request,
                reconciled,
                decision={
                    "status": "success",
                    "reason": "authenticated_current_success_reconciled",
                },
            )

        # A prior coordinator can die after it has marked an unfinished attempt
        # interrupted but before it creates the replacement attempt.  Preserve
        # that narrowly defined recovery privilege across another invocation;
        # ordinary QC failures/preemptions carry retry decisions instead and
        # must never receive an uncharged FORCE=0 continuation.
        if (
            recovered_unfinished_attempt is None
            and selection.mode == "create_checkpoint"
            and selection.parent_attempt is not None
            and selection.parent_completion is not None
            and selection.parent_completion.status == "interrupted"
            and selection.parent_completion.summary.get("reason")
            == "coordinator_recovered_unfinished_attempt"
        ):
            recovered_unfinished_attempt = selection.parent_attempt

        recovery_policy_identity = self._recovery_policy_identity(request)
        terminal_policy_migration = False
        # Recovery-policy upgrades may reopen only a completed QC failure.
        # Cancellation and interruption are lifecycle states, not evidence
        # that a newer numerical adapter should spend another calculation.
        if (
            self.force == 0
            and request.number == 4
            and recovered_unfinished_attempt is None
            and selection.mode == "create_checkpoint"
            and selection.parent_completion is not None
            and selection.parent_completion.status == "failed"
        ):
            prior_decision = selection.parent_completion.summary.get(
                "retry_decision", {}
            )
            prior_status = (
                str(prior_decision.get("status", ""))
                if isinstance(prior_decision, Mapping)
                else ""
            )
            prior_policy = selection.parent_completion.summary.get(
                "recovery_policy_identity"
            )
            prior_policy_value = (
                prior_policy.to_dict()
                if hasattr(prior_policy, "to_dict")
                else dict(prior_policy)
                if isinstance(prior_policy, Mapping)
                else prior_policy
            )
            if (
                (
                    prior_status in {"blocked", "exhausted", "not_applicable"}
                    or (not prior_status and prior_policy_value is None)
                )
                and prior_policy_value != recovery_policy_identity
            ):
                # A newly implemented adapter policy may reopen one bounded
                # pristine Stage-4 attempt, but must preserve the cumulative
                # correction budget lineage.  The policy is deliberately not
                # part of scientific/current-result identity, so successes are
                # never invalidated by a numerical recovery-code revision.
                selection = store.select(
                    force_mode=1,
                    run_id=(
                        f"{self.run_id}:terminal-policy-migration:"
                        f"{SCF_RECOVERY_POLICY_VERSION}"
                    ),
                    case_id=self.job.case_id,
                    stage=request.name,
                    state_id=request.state_id,
                    pristine_inputs=request.input_artifacts,
                    metadata=identity_metadata,
                    current_result_valid=False,
                    continue_budget_lineage=True,
                )
                terminal_policy_migration = True

        correction: Optional[CorrectionAction] = None
        command_overrides: List[str] = []
        env_overrides: Dict[str, str] = {}
        pristine_inputs = tuple(request.input_artifacts)
        attempt_inputs = pristine_inputs
        attempt_restart_mode = "pristine"
        exclusive_next_attempt = False
        if selection.mode == "create_checkpoint" and selection.parent_attempt is not None:
            parent_attempt = selection.parent_attempt
            history = store.correction_history(selection.generation)

            # If the unfinished attempt was itself a correction child, recover
            # the exact durable adapter plan that created it.  Restarting it
            # with generic pristine arguments would silently change the remedy
            # while retaining the old correction provenance.
            recovered_record: Optional[CorrectionRecord] = None
            if (
                recovered_unfinished_attempt is not None
                and recovered_unfinished_attempt.correction_action_id is not None
            ):
                for record in reversed(history.records):
                    if (
                        record.action.action_id
                        == recovered_unfinished_attempt.correction_action_id
                        and record.outcome in {"scheduled", "applied"}
                    ):
                        recovered_record = record
                        break
            elif recovered_unfinished_attempt is None:
                # A terminal attempt may advance only when its correction was
                # already durably charged.  Merely being in a failed lineage is
                # not authorization for another 50-step geometry run.
                for record in reversed(history.records):
                    if (
                        record.source_attempt_id == parent_attempt.attempt_id
                        and record.outcome in {"scheduled", "applied"}
                    ):
                        recovered_record = record
                        break

            if recovered_record is not None:
                if recovered_record.action.action_type.startswith("frequency_flatten_"):
                    decision_value = (
                        selection.parent_completion.summary.get("retry_decision", {})
                        if selection.parent_completion is not None
                        else {}
                    )
                    decision_payload = _plain_json_mapping(decision_value)
                    return StageOutcome(
                        "frequency_recovery_required",
                        request,
                        _safe_load(request.result_json),
                        decision=decision_payload,
                        action=recovered_record.action,
                    )
                try:
                    source_attempt_path = store._find_attempt_path(
                        recovered_record.source_attempt_id
                    )
                    source_attempt = Attempt.from_dict(
                        _safe_load(source_attempt_path / "attempt.json")
                    )
                    recovered_plan = _load_applied_action_plan(
                        state_root=state_root,
                        source_attempt=source_attempt,
                        correction=recovered_record,
                    )
                    if (
                        recovered_unfinished_attempt is not None
                        and tuple(recovered_unfinished_attempt.input_artifacts)
                        != tuple(recovered_plan.input_artifacts)
                    ):
                        raise ActionExecutionError(
                            "unfinished correction attempt inputs differ from its "
                            "immutable applied-action plan"
                        )
                except (ActionExecutionError, KeyError, OSError, RuntimeError, ValueError) as exc:
                    blocked = {
                        "status": "blocked",
                        "reason": (
                            "charged correction cannot be resumed faithfully: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                    }
                    return StageOutcome(
                        "blocked",
                        request,
                        _safe_load(request.result_json),
                        decision=blocked,
                    )
                correction = recovered_record.action
                command_overrides = list(recovered_plan.command_args)
                env_overrides = dict(recovered_plan.environment)
                attempt_inputs = tuple(recovered_plan.input_artifacts)
                if recovered_plan.pristine_input_artifacts is not None:
                    pristine_inputs = tuple(recovered_plan.pristine_input_artifacts)
                attempt_restart_mode = recovered_plan.restart_mode
                exclusive_next_attempt = recovered_plan.exclusive
                if recovered_plan.restart_pristine_generation:
                    selection = store.select(
                        force_mode=1,
                        run_id=(
                            f"{self.run_id}:recover-pristine:"
                            f"{recovered_record.source_attempt_id}"
                        ),
                        case_id=self.job.case_id,
                        stage=request.name,
                        state_id=request.state_id,
                        pristine_inputs=pristine_inputs,
                        metadata=identity_metadata,
                        current_result_valid=False,
                        continue_budget_lineage=True,
                    )
            elif recovered_unfinished_attempt is None:
                # Terminal failed/blocked/exhausted attempts without a durable
                # charged correction are no-ops under FORCE=0.  This closes the
                # repeated-invocation budget bypass where every invocation used
                # to gain a free checkpoint continuation.
                decision_value = (
                    selection.parent_completion.summary.get("retry_decision", {})
                    if selection.parent_completion is not None
                    else {}
                )
                decision_payload = _plain_json_mapping(decision_value)
                previous_status = str(decision_payload.get("status") or "blocked")
                if previous_status not in {"blocked", "exhausted", "not_applicable"}:
                    previous_status = "blocked"
                    decision_payload = {
                        **decision_payload,
                        "status": "blocked",
                        "action": None,
                        "reason": (
                            "terminal attempt has no durable budget-charged "
                            "correction plan; FORCE=0 will not rerun it"
                        ),
                    }
                return StageOutcome(
                    previous_status,
                    request,
                    _safe_load(request.result_json),
                    decision=decision_payload,
                )
            elif (
                request.number in {1, 4}
                and self.protocol.geometry_retry_max > 0
            ):
                # This is an actual coordinator-interruption recovery, not a
                # terminal QC retry.  Bind a strict physical checkpoint when
                # one exists; otherwise truthfully record a pristine restart.
                try:
                    initial_args, initial_checkpoint_inputs = _geometry_checkpoint_plan(
                        request,
                        recovered_unfinished_attempt,
                        self.protocol,
                        state_root,
                        required=False,
                        force_mode_override=selection.force_mode,
                        job_lock_fd=self.job_lock_fd,
                    )
                except (OSError, RuntimeError, ValueError):
                    initial_args, initial_checkpoint_inputs = [], ()
                if initial_args and initial_checkpoint_inputs:
                    command_overrides = list(initial_args)
                    attempt_inputs = pristine_inputs + tuple(initial_checkpoint_inputs)
                    attempt_restart_mode = "checkpoint"
        while True:
            attempt = store.create_attempt(
                selection,
                correction=correction,
                input_artifacts=attempt_inputs,
                metadata={
                    "tag": self.job.tag,
                    "retry_generation_id": selection.generation_id,
                    "terminal_policy_migration": terminal_policy_migration,
                    "recovery_policy_identity": recovery_policy_identity,
                },
                restart_mode=attempt_restart_mode,
            )
            attempt_dir = (
                Path(selection.generation_path)
                / "attempts"
                / f"attempt-{attempt.attempt_index:03d}"
            )
            command = list(request.command)
            if request.number in {1, 4}:
                command.extend(
                    [
                        "--geometry-attempt-id",
                        attempt.attempt_id,
                        "--retry-generation-id",
                        selection.generation_id,
                    ]
                )
            if (
                request.number == 5
                and attempt.force_mode == 1
                and attempt.attempt_index == 0
            ):
                # FORCE=1 invalidates reusable state artifacts once, at the
                # pristine generation boundary.  In-generation OOM/PCM/etc.
                # corrections may safely reuse a state artifact already
                # written and signature-validated by that first attempt.
                command.append("--force-state-recompute")
            command.extend(command_overrides)
            attempt_log = attempt_dir / "stage.log"
            _mark_running(request, attempt, attempt_dir)
            environment = os.environ.copy()
            environment.update(env_overrides)
            attempt_log.parent.mkdir(parents=True, exist_ok=True)
            admission_context = (
                self.admission.exclusive()
                if self.admission is not None and exclusive_next_attempt
                else self.admission.normal()
                if self.admission is not None
                else contextlib.nullcontext()
            )
            with admission_context:
                with attempt_log.open("w", encoding="utf-8") as handle:
                    handle.write("$ " + " ".join(command) + "\n")
                    handle.flush()
                    completed = subprocess.run(
                        command,
                        cwd=str(SCRIPT_DIR.parent),
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                        env=environment,
                        **_job_lock_subprocess_kwargs(self.job_lock_fd),
                    )
            result, result_parse_errors = _load_result(request.result_json)
            state_validation = (
                _electronic_state_validation(result, request.electronic_state_policy)
                if request.number == 4 and result.get("status") == "success"
                else {"status": "not_requested"}
            )
            radical_artifacts_valid = (
                _radical_artifacts_current(request, result, self.protocol)
                if request.number == 4 and result.get("status") == "success"
                else True
            )
            evidence_result = dict(result)
            structured_stage_error = result.get("error")
            has_structured_stage_failure = bool(
                result.get("status") == "failed"
                and isinstance(structured_stage_error, Mapping)
                and structured_stage_error
            )
            if completed.returncode != 0 and not has_structured_stage_failure:
                # A stage may atomically publish its nominal success JSON and
                # then fail during catalog/log finalization.  The process exit
                # is still non-terminal and must never be converted back to an
                # accepted success by RetryEngine's generic status fallback.
                # Conversely, stage programs normally publish a structured QC
                # failure and then re-raise; preserve that SCF/maxsteps/
                # imaginary-frequency evidence and carry the exit code only in
                # StageEvidence.runtime.
                evidence_result["status"] = "failed"
                evidence_result["error"] = {
                    "type": "RuntimeExitError",
                    "message": (
                        "stage subprocess exited nonzero after producing its result: "
                        f"returncode={completed.returncode}"
                    ),
                }
            if state_validation.get("status") == "failed":
                evidence_result["electronic_state_validation"] = state_validation
                evidence_result["error"] = {
                    "type": "ElectronicStateMismatch",
                    "message": "; ".join(state_validation["reasons"]),
                }
            elif not radical_artifacts_valid:
                # Do not let RetryEngine's generic `status == success` fallback
                # turn a QC result with missing requested analysis back into a
                # successful StageOutcome when no specialized handler matches.
                evidence_result["status"] = "failed"
                evidence_result["error"] = {
                    "type": "RadicalAnalysisContractError",
                    "message": (
                        "Requested open-shell radical analysis is missing, failed, "
                        "stale, or lacks its required Loewdin/SOMO/spin-density artifacts"
                    ),
                }
            if (
                completed.returncode == 0
                and result.get("status") == "success"
                and state_validation.get("status") != "failed"
                and radical_artifacts_valid
            ):
                success_snapshot = attempt_dir / "stage_result.json"
                shutil.copy2(request.result_json, success_snapshot)
                result_record = _artifact(success_snapshot, "stage_result")
                store.complete_attempt(
                    AttemptCompletion(
                        attempt_id=attempt.attempt_id,
                        status="success",
                        result_artifacts=(result_record,),
                        summary={
                            "returncode": 0,
                            "recovery_policy_identity": recovery_policy_identity,
                            "terminal_policy_migration": terminal_policy_migration,
                        },
                    )
                )
                return StageOutcome("success", request, result)

            trajectory = _trajectory_summary(
                request.trajectory_xyz, self.protocol.geometry_trend_window
            )
            safe_trajectory = bool(
                trajectory
                and trajectory.get("classification")
                not in {"unavailable", "no_safe_trajectory_frame"}
                and int(trajectory.get("window_used", 0) or 0) > 0
            )
            trusted_inputs = _artifacts_intact(attempt.input_artifacts)
            trusted_pristine_inputs = _artifacts_intact(pristine_inputs)
            trusted_sources_available = _artifact_sources_available(pristine_inputs)
            verified_frequency_diagnostic = False
            verified_frequency_seeds = False
            verified_frequency_state_label: Optional[str] = None
            if request.number == 5:
                try:
                    (
                        verified_frequency_state_label,
                        _,
                        _,
                        _,
                        _,
                    ) = _linked_frequency_diagnostic(evidence_result)
                    verified_frequency_diagnostic = True
                except (OSError, RuntimeError, TypeError, ValueError):
                    verified_frequency_diagnostic = False
                try:
                    _frequency_seeds(evidence_result)
                    verified_frequency_seeds = True
                except (OSError, RuntimeError, TypeError, ValueError):
                    verified_frequency_seeds = False
            if (
                verified_frequency_diagnostic
                and self.frequency_correction_ledger is not None
                and self.frequency_correction_ledger.state_label == "reference_q"
                and verified_frequency_state_label != "reference_q"
            ):
                _persist_cross_state_partial_observation(
                    failed_result=evidence_result,
                    failed_stage5_path=request.result_json,
                    selected=paths,
                    job=self.job,
                    direction=str(request.direction),
                    protocol=self.protocol,
                    ledger=self.frequency_correction_ledger,
                    root_sign=self.frequency_root_sign_context,
                )
            capabilities = {
                "scheduler_resource_control": True,
                "scheduler_walltime_control": False,
                "optimizer_cartesian_mode": request.number in {1, 4},
                "scf_converged_geometry_trajectory": (
                    safe_trajectory and self.protocol.geometry_retry_max > 0
                ),
                "verified_geometry_checkpoint": (
                    safe_trajectory and self.protocol.geometry_retry_max > 0
                ),
                "verified_checkpoint_or_pristine_input": (
                    trusted_inputs
                    or trusted_pristine_inputs
                    or trusted_sources_available
                ),
                "trusted_pristine_input": trusted_sources_available,
                "verified_parent_artifact": (
                    trusted_inputs or trusted_pristine_inputs
                ),
                "mode_displacement_seeds": verified_frequency_seeds,
                "configured_electronic_guess_registry": bool(
                    request.electronic_state_policy.get("electronic_guesses")
                ),
                "verified_frequency_diagnostic": verified_frequency_diagnostic,
                # The canonical target SCF already runs the complete bounded
                # damping/shift/de-shift/zero-cleanup ladder.  Repeating the
                # old 600/900-cycle profile is deliberately disabled.
                "backend_scf_iteration_control": request.number != 4,
                "backend_scf_stabilization_control": False,
                "backend_fresh_density_guess": bool(
                    request.number == 4
                    and self.protocol.scf_recovery_fresh_guesses
                ),
                "configured_lower_level_guess_method": bool(
                    request.number == 4
                    and (
                        self.protocol.scf_recovery_seed_basis
                        or self.protocol.scf_recovery_final_seed_basis
                    )
                ),
                "backend_alternate_scf_solver": bool(
                    request.number == 4 and self.protocol.scf_recovery_newton
                ),
                "hessian_transient_failure": False,
                "backend_memory_controls": False,
                "profile_allows_pcm_numerical_refinement": False,
                "optimizer_initial_hessian_capability": False,
            }
            evidence = StageEvidence.from_result(
                evidence_result,
                log_text=attempt_log.read_text(encoding="utf-8", errors="replace")[-65536:],
                artifacts=attempt.input_artifacts,
                verify_artifacts=True,
                base_dir=request.result_json.parent,
                runtime={
                    "returncode": completed.returncode,
                    "termination_reason": _runtime_reason(completed.returncode, attempt_log),
                },
                metadata={
                    "trusted_input_available": trusted_sources_available,
                    "electronic_state_criteria": dict(request.electronic_state_policy),
                    "safe_checkpoint_path": str(request.trajectory_xyz)
                    if request.trajectory_xyz
                    else None,
                    "scf_recovery_fresh_guesses": list(
                        self.protocol.scf_recovery_fresh_guesses
                    ) if request.number == 4 else [],
                    "scf_recovery_seed_basis": (
                        self.protocol.scf_recovery_seed_basis
                        if request.number == 4
                        else None
                    ),
                    "scf_recovery_final_seed_basis": (
                        self.protocol.scf_recovery_final_seed_basis
                        if request.number == 4
                        else None
                    ),
                    "scf_recovery_newton": bool(
                        request.number == 4 and self.protocol.scf_recovery_newton
                    ),
                    "scf_recovery_policy_version": SCF_RECOVERY_POLICY_VERSION,
                },
                capabilities=capabilities,
                trajectory_summary=trajectory,
                parse_errors=result_parse_errors,
                result_path=str(request.result_json),
                log_path=str(attempt_log),
            )
            history = store.correction_history(selection.generation)
            decision = self.engine.evaluate(evidence, attempt, history)
            decision_payload = {
                **decision.to_dict(),
                "source_attempt_id": attempt.attempt_id,
                "retry_generation_id": selection.generation_id,
                "correction_budget_snapshot": {
                    "total_used_before_action": len(history.records),
                    "handler_used_before_action": (
                        history.count_handler(decision.action.handler)
                        if decision.action is not None
                        else None
                    ),
                    "action_used_before_action": (
                        history.count_action(
                            decision.action.handler,
                            decision.action.action_type,
                        )
                        if decision.action is not None
                        else None
                    ),
                },
            }
            geometry_handlers = {
                "GeometryMaxStepsHandler",
                "GeometryStagnationHandler",
                "CoordinateSystemHandler",
            }
            geometry_corrections = sum(
                record.failure.handler in geometry_handlers for record in history.records
            )
            geometry_budget_exhausted = bool(
                decision.status == "retry"
                and decision.action is not None
                and decision.action.handler in geometry_handlers
                and geometry_corrections >= self.protocol.geometry_retry_max
            )
            if geometry_budget_exhausted:
                decision_payload = {
                    **decision_payload,
                    "status": "exhausted",
                    "action": None,
                    "reason": (
                        "stage geometry correction budget exhausted "
                        f"({geometry_corrections}/{self.protocol.geometry_retry_max})"
                    ),
                }
            frequency_budget_exhausted = False
            if (
                decision.status == "retry"
                and decision.action is not None
                and decision.action.action_type.startswith("frequency_flatten_")
                and self.frequency_correction_ledger is not None
                and not self.frequency_correction_ledger.try_consume(
                    state_label=verified_frequency_state_label
                )
            ):
                frequency_budget_exhausted = True
                decision_payload = {
                    **decision_payload,
                    "status": "exhausted",
                    "action": None,
                    "reason": (
                        "shared frequency-recovery correction budget exhausted "
                        f"({self.frequency_correction_ledger.used}/"
                        f"{self.frequency_correction_ledger.limit})"
                    ),
                }
            completion_status = (
                "interrupted"
                if "preemption" in _runtime_reason(completed.returncode, attempt_log)
                else "failed"
            )
            failed_result_artifacts: Tuple[ArtifactRecord, ...] = ()
            if request.result_json.is_file():
                failed_snapshot = attempt_dir / "failed_stage_result.json"
                shutil.copy2(request.result_json, failed_snapshot)
                failed_result_artifacts = (
                    _artifact(failed_snapshot, "failed_stage_result"),
                )
            store.complete_attempt(
                AttemptCompletion(
                    attempt_id=attempt.attempt_id,
                    status=completion_status,
                    result_artifacts=failed_result_artifacts,
                    summary={
                        "returncode": completed.returncode,
                        "retry_decision": decision_payload,
                        "recovery_policy_identity": recovery_policy_identity,
                        "terminal_policy_migration": terminal_policy_migration,
                    },
                )
            )
            if geometry_budget_exhausted:
                return StageOutcome(
                    "exhausted", request, result, decision=decision_payload
                )
            if frequency_budget_exhausted:
                return StageOutcome(
                    "exhausted", request, result, decision=decision_payload
                )
            if decision.status != "retry" or decision.action is None:
                return StageOutcome(
                    decision.status,
                    request,
                    result,
                    decision=decision_payload,
                )
            primary = decision.events[0]
            if decision.action.action_type.startswith("frequency_flatten_"):
                store.append_correction(
                    CorrectionRecord(
                        source_attempt_id=attempt.attempt_id,
                        failure=primary,
                        action=decision.action,
                        outcome="applied",
                    )
                )
                return StageOutcome(
                    "frequency_recovery_required",
                    request,
                    result,
                    decision=decision_payload,
                    action=decision.action,
                )
            try:
                plan = _action_plan(
                    decision.action,
                    request,
                    attempt,
                    self.protocol,
                    state_root,
                    evidence,
                    attempt_dir,
                    pristine_inputs,
                    job_lock_fd=self.job_lock_fd,
                )
                plan = _preserve_scf_recovery_for_resource_retry(
                    plan,
                    request=request,
                    action=decision.action,
                    previous_command_args=command_overrides,
                    previous_environment=env_overrides,
                    previous_exclusive=exclusive_next_attempt,
                )
            except (ActionExecutionError, OSError, RuntimeError, ValueError) as exc:
                store.append_correction(
                    CorrectionRecord(
                        source_attempt_id=attempt.attempt_id,
                        failure=primary,
                        action=decision.action,
                        outcome="failed",
                    )
                )
                blocked = {
                    **decision_payload,
                    "status": "blocked",
                    "action_execution_error": f"{type(exc).__name__}: {exc}",
                    "reason": (
                        "selected correction could not be executed faithfully: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                }
                return StageOutcome(
                    "blocked", request, result, decision=blocked
                )
            try:
                _write_applied_action_plan(
                    state_root=state_root,
                    attempt=attempt,
                    action=decision.action,
                    plan=plan,
                )
            except (ActionExecutionError, OSError, RuntimeError, ValueError) as exc:
                store.append_correction(
                    CorrectionRecord(
                        source_attempt_id=attempt.attempt_id,
                        failure=primary,
                        action=decision.action,
                        outcome="failed",
                    )
                )
                blocked = {
                    **decision_payload,
                    "status": "blocked",
                    "action_execution_error": f"{type(exc).__name__}: {exc}",
                    "reason": (
                        "selected correction could not be persisted faithfully: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                }
                return StageOutcome(
                    "blocked", request, result, decision=blocked
                )
            store.append_correction(
                CorrectionRecord(
                    source_attempt_id=attempt.attempt_id,
                    failure=primary,
                    action=decision.action,
                    outcome="applied",
                )
            )
            command_overrides = list(plan.command_args)
            env_overrides = dict(plan.environment)
            attempt_inputs = tuple(plan.input_artifacts)
            if plan.pristine_input_artifacts is not None:
                pristine_inputs = tuple(plan.pristine_input_artifacts)
            attempt_restart_mode = plan.restart_mode
            exclusive_next_attempt = plan.exclusive
            correction = decision.action
            next_force = (
                1 if plan.restart_pristine_generation else selection.force_mode
            )
            next_run_id = (
                f"{self.run_id}:pristine:{attempt.attempt_id}"
                if plan.restart_pristine_generation
                else selection.run_id
            )
            selection = store.select(
                force_mode=next_force,
                run_id=next_run_id,
                case_id=self.job.case_id,
                stage=request.name,
                state_id=request.state_id,
                pristine_inputs=pristine_inputs,
                metadata=identity_metadata,
                current_result_valid=False,
                continue_budget_lineage=plan.restart_pristine_generation,
            )


def _frequency_seeds(result: Mapping[str, Any]) -> Tuple[str, List[Mapping[str, Any]], Path]:
    """Authenticate legacy v2 plus/minus displacement artifacts."""

    error = result.get("error")
    diagnostic = error.get("imaginary_frequency") if isinstance(error, Mapping) else None
    if not isinstance(diagnostic, Mapping):
        raise RuntimeError("FrequencyFlatteningHandler selected without structured diagnostics")
    state_label = str(diagnostic.get("state_label") or "")
    raw_diagnostic_path = diagnostic.get("diagnostic_json_path")
    if not state_label or not isinstance(raw_diagnostic_path, str) or not raw_diagnostic_path.strip():
        raise RuntimeError("Frequency diagnostic lacks a state label or JSON path")
    diagnostic_path = Path(raw_diagnostic_path).expanduser().resolve()
    loaded, parse_errors = _load_result(diagnostic_path)
    if parse_errors:
        raise RuntimeError(parse_errors[0])
    if (
        loaded.get("stage") != "stage5_imaginary_frequency_diagnostic"
        or loaded.get("status") != "failed_nonpositive_frequency_hard_gate"
        or loaded.get("state_label") != state_label
    ):
        raise RuntimeError("Frequency diagnostic stage/status/state contract mismatch")
    recorded_self = loaded.get("diagnostic_json_path")
    if not isinstance(recorded_self, str) or Path(recorded_self).expanduser().resolve() != diagnostic_path:
        raise RuntimeError("Frequency diagnostic does not identify its own JSON path")
    records = loaded.get("displaced_seed_xyz")
    if not isinstance(records, list) or not records:
        raise RuntimeError("Frequency diagnostic has no displaced seed records")
    verified: List[Mapping[str, Any]] = []
    seen_modes: set[int] = set()
    for raw_record in records:
        if not isinstance(raw_record, Mapping):
            raise RuntimeError("Frequency diagnostic seed record is not an object")
        raw_index = raw_record.get("mode_index_zero_based")
        if isinstance(raw_index, bool) or not isinstance(raw_index, int) or raw_index < 0:
            raise RuntimeError("Frequency diagnostic has an invalid mode index")
        frequency = float(raw_record.get("frequency_cm1"))
        if not math.isfinite(frequency) or frequency > 0.0:
            raise RuntimeError("Frequency recovery seed is not a finite non-positive mode")
        if raw_index in seen_modes:
            raise RuntimeError("Frequency diagnostic contains duplicate mode indices")
        seen_modes.add(raw_index)
        record = dict(raw_record)
        for sign in ("plus", "minus"):
            path_value = record.get(f"{sign}_xyz_path")
            digest = record.get(f"{sign}_xyz_sha256")
            if not isinstance(path_value, str) or not isinstance(digest, str):
                raise RuntimeError("Frequency recovery requires both signed seed paths and hashes")
            seed_path = Path(path_value).expanduser().resolve()
            try:
                seed_path.relative_to(diagnostic_path.parent)
            except ValueError as exc:
                raise RuntimeError("Frequency seed is outside its diagnostic directory") from exc
            if not seed_path.is_file() or file_sha256(seed_path) != digest:
                raise RuntimeError(f"Frequency {sign} seed is missing or has a hash mismatch")
            record[f"{sign}_xyz_path"] = str(seed_path)
        verified.append(record)
    ordered = sorted(verified, key=lambda record: float(record["frequency_cm1"]))
    if not ordered:
        raise RuntimeError("Frequency diagnostic has no verified seed records")
    return state_label, ordered, diagnostic_path


def _linked_frequency_diagnostic(
    result: Mapping[str, Any],
) -> Tuple[str, Path, Mapping[str, Any], Path, Path]:
    """Authenticate the Stage-5 center/NPZ contract without displacement seeds."""

    error = result.get("error")
    reference = (
        error.get("imaginary_frequency") if isinstance(error, Mapping) else None
    )
    if not isinstance(reference, Mapping):
        reference = result.get("imaginary_frequency")
    if not isinstance(reference, Mapping):
        raise RuntimeError(
            "linked frequency recovery requires structured Stage-5 diagnostics"
        )
    state_label = reference.get("state_label")
    raw_diagnostic_path = reference.get("diagnostic_json_path")
    if not isinstance(state_label, str) or not state_label or not isinstance(
        raw_diagnostic_path, str
    ) or not raw_diagnostic_path.strip():
        raise RuntimeError("linked frequency diagnostic lacks state/path identity")
    diagnostic_path = Path(raw_diagnostic_path).expanduser().resolve()
    diagnostic, parse_errors = _load_result(diagnostic_path)
    if parse_errors:
        raise RuntimeError(parse_errors[0])
    recorded_self = diagnostic.get("diagnostic_json_path")
    state = diagnostic.get("state")
    if (
        diagnostic.get("stage") != "stage5_imaginary_frequency_diagnostic"
        or diagnostic.get("status")
        != "failed_nonpositive_frequency_hard_gate"
        or diagnostic.get("state_label") != state_label
        or not isinstance(recorded_self, str)
        or Path(recorded_self).expanduser().resolve() != diagnostic_path
        or not isinstance(state, Mapping)
        or isinstance(state.get("charge"), bool)
        or not isinstance(state.get("charge"), int)
        or isinstance(state.get("spin"), bool)
        or not isinstance(state.get("spin"), int)
    ):
        raise RuntimeError("linked frequency diagnostic base contract mismatch")

    center = diagnostic.get("center_geometry_xyz")
    array_artifact = diagnostic.get("diagnostic_array_artifact")
    if not isinstance(center, Mapping) or not isinstance(array_artifact, Mapping):
        raise RuntimeError("linked frequency diagnostic lacks center/NPZ artifacts")
    raw_center_path = center.get("path")
    center_sha256 = center.get("sha256")
    raw_npz_path = array_artifact.get("path")
    npz_sha256 = array_artifact.get("sha256")
    if not all(
        isinstance(value, str) and bool(value)
        for value in (
            raw_center_path,
            center_sha256,
            raw_npz_path,
            npz_sha256,
        )
    ):
        raise RuntimeError("linked frequency diagnostic artifact binding is invalid")
    center_path = Path(str(raw_center_path)).expanduser().resolve()
    npz_path = Path(str(raw_npz_path)).expanduser().resolve()
    try:
        center_path.relative_to(diagnostic_path.parent)
        npz_path.relative_to(diagnostic_path.parent)
    except ValueError as exc:
        raise RuntimeError(
            "linked frequency artifacts are outside their diagnostic directory"
        ) from exc
    if (
        not center_path.is_file()
        or file_sha256(center_path) != center_sha256
        or not npz_path.is_file()
        or file_sha256(npz_path) != npz_sha256
    ):
        raise RuntimeError("linked frequency diagnostic artifact hash mismatch")
    center_geometry_sha256, _ = _xyz_geometry_identity(center_path)
    if (
        center.get("geometry_sha256") != center_geometry_sha256
        or diagnostic.get("geometry_sha256") != center_geometry_sha256
    ):
        raise RuntimeError("linked frequency center geometry identity mismatch")
    referenced_npz = reference.get("diagnostic_npz_path")
    if (
        referenced_npz is not None
        and (
            not isinstance(referenced_npz, str)
            or Path(referenced_npz).expanduser().resolve() != npz_path
        )
    ):
        raise RuntimeError("linked frequency diagnostic NPZ reference mismatch")
    return state_label, diagnostic_path, diagnostic, center_path, npz_path


def _json_identity_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _trusted_hashed_path(
    raw_path: Any,
    expected_sha256: Any,
    *,
    trusted_root: Path,
) -> Optional[Path]:
    if not isinstance(raw_path, str) or not isinstance(expected_sha256, str):
        return None
    path = Path(raw_path).expanduser().resolve()
    try:
        path.relative_to(trusted_root.expanduser().resolve())
    except ValueError:
        return None
    if not path.is_file() or file_sha256(path) != expected_sha256:
        return None
    return path


def _authenticated_reference_partial_success(
    *,
    failed_result: Mapping[str, Any],
    failed_stage5_path: Path,
    selected: Mapping[int, Path],
    job: WorkflowJob,
    source_direction: str,
    protocol: Protocol,
    trusted_job_root: Path,
) -> Optional[Dict[str, Any]]:
    """Authenticate Stage-5 target failure plus completed reference Hessian.

    The Stage-5 partial-success artifact is only evidence for ``reference_q``;
    it is never accepted as reaction thermochemistry or as target-state
    success.  Every mutable-looking path is rebound to a checksum under the
    trusted job root before it can enter a pending active pointer.
    """

    if source_direction not in {"reduction", "oxidation"}:
        return None
    trusted_root = trusted_job_root.expanduser().resolve()
    failed_path = failed_stage5_path.expanduser().resolve()
    try:
        failed_path.relative_to(trusted_root)
    except ValueError:
        return None
    if not failed_path.is_file() or _safe_load(failed_path) != failed_result:
        return None
    if (
        failed_result.get("stage") != STAGE_NAME[5]
        or failed_result.get("status") == "success"
        or failed_result.get("tag") != job.tag
        or failed_result.get("direction") != source_direction
    ):
        return None
    expected_target = (
        "reduction_q_minus_1"
        if source_direction == "reduction"
        else "oxidation_q_plus_1"
    )
    linked_center = False
    try:
        failure_state, diagnostic_path, _, _, _ = _linked_frequency_diagnostic(
            failed_result
        )
        linked_center = True
    except (OSError, RuntimeError, TypeError, ValueError):
        # Already-published v2 pointers remain readable, but new LIBE partial
        # publications authenticate the Stage-5 center/NPZ contract above.
        try:
            failure_state, _, diagnostic_path = _frequency_seeds(failed_result)
        except (OSError, RuntimeError, TypeError, ValueError):
            return None
    if failure_state != expected_target:
        return None
    try:
        diagnostic_path.relative_to(trusted_root)
    except ValueError:
        return None

    stage1_path = Path(selected[1]).expanduser().resolve()
    stage2_path = Path(selected[2]).expanduser().resolve()
    stage4_path = Path(selected[4]).expanduser().resolve()
    if not all(path.is_file() for path in (stage1_path, stage2_path, stage4_path)):
        return None
    if (
        failed_result.get("input_frontier_json") != str(stage2_path)
        or failed_result.get("input_frontier_json_sha256") != file_sha256(stage2_path)
        or failed_result.get("input_adiabatic_json") != str(stage4_path)
        or failed_result.get("input_adiabatic_json_sha256") != file_sha256(stage4_path)
    ):
        return None
    authenticated_endpoint = _frequency_endpoint_from_failure(
        job=job,
        trusted_job_root=trusted_root,
        direction=source_direction,
        branch_paths={
            1: stage1_path,
            2: stage2_path,
            4: stage4_path,
            5: failed_path,
        },
        failed_result=failed_result,
        linked_center=linked_center,
    )
    if (
        authenticated_endpoint is None
        or authenticated_endpoint.affected_stage != 4
        or authenticated_endpoint.state_label != expected_target
        or authenticated_endpoint.diagnostic_path != diagnostic_path
    ):
        return None

    partial = failed_result.get("reference_state_partial_success")
    if not isinstance(partial, Mapping):
        return None
    if (
        partial.get("status") != "success_reference_state_only"
        or partial.get("whole_stage5_success") is not False
        or partial.get("state_label") != "reference_q"
        or not isinstance(partial.get("partial_success_artifact_id"), str)
    ):
        return None
    artifact_path = _trusted_hashed_path(
        partial.get("artifact_json_path"),
        partial.get("artifact_json_sha256"),
        trusted_root=trusted_root,
    )
    frequency_npz = _trusted_hashed_path(
        partial.get("frequency_artifact_npz"),
        partial.get("frequency_artifact_npz_sha256"),
        trusted_root=trusted_root,
    )
    if artifact_path is None or frequency_npz is None:
        return None
    artifact = _safe_load(artifact_path)
    thermal_protocol = artifact.get("thermal_protocol")
    reference_profile = _safe_load(protocol.reference_profile_json)
    reference_profile_sha256 = file_sha256(protocol.reference_profile_json)
    try:
        current_reference_profile_signature = reference_profile_signature(
            reference_profile
        )
    except Exception:
        return None
    applicability = reference_profile.get("applicability")
    profile_qrrho = reference_profile.get("thermal_qrrho")
    if (
        artifact.get("schema_version") != 2
        or artifact.get("stage") != "stage5_reference_state_partial_success"
        or artifact.get("status") != "success_reference_state_only"
        or artifact.get("whole_stage5_success") is not False
        or artifact.get("tag") != job.tag
        or artifact.get("direction") != source_direction
        or artifact.get("state_label") != "reference_q"
        or artifact.get("partial_success_artifact_id")
        != partial.get("partial_success_artifact_id")
        or artifact.get("artifact_json_path") != str(artifact_path)
        or artifact.get("frequency_artifact_npz") != str(frequency_npz)
        or artifact.get("frequency_artifact_npz_sha256")
        != partial.get("frequency_artifact_npz_sha256")
        or artifact.get("input_stage1_json") != str(stage1_path)
        or artifact.get("input_stage1_json_sha256") != file_sha256(stage1_path)
        or artifact.get("input_frontier_json") != str(stage2_path)
        or artifact.get("input_frontier_json_sha256") != file_sha256(stage2_path)
        or artifact.get("thermal_phase")
        != str(protocol.expected_run().thermal_phase).lower()
        or artifact.get("device") != protocol.device
        or failed_result.get("thermal_model") != protocol.thermal_model
        or failed_result.get("input_reference_profile_json")
        != str(protocol.reference_profile_json.expanduser().resolve())
        or failed_result.get("input_reference_profile_json_sha256")
        != reference_profile_sha256
        or failed_result.get("reference_profile_signature")
        != current_reference_profile_signature
        or artifact.get("input_reference_profile_json")
        != str(protocol.reference_profile_json.expanduser().resolve())
        or artifact.get("input_reference_profile_json_sha256")
        != reference_profile_sha256
        or artifact.get("reference_profile_signature")
        != current_reference_profile_signature
        or not isinstance(thermal_protocol, Mapping)
        or thermal_protocol.get("thermal_model") != protocol.thermal_model
        or thermal_protocol.get("max_center_gradient_au")
        != protocol.max_center_gradient_au
        or thermal_protocol.get("max_hessian_antisymmetry")
        != protocol.max_hessian_antisymmetry
        or not isinstance(applicability, Mapping)
        or thermal_protocol.get("temperature_K") != applicability.get("temperature_K")
        or thermal_protocol.get("pressure_Pa") != applicability.get("pressure_Pa")
        or not isinstance(profile_qrrho, Mapping)
        or thermal_protocol.get("qrrho_settings") != dict(profile_qrrho)
        or thermal_protocol.get("frequency_scale_factor")
        != profile_qrrho.get("frequency_scale_factor")
    ):
        return None
    frequencies = artifact.get("projected_vibrational_frequencies_cm1")
    gate = artifact.get("projected_vibrational_frequency_gate")
    if (
        not isinstance(frequencies, list)
        or not frequencies
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value) > 0.0
            for value in frequencies
        )
        or not isinstance(gate, Mapping)
        or gate.get("finite") is not True
        or gate.get("strictly_positive") is not True
        or gate.get("count") != len(frequencies)
    ):
        return None

    stage1 = _safe_load(stage1_path)
    if (
        artifact.get("stage1_geometry_sha256") != stage1.get("geometry_sha256")
        or artifact.get("stage1_method_signature") != stage1.get("method_signature")
    ):
        return None
    source_state_json = _trusted_hashed_path(
        artifact.get("source_state_thermochemistry_json"),
        artifact.get("source_state_thermochemistry_json_sha256"),
        trusted_root=trusted_root,
    )
    if source_state_json is None:
        return None
    source = _safe_load(source_state_json)
    if (
        source.get("stage") != "stage5_direct_solution_state_thermochemistry"
        or source.get("status") != "success"
        or source.get("tag") != job.tag
        or source.get("state_label") != "reference_q"
        or source.get("artifact_id") != artifact.get("reference_state_artifact_id")
        or source.get("geometry_sha256") != artifact.get("stage1_geometry_sha256")
        or source.get("method_signature") != artifact.get("reference_method_signature")
        or source.get("thermal_signature") != artifact.get("reference_thermal_signature")
        or source.get("frequency_artifact_npz") != str(frequency_npz)
        or source.get("frequency_artifact_npz_sha256")
        != partial.get("frequency_artifact_npz_sha256")
    ):
        return None
    return {
        "failed_stage5_path": str(failed_path),
        "failed_stage5_sha256": file_sha256(failed_path),
        "target_diagnostic_path": str(diagnostic_path),
        "target_diagnostic_sha256": file_sha256(diagnostic_path),
        "source_stage4_path": str(stage4_path),
        "source_stage4_sha256": file_sha256(stage4_path),
        "reference_partial_success_artifact_path": str(artifact_path),
        "reference_partial_success_artifact_sha256": file_sha256(artifact_path),
        "reference_partial_success_artifact_id": partial[
            "partial_success_artifact_id"
        ],
        "reference_state_thermochemistry_path": str(source_state_json),
        "reference_state_thermochemistry_sha256": file_sha256(source_state_json),
        "reference_frequency_npz_path": str(frequency_npz),
        "reference_frequency_npz_sha256": file_sha256(frequency_npz),
    }


def _persist_cross_state_partial_observation(
    *,
    failed_result: Mapping[str, Any],
    failed_stage5_path: Path,
    selected: Mapping[int, Path],
    job: WorkflowJob,
    direction: str,
    protocol: Protocol,
    ledger: FrequencyCorrectionLedger,
    root_sign: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Durably record Stage-5 progress before control returns to the tree."""

    if ledger.state_path is None or ledger.session_id is None:
        return None
    trusted_root = ledger.state_path.parents[2]
    binding = _authenticated_reference_partial_success(
        failed_result=failed_result,
        failed_stage5_path=failed_stage5_path,
        selected=selected,
        job=job,
        source_direction=direction,
        protocol=protocol,
        trusted_job_root=trusted_root,
    )
    if binding is None:
        return None
    score, model = _reference_partial_candidate_score(
        binding,
        stage2_path=Path(selected[2]),
        thermal_model=protocol.thermal_model,
    )
    sign = root_sign
    if sign not in {"plus", "minus"}:
        stage1 = _safe_load(Path(selected[1]))
        start = stage1.get("geometry_optimization_start")
        sign = start.get("selected_sign") if isinstance(start, Mapping) else None
    if sign not in {"plus", "minus"}:
        return None
    record = {
        "root_sign": sign,
        "score_hartree": score,
        "thermal_model": model,
        "stage_result_paths": {
            str(number): str(Path(selected[number]).expanduser().resolve())
            for number in (1, 2, 4, 5)
        },
        "stage_result_sha256": {
            str(number): file_sha256(Path(selected[number]))
            for number in (1, 2, 4, 5)
        },
        "partial_binding": binding,
    }
    observation_id = _json_identity_sha256(record)
    session = _safe_load(ledger.state_path)
    if (
        session.get("schema_version") != 1
        or session.get("status") != "running"
        or session.get("frequency_recovery_session_id") != ledger.session_id
        or session.get("state_label") != "reference_q"
    ):
        return None
    raw = session.get("observed_cross_state_reference_partials")
    observations = dict(raw) if isinstance(raw, Mapping) else {}
    observations[observation_id] = record
    _atomic_json(
        ledger.state_path,
        {
            **dict(session),
            "observed_cross_state_reference_partials": observations,
            "updated_at": time.time(),
        },
    )
    return record


def _validated_cross_state_partial_observations(
    session: Mapping[str, Any],
    *,
    job_root: Path,
    job: WorkflowJob,
    protocol: Protocol,
) -> List[Tuple[Any, ...]]:
    raw = session.get("observed_cross_state_reference_partials")
    if not isinstance(raw, Mapping):
        return []
    direction = session.get("direction")
    if direction not in SUPPORTED_REDOX_DIRECTIONS:
        return []
    validated: List[Tuple[Any, ...]] = []
    for observation_id, record in raw.items():
        if not isinstance(record, Mapping) or _json_identity_sha256(record) != observation_id:
            raise RuntimeError("durable cross-state partial observation identity mismatch")
        root_sign = record.get("root_sign")
        raw_paths = record.get("stage_result_paths")
        raw_hashes = record.get("stage_result_sha256")
        if (
            root_sign not in {"plus", "minus"}
            or not isinstance(raw_paths, Mapping)
            or not isinstance(raw_hashes, Mapping)
        ):
            raise RuntimeError("durable cross-state partial observation is malformed")
        selected: Dict[int, Path] = {}
        for number in (1, 2, 4, 5):
            path = _trusted_hashed_path(
                raw_paths.get(str(number)),
                raw_hashes.get(str(number)),
                trusted_root=job_root,
            )
            if path is None:
                raise RuntimeError("durable cross-state partial artifact changed")
            selected[number] = path
        binding = _authenticated_reference_partial_success(
            failed_result=_safe_load(selected[5]),
            failed_stage5_path=selected[5],
            selected=selected,
            job=job,
            source_direction=str(direction),
            protocol=protocol,
            trusted_job_root=job_root,
        )
        if binding is None or binding != record.get("partial_binding"):
            raise RuntimeError("durable cross-state partial proof no longer authenticates")
        score, model = _reference_partial_candidate_score(
            binding,
            stage2_path=selected[2],
            thermal_model=protocol.thermal_model,
        )
        if score != record.get("score_hartree") or model != record.get("thermal_model"):
            raise RuntimeError("durable cross-state partial score changed")
        validated.append(
            (score, model, str(root_sign), selected, dict(binding), {})
        )
    return validated


def _outstanding_expected_root_signs(
    session: Mapping[str, Any],
    *,
    observed_root_signs: set[str],
    inflight_plans: Sequence[Mapping[str, Any]],
    legacy_policy: bool,
) -> set[str]:
    raw_expected = session.get("expected_root_signs")
    if raw_expected is None:
        # Current reference sessions created before this field was added still
        # owe both orientations.  Legacy displacement-only sessions keep their
        # historical terminal/exact-migration semantics.
        expected = (
            {"plus", "minus"}
            if not legacy_policy and session.get("state_label") == "reference_q"
            else {str(item.get("root_sign")) for item in inflight_plans}
        )
    elif (
        isinstance(raw_expected, list)
        and len(raw_expected) == 2
        and set(raw_expected) == {"plus", "minus"}
    ):
        expected = {"plus", "minus"}
    else:
        raise RuntimeError("durable expected root-sign contract is corrupt")
    raw_outcomes = session.get("sign_outcomes")
    terminal = (
        {
            str(sign)
            for sign, outcome in raw_outcomes.items()
            if sign in {"plus", "minus"}
            and isinstance(outcome, Mapping)
            and outcome.get("status")
            in {
                "success",
                "failed",
                "dry_run",
                "success_reference_state_only",
            }
        }
        if isinstance(raw_outcomes, Mapping)
        else set()
    )
    return expected - (observed_root_signs | terminal)


def _persist_frequency_branch_plan(
    *,
    session_path: Path,
    session_id: str,
    round_index: int,
    root_sign: str,
    local_sign: str,
    branch_root: Path,
    diagnostic_path: Path,
    seed_path: Path,
    parent_snapshot: Path,
) -> None:
    record = {
        "frequency_recovery_session_id": session_id,
        "round_index": round_index,
        "root_sign": root_sign,
        "local_sign": local_sign,
        "branch_root": str(branch_root.expanduser().resolve()),
        "diagnostic_path": str(diagnostic_path.expanduser().resolve()),
        "diagnostic_sha256": file_sha256(diagnostic_path),
        "seed_path": str(seed_path.expanduser().resolve()),
        "seed_sha256": file_sha256(seed_path),
        "parent_snapshot_path": str(parent_snapshot.expanduser().resolve()),
        "parent_snapshot_sha256": file_sha256(parent_snapshot),
    }
    plan_id = _json_identity_sha256(record)
    session = _safe_load(session_path)
    if (
        session.get("status") != "running"
        or session.get("frequency_recovery_session_id") != session_id
    ):
        raise RuntimeError("frequency branch plan has no live durable session")
    raw = session.get("inflight_frequency_branch_plans")
    plans = dict(raw) if isinstance(raw, Mapping) else {}
    existing = plans.get(plan_id)
    if existing is not None and existing != record:
        raise RuntimeError("frequency branch plan identity collision")
    plans[plan_id] = record
    _atomic_json(
        session_path,
        {
            **dict(session),
            "inflight_frequency_branch_plans": plans,
            "updated_at": time.time(),
        },
    )


def _validated_inflight_frequency_branch_plans(
    session: Mapping[str, Any],
    *,
    job_root: Path,
) -> List[Mapping[str, Any]]:
    raw = session.get("inflight_frequency_branch_plans")
    if not isinstance(raw, Mapping):
        return []
    validated: List[Mapping[str, Any]] = []
    trusted_root = job_root.expanduser().resolve()
    for plan_id, record in raw.items():
        if not isinstance(record, Mapping) or _json_identity_sha256(record) != plan_id:
            raise RuntimeError("durable frequency branch plan identity mismatch")
        if record.get("frequency_recovery_session_id") != session.get(
            "frequency_recovery_session_id"
        ):
            raise RuntimeError("durable frequency branch plan session mismatch")
        branch_root = Path(str(record.get("branch_root") or "")).expanduser().resolve()
        try:
            branch_root.relative_to(trusted_root)
        except ValueError as exc:
            raise RuntimeError("durable frequency branch escaped the job root") from exc
        for prefix in ("diagnostic", "seed", "parent_snapshot"):
            if _trusted_hashed_path(
                record.get(f"{prefix}_path"),
                record.get(f"{prefix}_sha256"),
                trusted_root=trusted_root,
            ) is None:
                raise RuntimeError("durable frequency branch input changed")
        validated.append(record)
    return validated


def _pending_common_reference_proof(
    *,
    job: WorkflowJob,
    source_direction: str,
    selected: Mapping[int, Path],
    partial_binding: Mapping[str, Any],
    reference_safety: Mapping[str, Any],
    protocol: Protocol,
) -> Dict[str, Any]:
    exact_recoveries = reference_safety.get("exact_hessian_recoveries")
    stage1_exact = (
        dict(exact_recoveries["1"])
        if isinstance(exact_recoveries, Mapping)
        and isinstance(exact_recoveries.get("1"), Mapping)
        else None
    )
    identity = {
        "policy_version": PENDING_COMMON_REFERENCE_POLICY_VERSION,
        "tag": job.tag,
        "source_direction": source_direction,
        "state_label": "reference_q",
        "protocol_identity": protocol.identity(),
        "stage_result_paths": {
            str(number): str(Path(selected[number]).expanduser().resolve())
            for number in (1, 2)
        },
        "stage_result_sha256": {
            str(number): file_sha256(Path(selected[number])) for number in (1, 2)
        },
        "stage1_exact_hessian_recovery": stage1_exact,
        "target_failure_and_reference_success": dict(partial_binding),
    }
    return {**identity, "proof_sha256": _json_identity_sha256(identity)}


def _full_reference_source_selected_paths(
    payload: Mapping[str, Any],
    *,
    job_root: Path,
    job: WorkflowJob,
    direction: str,
    protocol: Protocol,
) -> Optional[Dict[int, Path]]:
    """Authenticate a complete reference-recovery source pointer in memory."""

    if (
        direction not in SUPPORTED_REDOX_DIRECTIONS
        or payload.get("schema_version") != 1
        or payload.get("status") != "selected_frequency_recovery"
        or payload.get("tag") != job.tag
        or payload.get("direction") != direction
        or payload.get("state_label") != "reference_q"
        or payload.get("minimum_validated") is not True
        or not isinstance(payload.get("frequency_recovery_session_id"), str)
    ):
        return None
    raw_paths = payload.get("stage_result_paths")
    raw_hashes = payload.get("stage_result_sha256")
    if not isinstance(raw_paths, Mapping) or not isinstance(raw_hashes, Mapping):
        return None
    canonical = _canonical_paths(job_root, job.tag, direction)
    selected = dict(canonical)
    trusted_root = job_root.expanduser().resolve()
    for number in (1, 2, 4, 5):
        path = _trusted_hashed_path(
            raw_paths.get(str(number)),
            raw_hashes.get(str(number)),
            trusted_root=trusted_root,
        )
        if path is None or path.name != canonical[number].name:
            return None
        selected[number] = path
    for number in (1, 2, 4, 5):
        request = _stage_request(
            job=job,
            job_root=job_root,
            paths=selected,
            stage=number,
            direction=direction,
            protocol=protocol,
        )
        if not _is_current(request, job, selected, protocol):
            return None
    if not _top_level_exact_hessian_proof_valid(
        payload,
        selected=selected,
        job_root=job_root,
        job=job,
        direction=direction,
        protocol=protocol,
    ) or not _exact_hessian_recoveries_valid(
        payload,
        selected=selected,
        job_root=job_root,
        job=job,
        direction=direction,
        protocol=protocol,
    ):
        return None
    return selected


def _full_common_reference_proof(
    *,
    job: WorkflowJob,
    source_direction: str,
    selected: Mapping[int, Path],
    source_payload: Mapping[str, Any],
    protocol: Protocol,
) -> Dict[str, Any]:
    # Match the exact JSON form that the atomic writer will make durable.  Retry
    # decisions may contain the engine's immutable FrozenDict wrapper.
    source_copy = json.loads(json.dumps(source_payload, default=_json_default))
    identity = {
        "policy_version": PENDING_COMMON_REFERENCE_POLICY_VERSION,
        "proof_kind": "full_source_stage5_success",
        "tag": job.tag,
        "source_direction": source_direction,
        "state_label": "reference_q",
        "protocol_identity": protocol.identity(),
        "stage_result_paths": {
            str(number): str(Path(selected[number]).expanduser().resolve())
            for number in (1, 2)
        },
        "stage_result_sha256": {
            str(number): file_sha256(Path(selected[number])) for number in (1, 2)
        },
        "source_full_pointer_payload": source_copy,
        "source_full_pointer_payload_sha256": _json_identity_sha256(source_copy),
    }
    return {**identity, "proof_sha256": _json_identity_sha256(identity)}


def _pending_common_reference_proof_valid(
    payload: Mapping[str, Any],
    *,
    selected: Mapping[int, Path],
    job_root: Path,
    job: WorkflowJob,
    protocol: Protocol,
) -> bool:
    proof = payload.get("pending_common_reference_proof")
    if not isinstance(proof, Mapping):
        return False
    source_direction = proof.get("source_direction")
    if source_direction not in {"reduction", "oxidation"}:
        return False
    if proof.get("proof_kind") == "full_source_stage5_success":
        source_payload = proof.get("source_full_pointer_payload")
        if (
            not isinstance(source_payload, Mapping)
            or proof.get("source_full_pointer_payload_sha256")
            != _json_identity_sha256(source_payload)
        ):
            return False
        source_selected = _full_reference_source_selected_paths(
            source_payload,
            job_root=job_root,
            job=job,
            direction=str(source_direction),
            protocol=protocol,
        )
        if source_selected is None or any(
            Path(selected[number]).expanduser().resolve()
            != source_selected[number].expanduser().resolve()
            for number in (1, 2)
        ):
            return False
        expected = _full_common_reference_proof(
            job=job,
            source_direction=str(source_direction),
            selected=source_selected,
            source_payload=source_payload,
            protocol=protocol,
        )
        return dict(proof) == expected
    raw_binding = proof.get("target_failure_and_reference_success")
    if not isinstance(raw_binding, Mapping):
        return False
    failed_path = _trusted_hashed_path(
        raw_binding.get("failed_stage5_path"),
        raw_binding.get("failed_stage5_sha256"),
        trusted_root=job_root,
    )
    if failed_path is None:
        return False
    source_stage4 = _trusted_hashed_path(
        raw_binding.get("source_stage4_path"),
        raw_binding.get("source_stage4_sha256"),
        trusted_root=job_root,
    )
    if source_stage4 is None:
        return False
    source_selected = dict(selected)
    source_selected[4] = source_stage4
    authenticated = _authenticated_reference_partial_success(
        failed_result=_safe_load(failed_path),
        failed_stage5_path=failed_path,
        selected=source_selected,
        job=job,
        source_direction=str(source_direction),
        protocol=protocol,
        trusted_job_root=job_root,
    )
    if authenticated is None or dict(raw_binding) != authenticated:
        return False
    reference_safety = _frequency_pointer_safety(payload)
    expected = _pending_common_reference_proof(
        job=job,
        source_direction=str(source_direction),
        selected=selected,
        partial_binding=authenticated,
        reference_safety=reference_safety,
        protocol=protocol,
    )
    return dict(proof) == expected


def _pending_common_reference_payload_valid(
    payload: Mapping[str, Any],
    *,
    job_root: Path,
    job: WorkflowJob,
    direction: str,
    protocol: Protocol,
) -> bool:
    if (
        payload.get("schema_version") != 1
        or payload.get("status") != "selected_frequency_recovery"
        or payload.get("tag") != job.tag
        or payload.get("direction") != direction
        or payload.get("selection_policy")
        != "new_common_reference_pending_direction_recompute"
        or payload.get("state_label") != "reference_q"
        or payload.get("pending_common_reference_policy_version")
        != PENDING_COMMON_REFERENCE_POLICY_VERSION
    ):
        return False
    raw_paths = payload.get("stage_result_paths")
    raw_hashes = payload.get("stage_result_sha256")
    if not isinstance(raw_paths, Mapping) or not isinstance(raw_hashes, Mapping):
        return False
    selected = _canonical_paths(job_root, job.tag, direction)
    trusted_root = job_root.expanduser().resolve()
    for number in (1, 2):
        path = _trusted_hashed_path(
            raw_paths.get(str(number)),
            raw_hashes.get(str(number)),
            trusted_root=trusted_root,
        )
        if path is None or path.name != selected[number].name:
            return False
        selected[number] = path
    for number in (1, 2):
        request = _stage_request(
            job=job,
            job_root=job_root,
            paths=selected,
            stage=number,
            direction=direction,
            protocol=protocol,
        )
        if not _is_current(request, job, selected, protocol):
            return False
    return bool(
        _top_level_exact_hessian_proof_valid(
            payload,
            selected=selected,
            job_root=job_root,
            job=job,
            direction=direction,
            protocol=protocol,
            allowed_stages=(1,),
        )
        and _exact_hessian_recoveries_valid(
            payload,
            selected=selected,
            job_root=job_root,
            job=job,
            direction=direction,
            protocol=protocol,
        )
        and _pending_common_reference_proof_valid(
            payload,
            selected=selected,
            job_root=job_root,
            job=job,
            protocol=protocol,
        )
    )


def _pending_common_reference_pointer_payloads(
    *,
    job: WorkflowJob,
    job_root: Path,
    source_direction: str,
    selected: Mapping[int, Path],
    session_id: str,
    source_attempt_id: Any,
    action_id: Any,
    partial_binding: Mapping[str, Any],
    reference_safety: Mapping[str, Any],
    protocol: Protocol,
) -> Dict[str, Dict[str, Any]]:
    proof = _pending_common_reference_proof(
        job=job,
        source_direction=source_direction,
        selected=selected,
        partial_binding=partial_binding,
        reference_safety=reference_safety,
        protocol=protocol,
    )
    payloads: Dict[str, Dict[str, Any]] = {}
    for direction in SUPPORTED_REDOX_DIRECTIONS:
        payloads[direction] = {
            **_frequency_pointer_safety(reference_safety),
            "schema_version": 1,
            "status": "selected_frequency_recovery",
            "tag": job.tag,
            "direction": direction,
            "selection_policy": "new_common_reference_pending_direction_recompute",
            "state_label": "reference_q",
            "frequency_recovery_session_id": session_id,
            "frequency_recovery_source_attempt_id": source_attempt_id,
            "frequency_recovery_action_id": action_id,
            "minimum_validated": True,
            "minimum_validation_scope": (
                "reference_q_harmonic_local_minimum_only; "
                "target_state_frequency_recovery_pending"
            ),
            "pending_common_reference_policy_version": (
                PENDING_COMMON_REFERENCE_POLICY_VERSION
            ),
            "pending_common_reference_source_direction": source_direction,
            "pending_common_reference_proof": proof,
            "stage_result_paths": {
                str(number): str(Path(selected[number]).expanduser().resolve())
                for number in (1, 2)
            },
            "stage_result_sha256": {
                str(number): file_sha256(Path(selected[number]))
                for number in (1, 2)
            },
        }
    return payloads


def _full_common_reference_pointer_payloads(
    *,
    job: WorkflowJob,
    job_root: Path,
    source_direction: str,
    selected: Mapping[int, Path],
    source_payload: Mapping[str, Any],
    protocol: Protocol,
) -> Dict[str, Dict[str, Any]]:
    authenticated_source = _full_reference_source_selected_paths(
        source_payload,
        job_root=job_root,
        job=job,
        direction=source_direction,
        protocol=protocol,
    )
    if authenticated_source is None or any(
        authenticated_source[number] != Path(selected[number]).expanduser().resolve()
        for number in (1, 2, 4, 5)
    ):
        raise RuntimeError("full common-reference source payload is unauthenticated")
    proof = _full_common_reference_proof(
        job=job,
        source_direction=source_direction,
        selected=authenticated_source,
        source_payload=source_payload,
        protocol=protocol,
    )
    payloads: Dict[str, Dict[str, Any]] = {}
    for direction in SUPPORTED_REDOX_DIRECTIONS:
        if direction == source_direction:
            payloads[direction] = dict(source_payload)
            continue
        canonical = _canonical_paths(job_root, job.tag, direction)
        payloads[direction] = {
            **_frequency_pointer_safety(source_payload),
            "schema_version": 1,
            "status": "selected_frequency_recovery",
            "tag": job.tag,
            "direction": direction,
            "selection_policy": "new_common_reference_pending_direction_recompute",
            "state_label": "reference_q",
            "frequency_recovery_session_id": source_payload.get(
                "frequency_recovery_session_id"
            ),
            "frequency_recovery_source_attempt_id": source_payload.get(
                "frequency_recovery_source_attempt_id"
            ),
            "frequency_recovery_action_id": source_payload.get(
                "frequency_recovery_action_id"
            ),
            "minimum_validated": True,
            "minimum_validation_scope": (
                "reference_q_harmonic_local_minimum_only; "
                "direction_specific_stage4_stage5_recompute_pending"
            ),
            "pending_common_reference_policy_version": (
                PENDING_COMMON_REFERENCE_POLICY_VERSION
            ),
            "pending_common_reference_source_direction": source_direction,
            "pending_common_reference_proof": proof,
            "downstream_stage_result_policy": "canonical_recompute",
            "canonical_downstream_stage_result_paths": {
                str(number): str(canonical[number]) for number in (4, 5)
            },
            "stage_result_paths": {
                str(number): str(authenticated_source[number])
                for number in (1, 2)
            },
            "stage_result_sha256": {
                str(number): file_sha256(authenticated_source[number])
                for number in (1, 2)
            },
        }
    return payloads


def _common_reference_publication_payloads_valid(
    session: Mapping[str, Any],
    *,
    job_root: Path,
    job: WorkflowJob,
    protocol: Protocol,
) -> bool:
    raw_payloads = session.get("pending_common_reference_pointer_payloads")
    if not isinstance(raw_payloads, Mapping) or set(raw_payloads) != set(
        SUPPORTED_REDOX_DIRECTIONS
    ):
        return False
    kind = session.get("common_reference_publication_kind")
    if kind is None:
        # Backward compatibility for already-durable partial-reference intents.
        kind = "partial_reference_only"
    source_direction = session.get("common_reference_publication_source_direction")
    if source_direction is None:
        source_direction = session.get("direction")
    if source_direction not in SUPPORTED_REDOX_DIRECTIONS:
        return False
    for direction in SUPPORTED_REDOX_DIRECTIONS:
        payload = raw_payloads.get(direction)
        if not isinstance(payload, Mapping):
            return False
        if kind == "full_source_success" and direction == source_direction:
            if _full_reference_source_selected_paths(
                payload,
                job_root=job_root,
                job=job,
                direction=direction,
                protocol=protocol,
            ) is None:
                return False
        elif kind in {"partial_reference_only", "full_source_success"}:
            if not _pending_common_reference_payload_valid(
                payload,
                job_root=job_root,
                job=job,
                direction=direction,
                protocol=protocol,
            ):
                return False
        else:
            return False
    return True


def _publish_pending_common_reference(
    *,
    job: WorkflowJob,
    job_root: Path,
    source_direction: str,
    selected: Mapping[int, Path],
    session_path: Path,
    session_id: str,
    partial_binding: Mapping[str, Any],
    reference_safety: Mapping[str, Any],
    protocol: Protocol,
    session_updates: Optional[Mapping[str, Any]] = None,
) -> None:
    """Crash-safely publish one common reference to every job direction."""

    current = _safe_load(session_path)
    payloads = _pending_common_reference_pointer_payloads(
        job=job,
        job_root=job_root,
        source_direction=source_direction,
        selected=selected,
        session_id=session_id,
        source_attempt_id=current.get("source_attempt_id"),
        action_id=current.get("action_id"),
        partial_binding=partial_binding,
        reference_safety=reference_safety,
        protocol=protocol,
    )
    if not all(
        _pending_common_reference_payload_valid(
            payload,
            job_root=job_root,
            job=job,
            direction=direction,
            protocol=protocol,
        )
        for direction, payload in payloads.items()
    ):
        raise RuntimeError("refusing to publish an unauthenticated pending reference")
    durable_payloads = {
        direction: dict(payload) for direction, payload in payloads.items()
    }
    _atomic_json(
        session_path,
        {
            **dict(current),
            **dict(session_updates or {}),
            "status": "pending_pointer_publication",
            "common_reference_publication_kind": "partial_reference_only",
            "common_reference_publication_source_direction": source_direction,
            "common_reference_publication_final_status": (
                "pending_target_frequency_recovery"
            ),
            "pending_common_reference_policy_version": (
                PENDING_COMMON_REFERENCE_POLICY_VERSION
            ),
            "pending_common_reference_pointer_payloads": durable_payloads,
            "pending_common_reference_proof": next(iter(payloads.values()))[
                "pending_common_reference_proof"
            ],
            "updated_at": time.time(),
        },
    )
    for direction, payload in payloads.items():
        pointer = job_root / "pipeline" / f"active_paths.{direction}.json"
        existing = _safe_load(pointer)
        if existing != payload:
            _atomic_json(pointer, payload)
    current = _safe_load(session_path)
    _atomic_json(
        session_path,
        {
            **dict(current),
            "status": "pending_target_frequency_recovery",
            "pending_pointer_publication_complete": True,
            "completed_at": time.time(),
        },
    )


def _publish_full_common_reference(
    *,
    job: WorkflowJob,
    job_root: Path,
    source_direction: str,
    selected: Mapping[int, Path],
    source_payload: Mapping[str, Any],
    session_path: Path,
    session_id: str,
    protocol: Protocol,
    session_updates: Optional[Mapping[str, Any]] = None,
) -> None:
    """Publish a complete source direction and pending peers via one intent."""

    current = _safe_load(session_path)
    if current.get("frequency_recovery_session_id") != session_id:
        raise RuntimeError("full common-reference publication session mismatch")
    payloads = _full_common_reference_pointer_payloads(
        job=job,
        job_root=job_root,
        source_direction=source_direction,
        selected=selected,
        source_payload=source_payload,
        protocol=protocol,
    )
    intent = {
        **dict(current),
        **dict(session_updates or {}),
        "status": "pending_pointer_publication",
        "common_reference_publication_kind": "full_source_success",
        "common_reference_publication_source_direction": source_direction,
        "common_reference_publication_final_status": "success",
        "pending_common_reference_policy_version": (
            PENDING_COMMON_REFERENCE_POLICY_VERSION
        ),
        "pending_common_reference_pointer_payloads": {
            direction: dict(payload) for direction, payload in payloads.items()
        },
        "updated_at": time.time(),
    }
    if not _common_reference_publication_payloads_valid(
        intent,
        job_root=job_root,
        job=job,
        protocol=protocol,
    ):
        raise RuntimeError("refusing unauthenticated full-reference publication")
    # This intent is the transaction record.  It must be durable before the
    # source pointer becomes visible, because the two pointer replaces cannot
    # themselves be one filesystem atomic operation.
    _atomic_json(session_path, intent)
    ordered_directions = (source_direction,) + tuple(
        item for item in SUPPORTED_REDOX_DIRECTIONS if item != source_direction
    )
    for direction in ordered_directions:
        pointer = job_root / "pipeline" / f"active_paths.{direction}.json"
        if _safe_load(pointer) != payloads[direction]:
            _atomic_json(pointer, payloads[direction])
    durable = _safe_load(session_path)
    _atomic_json(
        session_path,
        {
            **dict(durable),
            "status": "success",
            "pending_pointer_publication_complete": True,
            "stage_result_paths": dict(source_payload["stage_result_paths"]),
            "stage_result_sha256": dict(source_payload["stage_result_sha256"]),
            "completed_at": time.time(),
        },
    )


def _reconcile_pending_common_reference_session(
    *,
    session_path: Path,
    session: Mapping[str, Any],
    job_root: Path,
    job: WorkflowJob,
    protocol: Protocol,
) -> bool:
    """Finish either side of the session/pointer atomicity boundary."""

    if session.get("pending_common_reference_policy_version") != (
        PENDING_COMMON_REFERENCE_POLICY_VERSION
    ):
        return False
    if not _common_reference_publication_payloads_valid(
        session,
        job_root=job_root,
        job=job,
        protocol=protocol,
    ):
        return False
    raw_payloads = session.get("pending_common_reference_pointer_payloads")
    assert isinstance(raw_payloads, Mapping)
    payloads: Dict[str, Mapping[str, Any]] = {}
    for direction in SUPPORTED_REDOX_DIRECTIONS:
        payload = raw_payloads.get(direction)
        if not isinstance(payload, Mapping):
            return False
        payloads[direction] = payload
    for direction, payload in payloads.items():
        pointer = job_root / "pipeline" / f"active_paths.{direction}.json"
        if _safe_load(pointer) != payload:
            _atomic_json(pointer, payload)
    current = _safe_load(session_path)
    final_status = session.get("common_reference_publication_final_status")
    if final_status is None:
        final_status = "pending_target_frequency_recovery"
    if final_status not in {"success", "pending_target_frequency_recovery"}:
        return False
    source_direction = session.get("common_reference_publication_source_direction")
    if source_direction is None:
        source_direction = session.get("direction")
    source_payload = payloads.get(str(source_direction), {})
    _atomic_json(
        session_path,
        {
            **dict(current),
            "status": final_status,
            "pending_pointer_publication_complete": True,
            "reconciled_pending_pointer_publication": True,
            **(
                {
                    "stage_result_paths": dict(
                        source_payload.get("stage_result_paths", {})
                    ),
                    "stage_result_sha256": dict(
                        source_payload.get("stage_result_sha256", {})
                    ),
                }
                if final_status == "success"
                else {}
            ),
            "completed_at": current.get("completed_at") or time.time(),
        },
    )
    return True


def _reconcile_interrupted_pending_publications(
    *,
    job_root: Path,
    job: WorkflowJob,
    protocol: Protocol,
) -> None:
    """Complete job-wide pending publication before normal FORCE=0 planning."""

    session_root = job_root / "pipeline" / "frequency_recovery_sessions"
    if not session_root.is_dir():
        return
    live = [
        (session_path, _safe_load(session_path))
        for session_path in sorted(session_root.glob("session_*.json"))
    ]
    live = [item for item in live if item[1].get("status") == "pending_pointer_publication"]
    if len(live) > 1:
        raise RuntimeError(
            "multiple live pending common-reference publications exist; "
            "refusing filename-order replay"
        )
    for session_path, session in live:
        if (
            session.get("tag") != job.tag
            or session.get("direction") not in SUPPORTED_REDOX_DIRECTIONS
            or not _reconcile_pending_common_reference_session(
                session_path=session_path,
                session=session,
                job_root=job_root,
                job=job,
                protocol=protocol,
            )
        ):
            raise RuntimeError(
                "interrupted pending common-reference publication is corrupt; "
                "refusing normal FORCE=0 planning"
            )


def _supersede_pending_common_reference_sessions(
    *,
    job_root: Path,
    job: WorkflowJob,
    run_id: str,
) -> None:
    """Prevent a later FORCE=0 from resurrecting a pre-FORCE=1 lineage."""

    session_root = job_root / "pipeline" / "frequency_recovery_sessions"
    if not session_root.is_dir():
        return
    for session_path in sorted(session_root.glob("session_*.json")):
        session = _safe_load(session_path)
        if (
            session.get("tag") != job.tag
            or session.get("status")
            not in {
                "running",
                "pending_pointer_publication",
                "pending_linked_pointer_publication",
                "pending_target_frequency_recovery",
            }
        ):
            continue
        _atomic_json(
            session_path,
            {
                **dict(session),
                "status": "superseded_by_force_1",
                "superseded_by_run_id": run_id,
                "superseded_at": time.time(),
            },
        )


def _frequency_candidate_score(
    result: Mapping[str, Any],
    *,
    state_label: str,
    thermal_model: str,
) -> Tuple[float, str]:
    components = result.get("state_gibbs_components")
    if not isinstance(components, Mapping):
        raise RuntimeError("Recovered Stage 5 result has no Gibbs components")
    models = ("qrrho", "rrho") if thermal_model == "both" else (thermal_model,)
    key = (
        "reference_gibbs_hartree"
        if state_label == "reference_q"
        else "target_gibbs_hartree"
    )
    for model in models:
        values = components.get(model)
        if not isinstance(values, Mapping) or values.get(key) is None:
            continue
        score = float(values[key])
        if math.isfinite(score):
            return score, model
    raise RuntimeError(
        f"Recovered Stage 5 result lacks a finite {key} for requested model {thermal_model}"
    )


def _reference_partial_candidate_score(
    binding: Mapping[str, Any],
    *,
    stage2_path: Path,
    thermal_model: str,
) -> Tuple[float, str]:
    source = _safe_load(Path(str(binding["reference_state_thermochemistry_path"])))
    stage2 = _safe_load(stage2_path)
    corrections = source.get("thermal_corrections_g_minus_e_hartree")
    electronic = stage2.get("reference_energy_hartree")
    if not isinstance(corrections, Mapping) or electronic is None:
        raise RuntimeError("Reference partial success lacks selectable Gibbs components")
    models = ("qrrho", "rrho") if thermal_model == "both" else (thermal_model,)
    for model in models:
        value = corrections.get(model)
        if value is None:
            continue
        score = float(electronic) + float(value)
        if math.isfinite(score):
            return score, model
    raise RuntimeError("Reference partial success lacks the requested finite thermal model")


def _snapshot_parent(path: Path, root: Path, label: str) -> Path:
    target = root / f"{label}.parent.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    source_sha = file_sha256(path)
    if target.is_file():
        if file_sha256(target) != source_sha:
            raise RuntimeError("immutable frequency-recovery parent snapshot changed")
        return target
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    shutil.copy2(path, temporary)
    try:
        if file_sha256(temporary) != source_sha:
            raise RuntimeError("frequency-recovery parent changed during snapshot")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def _affected_frequency_stage(state_label: str, direction: str) -> int:
    target = (
        "reduction_q_minus_1"
        if direction == "reduction"
        else "oxidation_q_plus_1"
    )
    if state_label == "reference_q":
        return 1
    if state_label == target:
        return 4
    raise RuntimeError(f"Unsupported frequency recovery state label: {state_label!r}")


def _exact_hessian_budget_basis(
    *,
    protocol: Protocol,
    retry_policy: RetryPolicy,
    correction_snapshot: Mapping[str, Any],
    displacement_used: int,
) -> Dict[str, int]:
    """Compute the separately bounded phase-2 allowance without free retries."""

    def count(key: str) -> int:
        value = correction_snapshot.get(key, 0)
        return (
            int(value)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
            else 0
        )

    handler_before = count("handler_used_before_action")
    total_before = count("total_used_before_action")
    handler_remaining = max(
        0,
        int(retry_policy.handler_budgets.get("FrequencyFlatteningHandler", 0))
        - handler_before
        - int(displacement_used),
    )
    total_remaining = max(
        0,
        int(retry_policy.max_total_corrections)
        - total_before
        - int(displacement_used),
    )
    exact_action_limit = max(
        0,
        int(
            retry_policy.action_budgets.get(
                "FrequencyFlatteningHandler:frequency_flatten_with_exact_hessian",
                1,
            )
        ),
    )
    limit = min(
        int(protocol.frequency_exact_hessian_max),
        exact_action_limit,
        handler_remaining,
        total_remaining,
    )
    return {
        "protocol_limit": int(protocol.frequency_exact_hessian_max),
        "exact_action_limit": exact_action_limit,
        "handler_used_before_tree": handler_before,
        "handler_remaining_after_displacement": handler_remaining,
        "total_used_before_tree": total_before,
        "total_remaining_after_displacement": total_remaining,
        "displacement_corrections_charged": int(displacement_used),
        "effective_limit": max(0, limit),
    }


def _frequency_endpoint_from_failure(
    *,
    job: WorkflowJob,
    trusted_job_root: Path,
    direction: str,
    branch_paths: Mapping[int, Path],
    failed_result: Mapping[str, Any],
    allow_legacy_stage5_provenance: bool = False,
    linked_center: bool = False,
) -> Optional[FrequencyEscalationEndpoint]:
    """Authenticate a terminal nonminimum and its next optimization seed.

    The v3/LIBE policy binds the exact Stage-5 Hessian center.  The historical
    positive normal-mode orientation remains available only for v2 records.
    """

    seed_records: List[Mapping[str, Any]] = []
    linked_seed_path: Optional[Path] = None
    try:
        if linked_center:
            (
                state_label,
                diagnostic_path,
                diagnostic,
                linked_seed_path,
                _,
            ) = _linked_frequency_diagnostic(failed_result)
        else:
            state_label, seed_records, diagnostic_path = _frequency_seeds(
                failed_result
            )
            diagnostic = _safe_load(diagnostic_path)
        affected_stage = _affected_frequency_stage(state_label, direction)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None
    trusted_root = trusted_job_root.expanduser().resolve()
    parent_path = Path(branch_paths[affected_stage]).expanduser().resolve()
    try:
        diagnostic_path.relative_to(trusted_root)
        parent_path.relative_to(trusted_root)
    except ValueError:
        return None
    parent = _safe_load(parent_path)
    stage5_path = Path(branch_paths[5]).expanduser().resolve()
    stage5_result = _safe_load(stage5_path)
    stage5_error = stage5_result.get("error")
    stage5_frequency = (
        stage5_error.get("imaginary_frequency")
        if isinstance(stage5_error, Mapping)
        else None
    )
    geometry_key = "geometry_sha256" if affected_stage == 1 else "relaxed_geometry_sha256"
    method_key = (
        "method_signature"
        if affected_stage == 1
        else "geometry_optimization_method_signature"
    )
    if (
        parent.get("status") != "success"
        or parent.get("stage") != STAGE_NAME[affected_stage]
        or parent.get("tag") != job.tag
        or diagnostic.get("tag") != job.tag
        or diagnostic.get("state_label") != state_label
        or diagnostic.get("geometry_sha256") != parent.get(geometry_key)
        or diagnostic.get("method_signature") != parent.get(method_key)
        or not isinstance(stage5_frequency, Mapping)
        or Path(str(stage5_frequency.get("diagnostic_json_path", "")))
        .expanduser()
        .resolve()
        != diagnostic_path
    ):
        return None
    raw_frequencies = diagnostic.get("nonpositive_frequencies_cm1")
    if not isinstance(raw_frequencies, list) or not raw_frequencies:
        return None
    try:
        frequencies = tuple(float(value) for value in raw_frequencies)
        center_energy = float(diagnostic.get("center_electronic_energy_hartree"))
    except (TypeError, ValueError):
        return None
    if (
        not all(math.isfinite(value) and value <= 0.0 for value in frequencies)
        or not math.isfinite(center_energy)
    ):
        return None
    if linked_center:
        if linked_seed_path is None:
            return None
        seed_path = linked_seed_path
        raw_mode_indices = diagnostic.get("nonpositive_mode_indices")
        if not isinstance(raw_mode_indices, list) or len(raw_mode_indices) != len(
            frequencies
        ):
            return None
        try:
            mode_indices = tuple(int(value) for value in raw_mode_indices)
        except (TypeError, ValueError):
            return None
        if (
            any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in raw_mode_indices
            )
            or any(value < 0 for value in mode_indices)
            or len(set(mode_indices)) != len(mode_indices)
        ):
            return None
        worst_position = min(range(len(frequencies)), key=frequencies.__getitem__)
        mode_index_zero_based = mode_indices[worst_position]
        seed_sign = "center"
    else:
        # Mode eigenvector signs are arbitrary.  Legacy v2 selected the
        # authenticated positive orientation as one nonzero seed.
        seed_record = seed_records[0]
        seed_path = Path(str(seed_record["plus_xyz_path"])).expanduser().resolve()
        mode_index_zero_based = int(seed_record["mode_index_zero_based"])
        seed_sign = "plus"
    try:
        seed_path.relative_to(diagnostic_path.parent)
    except ValueError:
        return None
    try:
        seed_geometry_sha256, _ = _xyz_geometry_identity(seed_path)
    except (OSError, TypeError, ValueError):
        return None
    stage_paths: Dict[int, Path] = {}
    stage_hashes: Dict[int, str] = {}
    for number in (1, 2, 4, 5):
        raw = branch_paths.get(number)
        if raw is None:
            continue
        path = Path(raw).expanduser().resolve()
        try:
            path.relative_to(trusted_root)
        except ValueError:
            return None
        if not path.is_file():
            return None
        stage_paths[number] = path
        stage_hashes[number] = file_sha256(path)
    if affected_stage not in stage_paths:
        return None
    if any(number not in stage_paths for number in (1, 2, 4, 5)):
        return None
    stage1 = _safe_load(stage_paths[1])
    stage2 = _safe_load(stage_paths[2])
    stage4 = _safe_load(stage_paths[4])
    stage5 = _safe_load(stage_paths[5])
    if any(
        result.get("tag") != job.tag
        for result in (stage1, stage2, stage4, stage5)
    ) or (
        stage1.get("stage") != STAGE_NAME[1]
        or stage1.get("status") != "success"
        or stage2.get("stage") != STAGE_NAME[2]
        or stage2.get("status") != "success"
        or stage4.get("stage") != STAGE_NAME[4]
        or stage4.get("status") != "success"
        or stage4.get("direction") != direction
        or stage5.get("stage") != STAGE_NAME[5]
        or stage5.get("status") != "failed"
        or stage5.get("direction") != direction
    ):
        return None

    def bound_input(
        result: Mapping[str, Any], path_key: str, sha_key: str, expected: Path
    ) -> bool:
        raw_path = result.get(path_key)
        return (
            isinstance(raw_path, str)
            and Path(raw_path).expanduser().resolve() == expected
            and result.get(sha_key) == file_sha256(expected)
        )

    if not bound_input(stage2, "input_opt_json", "input_opt_json_sha256", stage_paths[1]):
        return None
    if not bound_input(
        stage4,
        "input_frontier_json",
        "input_frontier_json_sha256",
        stage_paths[2],
    ):
        return None
    # New Stage-5 failures declare both inputs exactly like successes.  A
    # legacy v1 failure has only input_path; its affected geometry is still
    # cryptographically bound by the diagnostic geometry/method checks above.
    if "input_frontier_json" in stage5 or "input_adiabatic_json" in stage5:
        if not (
            bound_input(
                stage5,
                "input_frontier_json",
                "input_frontier_json_sha256",
                stage_paths[2],
            )
            and bound_input(
                stage5,
                "input_adiabatic_json",
                "input_adiabatic_json_sha256",
                stage_paths[4],
            )
        ):
            return None
        stage5_provenance_mode = "full_input_path_and_sha256_chain"
    else:
        if (
            not allow_legacy_stage5_provenance
            or Path(str(stage5.get("input_path") or "")).expanduser().resolve()
            != stage_paths[2]
        ):
            return None
        stage5_provenance_mode = (
            "legacy_frontier_path_plus_diagnostic_geometry_method_binding"
        )
    identity = "|".join(
        (
            job.tag,
            direction,
            state_label,
            file_sha256(diagnostic_path),
            file_sha256(parent_path),
            file_sha256(seed_path),
            *(stage_hashes[number] for number in (1, 2, 4, 5)),
        )
    )
    return FrequencyEscalationEndpoint(
        endpoint_id=uuid.uuid5(uuid.NAMESPACE_URL, identity).hex,
        state_label=state_label,
        affected_stage=affected_stage,
        diagnostic_path=diagnostic_path,
        diagnostic_sha256=file_sha256(diagnostic_path),
        parent_path=parent_path,
        parent_sha256=file_sha256(parent_path),
        seed_path=seed_path,
        seed_sha256=file_sha256(seed_path),
        seed_geometry_sha256=seed_geometry_sha256,
        seed_sign=seed_sign,
        mode_index_zero_based=mode_index_zero_based,
        least_frequency_cm1=min(frequencies),
        center_energy_hartree=center_energy,
        stage5_provenance_mode=(
            f"{stage5_provenance_mode};linked_stage5_center_hessian"
            if linked_center
            else stage5_provenance_mode
        ),
        stage_paths=stage_paths,
        stage_sha256=stage_hashes,
    )


def _frequency_endpoint_from_record(
    value: Mapping[str, Any], *, trusted_job_root: Path, job: WorkflowJob, direction: str
) -> Optional[FrequencyEscalationEndpoint]:
    """Rebind a persisted endpoint only when every immutable hash still matches."""

    try:
        stage_paths = {
            int(number): Path(str(path)).expanduser().resolve()
            for number, path in dict(value["stage_paths"]).items()
        }
        stage_hashes = {
            int(number): str(digest)
            for number, digest in dict(value["stage_sha256"]).items()
        }
        seed_path = Path(str(value["seed_path"])).expanduser().resolve()
        seed_geometry_sha256, _ = _xyz_geometry_identity(seed_path)
        recorded_seed_geometry_sha256 = value.get("seed_geometry_sha256")
        if (
            recorded_seed_geometry_sha256 is not None
            and recorded_seed_geometry_sha256 != seed_geometry_sha256
        ):
            return None
        endpoint = FrequencyEscalationEndpoint(
            endpoint_id=str(value["endpoint_id"]),
            state_label=str(value["state_label"]),
            affected_stage=int(value["affected_stage"]),
            diagnostic_path=Path(str(value["diagnostic_path"])).expanduser().resolve(),
            diagnostic_sha256=str(value["diagnostic_sha256"]),
            parent_path=Path(str(value["parent_path"])).expanduser().resolve(),
            parent_sha256=str(value["parent_sha256"]),
            seed_path=seed_path,
            seed_sha256=str(value["seed_sha256"]),
            seed_geometry_sha256=seed_geometry_sha256,
            seed_sign=str(value["seed_sign"]),
            mode_index_zero_based=int(value["mode_index_zero_based"]),
            least_frequency_cm1=float(value["least_frequency_cm1"]),
            center_energy_hartree=float(value["center_energy_hartree"]),
            stage5_provenance_mode=str(value["stage5_provenance_mode"]),
            stage_paths=stage_paths,
            stage_sha256=stage_hashes,
        )
    except (KeyError, OSError, TypeError, UnicodeError, ValueError):
        return None
    trusted_root = trusted_job_root.expanduser().resolve()
    bound = (
        (endpoint.diagnostic_path, endpoint.diagnostic_sha256),
        (endpoint.parent_path, endpoint.parent_sha256),
        (endpoint.seed_path, endpoint.seed_sha256),
        *tuple(
            (path, endpoint.stage_sha256.get(number, ""))
            for number, path in endpoint.stage_paths.items()
        ),
    )
    try:
        if any(
            path.resolve().relative_to(trusted_root) is None
            or not path.is_file()
            or file_sha256(path) != digest
            for path, digest in bound
        ):
            return None
    except (OSError, ValueError):
        return None
    if endpoint.affected_stage not in {1, 4} or endpoint.seed_sign not in {
        "plus",
        "center",
    }:
        return None
    if endpoint.parent_path != endpoint.stage_paths.get(endpoint.affected_stage):
        return None
    if not (
        math.isfinite(endpoint.least_frequency_cm1)
        and endpoint.least_frequency_cm1 <= 0.0
        and math.isfinite(endpoint.center_energy_hartree)
    ):
        return None
    recomputed = _frequency_endpoint_from_failure(
        job=job,
        trusted_job_root=trusted_job_root,
        direction=direction,
        branch_paths=endpoint.stage_paths,
        failed_result=_safe_load(endpoint.stage_paths[5]),
        allow_legacy_stage5_provenance=(
            endpoint.stage5_provenance_mode.startswith("legacy_")
        ),
        linked_center=endpoint.seed_sign == "center",
    )
    if recomputed is None or recomputed.to_dict() != endpoint.to_dict():
        return None
    return recomputed


def _persist_frequency_endpoint(
    session_path: Path,
    *,
    session_id: str,
    endpoint: FrequencyEscalationEndpoint,
) -> None:
    payload = _safe_load(session_path)
    if (
        payload.get("schema_version") != 1
        or payload.get("frequency_recovery_session_id") != session_id
        or payload.get("status") != "running"
    ):
        raise RuntimeError("cannot append endpoint to an inactive frequency session")
    records = payload.get("frequency_escalation_endpoints", [])
    if not isinstance(records, list):
        raise RuntimeError("frequency escalation endpoint ledger is corrupt")
    by_id = {
        str(record.get("endpoint_id")): dict(record)
        for record in records
        if isinstance(record, Mapping)
    }
    by_id[endpoint.endpoint_id] = endpoint.to_dict()
    _atomic_json(
        session_path,
        {
            **dict(payload),
            "frequency_escalation_endpoints": [
                by_id[key] for key in sorted(by_id)
            ],
            "updated_at": time.time(),
        },
    )


def _legacy_frequency_endpoints(
    *,
    session: Mapping[str, Any],
    job: WorkflowJob,
    job_root: Path,
    direction: str,
) -> List[FrequencyEscalationEndpoint]:
    """Recover only hash-verifiable terminal branches from a v1 session.

    Earlier sessions persisted each sign's stage result paths but had no
    explicit endpoint ledger.  This migration never invents a rerun: it binds
    the existing failed Stage-5 JSON, its diagnostic, and the entire 1/2/4/5
    dependency chain before making the new one-shot policy eligible.
    """

    stage_sets: List[Mapping[str, Any]] = []

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            stages = value.get("stages")
            if isinstance(stages, Mapping):
                stage_sets.append(stages)
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(session.get("sign_outcomes", {}))
    # The historical FrozenDict crash could leave status=running before
    # sign_outcomes were committed.  Probe only the two deterministic root
    # branches bound to this exact session identity; never glob unrelated or
    # stale recovery trees from another session.
    raw_session_id = session.get("frequency_recovery_session_id")
    raw_diagnostic = session.get("diagnostic_path")
    raw_parent = session.get("parent_path")
    if all(isinstance(value, str) and value for value in (
        raw_session_id,
        raw_diagnostic,
        raw_parent,
    )):
        session_diagnostic = Path(str(raw_diagnostic)).expanduser().resolve()
        session_parent = Path(str(raw_parent)).expanduser().resolve()
        if session_diagnostic.is_file() and session_parent.is_file():
            try:
                _, session_seed_records, _ = _frequency_seeds(
                    {
                        "error": {
                            "imaginary_frequency": {
                                "state_label": session.get("state_label"),
                                "diagnostic_json_path": str(session_diagnostic),
                            }
                        }
                    }
                )
                root_mode_index = int(
                    session_seed_records[0]["mode_index_zero_based"]
                )
            except (KeyError, RuntimeError, TypeError, ValueError):
                root_mode_index = -1
            recovery_identity = uuid.uuid5(
                uuid.NAMESPACE_URL,
                "|".join(
                    (
                        str(raw_session_id),
                        job.tag,
                        direction,
                        str(session.get("state_label") or ""),
                        "0",
                        file_sha256(session_diagnostic),
                        file_sha256(session_parent),
                    )
                ),
            ).hex[:20]
            for sign in ("plus", "minus"):
                if root_mode_index < 0:
                    continue
                branch_root = (
                    job_root
                    / "frequency_recovery"
                    / direction
                    / f"recovery_{recovery_identity}_round_00"
                    / f"mode_{root_mode_index:04d}_{sign}"
                )
                stage5_path = _canonical_paths(
                    branch_root, job.tag, direction
                )[5]
                if stage5_path.is_file():
                    stage_sets.append(
                        {"stage5": {"result_json": str(stage5_path.resolve())}}
                    )
    endpoints: Dict[str, FrequencyEscalationEndpoint] = {}
    for stages in stage_sets:
        raw_stage5 = stages.get("stage5")
        if not isinstance(raw_stage5, Mapping) or not isinstance(
            raw_stage5.get("result_json"), str
        ):
            continue
        stage5_path = Path(str(raw_stage5["result_json"])).expanduser().resolve()
        failed_result = _safe_load(stage5_path)
        branch_paths: Dict[int, Path] = {5: stage5_path}
        for number in (1, 2, 4):
            record = stages.get(f"stage{number}")
            if isinstance(record, Mapping) and isinstance(
                record.get("result_json"), str
            ):
                branch_paths[number] = Path(
                    str(record["result_json"])
                ).expanduser().resolve()
                expected_sha = record.get("result_sha256")
                if (
                    isinstance(expected_sha, str)
                    and (
                        not branch_paths[number].is_file()
                        or file_sha256(branch_paths[number]) != expected_sha
                    )
                ):
                    branch_paths.pop(number, None)
        recorded_stage5_sha = raw_stage5.get("result_sha256")
        if (
            isinstance(recorded_stage5_sha, str)
            and (
                not stage5_path.is_file()
                or file_sha256(stage5_path) != recorded_stage5_sha
            )
        ):
            continue
        try:
            branch_root = stage5_path.parents[3]
        except IndexError:
            continue
        canonical = _canonical_paths(branch_root, job.tag, direction)
        for number in (1, 2, 4):
            if number not in branch_paths and canonical[number].is_file():
                branch_paths[number] = canonical[number]
        stage4 = _safe_load(branch_paths[4]) if 4 in branch_paths else {}
        raw_stage2 = stage4.get("input_frontier_json")
        if 2 not in branch_paths and isinstance(raw_stage2, str):
            branch_paths[2] = Path(raw_stage2).expanduser().resolve()
        stage2 = _safe_load(branch_paths[2]) if 2 in branch_paths else {}
        raw_stage1 = stage2.get("input_opt_json")
        if 1 not in branch_paths and isinstance(raw_stage1, str):
            branch_paths[1] = Path(raw_stage1).expanduser().resolve()
        if any(number not in branch_paths for number in (1, 2, 4, 5)):
            continue
        endpoint = _frequency_endpoint_from_failure(
            job=job,
            trusted_job_root=job_root,
            direction=direction,
            branch_paths=branch_paths,
            failed_result=failed_result,
            allow_legacy_stage5_provenance=True,
        )
        if endpoint is not None:
            endpoints[endpoint.endpoint_id] = endpoint
    return sorted(endpoints.values(), key=lambda item: item.rank())


def _exact_hessian_proof(
    result_path: Path,
    *,
    output_dir: Path,
    endpoint: FrequencyEscalationEndpoint,
    protocol: Protocol,
) -> Optional[Dict[str, Any]]:
    """Authenticate the full SCF -> exact Hessian -> optimizer evidence chain."""

    result = _safe_load(result_path)
    optimization = result.get("geometry_optimization")
    initial = (
        optimization.get("initial_hessian")
        if isinstance(optimization, Mapping)
        else None
    )
    artifact = initial.get("artifact") if isinstance(initial, Mapping) else None
    recovery_start = result.get("geometry_optimization_start")
    context = initial.get("context") if isinstance(initial, Mapping) else None
    recovery = context.get("frequency_recovery") if isinstance(context, Mapping) else None
    scf_gate = (
        initial.get("scf_convergence_gate") if isinstance(initial, Mapping) else None
    )
    optimizer_transport = (
        initial.get("optimizer_transport_evidence")
        if isinstance(initial, Mapping)
        else None
    )
    hessian = initial.get("hessian") if isinstance(initial, Mapping) else None
    backend = hessian.get("backend") if isinstance(hessian, Mapping) else None
    validation = hessian.get("validation") if isinstance(hessian, Mapping) else None
    optimizer_scf_gate = (
        optimization.get("scf_convergence_gate")
        if isinstance(optimization, Mapping)
        else None
    )
    parent = _safe_load(endpoint.parent_path)
    state_key = "reference_state" if endpoint.affected_stage == 1 else "target_state"
    method_key = "method" if endpoint.affected_stage == 1 else "geometry_optimization_method"
    signature_key = (
        "method_signature"
        if endpoint.affected_stage == 1
        else "geometry_optimization_method_signature"
    )
    expected_state = parent.get(state_key)
    method = result.get(method_key)
    expected_method_signature = parent.get(signature_key)
    result_method_signature = result.get(signature_key)
    linked_stage5 = endpoint.seed_sign == "center"
    expected_initial_mode = (
        LINKED_INITIAL_HESSIAN_MODE
        if linked_stage5
        else EXACT_INITIAL_HESSIAN_MODE
    )
    expected_initial_policy = (
        LINKED_INITIAL_HESSIAN_POLICY_VERSION
        if linked_stage5
        else EXACT_INITIAL_HESSIAN_POLICY_VERSION
    )
    expected_scf_phase = (
        "linked_stage5_exact_hessian_source"
        if linked_stage5
        else "exact_initial_hessian"
    )
    source_artifact = (
        initial.get("source_artifact") if isinstance(initial, Mapping) else None
    )

    def integer(value: Any) -> Optional[int]:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    if not isinstance(expected_state, Mapping):
        return None
    expected_charge = integer(expected_state.get("charge"))
    expected_spin = integer(expected_state.get("spin"))
    if expected_charge is None or expected_spin is None:
        return None
    expected_phase = str(protocol.expected_run().thermal_phase).lower()
    attempt_identity = (
        str(context.get("calculation_attempt_identity") or "")
        if isinstance(context, Mapping)
        else ""
    )
    expected_attempt_token = hashlib.sha256(
        attempt_identity.encode("utf-8")
    ).hexdigest()[:16]
    if (
        result.get("status") != "success"
        or result.get("stage") != STAGE_NAME[endpoint.affected_stage]
        or result.get("tag") != parent.get("tag")
        or (
            endpoint.affected_stage == 4
            and result.get("direction") != parent.get("direction")
        )
        or not isinstance(initial, Mapping)
        or initial.get("requested") is not True
        or initial.get("prepared") is not True
        or initial.get("used") is not True
        or initial.get("mode") != expected_initial_mode
        or initial.get("policy_version") != expected_initial_policy
        or initial.get("starting_geometry_sha256")
        != endpoint.seed_geometry_sha256
        or integer(initial.get("charge")) != expected_charge
        or integer(initial.get("spin")) != expected_spin
        or initial.get("method_signature") != expected_method_signature
        or result_method_signature != expected_method_signature
        or not isinstance(method, Mapping)
        or _settings_signature(method) != expected_method_signature
        or str(method.get("xc") or "").lower() != protocol.opt_xc.lower()
        or str(method.get("basis") or "").lower() != protocol.opt_basis.lower()
        or str(method.get("solvent_model") or "").lower() != expected_phase
        or optimization.get("converged") is not True
        or not isinstance(context, Mapping)
        or context.get("stage") != STAGE_NAME[endpoint.affected_stage]
        or context.get("tag") != parent.get("tag")
        or context.get("state_label") != endpoint.state_label
        or context.get("state") != dict(expected_state)
        or context.get("method_signature") != expected_method_signature
        or context.get("starting_geometry_sha256")
        != endpoint.seed_geometry_sha256
        or not attempt_identity
        or result.get("geometry_attempt_id") != attempt_identity
        or context.get("calculation_attempt_token") != expected_attempt_token
        or not isinstance(recovery, Mapping)
        or recovery.get("diagnostic_json_sha256") != endpoint.diagnostic_sha256
        or recovery.get("seed_xyz_sha256") != endpoint.seed_sha256
        or recovery.get("parent_result_json_sha256") != endpoint.parent_sha256
        or recovery.get("selected_sign") != endpoint.seed_sign
        or (
            not linked_stage5
            and recovery.get("mode_index_zero_based")
            != endpoint.mode_index_zero_based
        )
        or not isinstance(recovery_start, Mapping)
        or recovery_start.get("diagnostic_json_sha256")
        != endpoint.diagnostic_sha256
        or recovery_start.get("seed_xyz_sha256") != endpoint.seed_sha256
        or recovery_start.get("parent_result_json_sha256")
        != endpoint.parent_sha256
        or recovery_start.get("selected_sign") != endpoint.seed_sign
        or (
            not linked_stage5
            and recovery_start.get("mode_index_zero_based")
            != endpoint.mode_index_zero_based
        )
        or not isinstance(scf_gate, Mapping)
        or scf_gate.get("converged") is not True
        or scf_gate.get("phase") != expected_scf_phase
        or scf_gate.get("hessian_evaluated_only_after_convergence") is not True
        or not isinstance(scf_gate.get("attempts"), list)
        or not scf_gate.get("attempts")
        or not any(
            isinstance(attempt, Mapping) and attempt.get("converged") is True
            for attempt in scf_gate.get("attempts", [])
        )
        or not isinstance(optimizer_transport, Mapping)
        or (integer(optimizer_transport.get("factory_calls")) or 0) < 1
        or (integer(optimizer_transport.get("kernel_calls")) or 0) < 1
        or not isinstance(hessian, Mapping)
        or not isinstance(backend, Mapping)
        or not isinstance(validation, Mapping)
        or backend.get("mode") != "mf_hessian_backend_component_fd_allowed"
        or backend.get("hessian_api") != "mf.Hessian().kernel"
        or backend.get("is_gpu_backend") is not True
        or backend.get("allowlist_match") is not True
        or backend.get("thermal_phase") != expected_phase
        or (
            expected_phase == "pcm"
            and str(backend.get("pcm_method") or "").lower()
            != protocol.pcm_method.lower()
        )
        or backend.get("project_numerical_hessian") is not False
        or backend.get("full_numerical_hessian") is not False
        or backend.get("finite_difference_fallback_allowed") is not False
        or not isinstance(artifact, Mapping)
        or artifact.get("immutable") is not True
        or not isinstance(artifact.get("path"), str)
        or not isinstance(artifact.get("sha256"), str)
        or artifact.get("format") != "geometric_cartesian_hessian_text"
        or artifact.get("units") != "hartree_per_bohr2"
    ):
        return None
    linked_source_proof: Optional[Dict[str, Any]] = None
    if linked_stage5:
        diagnostic = _safe_load(endpoint.diagnostic_path)
        diagnostic_array = diagnostic.get("diagnostic_array_artifact")
        if not isinstance(diagnostic_array, Mapping):
            return None
        raw_npz_path = diagnostic_array.get("path")
        raw_npz_sha = diagnostic_array.get("sha256")
        if not isinstance(raw_npz_path, str) or not isinstance(raw_npz_sha, str):
            return None
        diagnostic_npz = Path(raw_npz_path).expanduser().resolve()
        try:
            diagnostic_npz.relative_to(endpoint.diagnostic_path.parent)
        except ValueError:
            return None
        expected_source_state = {
            "charge": expected_charge,
            "spin": expected_spin,
        }
        if (
            not isinstance(source_artifact, Mapping)
            or source_artifact.get("diagnostic_json_path")
            != str(endpoint.diagnostic_path)
            or source_artifact.get("diagnostic_json_sha256")
            != endpoint.diagnostic_sha256
            or source_artifact.get("diagnostic_npz_path")
            != str(diagnostic_npz)
            or source_artifact.get("diagnostic_npz_sha256") != raw_npz_sha
            or source_artifact.get("array_name")
            != "hessian_hartree_per_bohr2"
            or source_artifact.get("source_geometry_sha256")
            != endpoint.seed_geometry_sha256
            or source_artifact.get("source_method_signature")
            != expected_method_signature
            or source_artifact.get("source_state") != expected_source_state
            or not diagnostic_npz.is_file()
            or file_sha256(diagnostic_npz) != raw_npz_sha
            or recovery.get("diagnostic_npz_path") != str(diagnostic_npz)
            or recovery.get("diagnostic_npz_sha256") != raw_npz_sha
            or recovery_start.get("diagnostic_npz_path")
            != str(diagnostic_npz)
            or recovery_start.get("diagnostic_npz_sha256") != raw_npz_sha
            or recovery.get("hessian_recomputed") is not False
            or recovery_start.get("hessian_recomputed") is not False
        ):
            return None
        linked_source_proof = {
            **dict(source_artifact),
            "diagnostic_npz_path": str(diagnostic_npz),
            "diagnostic_npz_sha256": file_sha256(diagnostic_npz),
        }
    evaluations = (
        optimizer_scf_gate.get("evaluations")
        if isinstance(optimizer_scf_gate, Mapping)
        else None
    )
    first_evaluation = evaluations[0] if isinstance(evaluations, list) and evaluations else None
    root_consistency = (
        first_evaluation.get("exact_initial_hessian_root_consistency")
        if isinstance(first_evaluation, Mapping)
        else None
    )
    try:
        energy_delta = float(root_consistency["absolute_energy_delta_hartree"])
        coordinate_delta = float(
            root_consistency["max_abs_coordinate_delta_angstrom"]
        )
    except (KeyError, TypeError, ValueError):
        return None
    if (
        not isinstance(first_evaluation, Mapping)
        or first_evaluation.get("evaluation") != 1
        or first_evaluation.get("scf_converged") is not True
        or first_evaluation.get("gradient_evaluated") is not True
        or not isinstance(root_consistency, Mapping)
        or root_consistency.get("reference_geometry_sha256")
        != endpoint.seed_geometry_sha256
        or root_consistency.get("first_gradient_geometry_sha256")
        != endpoint.seed_geometry_sha256
        or not math.isfinite(energy_delta)
        or energy_delta < 0.0
        or energy_delta > 1.0e-7
        or not math.isfinite(coordinate_delta)
        or coordinate_delta < 0.0
        or coordinate_delta > 1.0e-8
    ):
        return None
    capability_policy = backend.get("capability_policy")
    cpscf = backend.get("cpscf_runtime_controls")
    try:
        cpscf_conv_tol = float(cpscf["conv_tol_cpscf"])
        cpscf_level_shift = float(cpscf["level_shift"])
    except (KeyError, TypeError, ValueError):
        return None
    if (
        not isinstance(capability_policy, Mapping)
        or capability_policy.get("policy_id")
        != "bench_mf_hessian_internal_component_fd_v3"
        or capability_policy.get("hessian_api") != "mf.Hessian().kernel"
        or not isinstance(cpscf, Mapping)
        or not math.isfinite(cpscf_conv_tol)
        or abs(cpscf_conv_tol - 1.0e-8) > 1.0e-15
        or integer(cpscf.get("max_cycle")) != 100
        or not math.isfinite(cpscf_level_shift)
        or abs(cpscf_level_shift) > 1.0e-15
        or cpscf.get("conv_tol_owner") != "authenticated_scf_object"
        or cpscf.get("hessian_base_is_scf_object") is not True
        or integer(backend.get("auxbasis_response")) != 2
    ):
        return None
    try:
        relative_antisymmetry = float(
            validation["relative_antisymmetry_before_symmetrization"]
        )
    except (KeyError, TypeError, ValueError):
        return None
    if (
        not math.isfinite(relative_antisymmetry)
        or relative_antisymmetry < 0.0
        or relative_antisymmetry > float(protocol.max_hessian_antisymmetry)
    ):
        return None
    solvent_assembly = backend.get("solvent_hessian_assembly_evidence")
    if expected_phase != "gas":
        required_components = {"de_solute", "de_solvent"}
        if expected_phase == "smd":
            required_components.add("de_cds")
        assembly_components = (
            solvent_assembly.get("components")
            if isinstance(solvent_assembly, Mapping)
            else None
        )
        if (
            not isinstance(solvent_assembly, Mapping)
            or solvent_assembly.get("reconstructs_returned_hessian") is not True
            or not isinstance(assembly_components, list)
            or not all(isinstance(value, str) for value in assembly_components)
            or not required_components.issubset(set(assembly_components))
        ):
            return None
        try:
            assembly_residual = float(solvent_assembly["relative_residual"])
            assembly_limit = float(solvent_assembly["maximum_relative_residual"])
        except (KeyError, TypeError, ValueError):
            return None
        if (
            not math.isfinite(assembly_residual)
            or assembly_residual < 0.0
            or assembly_residual > assembly_limit
        ):
            return None

    method_dispersion = " ".join(
        str(method.get(key) or "") for key in ("xc", "disp", "dispersion")
    ).lower()
    d3_expected = "d3" in method_dispersion
    dispersion_active = backend.get("dispersion_active") is True
    if d3_expected and not dispersion_active:
        return None
    if dispersion_active:
        component_provenance = backend.get("component_provenance")
        d3_component = (
            component_provenance.get("d3_dispersion")
            if isinstance(component_provenance, Mapping)
            else None
        )
        if (
            backend.get("dispersion_family") != "d3"
            or not isinstance(d3_component, Mapping)
            or not isinstance(d3_component.get("backend_inclusion_evidence"), Mapping)
        ):
            return None
    artifact_path = Path(str(artifact["path"])).expanduser().resolve()
    try:
        artifact_relative = artifact_path.relative_to(output_dir.expanduser().resolve())
    except ValueError:
        return None
    if (
        "hessian" not in {part.lower() for part in artifact_relative.parts}
        or not artifact_path.is_file()
        or file_sha256(artifact_path) != artifact.get("sha256")
        or not artifact_path.name.endswith(".exact_initial_hessian.txt")
        or endpoint.seed_geometry_sha256[:16] not in artifact_path.name
        or str(expected_method_signature)[:16] not in artifact_path.name
        or expected_attempt_token not in artifact_path.name
    ):
        return None
    try:
        _, natm = _xyz_geometry_identity(endpoint.seed_path)
        expected_shape = [3 * natm, 3 * natm]
        if artifact.get("shape") != expected_shape:
            return None
        rows = [
            line.split()
            for line in artifact_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) != expected_shape[0] or any(
            len(row) != expected_shape[1] for row in rows
        ):
            return None
        if not all(
            math.isfinite(float(value)) for row in rows for value in row
        ):
            return None
    except (OSError, UnicodeError, TypeError, ValueError):
        return None
    return {
        "policy_version": expected_initial_policy,
        "mode": expected_initial_mode,
        "prepared": True,
        "starting_geometry_sha256": initial["starting_geometry_sha256"],
        "seed_xyz_sha256": endpoint.seed_sha256,
        "state_label": endpoint.state_label,
        "state": {"charge": expected_charge, "spin": expected_spin},
        "method_signature": expected_method_signature,
        "scf_convergence_gate": {
            "converged": True,
            "hessian_evaluated_only_after_convergence": True,
        },
        "optimizer_transport_evidence": {
            "factory_calls": int(optimizer_transport["factory_calls"]),
            "kernel_calls": int(optimizer_transport["kernel_calls"]),
        },
        "root_consistency_gate": {
            "absolute_energy_delta_hartree": energy_delta,
            "max_abs_coordinate_delta_angstrom": coordinate_delta,
            "reference_geometry_sha256": endpoint.seed_geometry_sha256,
            "first_gradient_geometry_sha256": endpoint.seed_geometry_sha256,
        },
        "hessian_backend": {
            "mode": backend["mode"],
            "hessian_api": backend["hessian_api"],
            "thermal_phase": backend["thermal_phase"],
            "pcm_method": backend.get("pcm_method"),
            "allowlist_match": True,
            "capability_policy_id": capability_policy["policy_id"],
            "cpscf_runtime_controls": dict(cpscf),
            "dispersion_active": dispersion_active,
            "dispersion_family": backend.get("dispersion_family"),
            "solvent_hessian_assembly_evidence": (
                dict(solvent_assembly)
                if isinstance(solvent_assembly, Mapping)
                else None
            ),
        },
        **(
            {"source_artifact": linked_source_proof}
            if linked_source_proof is not None
            else {}
        ),
        "artifact": {
            **dict(artifact),
            "path": str(artifact_path),
            "sha256": file_sha256(artifact_path),
        },
    }


def _run_exact_hessian_escalation(
    *,
    job: WorkflowJob,
    job_root: Path,
    direction: str,
    endpoint: FrequencyEscalationEndpoint,
    protocol: Protocol,
    run_id: str,
    retry_policy: RetryPolicy,
    admission: Optional[GpuAdmissionController],
    job_lock_fd: Optional[int],
    session_path: Path,
    session_id: str,
    tree_budget: FrequencyCorrectionLedger,
) -> Optional[Dict[int, Path]]:
    """Decode/resume the legacy v2 one-shot exact-Hessian branch."""

    session = _safe_load(session_path)
    exact_limit = int(session.get("exact_hessian_correction_budget", 0))
    exact_used = int(session.get("exact_hessian_corrections_used", 0))
    exact_status = str(session.get("exact_hessian_status") or "not_started")
    if exact_limit < 1 or exact_used not in {0, 1}:
        return None
    if exact_used >= exact_limit and exact_status != "running":
        return None
    if tree_budget.used != tree_budget.limit:
        raise RuntimeError("exact-Hessian escalation requires exhausted displacement budget")
    exact_root = (
        job_root
        / "frequency_recovery"
        / direction
        / f"recovery_{session_id[:20]}_exact_hessian"
        / f"mode_{endpoint.mode_index_zero_based:04d}_{endpoint.seed_sign}"
    )
    branch_paths = _canonical_paths(exact_root, job.tag, direction)
    if endpoint.affected_stage == 4:
        branch_paths[1] = endpoint.stage_paths[1]
        branch_paths[2] = endpoint.stage_paths[2]
    parent_snapshot = _snapshot_parent(
        endpoint.parent_path,
        exact_root / "provenance",
        f"stage{endpoint.affected_stage}",
    )
    if (
        file_sha256(endpoint.parent_path) != endpoint.parent_sha256
        or file_sha256(parent_snapshot) != endpoint.parent_sha256
        or file_sha256(endpoint.diagnostic_path) != endpoint.diagnostic_sha256
        or file_sha256(endpoint.seed_path) != endpoint.seed_sha256
    ):
        raise RuntimeError("exact-Hessian endpoint changed before it was scheduled")
    resumed = exact_used == 1 and exact_status == "running"
    raw_endpoint_selection = session.get("exact_hessian_endpoint_selection")
    endpoint_selection = (
        dict(raw_endpoint_selection)
        if isinstance(raw_endpoint_selection, Mapping)
        else _select_frequency_endpoint([endpoint])[1]
    )
    plan = {
        "endpoint": endpoint.to_dict(),
        "endpoint_rank": list(endpoint.rank()),
        "endpoint_selection": endpoint_selection,
        "branch_root": str(exact_root.resolve()),
        "parent_snapshot_path": str(parent_snapshot.resolve()),
        "parent_snapshot_sha256": file_sha256(parent_snapshot),
        "optimizer_flag": "--optimizer-exact-initial-hessian",
        "seed_selection_policy": (
            "positive_orientation_of_most_negative_terminal_mode; "
            "normal-mode_sign_is_arbitrary"
        ),
        "selected_seed_orientation": endpoint.seed_sign,
        "normal_mode_sign_semantics": "arbitrary_orientation",
    }
    if resumed:
        persisted_plan = session.get("exact_hessian_plan")
        if not isinstance(persisted_plan, Mapping) or dict(persisted_plan) != plan:
            raise RuntimeError("durable exact-Hessian plan no longer matches its inputs")
    else:
        if exact_used != 0 or exact_status not in {"not_started", "eligible"}:
            return None
        _atomic_json(
            session_path,
            {
                **dict(session),
                "status": "running",
                "frequency_recovery_policy_version": FREQUENCY_RECOVERY_POLICY_VERSION,
                "exact_hessian_corrections_used": 1,
                "exact_hessian_status": "running",
                "exact_hessian_endpoint_id": endpoint.endpoint_id,
                "exact_hessian_endpoint_selection": endpoint_selection,
                "exact_hessian_plan": plan,
                "exact_hessian_started_at": time.time(),
                "updated_at": time.time(),
            },
        )
    recovery_args = [
        "--frequency-recovery-diagnostic-json",
        str(endpoint.diagnostic_path),
        "--frequency-recovery-seed-xyz",
        str(endpoint.seed_path),
        "--frequency-recovery-parent-json",
        str(parent_snapshot),
        "--optimizer-exact-initial-hessian",
    ]
    executor = StageExecutor(
        job=job,
        job_root=exact_root,
        protocol=protocol,
        force=0 if resumed else 1,
        run_id=f"{run_id}:{job.tag}:{direction}:frequency-exact-hessian",
        retry_policy=retry_policy,
        dry_run=False,
        admission=admission,
        frequency_correction_ledger=tree_budget,
        frequency_root_sign_context=endpoint.seed_sign,
        job_lock_fd=job_lock_fd,
    )
    sequence = [1, 2, 4, 5] if endpoint.affected_stage == 1 else [4, 5]
    stage_outcomes: Dict[str, Any] = {}
    proof: Optional[Dict[str, Any]] = None
    failure_reason: Optional[str] = None
    for number in sequence:
        extra = recovery_args if number == endpoint.affected_stage else ()
        request = _stage_request(
            job=job,
            job_root=exact_root,
            paths=branch_paths,
            stage=number,
            direction=direction,
            protocol=protocol,
            extra_args=extra,
            extra_input_artifacts=(
                (
                    _artifact(
                        endpoint.diagnostic_path,
                        "exact_hessian_frequency_diagnostic",
                    ),
                    _artifact(endpoint.seed_path, "exact_hessian_displaced_seed"),
                    _artifact(parent_snapshot, "exact_hessian_parent"),
                )
                if number == endpoint.affected_stage
                else ()
            ),
        )
        outcome = executor.run(request, branch_paths)
        stage_outcomes[f"stage{number}"] = {
            "status": outcome.status,
            "result_json": str(request.result_json.resolve()),
            "result_sha256": (
                file_sha256(request.result_json)
                if request.result_json.is_file()
                else None
            ),
            "decision": outcome.decision,
        }
        if (
            number == 5
            and endpoint.affected_stage == 1
            and outcome.status in {"frequency_recovery_required", "exhausted"}
            and proof is not None
        ):
            partial_binding = _authenticated_reference_partial_success(
                failed_result=outcome.result,
                failed_stage5_path=request.result_json,
                selected=branch_paths,
                job=job,
                source_direction=direction,
                protocol=protocol,
                trusted_job_root=job_root,
            )
            if partial_binding is not None:
                exact_record = {
                    "status": "success",
                    "minimum_validated": True,
                    "affected_stage": 1,
                    "source_direction": direction,
                    "endpoint_id": endpoint.endpoint_id,
                    "seed_sha256": endpoint.seed_sha256,
                    "seed_geometry_sha256": endpoint.seed_geometry_sha256,
                    "seed_orientation": endpoint.seed_sign,
                    "endpoint_rank": list(endpoint.rank()),
                    "endpoint": endpoint.to_dict(),
                    "proof": proof,
                }
                reference_safety = {
                    "frequency_recovery_session_id": session_id,
                    "frequency_recovery_source_attempt_id": session.get(
                        "source_attempt_id"
                    ),
                    "frequency_recovery_action_id": session.get("action_id"),
                    "frequency_recovery_diagnostic_sha256": (
                        endpoint.diagnostic_sha256
                    ),
                    "selected_mode_index_zero_based": (
                        endpoint.mode_index_zero_based
                    ),
                    "selected_sign": endpoint.seed_sign,
                    "frequency_recovery_round": session.get(
                        "max_frequency_recovery_rounds", 3
                    ),
                    "max_frequency_recovery_rounds": session.get(
                        "max_frequency_recovery_rounds", 3
                    ),
                    "frequency_tree_correction_budget": tree_budget.limit,
                    "frequency_tree_corrections_used": tree_budget.used,
                    "exact_hessian_correction_budget": exact_limit,
                    "exact_hessian_corrections_used": 1,
                    "exact_hessian_status": "success",
                    "exact_hessian_endpoint_id": endpoint.endpoint_id,
                    "exact_hessian_seed_sha256": endpoint.seed_sha256,
                    "exact_hessian_seed_geometry_sha256": (
                        endpoint.seed_geometry_sha256
                    ),
                    "exact_hessian_endpoint": endpoint.to_dict(),
                    "exact_hessian_endpoint_rank": list(endpoint.rank()),
                    "exact_hessian_endpoint_selection": endpoint_selection,
                    "exact_hessian_seed_orientation": endpoint.seed_sign,
                    "exact_hessian_source_direction": direction,
                    "exact_hessian_recoveries": {"1": exact_record},
                    "exact_hessian_proof": proof,
                    "minimum_validated": True,
                    "both_signs_succeeded": False,
                    "partial_sign_success": False,
                    "minimum_not_guaranteed": False,
                    "sign_outcomes": session.get("sign_outcomes", {}),
                }
                _publish_pending_common_reference(
                    job=job,
                    job_root=job_root,
                    source_direction=direction,
                    selected=branch_paths,
                    session_path=session_path,
                    session_id=session_id,
                    partial_binding=partial_binding,
                    reference_safety=reference_safety,
                    protocol=protocol,
                    session_updates={
                        "exact_hessian_status": "success",
                        "exact_hessian_proof": proof,
                        "exact_hessian_recoveries": {"1": exact_record},
                        "exact_hessian_stage_outcomes": stage_outcomes,
                        "minimum_validated": True,
                    },
                )
                return None
        if outcome.status not in {"success", "skipped_current"}:
            failure_reason = f"stage{number}_{outcome.status}"
            break
        if number == endpoint.affected_stage:
            proof = _exact_hessian_proof(
                request.result_json,
                output_dir=request.output_dir,
                endpoint=endpoint,
                protocol=protocol,
            )
            if proof is None:
                failure_reason = "exact_initial_hessian_proof_missing_or_corrupt"
                break
    if failure_reason is not None:
        current = _safe_load(session_path)
        _atomic_json(
            session_path,
            {
                **dict(current),
                "status": "failed",
                "exact_hessian_status": "failed",
                "exact_hessian_failure_reason": failure_reason,
                "exact_hessian_stage_outcomes": stage_outcomes,
                "frequency_tree_corrections_used": tree_budget.used,
                "completed_at": time.time(),
            },
        )
        return None
    stage5 = _safe_load(branch_paths[5])
    try:
        score, score_model = _frequency_candidate_score(
            stage5,
            state_label=endpoint.state_label,
            thermal_model=protocol.thermal_model,
        )
    except (RuntimeError, TypeError, ValueError) as exc:
        current = _safe_load(session_path)
        _atomic_json(
            session_path,
            {
                **dict(current),
                "status": "failed",
                "exact_hessian_status": "failed",
                "exact_hessian_failure_reason": (
                    f"stage5_positive_gate_result_invalid:{type(exc).__name__}:{exc}"
                ),
                "exact_hessian_stage_outcomes": stage_outcomes,
                "completed_at": time.time(),
            },
        )
        return None
    pointer_payload = {
        "schema_version": 1,
        "status": "selected_frequency_recovery",
        "tag": job.tag,
        "direction": direction,
        "frequency_recovery_session_id": session_id,
        "frequency_recovery_source_attempt_id": session.get("source_attempt_id"),
        "frequency_recovery_action_id": session.get("action_id"),
        "frequency_recovery_diagnostic_sha256": endpoint.diagnostic_sha256,
        "selection_policy": (
            "target_progress_first_then_same_state_least_absolute_nonpositive_"
            "frequency_then_one_fresh_same_method_exact_initial_hessian_then_"
            "positive_frequency_gate"
        ),
        "state_label": endpoint.state_label,
        "selected_mode_index_zero_based": endpoint.mode_index_zero_based,
        "selected_sign": endpoint.seed_sign,
        "selection_thermal_model": score_model,
        "selected_state_gibbs_hartree": score,
        "frequency_recovery_round": session.get("max_frequency_recovery_rounds", 3),
        "max_frequency_recovery_rounds": session.get(
            "max_frequency_recovery_rounds", 3
        ),
        "frequency_tree_correction_budget": tree_budget.limit,
        "frequency_tree_corrections_used": tree_budget.used,
        "exact_hessian_correction_budget": exact_limit,
        "exact_hessian_corrections_used": 1,
        "exact_hessian_status": "success",
        "exact_hessian_endpoint_id": endpoint.endpoint_id,
        "exact_hessian_seed_sha256": endpoint.seed_sha256,
        "exact_hessian_seed_geometry_sha256": endpoint.seed_geometry_sha256,
        "exact_hessian_endpoint": endpoint.to_dict(),
        "exact_hessian_endpoint_rank": list(endpoint.rank()),
        "exact_hessian_endpoint_selection": endpoint_selection,
        "exact_hessian_seed_orientation": endpoint.seed_sign,
        "exact_hessian_source_direction": direction,
        "exact_hessian_recoveries": {
            str(endpoint.affected_stage): {
                "status": "success",
                "minimum_validated": True,
                "affected_stage": endpoint.affected_stage,
                "source_direction": direction,
                "endpoint_id": endpoint.endpoint_id,
                "seed_sha256": endpoint.seed_sha256,
                "seed_geometry_sha256": endpoint.seed_geometry_sha256,
                "seed_orientation": endpoint.seed_sign,
                "endpoint_rank": list(endpoint.rank()),
                "endpoint": endpoint.to_dict(),
                "proof": proof,
            }
        },
        "minimum_validated": True,
        "minimum_validation_scope": (
            "harmonic_local_minimum_for_the_selected_state_and_geometry; "
            "not_a_global_conformer_minimum_claim"
        ),
        "both_signs_succeeded": False,
        "partial_sign_success": False,
        "minimum_not_guaranteed": False,
        "exact_hessian_proof": proof,
        "sign_outcomes": session.get("sign_outcomes", {}),
        "stage_result_paths": {
            str(number): str(branch_paths[number]) for number in (1, 2, 4, 5)
        },
        "stage_result_sha256": {
            str(number): file_sha256(branch_paths[number])
            for number in (1, 2, 4, 5)
        },
    }
    inherited_reference_safety = _authenticated_reference_safety_for_paths(
        job_root=job_root,
        job=job,
        direction=direction,
        protocol=protocol,
        expected_paths=branch_paths,
    )
    pointer_payload = {
        **pointer_payload,
        **_merge_frequency_pointer_safety(
            pointer_payload, inherited_reference_safety
        ),
    }
    if endpoint.state_label == "reference_q":
        _publish_full_common_reference(
            job=job,
            job_root=job_root,
            source_direction=direction,
            selected=branch_paths,
            source_payload=pointer_payload,
            session_path=session_path,
            session_id=session_id,
            protocol=protocol,
            session_updates={
                "exact_hessian_status": "success",
                "exact_hessian_proof": proof,
                "exact_hessian_stage_outcomes": stage_outcomes,
                "minimum_validated": True,
            },
        )
    else:
        _atomic_json(
            job_root / "pipeline" / f"active_paths.{direction}.json",
            pointer_payload,
        )
        current = _safe_load(session_path)
        _atomic_json(
            session_path,
            {
                **dict(current),
                "status": "success",
                "exact_hessian_status": "success",
                "exact_hessian_proof": proof,
                "exact_hessian_stage_outcomes": stage_outcomes,
                "minimum_validated": True,
                "stage_result_paths": pointer_payload["stage_result_paths"],
                "stage_result_sha256": pointer_payload["stage_result_sha256"],
                "completed_at": time.time(),
            },
        )
    return dict(branch_paths)


def _linked_hessian_budget_basis(
    *,
    protocol: Protocol,
    retry_policy: RetryPolicy,
    correction_snapshot: Mapping[str, Any],
) -> Dict[str, int]:
    """Bound one LIBE cycle lineage by every configured retry ceiling."""

    def count(key: str) -> int:
        value = correction_snapshot.get(key, 0)
        return (
            int(value)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
            else 0
        )

    protocol_limit = max(0, min(10, int(protocol.frequency_exact_hessian_max)))
    handler_before = count("handler_used_before_action")
    total_before = count("total_used_before_action")
    handler_limit = int(
        retry_policy.handler_budgets.get("FrequencyFlatteningHandler", 0)
    )
    action_limit = int(
        retry_policy.action_budgets.get(
            "FrequencyFlatteningHandler:frequency_flatten_with_exact_hessian",
            protocol_limit,
        )
    )
    handler_remaining = max(0, handler_limit - handler_before)
    total_remaining = max(
        0, int(retry_policy.max_total_corrections) - total_before
    )
    effective = min(
        protocol_limit,
        max(0, action_limit),
        handler_remaining,
        total_remaining,
    )
    return {
        "protocol_limit": protocol_limit,
        "exact_action_limit": max(0, action_limit),
        "handler_used_before_lineage": handler_before,
        "handler_remaining": handler_remaining,
        "total_used_before_lineage": total_before,
        "total_remaining": total_remaining,
        "effective_limit": max(0, effective),
    }


def _update_linked_cycle_record(
    session_path: Path,
    *,
    session_id: str,
    cycle_index: int,
    record_updates: Mapping[str, Any],
    session_updates: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Atomically update exactly one already-charged linked-Hessian cycle."""

    session = _safe_load(session_path)
    if (
        session.get("schema_version") != 2
        or session.get("frequency_recovery_session_id") != session_id
    ):
        raise RuntimeError("linked-Hessian session identity changed")
    raw_records = session.get("linked_hessian_cycle_records")
    if not isinstance(raw_records, list) or not 0 <= cycle_index < len(raw_records):
        raise RuntimeError("linked-Hessian cycle ledger is malformed")
    record = raw_records[cycle_index]
    if (
        not isinstance(record, Mapping)
        or record.get("cycle_index") != cycle_index
    ):
        raise RuntimeError("linked-Hessian cycle identity changed")
    records = [dict(item) for item in raw_records]
    records[cycle_index] = {**dict(record), **dict(record_updates)}
    updated = {
        **dict(session),
        **dict(session_updates or {}),
        "linked_hessian_cycle_records": records,
        "updated_at": time.time(),
    }
    _atomic_json(session_path, updated)
    return updated


def _libe_frequency_recovery(
    *,
    job: WorkflowJob,
    job_root: Path,
    direction: str,
    base_paths: Mapping[int, Path],
    failed: StageOutcome,
    protocol: Protocol,
    force: int,
    run_id: str,
    retry_policy: RetryPolicy,
    dry_run: bool,
    admission: Optional[GpuAdmissionController],
    job_lock_fd: Optional[int],
    selection_metadata: Optional[Dict[str, Any]],
) -> Optional[Dict[int, Path]]:
    """Run/resume sequential Stage5-Hessian -> OPT -> FREQ cycles.

    Each failed frequency gate supplies the exact center Hessian and center XYZ
    for the next cycle.  A cycle is charged before launching any subprocess;
    FORCE=0 may resume only that immutable running plan and never gains a free
    calculation after a crash.
    """

    if dry_run:
        return None
    initial_endpoint = _frequency_endpoint_from_failure(
        job=job,
        trusted_job_root=job_root,
        direction=direction,
        branch_paths=base_paths,
        failed_result=failed.result,
        linked_center=True,
    )
    if initial_endpoint is None:
        raise RuntimeError(
            "LIBE recovery requires an authenticated Stage-5 center Hessian"
        )
    decision = failed.decision if isinstance(failed.decision, Mapping) else {}
    raw_snapshot = decision.get("correction_budget_snapshot")
    correction_snapshot = (
        raw_snapshot if isinstance(raw_snapshot, Mapping) else {}
    )
    budget = _linked_hessian_budget_basis(
        protocol=protocol,
        retry_policy=retry_policy,
        correction_snapshot=correction_snapshot,
    )
    cycle_limit = int(budget["effective_limit"])
    if cycle_limit < 1:
        return None

    source_attempt_id = str(decision.get("source_attempt_id") or "unbound-source")
    raw_action = decision.get("action")
    action_id = (
        failed.action.action_id
        if failed.action is not None
        else str(raw_action.get("action_id") or "unbound-action")
        if isinstance(raw_action, Mapping)
        else "unbound-action"
    )
    session_id = uuid.uuid5(
        uuid.NAMESPACE_URL,
        "|".join(
            (
                FREQUENCY_RECOVERY_POLICY_VERSION,
                job.tag,
                direction,
                initial_endpoint.state_label,
                source_attempt_id,
                action_id,
                initial_endpoint.diagnostic_sha256,
                initial_endpoint.parent_sha256,
                run_id if force == 1 else "force-zero-lineage",
            )
        ),
    ).hex
    session_root = job_root / "pipeline" / "frequency_recovery_sessions"
    session_path = session_root / f"session_{session_id}.json"

    # V2 displacement sessions cannot be interpreted as linked-Hessian cycle
    # ledgers.  Preserve successful active pointers, but retire every matching
    # non-success session rather than guessing at a resume point.
    active_pointer = _safe_load(
        job_root / "pipeline" / f"active_paths.{direction}.json"
    )
    active_pointer_session_id = (
        active_pointer.get("frequency_recovery_session_id")
        if (
            active_pointer.get("status") == "selected_frequency_recovery"
            and active_pointer.get("tag") == job.tag
            and active_pointer.get("direction") == direction
            and isinstance(
                active_pointer.get("frequency_recovery_session_id"), str
            )
            and active_pointer.get("frequency_recovery_session_id")
        )
        else None
    )
    resumable_statuses = {
        "running",
        "pending_linked_pointer_publication",
        "pending_pointer_publication",
        "pending_target_frequency_recovery",
    }
    deterministic_current: List[Tuple[Path, Mapping[str, Any]]] = []
    active_success: List[Tuple[Path, Mapping[str, Any]]] = []
    resumable_current: List[Tuple[Path, Mapping[str, Any]]] = []
    if force == 0 and session_root.is_dir():
        for candidate_path in sorted(session_root.glob("session_*.json")):
            candidate = _safe_load(candidate_path)
            if not (
                candidate.get("tag") == job.tag
                and candidate.get("direction") == direction
                and candidate.get("state_label") == initial_endpoint.state_label
                and candidate.get("diagnostic_sha256")
                == initial_endpoint.diagnostic_sha256
                and candidate.get("parent_sha256") == initial_endpoint.parent_sha256
            ):
                continue
            if (
                candidate.get("schema_version") == 2
                and candidate.get("frequency_recovery_policy_version")
                == FREQUENCY_RECOVERY_POLICY_VERSION
            ):
                candidate_id = candidate.get("frequency_recovery_session_id")
                if candidate_id == session_id:
                    deterministic_current.append((candidate_path, candidate))
                if (
                    candidate.get("status") == "success"
                    and active_pointer_session_id is not None
                    and candidate_id == active_pointer_session_id
                ):
                    active_success.append((candidate_path, candidate))
                elif candidate.get("status") in resumable_statuses:
                    resumable_current.append((candidate_path, candidate))
                continue
            if candidate.get("status") != "success":
                _atomic_json(
                    candidate_path,
                    {
                        **dict(candidate),
                        "status": "superseded_by_frequency_policy_v3",
                        "superseded_by_policy_version": (
                            FREQUENCY_RECOVERY_POLICY_VERSION
                        ),
                        "superseded_at": time.time(),
                    },
                )
    # The active selection wins over an unrelated interrupted
    # attempt.  Without one, exactly one resumable session may be continued.
    # The deterministic terminal session is retained only as a fail-closed
    # record; unrelated historical terminal sessions are deliberately ignored.
    if (
        len(active_success) > 1
        or len(resumable_current) > 1
        or len(deterministic_current) > 1
    ):
        raise RuntimeError(
            "multiple live LIBE sessions match one immutable frequency failure"
        )
    matching_current = (
        active_success
        if active_success
        else resumable_current
        if resumable_current
        else deterministic_current
    )
    if len(matching_current) > 1:
        raise RuntimeError(
            "multiple live LIBE sessions match one immutable frequency failure"
        )
    if matching_current:
        session_path, session = matching_current[0]
        raw_id = session.get("frequency_recovery_session_id")
        if not isinstance(raw_id, str) or not raw_id:
            raise RuntimeError("matched LIBE session has no identity")
        if session_path != session_root / f"session_{raw_id}.json":
            raise RuntimeError("matched LIBE session path is noncanonical")
        session_id = raw_id
    else:
        session = _safe_load(session_path)

    if session:
        if (
            session.get("schema_version") != 2
            or session.get("frequency_recovery_session_id") != session_id
            or session.get("frequency_recovery_policy_version")
            != FREQUENCY_RECOVERY_POLICY_VERSION
            or session.get("tag") != job.tag
            or session.get("direction") != direction
            or session.get("diagnostic_sha256")
            != initial_endpoint.diagnostic_sha256
            or session.get("parent_sha256") != initial_endpoint.parent_sha256
        ):
            raise RuntimeError("LIBE frequency session identity is corrupt")
        if session.get("status") == "pending_linked_pointer_publication":
            pending = session.get("pending_active_pointer_payload")
            if not isinstance(pending, Mapping):
                raise RuntimeError("pending LIBE pointer payload is missing")
            raw_paths = pending.get("stage_result_paths")
            raw_hashes = pending.get("stage_result_sha256")
            if not isinstance(raw_paths, Mapping) or not isinstance(
                raw_hashes, Mapping
            ):
                raise RuntimeError("pending LIBE pointer artifact map is missing")
            pending_paths: Dict[int, Path] = {}
            for number in (1, 2, 4, 5):
                bound = _trusted_hashed_path(
                    raw_paths.get(str(number)),
                    raw_hashes.get(str(number)),
                    trusted_root=job_root,
                )
                if bound is None:
                    raise RuntimeError("pending LIBE pointer artifact changed")
                pending_paths[number] = bound
            if pending.get("state_label") == "reference_q":
                _publish_full_common_reference(
                    job=job,
                    job_root=job_root,
                    source_direction=direction,
                    selected=pending_paths,
                    source_payload=pending,
                    session_path=session_path,
                    session_id=session_id,
                    protocol=protocol,
                    session_updates={
                        "exact_hessian_status": "success",
                        "minimum_validated": True,
                    },
                )
            else:
                if not (
                    _top_level_exact_hessian_proof_valid(
                        pending,
                        selected=pending_paths,
                        job_root=job_root,
                        job=job,
                        direction=direction,
                        protocol=protocol,
                    )
                    and _exact_hessian_recoveries_valid(
                        pending,
                        selected=pending_paths,
                        job_root=job_root,
                        job=job,
                        direction=direction,
                        protocol=protocol,
                    )
                ):
                    raise RuntimeError("pending LIBE pointer proof is invalid")
                _atomic_json(
                    job_root / "pipeline" / f"active_paths.{direction}.json",
                    pending,
                )
                current_pending = _safe_load(session_path)
                _atomic_json(
                    session_path,
                    {
                        **dict(current_pending),
                        "status": "success",
                        "pending_linked_pointer_publication_complete": True,
                        "completed_at": time.time(),
                    },
                )
            session = _safe_load(session_path)
        pointer = _safe_load(
            job_root / "pipeline" / f"active_paths.{direction}.json"
        )
        if (
            session.get("status") == "success"
            and pointer.get("status") == "selected_frequency_recovery"
            and pointer.get("frequency_recovery_session_id") == session_id
        ):
            selected_existing = _active_paths(
                job_root,
                job.tag,
                direction,
                force=0,
                job=job,
                protocol=protocol,
            )
            canonical = _canonical_paths(job_root, job.tag, direction)
            if any(
                selected_existing[number] != canonical[number]
                for number in (1, 2, 4, 5)
            ):
                if selection_metadata is not None:
                    selection_metadata.update(_frequency_pointer_safety(pointer))
                return selected_existing
        if session.get("status") not in {"running"}:
            return None
        recorded_limit = session.get("linked_hessian_cycle_limit")
        if (
            isinstance(recorded_limit, bool)
            or not isinstance(recorded_limit, int)
            or not 1 <= recorded_limit <= 10
        ):
            raise RuntimeError("LIBE cycle limit is corrupt")
        cycle_limit = recorded_limit
    else:
        session = {
            "schema_version": 2,
            "status": "running",
            "frequency_recovery_session_id": session_id,
            "frequency_recovery_policy_version": FREQUENCY_RECOVERY_POLICY_VERSION,
            "tag": job.tag,
            "direction": direction,
            "state_label": initial_endpoint.state_label,
            "source_attempt_id": source_attempt_id,
            "action_id": action_id,
            "diagnostic_path": str(initial_endpoint.diagnostic_path),
            "diagnostic_sha256": initial_endpoint.diagnostic_sha256,
            "parent_path": str(initial_endpoint.parent_path),
            "parent_sha256": initial_endpoint.parent_sha256,
            "linked_hessian_budget_basis": budget,
            "linked_hessian_cycle_limit": cycle_limit,
            "linked_hessian_cycles_used": 0,
            "linked_hessian_cycle_records": [],
            # Backward-compatible aliases used by collectors/pointer safety.
            "frequency_tree_correction_budget": 0,
            "frequency_tree_corrections_used": 0,
            "exact_hessian_correction_budget": cycle_limit,
            "exact_hessian_corrections_used": 0,
            "exact_hessian_status": "not_started",
            "next_linked_hessian_endpoint": initial_endpoint.to_dict(),
            "originating_run_id": run_id,
            "force_mode": force,
            "started_at": time.time(),
        }
        _atomic_json(session_path, session)

    while True:
        session = _safe_load(session_path)
        used = session.get("linked_hessian_cycles_used")
        records = session.get("linked_hessian_cycle_records")
        if (
            isinstance(used, bool)
            or not isinstance(used, int)
            or not isinstance(records, list)
            or used != len(records)
            or not 0 <= used <= cycle_limit
        ):
            raise RuntimeError("LIBE cycle ledger count is corrupt")

        # success_reference_state_only is the intentional crash window between
        # committing the proved cycle and publishing the common-reference
        # pointer transaction.  Re-enter the immutable cycle plan to finish it.
        resumed = bool(
            records
            and records[-1].get("status")
            in {"running", "success_reference_state_only"}
        )
        if resumed:
            cycle_index = used - 1
            cycle_record = records[-1]
            raw_endpoint = cycle_record.get("endpoint")
        else:
            if used >= cycle_limit:
                _atomic_json(
                    session_path,
                    {
                        **dict(session),
                        "status": "exhausted",
                        "exact_hessian_status": "exhausted",
                        "completed_at": time.time(),
                    },
                )
                return None
            cycle_index = used
            raw_endpoint = session.get("next_linked_hessian_endpoint")
        endpoint = (
            _frequency_endpoint_from_record(
                raw_endpoint,
                trusted_job_root=job_root,
                job=job,
                direction=direction,
            )
            if isinstance(raw_endpoint, Mapping)
            else None
        )
        if endpoint is None or endpoint.seed_sign != "center":
            raise RuntimeError("LIBE cycle endpoint no longer authenticates")

        cycle_root = (
            job_root
            / "frequency_recovery"
            / direction
            / f"recovery_{session_id[:20]}_libe"
            / f"cycle_{cycle_index + 1:02d}"
        )
        branch_paths = _canonical_paths(cycle_root, job.tag, direction)
        if endpoint.affected_stage == 4:
            branch_paths[1] = endpoint.stage_paths[1]
            branch_paths[2] = endpoint.stage_paths[2]
        parent_snapshot = _snapshot_parent(
            endpoint.parent_path,
            cycle_root / "provenance",
            f"stage{endpoint.affected_stage}",
        )
        plan = {
            "cycle_index": cycle_index,
            "endpoint": endpoint.to_dict(),
            "branch_root": str(cycle_root.resolve()),
            "parent_snapshot_path": str(parent_snapshot.resolve()),
            "parent_snapshot_sha256": file_sha256(parent_snapshot),
            "optimizer_flag": "--optimizer-exact-initial-hessian",
            "seed_selection_policy": "authenticated_stage5_hessian_center",
            "selected_seed_orientation": "center",
        }
        if resumed:
            persisted_plan = {
                key: cycle_record.get(key) for key in plan
            }
            if persisted_plan != plan:
                raise RuntimeError("durable LIBE cycle plan changed")
        else:
            cycle_record = {
                **plan,
                "status": "running",
                "started_at": time.time(),
            }
            _atomic_json(
                session_path,
                {
                    **dict(session),
                    "status": "running",
                    "linked_hessian_cycles_used": used + 1,
                    "linked_hessian_cycle_records": [*records, cycle_record],
                    "exact_hessian_corrections_used": used + 1,
                    "exact_hessian_status": "running",
                    "next_linked_hessian_endpoint": None,
                    "updated_at": time.time(),
                },
            )

        recovery_args = [
            "--frequency-recovery-diagnostic-json",
            str(endpoint.diagnostic_path),
            "--frequency-recovery-seed-xyz",
            str(endpoint.seed_path),
            "--frequency-recovery-parent-json",
            str(parent_snapshot),
            "--optimizer-exact-initial-hessian",
        ]
        endpoint_diagnostic = _safe_load(endpoint.diagnostic_path)
        endpoint_array = endpoint_diagnostic.get("diagnostic_array_artifact")
        diagnostic_npz_path = (
            _trusted_hashed_path(
                endpoint_array.get("path"),
                endpoint_array.get("sha256"),
                trusted_root=job_root,
            )
            if isinstance(endpoint_array, Mapping)
            else None
        )
        if diagnostic_npz_path is None:
            raise RuntimeError("linked-Hessian diagnostic NPZ changed before launch")
        executor = StageExecutor(
            job=job,
            job_root=cycle_root,
            protocol=protocol,
            force=0 if resumed else 1,
            run_id=(
                f"{run_id}:{job.tag}:{direction}:libe-cycle-{cycle_index + 1}"
            ),
            retry_policy=retry_policy,
            dry_run=False,
            admission=admission,
            job_lock_fd=job_lock_fd,
        )
        sequence = (
            [1, 2, 4, 5] if endpoint.affected_stage == 1 else [4, 5]
        )
        stage_outcomes: Dict[str, Any] = {}
        proof: Optional[Dict[str, Any]] = None
        terminal_outcome: Optional[StageOutcome] = None
        for number in sequence:
            extra = recovery_args if number == endpoint.affected_stage else ()
            request = _stage_request(
                job=job,
                job_root=cycle_root,
                paths=branch_paths,
                stage=number,
                direction=direction,
                protocol=protocol,
                extra_args=extra,
                extra_input_artifacts=(
                    (
                        _artifact(
                            endpoint.diagnostic_path,
                            "linked_hessian_frequency_diagnostic",
                        ),
                        _artifact(
                            endpoint.seed_path,
                            "linked_hessian_center_seed",
                        ),
                        _artifact(
                            diagnostic_npz_path,
                            "linked_hessian_diagnostic_npz",
                        ),
                        _artifact(parent_snapshot, "linked_hessian_parent"),
                    )
                    if number == endpoint.affected_stage
                    else ()
                ),
            )
            outcome = executor.run(request, branch_paths)
            stage_outcomes[f"stage{number}"] = {
                "status": outcome.status,
                "result_json": str(request.result_json.resolve()),
                "result_sha256": (
                    file_sha256(request.result_json)
                    if request.result_json.is_file()
                    else None
                ),
                "decision": outcome.decision,
            }
            if outcome.status not in {
                "success",
                "skipped_current",
            }:
                terminal_outcome = outcome
                break
            if number == endpoint.affected_stage:
                proof = _exact_hessian_proof(
                    request.result_json,
                    output_dir=request.output_dir,
                    endpoint=endpoint,
                    protocol=protocol,
                )
                if proof is None:
                    terminal_outcome = StageOutcome(
                        "blocked",
                        request,
                        outcome.result,
                        decision={
                            "reason": "linked_exact_hessian_proof_missing_or_corrupt"
                        },
                    )
                    break

        if terminal_outcome is None:
            stage5 = _safe_load(branch_paths[5])
            try:
                score, score_model = _frequency_candidate_score(
                    stage5,
                    state_label=endpoint.state_label,
                    thermal_model=protocol.thermal_model,
                )
            except (RuntimeError, TypeError, ValueError) as exc:
                _update_linked_cycle_record(
                    session_path,
                    session_id=session_id,
                    cycle_index=cycle_index,
                    record_updates={
                        "status": "failed",
                        "stage_outcomes": stage_outcomes,
                        "failure_reason": (
                            f"stage5_positive_result_invalid:{type(exc).__name__}:{exc}"
                        ),
                        "completed_at": time.time(),
                    },
                    session_updates={
                        "status": "failed",
                        "exact_hessian_status": "failed",
                        "completed_at": time.time(),
                    },
                )
                return None

            exact_record = {
                "status": "success",
                "minimum_validated": True,
                "affected_stage": endpoint.affected_stage,
                "source_direction": direction,
                "endpoint_id": endpoint.endpoint_id,
                "seed_sha256": endpoint.seed_sha256,
                "seed_geometry_sha256": endpoint.seed_geometry_sha256,
                "seed_orientation": endpoint.seed_sign,
                "endpoint_rank": list(endpoint.rank()),
                "endpoint": endpoint.to_dict(),
                "proof": proof,
                "linked_hessian_cycle_count": cycle_index + 1,
            }
            raw_completed_records = _safe_load(session_path).get(
                "linked_hessian_cycle_records", []
            )
            if (
                not isinstance(raw_completed_records, list)
                or len(raw_completed_records) != cycle_index + 1
            ):
                raise RuntimeError("linked-Hessian completion ledger changed")
            completed_cycle_records = [
                dict(item) for item in raw_completed_records
            ]
            completed_cycle_records[cycle_index] = {
                **completed_cycle_records[cycle_index],
                "status": "success",
                "stage_outcomes": stage_outcomes,
                "proof": proof,
                "completed_at": time.time(),
            }
            pointer_payload = {
                "schema_version": 1,
                "status": "selected_frequency_recovery",
                "tag": job.tag,
                "direction": direction,
                "frequency_recovery_policy_version": (
                    FREQUENCY_RECOVERY_POLICY_VERSION
                ),
                "frequency_recovery_session_id": session_id,
                "frequency_recovery_source_attempt_id": session.get(
                    "source_attempt_id"
                ),
                "frequency_recovery_action_id": session.get("action_id"),
                "frequency_recovery_diagnostic_sha256": (
                    endpoint.diagnostic_sha256
                ),
                "selection_policy": (
                    "libe_sequential_stage5_exact_hessian_center_opt_freq_"
                    "until_positive_gate"
                ),
                "state_label": endpoint.state_label,
                "selected_mode_index_zero_based": (
                    endpoint.mode_index_zero_based
                ),
                "selected_sign": "center",
                "selection_thermal_model": score_model,
                "selected_state_gibbs_hartree": score,
                "frequency_recovery_round": cycle_index,
                "max_frequency_recovery_rounds": cycle_limit,
                "frequency_tree_correction_budget": 0,
                "frequency_tree_corrections_used": 0,
                "linked_hessian_cycle_limit": cycle_limit,
                "linked_hessian_cycles_used": cycle_index + 1,
                "linked_hessian_cycle_records": completed_cycle_records,
                "exact_hessian_correction_budget": cycle_limit,
                "exact_hessian_corrections_used": cycle_index + 1,
                "exact_hessian_status": "success",
                "exact_hessian_endpoint_id": endpoint.endpoint_id,
                "exact_hessian_seed_sha256": endpoint.seed_sha256,
                "exact_hessian_seed_geometry_sha256": (
                    endpoint.seed_geometry_sha256
                ),
                "exact_hessian_endpoint": endpoint.to_dict(),
                "exact_hessian_endpoint_rank": list(endpoint.rank()),
                "exact_hessian_endpoint_selection": {
                    "policy": "sequential_cycle_order",
                    "selected_endpoint_id": endpoint.endpoint_id,
                    "selected_cycle_index": cycle_index,
                },
                "exact_hessian_seed_orientation": "center",
                "exact_hessian_source_direction": direction,
                "exact_hessian_recoveries": {
                    str(endpoint.affected_stage): exact_record
                },
                "exact_hessian_proof": proof,
                "minimum_validated": True,
                "minimum_validation_scope": (
                    "harmonic_local_minimum_for_the_selected_state_and_geometry; "
                    "not_a_global_conformer_minimum_claim"
                ),
                "both_signs_succeeded": False,
                "sign_sampling_policy": "not_applicable_libe_center_link",
                "partial_sign_success": False,
                "minimum_not_guaranteed": False,
                "sign_outcomes": {
                    "center": {
                        "status": "success",
                        "cycles_used": cycle_index + 1,
                    }
                },
                "stage_result_paths": {
                    str(number): str(branch_paths[number])
                    for number in (1, 2, 4, 5)
                },
                "stage_result_sha256": {
                    str(number): file_sha256(branch_paths[number])
                    for number in (1, 2, 4, 5)
                },
            }
            inherited_reference_safety = _authenticated_reference_safety_for_paths(
                job_root=job_root,
                job=job,
                direction=direction,
                protocol=protocol,
                expected_paths=branch_paths,
            )
            pointer_payload = {
                **pointer_payload,
                **_merge_frequency_pointer_safety(
                    pointer_payload, inherited_reference_safety
                ),
            }
            _update_linked_cycle_record(
                session_path,
                session_id=session_id,
                cycle_index=cycle_index,
                record_updates={
                    "status": "success",
                    "stage_outcomes": stage_outcomes,
                    "proof": proof,
                    "completed_at": time.time(),
                },
                session_updates={
                    "status": "pending_linked_pointer_publication",
                    "exact_hessian_status": "success",
                    "exact_hessian_proof": proof,
                    "exact_hessian_recoveries": {
                        str(endpoint.affected_stage): exact_record
                    },
                    "minimum_validated": True,
                    "stage_result_paths": pointer_payload[
                        "stage_result_paths"
                    ],
                    "stage_result_sha256": pointer_payload[
                        "stage_result_sha256"
                    ],
                    "pending_active_pointer_payload": pointer_payload,
                },
            )
            if endpoint.state_label == "reference_q":
                _publish_full_common_reference(
                    job=job,
                    job_root=job_root,
                    source_direction=direction,
                    selected=branch_paths,
                    source_payload=pointer_payload,
                    session_path=session_path,
                    session_id=session_id,
                    protocol=protocol,
                    session_updates={
                        "exact_hessian_status": "success",
                        "exact_hessian_proof": proof,
                        "minimum_validated": True,
                    },
                )
            else:
                _atomic_json(
                    job_root / "pipeline" / f"active_paths.{direction}.json",
                    pointer_payload,
                )
                published = _safe_load(session_path)
                _atomic_json(
                    session_path,
                    {
                        **dict(published),
                        "status": "success",
                        "pending_linked_pointer_publication_complete": True,
                        "completed_at": time.time(),
                    },
                )
            if selection_metadata is not None:
                selection_metadata.update(_frequency_pointer_safety(pointer_payload))
            return dict(branch_paths)

        # A Stage-1 linked cycle may finish the reference minimum and expose a
        # target-state imaginary mode.  Publish the authenticated reference
        # partial and let normal planning create the target's independent
        # linked-Hessian session.
        if (
            terminal_outcome.request.number == 5
            and endpoint.affected_stage == 1
            and proof is not None
        ):
            partial_binding = _authenticated_reference_partial_success(
                failed_result=terminal_outcome.result,
                failed_stage5_path=terminal_outcome.request.result_json,
                selected=branch_paths,
                job=job,
                source_direction=direction,
                protocol=protocol,
                trusted_job_root=job_root,
            )
            if partial_binding is not None:
                exact_record = {
                    "status": "success",
                    "minimum_validated": True,
                    "affected_stage": 1,
                    "source_direction": direction,
                    "endpoint_id": endpoint.endpoint_id,
                    "seed_sha256": endpoint.seed_sha256,
                    "seed_geometry_sha256": endpoint.seed_geometry_sha256,
                    "seed_orientation": "center",
                    "endpoint_rank": list(endpoint.rank()),
                    "endpoint": endpoint.to_dict(),
                    "proof": proof,
                    "linked_hessian_cycle_count": cycle_index + 1,
                }
                updated_reference_session = _update_linked_cycle_record(
                    session_path,
                    session_id=session_id,
                    cycle_index=cycle_index,
                    record_updates={
                        "status": "success_reference_state_only",
                        "stage_outcomes": stage_outcomes,
                        "proof": proof,
                        "completed_at": time.time(),
                    },
                )
                reference_safety = {
                    "frequency_recovery_session_id": session_id,
                    "frequency_recovery_source_attempt_id": session.get(
                        "source_attempt_id"
                    ),
                    "frequency_recovery_action_id": session.get("action_id"),
                    "frequency_recovery_diagnostic_sha256": (
                        endpoint.diagnostic_sha256
                    ),
                    "selected_sign": "center",
                    "frequency_recovery_round": cycle_index,
                    "max_frequency_recovery_rounds": cycle_limit,
                    "frequency_tree_correction_budget": 0,
                    "frequency_tree_corrections_used": 0,
                    "linked_hessian_cycle_limit": cycle_limit,
                    "linked_hessian_cycles_used": cycle_index + 1,
                    "linked_hessian_cycle_records": updated_reference_session.get(
                        "linked_hessian_cycle_records", []
                    ),
                    "exact_hessian_correction_budget": cycle_limit,
                    "exact_hessian_corrections_used": cycle_index + 1,
                    "exact_hessian_status": "success",
                    "exact_hessian_endpoint_id": endpoint.endpoint_id,
                    "exact_hessian_seed_sha256": endpoint.seed_sha256,
                    "exact_hessian_seed_geometry_sha256": (
                        endpoint.seed_geometry_sha256
                    ),
                    "exact_hessian_endpoint": endpoint.to_dict(),
                    "exact_hessian_endpoint_rank": list(endpoint.rank()),
                    "exact_hessian_seed_orientation": "center",
                    "exact_hessian_source_direction": direction,
                    "exact_hessian_recoveries": {"1": exact_record},
                    "exact_hessian_proof": proof,
                    "minimum_validated": True,
                    "both_signs_succeeded": False,
                    "sign_sampling_policy": "not_applicable_libe_center_link",
                    "partial_sign_success": False,
                    "minimum_not_guaranteed": False,
                    "sign_outcomes": {
                        "center": {
                            "status": "success_reference_state_only",
                            "cycles_used": cycle_index + 1,
                        }
                    },
                }
                _publish_pending_common_reference(
                    job=job,
                    job_root=job_root,
                    source_direction=direction,
                    selected=branch_paths,
                    session_path=session_path,
                    session_id=session_id,
                    partial_binding=partial_binding,
                    reference_safety=reference_safety,
                    protocol=protocol,
                    session_updates={
                        "exact_hessian_status": "success",
                        "exact_hessian_proof": proof,
                        "exact_hessian_recoveries": {"1": exact_record},
                        "minimum_validated": True,
                    },
                )
                return None

        next_endpoint = (
            _frequency_endpoint_from_failure(
                job=job,
                trusted_job_root=job_root,
                direction=direction,
                branch_paths=branch_paths,
                failed_result=terminal_outcome.result,
                linked_center=True,
            )
            if terminal_outcome.request.number == 5
            and terminal_outcome.status
            in {"frequency_recovery_required", "exhausted"}
            else None
        )
        if next_endpoint is None or next_endpoint.state_label != endpoint.state_label:
            _update_linked_cycle_record(
                session_path,
                session_id=session_id,
                cycle_index=cycle_index,
                record_updates={
                    "status": "failed",
                    "stage_outcomes": stage_outcomes,
                    "failure_reason": (
                        f"stage{terminal_outcome.request.number}_"
                        f"{terminal_outcome.status}"
                    ),
                    "completed_at": time.time(),
                },
                session_updates={
                    "status": "failed",
                    "exact_hessian_status": "failed",
                    "completed_at": time.time(),
                },
            )
            return None
        _update_linked_cycle_record(
            session_path,
            session_id=session_id,
            cycle_index=cycle_index,
            record_updates={
                "status": "nonpositive_frequency",
                "stage_outcomes": stage_outcomes,
                "proof": proof,
                "next_endpoint_id": next_endpoint.endpoint_id,
                "completed_at": time.time(),
            },
            session_updates={
                "status": "running",
                "exact_hessian_status": "running",
                "next_linked_hessian_endpoint": next_endpoint.to_dict(),
            },
        )


def _frequency_recovery(
    *,
    job: WorkflowJob,
    job_root: Path,
    direction: str,
    base_paths: Mapping[int, Path],
    failed: StageOutcome,
    protocol: Protocol,
    force: int,
    run_id: str,
    retry_policy: RetryPolicy,
    dry_run: bool,
    admission: Optional[GpuAdmissionController] = None,
    job_lock_fd: Optional[int] = None,
    _round: int = 0,
    _max_rounds: Optional[int] = None,
    _tree_budget: Optional[FrequencyCorrectionLedger] = None,
    _session_path: Optional[Path] = None,
    _session_id: Optional[str] = None,
    _selection_metadata: Optional[Dict[str, Any]] = None,
    _escalation_endpoints: Optional[List[FrequencyEscalationEndpoint]] = None,
    _trusted_job_root: Optional[Path] = None,
    _partial_reference_sink: Optional[List[Tuple[Any, ...]]] = None,
    _root_sign_context: Optional[str] = None,
    _resume_root_selection: bool = False,
    _resume_branch_force_zero: bool = False,
) -> Optional[Dict[int, Path]]:
    if dry_run:
        # Linked frequency recovery is evidence-driven: the immutable Stage-5
        # center/NPZ pair exists only after a real failed frequency gate.  A dry
        # run must not create session ledgers, snapshots, or cycle directories.
        return None
    if _tree_budget is None:
        # All newly entered v3 recoveries use the LIBE linked-Hessian lineage.
        # The displacement implementation below remains only as inert legacy
        # decoding code for explicitly supplied old internal state; production
        # root calls can no longer enter it.
        return _libe_frequency_recovery(
            job=job,
            job_root=job_root,
            direction=direction,
            base_paths=base_paths,
            failed=failed,
            protocol=protocol,
            force=force,
            run_id=run_id,
            retry_policy=retry_policy,
            dry_run=dry_run,
            admission=admission,
            job_lock_fd=job_lock_fd,
            selection_metadata=_selection_metadata,
        )
    root_call = _tree_budget is None
    root_selection_call = root_call or _resume_root_selection
    if _trusted_job_root is None:
        _trusted_job_root = job_root.expanduser().resolve()
    if _escalation_endpoints is None:
        _escalation_endpoints = []
    if _partial_reference_sink is None:
        _partial_reference_sink = []
    tree_limit: Optional[int] = None
    correction_snapshot: Mapping[str, Any] = {}
    if _max_rounds is None:
        root_decision = failed.decision if isinstance(failed.decision, Mapping) else {}
        raw_snapshot = root_decision.get("correction_budget_snapshot")
        snapshot = raw_snapshot if isinstance(raw_snapshot, Mapping) else {}
        correction_snapshot = snapshot

        def used_before(key: str) -> int:
            value = snapshot.get(key, 0)
            return (
                int(value)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0
                else 0
            )

        configured_handler = int(
            retry_policy.handler_budgets.get("FrequencyFlatteningHandler", 0)
        )
        configured_action = int(
            retry_policy.action_budgets.get(
                "FrequencyFlatteningHandler:frequency_flatten_from_mode_displacements",
                3,
            )
        )
        tree_limit = min(
            configured_handler - used_before("handler_used_before_action"),
            configured_action - used_before("action_used_before_action"),
            retry_policy.max_total_corrections
            - used_before("total_used_before_action"),
        )
        if tree_limit <= 0:
            return None
        _max_rounds = min(3, tree_limit)
    if _round < 0 or _round >= _max_rounds:
        return None
    state_label, seed_records, diagnostic_path = _frequency_seeds(failed.result)
    diagnostic = _safe_load(diagnostic_path)
    if diagnostic.get("tag") != job.tag:
        raise RuntimeError("Frequency diagnostic tag does not match the workflow job")
    affected_stage = _affected_frequency_stage(state_label, direction)
    parent_path = base_paths[affected_stage]
    parent = _safe_load(parent_path)
    expected_parent_stage = STAGE_NAME[affected_stage]
    if (
        parent.get("status") != "success"
        or parent.get("stage") != expected_parent_stage
        or parent.get("tag") != job.tag
    ):
        raise RuntimeError("Frequency recovery parent is not the expected successful state")
    if root_call:
        if tree_limit is None:
            raise RuntimeError("frequency recovery tree limit was not initialized")
        decision = failed.decision if isinstance(failed.decision, Mapping) else {}
        source_attempt_id = str(decision.get("source_attempt_id") or "unbound-source")
        raw_decision_action = decision.get("action")
        if failed.action is not None:
            action_id = failed.action.action_id
        elif isinstance(raw_decision_action, Mapping):
            action_id = str(raw_decision_action.get("action_id") or "unbound-action")
        else:
            action_id = "unbound-action"
        explicit_force_identity = (
            run_id if force == 1 or dry_run else "force-zero-lineage"
        )
        _session_id = uuid.uuid5(
            uuid.NAMESPACE_URL,
            "|".join(
                (
                    job.tag,
                    direction,
                    state_label,
                    source_attempt_id,
                    action_id,
                    file_sha256(diagnostic_path),
                    file_sha256(parent_path),
                    explicit_force_identity,
                )
            ),
        ).hex
        _session_path = (
            job_root
            / "pipeline"
            / "frequency_recovery_sessions"
            / f"session_{_session_id}.json"
        )
        if force == 0:
            session_root = _session_path.parent
            matching_sessions: List[Tuple[Path, Mapping[str, Any]]] = []
            if session_root.is_dir():
                for candidate_path in sorted(session_root.glob("session_*.json")):
                    candidate = _safe_load(candidate_path)
                    legacy_exact_migration_candidate = bool(
                        candidate.get("status") == "failed"
                        and candidate.get("frequency_recovery_policy_version")
                        != FREQUENCY_RECOVERY_POLICY_VERSION
                        and candidate.get("frequency_tree_corrections_used")
                        == candidate.get("frequency_tree_correction_budget")
                        and candidate.get("exact_hessian_corrections_used", 0) == 0
                    )
                    authenticated_legacy_endpoints: List[
                        FrequencyEscalationEndpoint
                    ] = []
                    if legacy_exact_migration_candidate:
                        raw_legacy_endpoints = candidate.get(
                            "frequency_escalation_endpoints"
                        )
                        if isinstance(raw_legacy_endpoints, list):
                            for raw_endpoint in raw_legacy_endpoints:
                                if not isinstance(raw_endpoint, Mapping):
                                    continue
                                rebound = _frequency_endpoint_from_record(
                                    raw_endpoint,
                                    trusted_job_root=job_root,
                                    job=job,
                                    direction=direction,
                                )
                                if rebound is not None:
                                    authenticated_legacy_endpoints.append(rebound)
                        if not authenticated_legacy_endpoints:
                            authenticated_legacy_endpoints = (
                                _legacy_frequency_endpoints(
                                    session=candidate,
                                    job=job,
                                    job_root=job_root,
                                    direction=direction,
                                )
                            )
                    legacy_exact_migration = bool(authenticated_legacy_endpoints)
                    if (
                        candidate.get("schema_version") == 1
                        and candidate.get("tag") == job.tag
                        and candidate.get("direction") == direction
                        and candidate.get("state_label") == state_label
                        and candidate.get("diagnostic_sha256")
                        == file_sha256(diagnostic_path)
                        and candidate.get("parent_sha256") == file_sha256(parent_path)
                        and (
                            candidate.get("status")
                            not in {"failed", "superseded_by_force_1"}
                            or legacy_exact_migration
                        )
                    ):
                        matching_sessions.append((candidate_path, candidate))
            if len(matching_sessions) > 1:
                raise RuntimeError(
                    "multiple live frequency sessions match one immutable failure lineage"
                )
            if matching_sessions:
                _session_path, matched_session = matching_sessions[0]
                matched_id = matched_session.get("frequency_recovery_session_id")
                if not isinstance(matched_id, str) or not matched_id:
                    raise RuntimeError("matched frequency session has no valid identity")
                _session_id = matched_id
        existing_session = _safe_load(_session_path)
        if existing_session:
            if (
                existing_session.get("schema_version") != 1
                or existing_session.get("frequency_recovery_session_id") != _session_id
                or existing_session.get("tag") != job.tag
                or existing_session.get("direction") != direction
                or existing_session.get("diagnostic_sha256")
                != file_sha256(diagnostic_path)
                or existing_session.get("parent_sha256") != file_sha256(parent_path)
            ):
                raise RuntimeError("frequency recovery session identity is corrupt")
            if existing_session.get("status") in {
                "pending_pointer_publication",
                "pending_target_frequency_recovery",
            }:
                if not _reconcile_pending_common_reference_session(
                    session_path=_session_path,
                    session=existing_session,
                    job_root=job_root,
                    job=job,
                    protocol=protocol,
                ):
                    raise RuntimeError(
                        "pending common-reference session proof is missing or corrupt"
                    )
                # The reference tree is complete.  The caller must return to
                # normal FORCE=0 planning so Stage 4/5 receive a fresh target
                # state session and independent 3+1 budget.
                return None
            pointer = _safe_load(
                job_root / "pipeline" / f"active_paths.{direction}.json"
            )
            if (
                pointer.get("status") == "selected_frequency_recovery"
                and pointer.get("frequency_recovery_session_id") == _session_id
            ):
                selected_existing = _active_paths(
                    job_root,
                    job.tag,
                    direction,
                    force=0,
                    job=job,
                    protocol=protocol,
                )
                canonical_existing = _canonical_paths(job_root, job.tag, direction)
                if any(
                    selected_existing[number] != canonical_existing[number]
                    for number in (1, 2, 4, 5)
                ):
                    if (
                        pointer.get("exact_hessian_status") == "success"
                        and existing_session.get("status") == "running"
                        and existing_session.get("exact_hessian_status") == "running"
                        and existing_session.get("exact_hessian_corrections_used")
                        == 1
                    ):
                        existing_session = {
                            **dict(existing_session),
                            "status": "success",
                            "exact_hessian_status": "success",
                            "exact_hessian_proof": pointer.get(
                                "exact_hessian_proof"
                            ),
                            "minimum_validated": True,
                            "stage_result_paths": pointer.get(
                                "stage_result_paths"
                            ),
                            "stage_result_sha256": pointer.get(
                                "stage_result_sha256"
                            ),
                            "reconciled_from_authenticated_active_pointer": True,
                            "completed_at": time.time(),
                        }
                        _atomic_json(_session_path, existing_session)
                    if _selection_metadata is not None:
                        _selection_metadata.update(
                            {
                                key: pointer[key]
                                for key in FREQUENCY_POINTER_SAFETY_KEYS
                                if key in pointer
                            }
                        )
                    return selected_existing
            raw_endpoint_records = existing_session.get(
                "frequency_escalation_endpoints", []
            )
            persisted_endpoints: List[FrequencyEscalationEndpoint] = []
            if isinstance(raw_endpoint_records, list):
                for raw_endpoint in raw_endpoint_records:
                    if not isinstance(raw_endpoint, Mapping):
                        continue
                    rebound = _frequency_endpoint_from_record(
                        raw_endpoint,
                        trusted_job_root=job_root,
                        job=job,
                        direction=direction,
                    )
                    if rebound is not None:
                        persisted_endpoints.append(rebound)
            legacy_policy = (
                existing_session.get("frequency_recovery_policy_version")
                != FREQUENCY_RECOVERY_POLICY_VERSION
            )
            if legacy_policy and not persisted_endpoints:
                persisted_endpoints = _legacy_frequency_endpoints(
                    session=existing_session,
                    job=job,
                    job_root=job_root,
                    direction=direction,
                )
            raw_tree_limit = existing_session.get(
                "frequency_tree_correction_budget", tree_limit
            )
            raw_tree_used = existing_session.get(
                "frequency_tree_corrections_used", 0
            )
            observed_partials = _validated_cross_state_partial_observations(
                existing_session,
                job_root=job_root,
                job=job,
                protocol=protocol,
            )
            inflight_plans = _validated_inflight_frequency_branch_plans(
                existing_session,
                job_root=job_root,
            )
            observed_root_signs = {item[2] for item in observed_partials}
            # The expected signs are committed in the same first session write,
            # before either branch launches.  Therefore a crash after the plus
            # observation but before the minus plan cannot make the tree look
            # complete.  A terminal sign outcome is also accepted as evidence
            # that the orientation was actually attempted.
            outstanding_inflight_signs = _outstanding_expected_root_signs(
                existing_session,
                observed_root_signs=observed_root_signs,
                inflight_plans=inflight_plans,
                legacy_policy=legacy_policy,
            )
            if (
                observed_partials
                and isinstance(raw_tree_limit, int)
                and isinstance(raw_tree_used, int)
                and raw_tree_limit > 0
                and raw_tree_used == raw_tree_limit
                and not outstanding_inflight_signs
                and not (
                    existing_session.get("exact_hessian_corrections_used") == 1
                    and existing_session.get("exact_hessian_status") == "running"
                )
            ):
                selected_observation = min(
                    observed_partials, key=lambda item: item[0]
                )
                score, model, selected_sign, selected_paths, binding, _ = (
                    selected_observation
                )
                observed_signs = {item[2] for item in observed_partials}
                both_observed = observed_signs == {"plus", "minus"}
                reference_safety = {
                    "frequency_recovery_session_id": _session_id,
                    "frequency_recovery_source_attempt_id": existing_session.get(
                        "source_attempt_id"
                    ),
                    "frequency_recovery_action_id": existing_session.get("action_id"),
                    "frequency_recovery_diagnostic_sha256": existing_session.get(
                        "diagnostic_sha256"
                    ),
                    "selected_sign": selected_sign,
                    "selection_thermal_model": model,
                    "selected_state_gibbs_hartree": score,
                    "frequency_tree_correction_budget": raw_tree_limit,
                    "frequency_tree_corrections_used": raw_tree_used,
                    "minimum_validated": True,
                    "both_signs_succeeded": both_observed,
                    "partial_sign_success": not both_observed,
                    "minimum_not_guaranteed": not both_observed,
                    "sign_outcomes": existing_session.get("sign_outcomes", {}),
                }
                _publish_pending_common_reference(
                    job=job,
                    job_root=job_root,
                    source_direction=direction,
                    selected=selected_paths,
                    session_path=_session_path,
                    session_id=_session_id,
                    partial_binding=binding,
                    reference_safety=reference_safety,
                    protocol=protocol,
                )
                return None
            if (
                isinstance(raw_tree_limit, int)
                and not isinstance(raw_tree_limit, bool)
                and isinstance(raw_tree_used, int)
                and not isinstance(raw_tree_used, bool)
                and raw_tree_limit > 0
                and raw_tree_used == raw_tree_limit
                and not outstanding_inflight_signs
                and persisted_endpoints
            ):
                raw_basis = existing_session.get("exact_hessian_budget_basis")
                exact_basis = (
                    dict(raw_basis)
                    if isinstance(raw_basis, Mapping)
                    else _exact_hessian_budget_basis(
                        protocol=protocol,
                        retry_policy=retry_policy,
                        correction_snapshot=correction_snapshot,
                        displacement_used=raw_tree_used,
                    )
                )
                exact_limit = int(
                    existing_session.get(
                        "exact_hessian_correction_budget",
                        exact_basis.get("effective_limit", 0),
                    )
                )
                exact_used = int(
                    existing_session.get("exact_hessian_corrections_used", 0)
                )
                exact_status = str(
                    existing_session.get("exact_hessian_status") or "not_started"
                )
                if legacy_policy and exact_used == 0:
                    # One-time policy migration: retain the already charged 3/3
                    # displacement ledger and expose only the newly implemented
                    # exact-Hessian budget.  This also repairs the historical
                    # status=running terminal left by the FrozenDict crash.
                    migrated_exact_limit = int(
                        exact_basis.get("effective_limit", 0)
                    )
                    existing_session = {
                        **dict(existing_session),
                        "status": (
                            "running" if migrated_exact_limit > 0 else "failed"
                        ),
                        "frequency_recovery_policy_version": (
                            FREQUENCY_RECOVERY_POLICY_VERSION
                        ),
                        "frequency_escalation_endpoints": [
                            item.to_dict() for item in persisted_endpoints
                        ],
                        "exact_hessian_budget_basis": exact_basis,
                        "exact_hessian_correction_budget": migrated_exact_limit,
                        "exact_hessian_corrections_used": 0,
                        "exact_hessian_status": (
                            "eligible"
                            if migrated_exact_limit > 0
                            else "disabled_by_retry_budget"
                        ),
                        "policy_migration": {
                            "from": "legacy-displacement-only",
                            "to": FREQUENCY_RECOVERY_POLICY_VERSION,
                            "preserved_frequency_tree_corrections_used": raw_tree_used,
                            "migrated_at": time.time(),
                        },
                        "completed_at": (
                            None if migrated_exact_limit > 0 else time.time()
                        ),
                        "updated_at": time.time(),
                    }
                    _atomic_json(_session_path, existing_session)
                    exact_limit = migrated_exact_limit
                    exact_status = (
                        "eligible"
                        if migrated_exact_limit > 0
                        else "disabled_by_retry_budget"
                    )
                if (
                    exact_limit > 0
                    and exact_used in {0, 1}
                    and (
                        exact_used == 0
                        or (exact_used == 1 and exact_status == "running")
                    )
                ):
                    _tree_budget = FrequencyCorrectionLedger(
                        limit=raw_tree_limit,
                        used=raw_tree_used,
                        state_path=_session_path,
                        session_id=_session_id,
                        state_label=str(existing_session.get("state_label") or state_label),
                    )
                    selected_endpoint, endpoint_selection = (
                        _select_frequency_endpoint(persisted_endpoints)
                    )
                    if exact_used == 1:
                        selected_id = existing_session.get(
                            "exact_hessian_endpoint_id"
                        )
                        matches = [
                            item
                            for item in persisted_endpoints
                            if item.endpoint_id == selected_id
                        ]
                        if len(matches) != 1:
                            raise RuntimeError(
                                "durable exact-Hessian endpoint is missing or ambiguous"
                            )
                        selected_endpoint = matches[0]
                    selection_session = _safe_load(_session_path)
                    _atomic_json(
                        _session_path,
                        {
                            **dict(selection_session),
                            "exact_hessian_endpoint_selection": {
                                **endpoint_selection,
                                "selected_endpoint_id": selected_endpoint.endpoint_id,
                            },
                            "updated_at": time.time(),
                        },
                    )
                    selected_exact = _run_exact_hessian_escalation(
                        job=job,
                        job_root=job_root,
                        direction=direction,
                        endpoint=selected_endpoint,
                        protocol=protocol,
                        run_id=run_id,
                        retry_policy=retry_policy,
                        admission=admission,
                        job_lock_fd=job_lock_fd,
                        session_path=_session_path,
                        session_id=_session_id,
                        tree_budget=_tree_budget,
                    )
                    if selected_exact is not None and _selection_metadata is not None:
                        exact_pointer = _safe_load(
                            job_root
                            / "pipeline"
                            / f"active_paths.{direction}.json"
                        )
                        _selection_metadata.update(
                            _frequency_pointer_safety(exact_pointer)
                        )
                    return selected_exact
            if (
                existing_session.get("status") == "running"
                and existing_session.get("state_label") == "reference_q"
                and (
                    observed_partials
                    or inflight_plans
                    or outstanding_inflight_signs
                )
                and isinstance(raw_tree_limit, int)
                and isinstance(raw_tree_used, int)
                and 0 <= raw_tree_used <= raw_tree_limit
                and (
                    raw_tree_used < raw_tree_limit or bool(outstanding_inflight_signs)
                )
            ):
                resumed_budget = FrequencyCorrectionLedger(
                    limit=raw_tree_limit,
                    used=raw_tree_used,
                    state_path=_session_path,
                    session_id=_session_id,
                    state_label="reference_q",
                )
                return _frequency_recovery(
                    job=job,
                    job_root=job_root,
                    direction=direction,
                    base_paths=base_paths,
                    failed=failed,
                    protocol=protocol,
                    force=force,
                    run_id=run_id,
                    retry_policy=retry_policy,
                    dry_run=dry_run,
                    admission=admission,
                    job_lock_fd=job_lock_fd,
                    _round=0,
                    _max_rounds=int(
                        existing_session.get("max_frequency_recovery_rounds", 3)
                    ),
                    _tree_budget=resumed_budget,
                    _session_path=_session_path,
                    _session_id=_session_id,
                    _selection_metadata=_selection_metadata,
                    _escalation_endpoints=persisted_endpoints,
                    _trusted_job_root=job_root,
                    _partial_reference_sink=list(observed_partials),
                    _resume_root_selection=True,
                    _resume_branch_force_zero=True,
                )
            # A non-exhausted orphan tree cannot be granted free displacement
            # corrections, and a charged terminal exact attempt cannot be run
            # twice.  Both remain fail-closed under FORCE=0.
            return None
        exact_budget_basis = _exact_hessian_budget_basis(
            protocol=protocol,
            retry_policy=retry_policy,
            correction_snapshot=correction_snapshot,
            displacement_used=tree_limit,
        )
        _atomic_json(
            _session_path,
            {
                "schema_version": 1,
                "status": "running",
                "frequency_recovery_session_id": _session_id,
                "tag": job.tag,
                "direction": direction,
                "state_label": state_label,
                "source_attempt_id": source_attempt_id,
                "action_id": action_id,
                "diagnostic_path": str(diagnostic_path),
                "diagnostic_sha256": file_sha256(diagnostic_path),
                "parent_path": str(parent_path.resolve()),
                "parent_sha256": file_sha256(parent_path),
                "frequency_tree_correction_budget": tree_limit,
                "frequency_tree_corrections_used": 1,
                "frequency_recovery_policy_version": (
                    FREQUENCY_RECOVERY_POLICY_VERSION
                ),
                "max_frequency_recovery_rounds": _max_rounds,
                # Both root orientations are part of one immutable recovery
                # action.  Recording the obligation before the first launch is
                # what makes plus-complete/minus-not-started crash-resumable.
                "expected_root_signs": ["plus", "minus"],
                "frequency_escalation_endpoints": [],
                "exact_hessian_budget_basis": exact_budget_basis,
                "exact_hessian_correction_budget": exact_budget_basis[
                    "effective_limit"
                ],
                "exact_hessian_corrections_used": 0,
                "exact_hessian_status": (
                    "not_started"
                    if exact_budget_basis["effective_limit"] > 0
                    else "disabled"
                ),
                "originating_run_id": run_id,
                "force_mode": force,
                "started_at": time.time(),
            },
        )
        # The Stage 5 failure that invoked this function has already appended
        # one FrequencyFlatteningHandler correction.  Charge it at the durable
        # root before any child StageExecutor can append a leaf correction.
        _tree_budget = FrequencyCorrectionLedger(
            limit=tree_limit,
            used=1,
            state_path=_session_path,
            session_id=_session_id,
            state_label=state_label,
        )
    if _tree_budget is None or _session_path is None or _session_id is None:
        raise RuntimeError("frequency recovery session/ledger was not initialized")
    candidates: List[
        Tuple[float, str, str, Dict[int, Path], Dict[str, Any]]
    ] = []
    partial_reference_candidates = _partial_reference_sink
    sign_outcomes: Dict[str, Any] = {}
    most_negative = seed_records[0]
    recovery_identity = uuid.uuid5(
        uuid.NAMESPACE_URL,
        "|".join(
            (
                _session_id,
                job.tag,
                direction,
                state_label,
                str(_round),
                file_sha256(diagnostic_path),
                file_sha256(parent_path),
            )
        ),
    ).hex[:20]
    for sign in ("plus", "minus"):
        if (
            _resume_root_selection
            and _root_sign_context is None
            and any(item[2] == sign for item in partial_reference_candidates)
        ):
            sign_outcomes[sign] = {
                "status": "success_reference_state_only",
                "source": "durable_cross_state_partial_observation",
            }
            continue
        candidate_safety: Dict[str, Any] = {}
        reference_partial_for_sign = False
        raw_seed = most_negative.get(f"{sign}_xyz_path")
        if not isinstance(raw_seed, str):
            raise RuntimeError("Verified frequency record unexpectedly lacks one signed seed")
        seed_path = Path(raw_seed).expanduser().resolve()
        branch_root = (
            job_root
            / "frequency_recovery"
            / direction
            / f"recovery_{recovery_identity}_round_{_round:02d}"
            / f"mode_{int(most_negative.get('mode_index_zero_based', 0)):04d}_{sign}"
        )
        branch_paths = _canonical_paths(branch_root, job.tag, direction)
        if affected_stage == 4:
            branch_paths[1] = base_paths[1]
            branch_paths[2] = base_paths[2]
        parent_snapshot = _snapshot_parent(
            parent_path, branch_root / "provenance", f"stage{affected_stage}"
        )
        _persist_frequency_branch_plan(
            session_path=_session_path,
            session_id=_session_id,
            round_index=_round,
            root_sign=_root_sign_context or sign,
            local_sign=sign,
            branch_root=branch_root,
            diagnostic_path=diagnostic_path,
            seed_path=seed_path,
            parent_snapshot=parent_snapshot,
        )
        if _resume_branch_force_zero and branch_paths[5].is_file():
            existing_failed_stage5 = _safe_load(branch_paths[5])
            binding = _authenticated_reference_partial_success(
                failed_result=existing_failed_stage5,
                failed_stage5_path=branch_paths[5],
                selected=branch_paths,
                job=job,
                source_direction=direction,
                protocol=protocol,
                trusted_job_root=_trusted_job_root,
            )
            if binding is not None:
                score, model = _reference_partial_candidate_score(
                    binding,
                    stage2_path=branch_paths[2],
                    thermal_model=protocol.thermal_model,
                )
                durable = _persist_cross_state_partial_observation(
                    failed_result=existing_failed_stage5,
                    failed_stage5_path=branch_paths[5],
                    selected=branch_paths,
                    job=job,
                    direction=direction,
                    protocol=protocol,
                    ledger=_tree_budget,
                    root_sign=_root_sign_context or sign,
                )
                if durable is None:
                    raise RuntimeError(
                        "authenticated orphan partial could not be persisted"
                    )
                partial_reference_candidates.append(
                    (
                        score,
                        model,
                        _root_sign_context or sign,
                        dict(branch_paths),
                        dict(binding),
                        {},
                    )
                )
                sign_outcomes[sign] = {
                    "status": "success_reference_state_only",
                    "source": "authenticated_orphan_stage5_result",
                    "score_hartree": score,
                    "thermal_model": model,
                }
                continue
        recovery_args = [
            "--frequency-recovery-diagnostic-json",
            str(diagnostic_path),
            "--frequency-recovery-seed-xyz",
            str(seed_path),
            "--frequency-recovery-parent-json",
            str(parent_snapshot),
        ]
        executor = StageExecutor(
            job=job,
            job_root=branch_root,
            protocol=protocol,
            force=0 if _resume_branch_force_zero else 1,
            run_id=(
                f"{run_id}:{job.tag}:{direction}:freq:"
                f"{int(most_negative['mode_index_zero_based'])}:{sign}"
            ),
            retry_policy=retry_policy,
            dry_run=dry_run,
            admission=admission,
            frequency_correction_ledger=_tree_budget,
            frequency_root_sign_context=_root_sign_context or sign,
            job_lock_fd=job_lock_fd,
        )
        sequence = [1, 2, 4, 5] if affected_stage == 1 else [4, 5]
        success = True
        stage_outcomes: Dict[str, Any] = {}
        for number in sequence:
            extra = recovery_args if number == affected_stage else ()
            request = _stage_request(
                job=job,
                job_root=branch_root,
                paths=branch_paths,
                stage=number,
                direction=direction,
                protocol=protocol,
                extra_args=extra,
                extra_input_artifacts=(
                    (
                        _artifact(diagnostic_path, "frequency_recovery_diagnostic"),
                        _artifact(seed_path, "frequency_recovery_seed"),
                        _artifact(parent_snapshot, "frequency_recovery_parent"),
                    )
                    if number == affected_stage
                    else ()
                ),
            )
            outcome = executor.run(request, branch_paths)
            stage_outcomes[f"stage{number}"] = {
                "status": outcome.status,
                "result_json": str(request.result_json),
                "result_sha256": (
                    file_sha256(request.result_json)
                    if request.result_json.is_file()
                    else None
                ),
                "decision": outcome.decision,
            }
            if number == 5 and outcome.status in {
                "frequency_recovery_required",
                "exhausted",
            }:
                endpoint = _frequency_endpoint_from_failure(
                    job=job,
                    trusted_job_root=_trusted_job_root,
                    direction=direction,
                    branch_paths=branch_paths,
                    failed_result=outcome.result,
                )
                if (
                    endpoint is not None
                    and endpoint.state_label == state_label
                    and all(
                    known.endpoint_id != endpoint.endpoint_id
                    for known in _escalation_endpoints
                    )
                ):
                    _escalation_endpoints.append(endpoint)
                    _persist_frequency_endpoint(
                        _session_path,
                        session_id=_session_id,
                        endpoint=endpoint,
                    )
                try:
                    exposed_state, _, _ = _frequency_seeds(outcome.result)
                except (OSError, RuntimeError, TypeError, ValueError):
                    exposed_state = ""
                expected_target = (
                    "reduction_q_minus_1"
                    if direction == "reduction"
                    else "oxidation_q_plus_1"
                )
                if state_label == "reference_q" and exposed_state == expected_target:
                    partial_binding = _authenticated_reference_partial_success(
                        failed_result=outcome.result,
                        failed_stage5_path=request.result_json,
                        selected=branch_paths,
                        job=job,
                        source_direction=direction,
                        protocol=protocol,
                        trusted_job_root=_trusted_job_root,
                    )
                    if partial_binding is not None:
                        try:
                            partial_score, partial_model = (
                                _reference_partial_candidate_score(
                                    partial_binding,
                                    stage2_path=branch_paths[2],
                                    thermal_model=protocol.thermal_model,
                                )
                            )
                        except (KeyError, RuntimeError, TypeError, ValueError):
                            partial_binding = None
                    if partial_binding is not None:
                        reference_partial_for_sign = True
                        partial_reference_candidates.append(
                            (
                                partial_score,
                                partial_model,
                                _root_sign_context or sign,
                                dict(branch_paths),
                                dict(partial_binding),
                                dict(stage_outcomes),
                            )
                        )
                        sign_outcomes[sign] = {
                            "status": "success_reference_state_only",
                            "target_state_status": outcome.status,
                            "score_hartree": partial_score,
                            "thermal_model": partial_model,
                            "stages": stage_outcomes,
                        }
            if (
                number == 5
                and outcome.status == "frequency_recovery_required"
                and _round + 1 < _max_rounds
                and not reference_partial_for_sign
            ):
                nested_safety: Dict[str, Any] = {}
                partial_count_before_nested = len(partial_reference_candidates)
                nested = _frequency_recovery(
                    job=job,
                    job_root=branch_root,
                    direction=direction,
                    base_paths=branch_paths,
                    failed=outcome,
                    protocol=protocol,
                    force=1,
                    run_id=(
                        f"{run_id}:round{_round}:mode"
                        f"{int(most_negative['mode_index_zero_based'])}:{sign}"
                    ),
                    retry_policy=retry_policy,
                    dry_run=dry_run,
                    admission=admission,
                    job_lock_fd=job_lock_fd,
                    _round=_round + 1,
                    _max_rounds=_max_rounds,
                    _tree_budget=_tree_budget,
                    _session_path=_session_path,
                    _session_id=_session_id,
                    _selection_metadata=nested_safety,
                    _escalation_endpoints=_escalation_endpoints,
                    _trusted_job_root=_trusted_job_root,
                    _partial_reference_sink=partial_reference_candidates,
                    _root_sign_context=_root_sign_context or sign,
                    _resume_branch_force_zero=_resume_branch_force_zero,
                )
                if nested is not None:
                    branch_paths = nested
                    candidate_safety.update(nested_safety)
                    stage_outcomes["iterative_frequency_recovery"] = {
                        "status": "success",
                        "round": _round + 1,
                        "frequency_recovery_safety": dict(nested_safety),
                        "active_paths": {
                            str(key): str(value) for key, value in nested.items()
                        },
                    }
                    break
                if len(partial_reference_candidates) > partial_count_before_nested:
                    reference_partial_for_sign = True
                    sign_outcomes[sign] = {
                        "status": "success_reference_state_only",
                        "source": "nested_frequency_recovery",
                        "stages": stage_outcomes,
                    }
            if outcome.status not in {"success", "skipped_current", "dry_run"}:
                success = False
                break
        if success and not dry_run:
            result = _safe_load(branch_paths[5])
            try:
                score, score_model = _frequency_candidate_score(
                    result,
                    state_label=state_label,
                    thermal_model=protocol.thermal_model,
                )
            except (RuntimeError, TypeError, ValueError) as exc:
                # A completed Hessian branch without the requested finite Gibbs
                # quantity is not a selectable minimum.  Preserve the failure
                # and still attempt the opposite displacement sign.
                sign_outcomes[sign] = {
                    "status": "failed",
                    "selection_error": f"{type(exc).__name__}: {exc}",
                    "nested_frequency_recovery_safety": (
                        dict(candidate_safety) if candidate_safety else None
                    ),
                    "stages": stage_outcomes,
                }
            else:
                candidates.append(
                    (
                        score,
                        score_model,
                        sign,
                        dict(branch_paths),
                        dict(candidate_safety),
                    )
                )
                sign_outcomes[sign] = {
                    "status": "success",
                    "score_hartree": score,
                    "thermal_model": score_model,
                    "nested_frequency_recovery_safety": (
                        dict(candidate_safety) if candidate_safety else None
                    ),
                    "stages": stage_outcomes,
                }
        elif success:
            candidates.append(
                (0.0, protocol.thermal_model, sign, dict(branch_paths), {})
            )
            sign_outcomes[sign] = {"status": "dry_run", "stages": stage_outcomes}
        elif reference_partial_for_sign:
            # Already recorded above; keep it distinct from a failed reference
            # branch while the opposite displacement sign is still attempted.
            pass
        else:
            sign_outcomes[sign] = {"status": "failed", "stages": stage_outcomes}
    if (
        root_selection_call
        and partial_reference_candidates
        and state_label == "reference_q"
    ):
        selected_partial = min(partial_reference_candidates, key=lambda item: item[0])
        best_complete_score = min((item[0] for item in candidates), default=math.inf)
        if selected_partial[0] < best_complete_score:
            (
                partial_score,
                partial_model,
                partial_sign,
                partial_paths,
                partial_binding,
                _,
            ) = selected_partial
            reference_success_count = len(
                {item[2] for item in partial_reference_candidates}
                | {item[2] for item in candidates}
            )
            reference_both_signs = reference_success_count == 2
            session = _safe_load(_session_path)
            reference_safety = {
                "frequency_recovery_session_id": _session_id,
                "frequency_recovery_source_attempt_id": session.get(
                    "source_attempt_id"
                ),
                "frequency_recovery_action_id": session.get("action_id"),
                "frequency_recovery_diagnostic_sha256": file_sha256(diagnostic_path),
                "selected_mode_index_zero_based": int(
                    most_negative["mode_index_zero_based"]
                ),
                "selected_sign": partial_sign,
                "selection_thermal_model": partial_model,
                "selected_state_gibbs_hartree": partial_score,
                "frequency_recovery_round": _round,
                "max_frequency_recovery_rounds": _max_rounds,
                "frequency_tree_correction_budget": _tree_budget.limit,
                "frequency_tree_corrections_used": _tree_budget.used,
                "minimum_validated": True,
                "both_signs_succeeded": reference_both_signs,
                "partial_sign_success": not reference_both_signs,
                "minimum_not_guaranteed": not reference_both_signs,
                "sign_outcomes": dict(sign_outcomes),
            }
            _publish_pending_common_reference(
                job=job,
                job_root=_trusted_job_root,
                source_direction=direction,
                selected=partial_paths,
                session_path=_session_path,
                session_id=_session_id,
                partial_binding=partial_binding,
                reference_safety=reference_safety,
                protocol=protocol,
            )
            return None
    # Both signs are always attempted.  A sole state-valid positive minimum is
    # usable, but the pointer records that the two-sided minimum comparison is
    # incomplete rather than pretending the failed branch never existed.
    if not candidates:
        if root_selection_call:
            session = _safe_load(_session_path)
            _atomic_json(
                _session_path,
                {
                    **dict(session),
                    "status": "running",
                    "frequency_tree_corrections_used": _tree_budget.used,
                    "sign_outcomes": sign_outcomes,
                    "updated_at": time.time(),
                },
            )
            if (
                _tree_budget.used == _tree_budget.limit
                and _escalation_endpoints
                and int(
                    _safe_load(_session_path).get(
                        "exact_hessian_correction_budget", 0
                    )
                )
                > 0
            ):
                selected_endpoint, endpoint_selection = (
                    _select_frequency_endpoint(_escalation_endpoints)
                )
                selection_session = _safe_load(_session_path)
                _atomic_json(
                    _session_path,
                    {
                        **dict(selection_session),
                        "exact_hessian_endpoint_selection": endpoint_selection,
                        "updated_at": time.time(),
                    },
                )
                selected_exact = _run_exact_hessian_escalation(
                    job=job,
                    job_root=_trusted_job_root,
                    direction=direction,
                    endpoint=selected_endpoint,
                    protocol=protocol,
                    run_id=run_id,
                    retry_policy=retry_policy,
                    admission=admission,
                    job_lock_fd=job_lock_fd,
                    session_path=_session_path,
                    session_id=_session_id,
                    tree_budget=_tree_budget,
                )
                if selected_exact is not None and _selection_metadata is not None:
                    exact_pointer = _safe_load(
                        _trusted_job_root
                        / "pipeline"
                        / f"active_paths.{direction}.json"
                    )
                    _selection_metadata.update(
                        _frequency_pointer_safety(exact_pointer)
                    )
                return selected_exact
            session = _safe_load(_session_path)
            _atomic_json(
                _session_path,
                {
                    **dict(session),
                    "status": "failed",
                    "frequency_tree_corrections_used": _tree_budget.used,
                    "sign_outcomes": sign_outcomes,
                    "exact_hessian_status": (
                        "ineligible_displacement_budget_not_exhausted"
                        if _tree_budget.used != _tree_budget.limit
                        else "ineligible_no_authenticated_endpoint"
                        if not _escalation_endpoints
                        else "disabled"
                    ),
                    "completed_at": time.time(),
                },
            )
        return None
    score, score_model, selected_sign, selected, selected_safety = min(
        candidates, key=lambda item: item[0]
    )
    nested_minimum_not_guaranteed = any(
        safety.get("minimum_not_guaranteed") is True
        or safety.get("partial_sign_success") is True
        for _, _, _, _, safety in candidates
    )
    reference_candidate_count = (
        len(
            {item[2] for item in candidates}
            | {item[2] for item in partial_reference_candidates}
        )
        if state_label == "reference_q"
        else len(candidates)
    )
    partial_sign_success = (
        reference_candidate_count == 1 or nested_minimum_not_guaranteed
    )
    minimum_not_guaranteed = (
        reference_candidate_count == 1 or nested_minimum_not_guaranteed
    )
    both_signs_succeeded = (
        reference_candidate_count == 2 and not minimum_not_guaranteed
    )
    if not dry_run:
        pointer_payload = {
            "schema_version": 1,
            "status": "selected_frequency_recovery",
            "tag": job.tag,
            "direction": direction,
            "frequency_recovery_session_id": _session_id,
            "frequency_recovery_source_attempt_id": _safe_load(_session_path).get(
                "source_attempt_id"
            ),
            "frequency_recovery_action_id": _safe_load(_session_path).get("action_id"),
            "frequency_recovery_diagnostic_sha256": file_sha256(diagnostic_path),
            "selection_policy": "lowest_state_free_energy_among_positive_frequency_plus_minus_branches",
            "state_label": state_label,
            "selected_mode_index_zero_based": int(
                most_negative["mode_index_zero_based"]
            ),
            "selected_sign": selected_sign,
            "selection_thermal_model": score_model,
            "selected_state_gibbs_hartree": score,
            "frequency_recovery_round": _round,
            "max_frequency_recovery_rounds": _max_rounds,
            "frequency_tree_correction_budget": _tree_budget.limit,
            "frequency_tree_corrections_used": _tree_budget.used,
            "both_signs_succeeded": both_signs_succeeded,
            "partial_sign_success": partial_sign_success,
            "minimum_not_guaranteed": minimum_not_guaranteed,
            "minimum_validated": True,
            "minimum_validation_scope": (
                "harmonic_local_minimum_for_the_selected_state_and_geometry; "
                "not_a_global_conformer_minimum_claim"
            ),
            "selected_candidate_nested_frequency_recovery_safety": (
                dict(selected_safety) if selected_safety else None
            ),
            "sign_outcomes": sign_outcomes,
            "stage_result_paths": {
                str(key): str(path) for key, path in selected.items()
            },
            "stage_result_sha256": {
                str(key): file_sha256(path)
                for key, path in selected.items()
                if path.is_file()
            },
        }
        inherited_reference_safety = _authenticated_reference_safety_for_paths(
            job_root=job_root,
            job=job,
            direction=direction,
            protocol=protocol,
            expected_paths=selected,
        )
        pointer_payload = {
            **pointer_payload,
            **_merge_frequency_pointer_safety(
                pointer_payload, inherited_reference_safety
            ),
        }
        if state_label == "reference_q" and root_selection_call:
            _publish_full_common_reference(
                job=job,
                job_root=_trusted_job_root,
                source_direction=direction,
                selected=selected,
                source_payload=pointer_payload,
                session_path=_session_path,
                session_id=_session_id,
                protocol=protocol,
                session_updates={
                    "frequency_tree_corrections_used": _tree_budget.used,
                    "selected_sign": selected_sign,
                    "partial_sign_success": partial_sign_success,
                    "minimum_not_guaranteed": minimum_not_guaranteed,
                    "minimum_validated": True,
                    "both_signs_succeeded": both_signs_succeeded,
                    "selected_candidate_nested_frequency_recovery_safety": (
                        dict(selected_safety) if selected_safety else None
                    ),
                    "sign_outcomes": sign_outcomes,
                },
            )
        else:
            _atomic_json(
                job_root / "pipeline" / f"active_paths.{direction}.json",
                pointer_payload,
            )
        if root_selection_call and state_label != "reference_q":
            session = _safe_load(_session_path)
            _atomic_json(
                _session_path,
                {
                    **dict(session),
                    "status": "success",
                    "frequency_tree_corrections_used": _tree_budget.used,
                    "selected_sign": selected_sign,
                    "partial_sign_success": partial_sign_success,
                    "minimum_not_guaranteed": minimum_not_guaranteed,
                    "minimum_validated": True,
                    "both_signs_succeeded": both_signs_succeeded,
                    "selected_candidate_nested_frequency_recovery_safety": (
                        dict(selected_safety) if selected_safety else None
                    ),
                    "sign_outcomes": sign_outcomes,
                    "stage_result_paths": pointer_payload["stage_result_paths"],
                    "stage_result_sha256": pointer_payload["stage_result_sha256"],
                    "completed_at": time.time(),
                },
            )
        if _selection_metadata is not None:
            _selection_metadata.update(
                {
                    key: pointer_payload[key]
                    for key in FREQUENCY_POINTER_SAFETY_KEYS
                    if key in pointer_payload
                }
            )
    return selected


def _execute_job_unlocked(
    *,
    job: WorkflowJob,
    project_root: Path,
    protocol: Protocol,
    force: int,
    run_id: str,
    retry_policy: RetryPolicy,
    dry_run: bool,
    admission: Optional[GpuAdmissionController] = None,
    job_lock_fd: Optional[int] = None,
) -> Dict[str, Any]:
    job_root = project_root / "jobs" / job.tag
    if not dry_run:
        job_root.mkdir(parents=True, exist_ok=True)
    if force == 0 and not dry_run:
        _reconcile_interrupted_pending_publications(
            job_root=job_root,
            job=job,
            protocol=protocol,
        )
    record: Dict[str, Any] = {
        "case_id": job.case_id,
        "conformer_id": job.conformer_id,
        "tag": job.tag,
        "job_root": str(job_root),
        "directions": {},
    }
    accepted = {"success", "skipped_current", "dry_run"}

    def outcome_record(outcome: StageOutcome) -> Dict[str, Any]:
        value = {
            "status": outcome.status,
            "result_json": str(outcome.request.result_json),
            "decision": outcome.decision,
        }
        if outcome.status == "dry_run":
            value["plan"] = dict(outcome.result)
        return value

    # Reference optimization and frontier evaluation are shared by every
    # direction.  In particular FORCE=1 must not overwrite them once per
    # direction and invalidate an already completed reduction/oxidation chain.
    shared_direction = job.directions[0]
    shared_paths = _canonical_paths(job_root, job.tag, shared_direction)
    shared_executor = StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=force,
        run_id=f"{run_id}:{job.tag}:shared",
        retry_policy=retry_policy,
        dry_run=dry_run,
        admission=admission,
        job_lock_fd=job_lock_fd,
    )
    shared_outcomes: Dict[str, Any] = {}
    shared_ok = True
    for number in (1, 2):
        request = _stage_request(
            job=job,
            job_root=job_root,
            paths=shared_paths,
            stage=number,
            direction=shared_direction,
            protocol=protocol,
        )
        outcome = shared_executor.run(request, shared_paths)
        shared_outcomes[f"stage{number}"] = outcome_record(outcome)
        if outcome.status not in accepted:
            shared_ok = False
            break

    shared_reference_override: Optional[Dict[int, Path]] = None
    shared_reference_safety: Dict[str, Any] = {}
    shared_reference_source_direction: Optional[str] = None
    sequential_pending_stop = False
    for direction in job.directions:
        outcomes = dict(shared_outcomes)
        if sequential_pending_stop:
            record["directions"][direction] = {
                "stages": outcomes,
                "status": "failed",
                "pending_reason": (
                    "new common reference selected; target-state frequency "
                    "recovery starts with a fresh budget on the next FORCE=0 run"
                ),
            }
            continue
        if not shared_ok:
            record["directions"][direction] = {
                "stages": outcomes,
                "status": "failed",
            }
            continue

        paths = _validated_active_paths(
            job=job,
            job_root=job_root,
            direction=direction,
            protocol=protocol,
            force=force,
            run_id=run_id,
            mutate=not dry_run,
        )
        canonical = _canonical_paths(job_root, job.tag, direction)
        if shared_reference_override is not None:
            paths[1] = shared_reference_override[1]
            paths[2] = shared_reference_override[2]
        # An authenticated active pointer may select a reference-state
        # frequency-recovery branch.  It must still satisfy the current method
        # contract; otherwise abandon the whole pointer, not a mixture of it.
        if any(paths[number] != canonical[number] for number in (1, 2)):
            active_shared_current = True
            for number in (1, 2):
                request = _stage_request(
                    job=job,
                    job_root=paths[number].parent.parent.parent,
                    paths=paths,
                    stage=number,
                    direction=direction,
                    protocol=protocol,
                )
                if not _is_current(request, job, paths, protocol):
                    active_shared_current = False
                    break
                outcomes[f"stage{number}"] = {
                    "status": "skipped_current",
                    "result_json": str(paths[number]),
                    "decision": None,
                }
            if not active_shared_current:
                paths = canonical
                outcomes = dict(shared_outcomes)
            elif shared_reference_override is None:
                shared_reference_override = {1: paths[1], 2: paths[2]}
                active_pointer = _safe_load(
                    job_root / "pipeline" / f"active_paths.{direction}.json"
                )
                if active_pointer.get("state_label") == "reference_q":
                    shared_reference_safety = _frequency_pointer_safety(active_pointer)
                    shared_reference_source_direction = direction

        required_failed = False
        sequence = ([3] if protocol.run_stage3 else []) + [4] + (
            [5] if protocol.run_stage5 else []
        )
        for number in sequence:
            stage_root = _output_dir_for_result(
                paths[number], number, direction
            ).parent
            executor = StageExecutor(
                job=job,
                job_root=stage_root,
                protocol=protocol,
                force=force,
                run_id=f"{run_id}:{job.tag}:{direction}:stage{number}",
                retry_policy=retry_policy,
                dry_run=dry_run,
                admission=admission,
                job_lock_fd=job_lock_fd,
            )
            request = _stage_request(
                job=job,
                job_root=stage_root,
                paths=paths,
                stage=number,
                direction=direction,
                protocol=protocol,
            )
            outcome = executor.run(request, paths)
            outcomes[f"stage{number}"] = outcome_record(outcome)
            if number == 3:
                # Stage 3 is an optional fixed-geometry diagnostic.  Preserve
                # its failure, but do not suppress the required adiabatic path.
                continue
            if outcome.status == "frequency_recovery_required":
                (
                    frequency_state_label,
                    _,
                    _,
                    _,
                    _,
                ) = _linked_frequency_diagnostic(outcome.result)
                paths_before_recovery = dict(paths)
                recovered = _frequency_recovery(
                    job=job,
                    job_root=job_root,
                    direction=direction,
                    base_paths=paths,
                    failed=outcome,
                    protocol=protocol,
                    force=force,
                    run_id=run_id,
                    retry_policy=retry_policy,
                    dry_run=dry_run,
                    admission=admission,
                    job_lock_fd=job_lock_fd,
                )
                if recovered is not None:
                    paths = recovered
                    outcomes[f"stage{number}"] = {
                        **outcomes[f"stage{number}"],
                        "status": "dry_run" if dry_run else "success",
                        "initial_status": "frequency_recovery_required",
                        "result_json": str(paths[number]),
                    }
                    for selected_stage in (1, 2, 4, 5):
                        if selected_stage == number:
                            continue
                        if paths[selected_stage].is_file() or dry_run:
                            outcomes[f"stage{selected_stage}"] = {
                                "status": "dry_run" if dry_run else "success",
                                "result_json": str(paths[selected_stage]),
                                "decision": None,
                                "frequency_recovery_selected": True,
                            }
                    outcomes["frequency_recovery"] = {
                        "status": "dry_run" if dry_run else "success",
                        "active_paths": {
                            str(key): str(value) for key, value in paths.items()
                        },
                    }
                    if frequency_state_label == "reference_q":
                        shared_reference_override = {1: paths[1], 2: paths[2]}
                        selected_reference_pointer = _safe_load(
                            job_root
                            / "pipeline"
                            / f"active_paths.{direction}.json"
                        )
                        selected_reference_safety = _frequency_pointer_safety(
                            selected_reference_pointer
                        )
                        shared_reference_safety = dict(selected_reference_safety)
                        shared_reference_source_direction = direction
                        if record["directions"] and not dry_run:
                            # A later direction found a new common reference
                            # minimum.  Earlier direction-specific results are
                            # now stale and must never be reported as success.
                            for prior_direction, prior in record["directions"].items():
                                prior["status"] = "failed"
                                prior["invalidated_reason"] = (
                                    "a later direction selected a different "
                                    "reference-state frequency-recovery minimum; rerun required"
                                )
                                # The job-wide publication transaction already
                                # installed an authenticated pending pointer for
                                # every non-source direction before the source
                                # recovery returned.  Rewriting it here would
                                # create an unauthenticated mixed-reference
                                # crash window.
                        if (
                            paths_before_recovery[1] == paths[1]
                            and paths_before_recovery[2] == paths[2]
                        ):
                            raise RuntimeError(
                                "reference frequency recovery did not replace shared Stage 1/2 paths"
                            )
                    break
                pending_pointer = _safe_load(
                    job_root / "pipeline" / f"active_paths.{direction}.json"
                )
                if (
                    frequency_state_label == "reference_q"
                    and pending_pointer.get("pending_common_reference_policy_version")
                    == PENDING_COMMON_REFERENCE_POLICY_VERSION
                    and _pending_common_reference_payload_valid(
                        pending_pointer,
                        job_root=job_root,
                        job=job,
                        direction=direction,
                        protocol=protocol,
                    )
                ):
                    pending_paths = _validated_active_paths(
                        job=job,
                        job_root=job_root,
                        direction=direction,
                        protocol=protocol,
                        force=0,
                        run_id=run_id,
                        mutate=False,
                    )
                    shared_reference_override = {
                        1: pending_paths[1],
                        2: pending_paths[2],
                    }
                    shared_reference_safety = _frequency_pointer_safety(
                        pending_pointer
                    )
                    shared_reference_source_direction = direction
                    outcomes["frequency_recovery"] = {
                        "status": "pending_target_frequency_recovery",
                        "selection_policy": pending_pointer.get("selection_policy"),
                        "selected_reference_paths": {
                            "1": str(pending_paths[1]),
                            "2": str(pending_paths[2]),
                        },
                    }
                    for prior in record["directions"].values():
                        prior["status"] = "failed"
                        prior["invalidated_reason"] = (
                            "new common reference minimum selected; direction-specific "
                            "Stage 4/5 must be recomputed"
                        )
                    required_failed = True
                    sequential_pending_stop = True
                    break
            if outcome.status not in accepted:
                required_failed = True
                break

        required_numbers = {1, 2, 4} | ({5} if protocol.run_stage5 else set())
        direction_success = (
            not required_failed
            and all(
                outcomes.get(f"stage{number}", {}).get("status") in accepted
                for number in required_numbers
            )
        )
        record["directions"][direction] = {
            "stages": outcomes,
            "status": "success" if direction_success else "failed",
        }
        if (
            direction_success
            and not dry_run
            and any(paths[key] != canonical[key] for key in (1, 2, 4, 5))
        ):
            pointer_path = job_root / "pipeline" / f"active_paths.{direction}.json"
            existing_pointer = _safe_load(pointer_path)
            existing_paths = existing_pointer.get("stage_result_paths")
            existing_hashes = existing_pointer.get("stage_result_sha256")
            preserve_existing_selection = bool(
                existing_pointer.get("status") == "selected_frequency_recovery"
                and existing_pointer.get("tag") == job.tag
                and existing_pointer.get("direction") == direction
                and isinstance(existing_paths, Mapping)
                and isinstance(existing_hashes, Mapping)
                and all(
                    isinstance(existing_paths.get(str(key)), str)
                    and Path(existing_paths[str(key)]).expanduser().resolve()
                    == value.expanduser().resolve()
                    and existing_hashes.get(str(key)) == file_sha256(value)
                    for key, value in paths.items()
                    if value.is_file()
                )
            )
            preserve_pending_reference = bool(
                existing_pointer.get("status") == "selected_frequency_recovery"
                and existing_pointer.get("tag") == job.tag
                and existing_pointer.get("direction") == direction
                and existing_pointer.get("selection_policy")
                == "new_common_reference_pending_direction_recompute"
                and isinstance(existing_paths, Mapping)
                and isinstance(existing_hashes, Mapping)
                and all(
                    isinstance(existing_paths.get(str(key)), str)
                    and Path(existing_paths[str(key)]).expanduser().resolve()
                    == paths[key].expanduser().resolve()
                    and existing_hashes.get(str(key)) == file_sha256(paths[key])
                    for key in (1, 2)
                )
            )
            preserved = (
                dict(existing_pointer)
                if preserve_existing_selection or preserve_pending_reference
                else {}
            )
            inherited_reference_safety = (
                shared_reference_safety
                if shared_reference_override is not None
                and paths[1] == shared_reference_override[1]
                and direction != shared_reference_source_direction
                else {}
            )
            combined_frequency_safety = _merge_frequency_pointer_safety(
                preserved, inherited_reference_safety
            )
            _atomic_json(
                pointer_path,
                {
                    **preserved,
                    **combined_frequency_safety,
                    "schema_version": 1,
                    "status": "selected_frequency_recovery",
                    "tag": job.tag,
                    "direction": direction,
                    "selection_policy": (
                        "recomputed_from_selected_common_reference"
                        if preserve_pending_reference
                        else preserved.get(
                            "selection_policy",
                            "propagated_common_reference_or_selected_target_minimum",
                        )
                    ),
                    "state_label": preserved.get(
                        "state_label",
                        (
                            "reference_q"
                            if shared_reference_override is not None
                            and paths[1] == shared_reference_override[1]
                            else "target_state"
                        ),
                    ),
                    "stage_result_paths": {
                        str(key): str(value) for key, value in paths.items()
                    },
                    "stage_result_sha256": {
                        str(key): file_sha256(value)
                        for key, value in paths.items()
                        if value.is_file()
                    },
                },
            )
    record["status"] = (
        "success"
        if all(value["status"] == "success" for value in record["directions"].values())
        else "failed"
    )
    if not dry_run:
        _atomic_json(job_root / "pipeline" / "latest_job_summary.json", record)
    return record


def execute_job(
    *,
    job: WorkflowJob,
    project_root: Path,
    protocol: Protocol,
    force: int,
    run_id: str,
    retry_policy: RetryPolicy,
    dry_run: bool,
    admission: Optional[GpuAdmissionController] = None,
) -> Dict[str, Any]:
    """Execute one job while excluding concurrent coordinators for that tag."""

    job_root = project_root / "jobs" / job.tag
    if dry_run:
        # Lock acquisition itself creates/updates a durable lock file.  Since
        # every downstream dry-run path is read-only, no coordinator lock is
        # needed and the project tree must remain byte-for-byte untouched.
        return _execute_job_unlocked(
            job=job,
            project_root=project_root,
            protocol=protocol,
            force=force,
            run_id=run_id,
            retry_policy=retry_policy,
            dry_run=True,
            admission=admission,
            job_lock_fd=None,
        )
    with _job_execution_lock(job_root, run_id) as job_lock_fd:
        if force == 1 and not dry_run:
            # FORCE=1 starts a canonical lineage.  Ignoring an old selected
            # frequency branch only in memory is insufficient: a later
            # FORCE=0 would resurrect that pointer after canonical success.
            _supersede_pending_common_reference_sessions(
                job_root=job_root,
                job=job,
                run_id=run_id,
            )
            for direction in SUPPORTED_REDOX_DIRECTIONS:
                _retire_active_paths_pointer(
                    job_root,
                    tag=job.tag,
                    direction=direction,
                    run_id=run_id,
                    reason="explicit_force_1_canonical_reset",
                )
        return _execute_job_unlocked(
            job=job,
            project_root=project_root,
            protocol=protocol,
            force=force,
            run_id=run_id,
            retry_policy=retry_policy,
            dry_run=dry_run,
            admission=admission,
            job_lock_fd=job_lock_fd,
        )


_MANIFEST_PROTOCOL_FIELDS: Mapping[str, str] = {
    "python": "str",
    "device": "str",
    "opt_xc": "str",
    "opt_basis": "str",
    "final_xc": "str",
    "final_basis": "str",
    "pcm_method": "str",
    "pcm_eps": "float",
    "pcm_lebedev_order": "int",
    "maxsteps": "int",
    "geometry_retry_steps": "int",
    "geometry_retry_max": "int",
    "geometry_trend_window": "int",
    "geometry_retry_trust": "float",
    "geometry_retry_tmax": "float",
    "frontier_window": "int",
    "thermal_model": "str",
    "reference_profile_json": "path",
    "run_stage3": "bool",
    "run_stage5": "bool",
    "radical_analysis": "bool",
    "cube_resolution_bohr": "float",
    "cube_margin_bohr": "float",
    "radical_localization_threshold": "float",
    "radical_localization_margin": "float",
    "allow_extreme_charge": "bool",
    "max_center_gradient_au": "float",
    "max_hessian_antisymmetry": "float",
    "scf_recovery_fresh_guesses": "string_list",
    "scf_recovery_seed_basis": "optional_str",
    "scf_recovery_final_seed_basis": "optional_str",
    "scf_recovery_newton": "bool",
    "frequency_exact_hessian_max": "int",
}
_MANIFEST_EXECUTION_FIELDS: Mapping[str, str] = {
    "max_parallel": "int",
    "gpu_utilization_threshold": "optional_float",
    "gpu_poll_seconds": "float",
    "only_tags": "string_list",
    "dry_run": "bool",
}
_MANIFEST_RETRY_FIELDS: Mapping[str, str] = {
    "max_total_corrections": "int",
    "max_same_failure": "int",
    "handler_budgets": "budget_mapping",
    "action_budgets": "budget_mapping",
}

# Keep manifest budget keys fail-closed.  RetryPolicy deliberately treats a
# missing handler budget as zero and ignores action-budget entries that never
# match a CorrectionAction; without this registry a one-character typo would
# therefore change retry behaviour silently.
_KNOWN_RETRY_ACTIONS: Mapping[str, frozenset[str]] = {
    "InputAndProvenanceHandler": frozenset(
        {
            "rebuild_input_and_provenance_manifest",
            "restart_generation_from_pristine_input",
        }
    ),
    "ArtifactCorruptionHandler": frozenset(
        {
            "quarantine_and_regenerate_artifacts",
            "restart_generation_from_pristine_input",
        }
    ),
    "OOMHandler": frozenset(
        {"reschedule_exclusive_accelerator", "reduce_backend_memory_footprint"}
    ),
    "WalltimePreemptionHandler": frozenset(
        {"resume_after_preemption", "request_longer_walltime"}
    ),
    "PCMBackendHandler": frozenset(
        {"reinitialize_pcm_backend", "tighten_pcm_numerics"}
    ),
    "HessianCapabilityHandler": frozenset(
        {"select_profile_compatible_hessian_backend", "restart_hessian_backend"}
    ),
    "CoordinateSystemHandler": frozenset(
        {"rebuild_internal_coordinates", "switch_optimizer_to_cartesian_coordinates"}
    ),
    "SCFConvergenceHandler": frozenset(
        {
            "increase_scf_iterations",
            "stabilize_scf_and_deshift",
            "use_alternate_scf_solver",
            "restart_with_fresh_density_guess",
            "lower_level_density_guess_then_target_cleanup",
        }
    ),
    "ElectronicStateHandler": frozenset(
        {
            "stability_analysis_and_restart",
            "state_following_from_last_valid_checkpoint",
            "alternate_configured_electronic_guess",
        }
    ),
    "GeometryStagnationHandler": frozenset(
        {
            "reduce_optimizer_trust_radius",
            "rebuild_initial_hessian",
            "configured_lower_level_preoptimization",
        }
    ),
    "GeometryMaxStepsHandler": frozenset(
        {"continue_from_safe_geometry_checkpoint", "continue_with_reduced_trust"}
    ),
    "FrequencyFlatteningHandler": frozenset(
        {
            "frequency_flatten_with_exact_hessian",
            "frequency_flatten_from_mode_displacements",
        }
    ),
}


def _validate_manifest_budget_keys(
    mapping: Mapping[str, int],
    *,
    kind: str,
    label: str,
) -> None:
    known_handlers = frozenset(RetryPolicy().handler_budgets)
    if kind == "handler_budgets":
        unknown = sorted(set(mapping) - known_handlers)
        if unknown:
            raise ValueError(f"{label} contains unknown retry handlers: {unknown}")
        return
    if kind != "action_budgets":
        raise AssertionError(f"unknown retry budget kind: {kind}")
    malformed: List[str] = []
    unknown: List[str] = []
    for composite in mapping:
        if composite.count(":") != 1:
            malformed.append(composite)
            continue
        handler, action_type = composite.split(":", 1)
        if not handler or not action_type:
            malformed.append(composite)
            continue
        if handler not in known_handlers or action_type not in _KNOWN_RETRY_ACTIONS.get(
            handler, frozenset()
        ):
            unknown.append(composite)
    if malformed:
        raise ValueError(
            f"{label} keys must use KnownHandler:known_action_type: {sorted(malformed)}"
        )
    if unknown:
        raise ValueError(f"{label} contains unknown retry actions: {sorted(unknown)}")


def _coerce_manifest_value(
    value: Any,
    kind: str,
    *,
    label: str,
    manifest_path: Path,
) -> Any:
    if kind in {"str", "path"}:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a non-empty string")
        if kind == "path":
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = manifest_path.parent / path
            return str(path.resolve())
        return value
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{label} must be a JSON boolean")
        return value
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{label} must be a JSON integer")
        return int(value)
    if kind in {"float", "optional_float"}:
        if value is None and kind == "optional_float":
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must be a finite JSON number")
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError(f"{label} must be finite")
        return converted
    if kind == "string_list":
        if not isinstance(value, list) or any(
            not isinstance(item, str) or not item for item in value
        ):
            raise ValueError(f"{label} must be a list of non-empty strings")
        return list(value)
    if kind == "optional_str":
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be null or a non-empty string")
        return value.strip()
    if kind == "budget_mapping":
        if not isinstance(value, Mapping):
            raise ValueError(f"{label} must be an object")
        normalized: Dict[str, int] = {}
        for raw_key, raw_limit in value.items():
            if not isinstance(raw_key, str) or not raw_key:
                raise ValueError(f"{label} keys must be non-empty strings")
            if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 0:
                raise ValueError(f"{label}.{raw_key} must be a non-negative integer")
            normalized[raw_key] = int(raw_limit)
        return normalized
    raise AssertionError(f"unknown manifest coercion kind: {kind}")


def _apply_manifest_defaults(
    args: argparse.Namespace,
    manifest: Any,
    parser: argparse.ArgumentParser,
    argv: Sequence[str],
) -> None:
    """Merge manifest defaults, with an explicitly supplied CLI option winning."""

    actions = {action.dest: action for action in parser._actions}

    def supplied(dest: str) -> bool:
        action = actions.get(dest)
        if action is None:
            return False
        return any(
            token == option or token.startswith(option + "=")
            for token in argv
            for option in action.option_strings
        )

    sections = (
        ("protocol", manifest.protocol, _MANIFEST_PROTOCOL_FIELDS),
        ("retry_policy", manifest.retry_policy, _MANIFEST_RETRY_FIELDS),
        ("execution", manifest.execution, _MANIFEST_EXECUTION_FIELDS),
    )
    for section_name, section, supported in sections:
        seen: set[str] = set()
        for raw_key, raw_value in section.items():
            key = str(raw_key).replace("-", "_")
            if key in seen:
                raise ValueError(
                    f"manifest {section_name} contains duplicate normalized key {key!r}"
                )
            seen.add(key)
            if key not in supported:
                raise ValueError(
                    f"unsupported manifest {section_name} key {raw_key!r}; "
                    "the runner refuses to ignore executable configuration"
                )
            if supplied(key):
                continue
            converted = _coerce_manifest_value(
                raw_value,
                supported[key],
                label=f"manifest.{section_name}.{raw_key}",
                manifest_path=manifest.path,
            )
            if key in {"handler_budgets", "action_budgets"}:
                _validate_manifest_budget_keys(
                    converted,
                    kind=key,
                    label=f"manifest.{section_name}.{raw_key}",
                )
                setattr(args, f"manifest_{key}", converted)
            else:
                setattr(args, key, converted)


def _protocol_from_args(args: argparse.Namespace) -> Protocol:
    if args.pcm_eps is None:
        raise ValueError("--pcm-eps or manifest.protocol.pcm_eps is required")
    if args.reference_profile_json is None and args.run_stage5:
        raise ValueError(
            "--reference-profile-json or manifest.protocol.reference_profile_json "
            "is required when Stage 5 is enabled"
        )
    profile = (
        Path(args.reference_profile_json).expanduser().resolve()
        if args.reference_profile_json is not None
        else Path("__reference_profile_not_configured__.json").resolve()
    )
    if args.run_stage5 and not profile.is_file():
        raise ValueError("--reference-profile-json must exist when Stage 5 is enabled")
    configured_python = shutil.which(str(args.python))
    if configured_python is None:
        candidate_python = Path(str(args.python)).expanduser()
        configured_python = str(candidate_python.resolve()) if candidate_python.is_file() else None
    if configured_python is None:
        raise ValueError(f"--python executable does not exist: {args.python!r}")
    if Path(configured_python).resolve() != Path(sys.executable).resolve():
        raise ValueError(
            "--python must resolve to the coordinator interpreter because "
            "stage-current software-version validation runs in-process"
        )
    fresh_guesses = tuple(str(value).strip().lower() for value in args.scf_recovery_fresh_guesses)
    if (
        not fresh_guesses
        or len(set(fresh_guesses)) != len(fresh_guesses)
        or any(guess not in SUPPORTED_FRESH_GUESSES for guess in fresh_guesses)
    ):
        raise ValueError(
            "--scf-recovery-fresh-guesses must be a non-empty, duplicate-free "
            f"subset of {sorted(SUPPORTED_FRESH_GUESSES)}"
        )
    seed_basis_value = args.scf_recovery_seed_basis
    seed_basis = (
        None
        if seed_basis_value is None
        or str(seed_basis_value).strip().lower() in {"none", "off", "disabled"}
        else str(seed_basis_value).strip()
    )
    if seed_basis is not None and seed_basis.lower() == str(args.opt_basis).lower():
        raise ValueError(
            "--scf-recovery-seed-basis must differ from the production optimization basis"
        )
    final_seed_basis_value = args.scf_recovery_final_seed_basis
    final_seed_basis = (
        None
        if final_seed_basis_value is None
        or str(final_seed_basis_value).strip().lower()
        in {"none", "off", "disabled"}
        else str(final_seed_basis_value).strip()
    )
    if (
        final_seed_basis is not None
        and final_seed_basis.lower() == str(args.final_basis).lower()
    ):
        raise ValueError(
            "--scf-recovery-final-seed-basis must differ from the production final basis"
        )
    return Protocol(
        python=str(Path(configured_python).resolve()),
        device=args.device,
        opt_xc=args.opt_xc,
        opt_basis=args.opt_basis,
        final_xc=args.final_xc,
        final_basis=args.final_basis,
        pcm_method=args.pcm_method,
        pcm_eps=args.pcm_eps,
        pcm_lebedev_order=args.pcm_lebedev_order,
        maxsteps=args.maxsteps,
        geometry_retry_steps=args.geometry_retry_steps,
        geometry_retry_max=args.geometry_retry_max,
        geometry_trend_window=args.geometry_trend_window,
        geometry_retry_trust=args.geometry_retry_trust,
        geometry_retry_tmax=args.geometry_retry_tmax,
        frontier_window=args.frontier_window,
        thermal_model=args.thermal_model,
        reference_profile_json=profile,
        run_stage3=args.run_stage3,
        run_stage5=args.run_stage5,
        radical_analysis=args.radical_analysis,
        cube_resolution_bohr=args.cube_resolution_bohr,
        cube_margin_bohr=args.cube_margin_bohr,
        radical_localization_threshold=args.radical_localization_threshold,
        radical_localization_margin=args.radical_localization_margin,
        allow_extreme_charge=args.allow_extreme_charge,
        max_center_gradient_au=args.max_center_gradient_au,
        max_hessian_antisymmetry=args.max_hessian_antisymmetry,
        scf_recovery_fresh_guesses=fresh_guesses,
        scf_recovery_seed_basis=seed_basis,
        scf_recovery_final_seed_basis=final_seed_basis,
        scf_recovery_newton=args.scf_recovery_newton,
        frequency_exact_hessian_max=args.frequency_exact_hessian_max,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--force", type=int, choices=(0, 1), default=0)
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--gpu-utilization-threshold", type=float, default=None)
    parser.add_argument("--gpu-poll-seconds", type=float, default=10.0)
    parser.add_argument("--only-tags", nargs="*", default=[])
    parser.add_argument("--opt-xc", default="wb97x-d3bj")
    parser.add_argument("--opt-basis", default="def2-svpd")
    parser.add_argument("--final-xc", default="wb97x-d3bj")
    parser.add_argument("--final-basis", default="def2-tzvpd")
    parser.add_argument("--pcm-method", default="IEF-PCM")
    parser.add_argument("--pcm-eps", type=float, default=None)
    parser.add_argument("--pcm-lebedev-order", type=int, default=29)
    parser.add_argument("--maxsteps", type=int, default=200)
    parser.add_argument("--geometry-retry-steps", type=int, default=50)
    parser.add_argument("--geometry-retry-max", type=int, default=3)
    parser.add_argument("--geometry-trend-window", type=int, default=20)
    parser.add_argument("--geometry-retry-trust", type=float, default=0.05)
    parser.add_argument("--geometry-retry-tmax", type=float, default=0.15)
    parser.add_argument("--frontier-window", type=int, default=3)
    parser.add_argument("--thermal-model", choices=("rrho", "qrrho", "both"), default="both")
    parser.add_argument("--reference-profile-json", default=None)
    parser.add_argument("--run-stage3", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-stage5", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--radical-analysis", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cube-resolution-bohr", type=float, default=0.25)
    parser.add_argument("--cube-margin-bohr", type=float, default=5.0)
    parser.add_argument("--radical-localization-threshold", type=float, default=0.55)
    parser.add_argument("--radical-localization-margin", type=float, default=0.15)
    parser.add_argument("--allow-extreme-charge", action="store_true")
    parser.add_argument("--max-center-gradient-au", type=float, default=3.0e-4)
    parser.add_argument("--max-hessian-antisymmetry", type=float, default=1.0e-5)
    parser.add_argument(
        "--scf-recovery-fresh-guesses",
        nargs="*",
        default=list(FRESH_GUESS_CANDIDATES),
        help=(
            "Ordered Stage-4 fresh density guesses after the canonical "
            "damping/de-shift ladder (default: atom huckel; vsap is explicit opt-in)."
        ),
    )
    parser.add_argument(
        "--scf-recovery-seed-basis",
        default="def2-svp",
        help=(
            "Cheaper basis used only to generate a projected Stage-4 density; "
            "use 'none' to disable."
        ),
    )
    parser.add_argument(
        "--scf-recovery-final-seed-basis",
        default="def2-tzvp",
        help=(
            "Cheaper same-cardinality basis used only to seed the final Stage-4 "
            "single point (default: def2-TZVP -> def2-TZVPD); use 'none' to disable."
        ),
    )
    parser.add_argument(
        "--scf-recovery-newton",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable one bounded Newton/CIAH density-seed attempt as the last SCF "
            "remedy. The backend capability is checked at runtime and the resulting "
            "density must still pass production DIIS cleanup."
        ),
    )
    parser.add_argument(
        "--frequency-exact-hessian-max",
        type=int,
        default=10,
        help=(
            "Maximum sequential LIBE-style Stage-5 exact-Hessian-linked "
            "OPT/FREQ cycles (default 10; 0 disables)."
        ),
    )
    parser.add_argument("--max-total-corrections", type=int, default=20)
    parser.add_argument("--max-same-failure", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    argv = sys.argv[1:]
    args = parser.parse_args(argv)
    manifest = load_workflow_manifest(Path(args.manifest))
    _apply_manifest_defaults(args, manifest, parser, argv)
    if args.max_parallel < 1:
        raise ValueError("--max-parallel must be positive")
    if args.gpu_poll_seconds <= 0.0:
        raise ValueError("--gpu-poll-seconds must be positive")
    if args.device not in {"gpu", "cpu"}:
        raise ValueError("device must be gpu or cpu")
    if args.thermal_model not in {"rrho", "qrrho", "both"}:
        raise ValueError("thermal_model must be rrho, qrrho, or both")
    finite_protocol_values = {
        "pcm_eps": args.pcm_eps,
        "gpu_poll_seconds": args.gpu_poll_seconds,
        "geometry_retry_trust": args.geometry_retry_trust,
        "geometry_retry_tmax": args.geometry_retry_tmax,
        "cube_resolution_bohr": args.cube_resolution_bohr,
        "cube_margin_bohr": args.cube_margin_bohr,
        "radical_localization_threshold": args.radical_localization_threshold,
        "radical_localization_margin": args.radical_localization_margin,
        "max_center_gradient_au": args.max_center_gradient_au,
        "max_hessian_antisymmetry": args.max_hessian_antisymmetry,
    }
    if args.gpu_utilization_threshold is not None:
        finite_protocol_values["gpu_utilization_threshold"] = (
            args.gpu_utilization_threshold
        )
    nonfinite = sorted(
        key
        for key, value in finite_protocol_values.items()
        if value is None or not math.isfinite(float(value))
    )
    if nonfinite:
        raise ValueError(f"protocol/execution values must be finite: {nonfinite}")
    if args.pcm_eps is None or args.pcm_eps <= 0.0:
        raise ValueError("PCM epsilon must be positive")
    if args.pcm_lebedev_order < 1:
        raise ValueError("PCM Lebedev order must be positive")
    if args.maxsteps < 1 or args.geometry_retry_steps < 1:
        raise ValueError("geometry step budgets must be positive")
    if args.geometry_retry_max < 0:
        raise ValueError("--geometry-retry-max must be non-negative")
    if not 0 <= args.frequency_exact_hessian_max <= 10:
        raise ValueError("--frequency-exact-hessian-max must be in 0..10")
    if args.geometry_trend_window < 2:
        raise ValueError("--geometry-trend-window must be at least 2")
    if args.geometry_retry_trust <= 0 or args.geometry_retry_tmax <= 0:
        raise ValueError("geometry retry trust values must be positive")
    if args.geometry_retry_trust > args.geometry_retry_tmax:
        raise ValueError("geometry retry trust must be <= tmax")
    if args.frontier_window < 1:
        raise ValueError("--frontier-window must be positive")
    if args.cube_resolution_bohr <= 0.0 or args.cube_margin_bohr < 0.0:
        raise ValueError("radical cube resolution must be positive and margin non-negative")
    if not 0.0 <= args.radical_localization_threshold <= 1.0:
        raise ValueError("radical localization threshold must be in 0..1")
    if not 0.0 <= args.radical_localization_margin <= 1.0:
        raise ValueError("radical localization margin must be in 0..1")
    if args.max_center_gradient_au <= 0.0 or args.max_hessian_antisymmetry <= 0.0:
        raise ValueError("Stage 5 gradient and Hessian thresholds must be positive")
    if args.gpu_utilization_threshold is not None and not 0 <= args.gpu_utilization_threshold <= 100:
        raise ValueError("--gpu-utilization-threshold must be in 0..100")
    _require_coordinator_stage_python_match(args.python)
    protocol = _protocol_from_args(args)
    project_root = Path(args.project_root).expanduser().resolve()
    if not args.dry_run:
        project_root.mkdir(parents=True, exist_ok=True)
    requested = set(args.only_tags)
    known = {job.tag for job in manifest.jobs}
    unknown = sorted(requested - known)
    if unknown:
        raise ValueError(f"--only-tags contains unknown tags: {unknown}")
    jobs = [job for job in manifest.jobs if not requested or job.tag in requested]
    incompatible_state_policies = [
        job.tag for job in jobs if job.electronic_state_policy and not protocol.radical_analysis
    ]
    if incompatible_state_policies:
        raise ValueError(
            "electronic_state_policy requires radical analysis, but "
            f"--no-radical-analysis is active for jobs {incompatible_state_policies}"
        )
    default_policy = RetryPolicy()
    handler_budgets = default_policy.handler_budgets.to_dict()
    handler_budgets.update(getattr(args, "manifest_handler_budgets", {}))
    action_budgets = default_policy.action_budgets.to_dict()
    action_budgets.update(getattr(args, "manifest_action_budgets", {}))
    retry_policy = RetryPolicy(
        max_total_corrections=args.max_total_corrections,
        max_same_failure=args.max_same_failure,
        handler_budgets=handler_budgets,
        action_budgets=action_budgets,
    )
    run_id = f"direct-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:12]}"
    admission = GpuAdmissionController(
        args.max_parallel, args.gpu_utilization_threshold, args.gpu_poll_seconds
    )

    def submit(job: WorkflowJob) -> Dict[str, Any]:
        return execute_job(
            job=job,
            project_root=project_root,
            protocol=protocol,
            force=args.force,
            run_id=run_id,
            retry_policy=retry_policy,
            dry_run=args.dry_run,
            admission=admission,
        )

    records: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        future_to_job = {pool.submit(submit, job): job for job in jobs}
        for future in concurrent.futures.as_completed(future_to_job):
            job = future_to_job[future]
            try:
                records.append(future.result())
            except Exception as exc:
                records.append(
                    {
                        "case_id": job.case_id,
                        "conformer_id": job.conformer_id,
                        "tag": job.tag,
                        "status": "coordinator_failed",
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                    }
                )
    summary = {
        "schema_version": "direct-solution-run-summary-v1",
        "run_id": run_id,
        "force": args.force,
        "manifest": manifest.as_dict(),
        "manifest_file_sha256": file_sha256(Path(args.manifest).expanduser().resolve()),
        "protocol": protocol.identity(),
        "retry_policy": {
            "max_total_corrections": retry_policy.max_total_corrections,
            "max_same_failure": retry_policy.max_same_failure,
            "handler_budgets": retry_policy.handler_budgets.to_dict(),
            "action_budgets": retry_policy.action_budgets.to_dict(),
        },
        "execution": {
            "max_parallel": args.max_parallel,
            "gpu_utilization_threshold": args.gpu_utilization_threshold,
            "gpu_poll_seconds": args.gpu_poll_seconds,
            "dry_run": args.dry_run,
        },
        "jobs": sorted(records, key=lambda item: item["tag"]),
    }
    summary["status"] = (
        "success" if all(item.get("status") == "success" for item in records) else "failed"
    )
    summary_path = project_root / "pipeline" / "latest_run_summary.json"
    if args.dry_run:
        print(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
                default=_json_default,
            )
        )
    else:
        _atomic_json(summary_path, summary)
        print(summary_path)
    return 0 if summary["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
