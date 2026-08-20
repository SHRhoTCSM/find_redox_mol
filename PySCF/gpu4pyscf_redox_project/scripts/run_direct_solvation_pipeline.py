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
    "both_signs_succeeded",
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
    if not inherited:
        return current
    if not current:
        return {
            **inherited,
            "frequency_recovery_lineage": {"shared_reference": dict(inherited)},
        }
    if (
        current.get("frequency_recovery_session_id") is not None
        and current.get("frequency_recovery_session_id")
        == inherited.get("frequency_recovery_session_id")
    ):
        return current

    sources = (current, inherited)
    incomplete = any(
        source.get("minimum_not_guaranteed") is True
        or source.get("partial_sign_success") is True
        or (
            "both_signs_succeeded" in source
            and source.get("both_signs_succeeded") is not True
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
    return combined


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

    def try_consume(self) -> bool:
        with self._lock:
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


def _active_paths(job_root: Path, tag: str, direction: str, *, force: int) -> Dict[int, Path]:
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
        if valid_reference:
            # Stage 4/5 in a pending pointer are intentionally stale.  Preserve
            # the authenticated recovered common reference, but route the
            # direction-specific recomputation to canonical outputs so the old
            # immutable branch is never overwritten.
            if mutate and payload.get("downstream_paths_sanitized") is not True:
                retired_pending = _retire_active_paths_pointer(
                    job_root,
                    tag=job.tag,
                    direction=direction,
                    run_id=run_id,
                    reason="pending_common_reference_downstream_paths_sanitized",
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
    paths = _active_paths(job_root, job.tag, direction, force=force)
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
            verified_frequency_seeds = False
            if request.number == 5:
                try:
                    _frequency_seeds(evidence_result)
                    verified_frequency_seeds = True
                except (OSError, RuntimeError, TypeError, ValueError):
                    verified_frequency_seeds = False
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
                "verified_frequency_diagnostic": verified_frequency_seeds,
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
                and not self.frequency_correction_ledger.try_consume()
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


def _snapshot_parent(path: Path, root: Path, label: str) -> Path:
    target = root / f"{label}.parent.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    return target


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
) -> Optional[Dict[int, Path]]:
    if dry_run:
        # Frequency recovery is evidence-driven: signed seed branches can only
        # be planned after a real failed Hessian attempt.  A dry run must not
        # create session ledgers, parent snapshots, or branch directories.
        return None
    root_call = _tree_budget is None
    tree_limit: Optional[int] = None
    if _max_rounds is None:
        root_decision = failed.decision if isinstance(failed.decision, Mapping) else {}
        raw_snapshot = root_decision.get("correction_budget_snapshot")
        snapshot = raw_snapshot if isinstance(raw_snapshot, Mapping) else {}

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
    target_label = "reduction_q_minus_1" if direction == "reduction" else "oxidation_q_plus_1"
    affected_stage = 1 if state_label == "reference_q" else 4 if state_label == target_label else None
    if affected_stage is None:
        raise RuntimeError(f"Unsupported frequency recovery state label: {state_label!r}")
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
            pointer = _safe_load(
                job_root / "pipeline" / f"active_paths.{direction}.json"
            )
            if (
                pointer.get("status") == "selected_frequency_recovery"
                and pointer.get("frequency_recovery_session_id") == _session_id
            ):
                selected_existing = _active_paths(
                    job_root, job.tag, direction, force=0
                )
                canonical_existing = _canonical_paths(job_root, job.tag, direction)
                if any(
                    selected_existing[number] != canonical_existing[number]
                    for number in (1, 2, 4, 5)
                ):
                    if _selection_metadata is not None:
                        _selection_metadata.update(
                            {
                                key: pointer[key]
                                for key in FREQUENCY_POINTER_SAFETY_KEYS
                                if key in pointer
                            }
                        )
                    return selected_existing
            # running means a prior coordinator died mid-tree; failed means the
            # charged correction already completed without a selectable
            # minimum.  Both are fail-closed under FORCE=0 and cannot reset the
            # tree ledger merely because the coordinator was invoked again.
            return None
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
        )
    if _tree_budget is None or _session_path is None or _session_id is None:
        raise RuntimeError("frequency recovery session/ledger was not initialized")
    candidates: List[
        Tuple[float, str, str, Dict[int, Path], Dict[str, Any]]
    ] = []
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
        candidate_safety: Dict[str, Any] = {}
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
            force=1,
            run_id=(
                f"{run_id}:{job.tag}:{direction}:freq:"
                f"{int(most_negative['mode_index_zero_based'])}:{sign}"
            ),
            retry_policy=retry_policy,
            dry_run=dry_run,
            admission=admission,
            frequency_correction_ledger=_tree_budget,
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
                "decision": outcome.decision,
            }
            if (
                number == 5
                and outcome.status == "frequency_recovery_required"
                and _round + 1 < _max_rounds
            ):
                nested_safety: Dict[str, Any] = {}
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
        else:
            sign_outcomes[sign] = {"status": "failed", "stages": stage_outcomes}
    # Both signs are always attempted.  A sole state-valid positive minimum is
    # usable, but the pointer records that the two-sided minimum comparison is
    # incomplete rather than pretending the failed branch never existed.
    if not candidates:
        if root_call:
            session = _safe_load(_session_path)
            _atomic_json(
                _session_path,
                {
                    **dict(session),
                    "status": "failed",
                    "frequency_tree_corrections_used": _tree_budget.used,
                    "sign_outcomes": sign_outcomes,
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
    partial_sign_success = len(candidates) == 1 or nested_minimum_not_guaranteed
    minimum_not_guaranteed = len(candidates) == 1 or nested_minimum_not_guaranteed
    both_signs_succeeded = len(candidates) == 2 and not minimum_not_guaranteed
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
        _atomic_json(
            job_root / "pipeline" / f"active_paths.{direction}.json",
            pointer_payload,
        )
        if root_call:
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
    for direction in job.directions:
        outcomes = dict(shared_outcomes)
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
                frequency_state_label, _, _ = _frequency_seeds(outcome.result)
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
                                prior_paths = _active_paths(
                                    job_root, job.tag, prior_direction, force=0
                                )
                                prior_paths[1] = paths[1]
                                prior_paths[2] = paths[2]
                                _atomic_json(
                                    job_root
                                    / "pipeline"
                                    / f"active_paths.{prior_direction}.json",
                                    {
                                        **selected_reference_safety,
                                        "schema_version": 1,
                                        "status": "selected_frequency_recovery",
                                        "tag": job.tag,
                                        "direction": prior_direction,
                                        "selection_policy": "new_common_reference_pending_direction_recompute",
                                        "state_label": "reference_q",
                                        "stage_result_paths": {
                                            str(key): str(value)
                                            for key, value in prior_paths.items()
                                        },
                                        "stage_result_sha256": {
                                            str(key): file_sha256(value)
                                            for key, value in prior_paths.items()
                                            if value.is_file()
                                        },
                                    },
                                )
                        if (
                            paths_before_recovery[1] == paths[1]
                            and paths_before_recovery[2] == paths[2]
                        ):
                            raise RuntimeError(
                                "reference frequency recovery did not replace shared Stage 1/2 paths"
                            )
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
            for direction in job.directions:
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
