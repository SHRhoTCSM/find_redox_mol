#!/usr/bin/env python3
"""Schema-v2 stage 4: phase-consistent adiabatic relaxation by direction."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from direct_solvation_recovery import validate_frequency_recovery_seed
from radical_analysis import analyze_converged_radical
from scf_recovery import (
    SCF_RECOVERY_POLICY_VERSION,
    build_lower_basis_density_seed,
)
from redox_common import (
    GEOMETRY_RETRY_CHECKPOINT_SCHEMA_VERSION,
    GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION,
    HARTREE2EV,
    LINKED_INITIAL_HESSIAN_MODE,
    LINKED_INITIAL_HESSIAN_POLICY_VERSION,
    OPT_SETTINGS,
    SCHEMA_VERSION_V2,
    SCFConvergenceError,
    append_catalog_entry,
    atomic_write_json,
    build_mol,
    default_v2_stage_output_dir,
    electronic_only_correction_status,
    file_sha256,
    fragment_integrity_report,
    geometry_retry_method_signature,
    geometry_sha256,
    is_extremizing_direction,
    load_json,
    make_mf,
    make_trajectory_callback,
    prepare_result_layout,
    read_xyz,
    require_execution_backend_match,
    require_runtime_method_match,
    require_software_versions_match,
    resolved_method_settings,
    result_failure,
    run_geometry_optimization,
    run_scf_with_retry,
    settings_signature,
    spin_square_summary,
    write_xyz,
)


STAGE_NAME = "stage4_adiabatic_relaxation"


def _stage4_scf_recovery_error(
    exc: BaseException,
    *,
    phase: str,
    strategy: str,
) -> SCFConvergenceError:
    """Preserve SCF evidence while identifying the failed Stage-4 subphase."""

    if isinstance(exc, SCFConvergenceError):
        attempts = [dict(attempt) for attempt in exc.attempts]
        context = dict(exc.context)
    else:
        attempts = [
            {
                "attempt": 1,
                "purpose": f"{strategy}_preparation",
                "converged": False,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        ]
        context = {}
    context.update(
        {
            "scf_phase": phase,
            "scf_recovery_strategy": strategy,
        }
    )
    return SCFConvergenceError(str(exc), attempts, context=context)


def _require_initial_guess_capability(mf: Any, guess: str, *, phase: str) -> None:
    """Fail as structured SCF evidence when a backend cannot build a guess."""

    capability_key = "1e" if guess == "hcore" else guess
    required = [f"init_guess_by_{capability_key}"]
    if guess == "vsap":
        required.append("get_vsap")
    missing = [name for name in required if not callable(getattr(mf, name, None))]
    if missing:
        raise SCFConvergenceError(
            f"Backend does not support initial guess {guess!r}; missing {missing}.",
            [
                {
                    "attempt": 1,
                    "purpose": "fresh_density_capability_check",
                    "solver": "diis",
                    "converged": False,
                    "error_type": "SCFRecoveryCapabilityError",
                    "error_message": f"missing backend methods: {missing}",
                }
            ],
            context={
                "scf_phase": phase,
                "scf_recovery_strategy": "fresh_density_guess",
                "initial_guess": guess,
            },
        )


def _build_fresh_initial_density(
    mf: Any,
    mol: Any,
    guess: str,
    *,
    phase: str,
) -> tuple[Any, Dict[str, Any]]:
    """Materialize a fresh guess now so backend failures remain classifiable."""

    _require_initial_guess_capability(mf, guess, phase=phase)
    generator = getattr(mf, "get_init_guess", None)
    if not callable(generator):
        raise SCFConvergenceError(
            "Backend does not expose get_init_guess for fresh-density recovery.",
            [
                {
                    "attempt": 1,
                    "purpose": "fresh_density_capability_check",
                    "solver": "diis",
                    "converged": False,
                    "error_type": "SCFRecoveryCapabilityError",
                    "error_message": "mf.get_init_guess is unavailable",
                }
            ],
            context={
                "scf_phase": phase,
                "scf_recovery_strategy": "fresh_density_guess",
                "initial_guess": guess,
            },
        )
    try:
        density = generator(mol, key=guess)
    except Exception as exc:
        raise _stage4_scf_recovery_error(
            exc,
            phase=phase,
            strategy=f"fresh_density_guess:{guess}",
        ) from exc
    return density, {
        "strategy": "fresh_backend_density_guess",
        "initial_guess": guess,
        "scf_phase": phase,
        "production_cleanup_required": True,
    }


def adiabatic_relaxation(
    frontier_json: str,
    output_dir: str,
    direction: str,
    device: str = "gpu",
    opt_level: str = "low",
    charge_override: Optional[int] = None,
    spin_override: Optional[int] = None,
    maxsteps: Optional[int] = None,
    initial_geometry: str = "stage1_optimized",
    solvent_model: str = "smd",
    pcm_method: Optional[str] = None,
    pcm_eps: Optional[float] = None,
    pcm_lebedev_order: Optional[int] = None,
    save_trajectory: bool = True,
    xc: Optional[str] = None,
    basis: Optional[str] = None,
    allow_extreme_charge: bool = False,
    save_radical_analysis: bool = False,
    radical_output_dir: Optional[str] = None,
    radical_cube_resolution_bohr: float = 0.25,
    radical_cube_margin_bohr: float = 5.0,
    radical_localization_threshold: float = 0.55,
    radical_localization_margin: float = 0.15,
    restart_xyz: Optional[str] = None,
    restart_checkpoint_json: Optional[str] = None,
    optimizer_trust: Optional[float] = None,
    optimizer_tmax: Optional[float] = None,
    optimizer_coordinate_system: Optional[str] = None,
    protocol_initial_maxsteps: Optional[int] = None,
    geometry_attempt_id: Optional[str] = None,
    retry_generation_id: Optional[str] = None,
    allow_legacy_retry_checkpoint: bool = False,
    initial_guess: Optional[str] = None,
    density_seed_basis: Optional[str] = None,
    final_density_seed_basis: Optional[str] = None,
    scf_solver: str = "diis",
    scf_recovery_phase: str = "both",
    frequency_recovery_diagnostic_json: Optional[str] = None,
    frequency_recovery_seed_xyz: Optional[str] = None,
    frequency_recovery_parent_json: Optional[str] = None,
    optimizer_exact_initial_hessian: bool = False,
) -> Dict[str, Any]:
    if direction not in {"reduction", "oxidation"}:
        raise ValueError("direction must be 'reduction' or 'oxidation'")
    if opt_level not in {"low", "high"}:
        raise ValueError("opt_level must be 'low' or 'high'")
    if initial_geometry not in {"stage1_optimized", "raw_input"}:
        raise ValueError("initial_geometry must be 'stage1_optimized' or 'raw_input'")
    if initial_guess not in {
        None,
        "minao",
        "atom",
        "huckel",
        "hcore",
        "1e",
        "sap",
        "vsap",
    }:
        raise ValueError("Unsupported target-state initial guess")
    if scf_solver not in {"diis", "newton"}:
        raise ValueError("Unsupported target-state SCF solver")
    if scf_recovery_phase not in {"geometry", "final_sp", "both"}:
        raise ValueError(
            "Target-state SCF recovery phase must be geometry, final_sp, or both"
        )
    if density_seed_basis is not None and not str(density_seed_basis).strip():
        raise ValueError("Target density-seed basis must be non-empty")
    if final_density_seed_basis is not None and not str(final_density_seed_basis).strip():
        raise ValueError("Final-SP density-seed basis must be non-empty")
    active_recovery_strategies = sum(
        (
            initial_guess is not None,
            density_seed_basis is not None or final_density_seed_basis is not None,
            scf_solver != "diis",
        )
    )
    if active_recovery_strategies > 1:
        raise ValueError(
            "Use exactly one Stage-4 SCF recovery strategy per retry attempt"
        )
    apply_geometry_recovery = scf_recovery_phase in {"geometry", "both"}
    apply_final_sp_recovery = scf_recovery_phase in {"final_sp", "both"}

    started_at = time.time()
    frontier_result = load_json(frontier_json)
    tag = str(frontier_result.get("tag", Path(frontier_json).stem))
    geom_tag = "" if initial_geometry == "stage1_optimized" else f"_{initial_geometry}"
    layout = prepare_result_layout(output_dir, include_xyz=True, mode=direction)
    json_path = layout["json"] / f"{tag}.adiabatic_{direction}{geom_tag}.json"
    xyz_path = layout["xyz"] / f"{tag}.{direction}_relaxed{geom_tag}.xyz"
    trajectory_path = layout["xyz"] / f"{tag}.{direction}_relaxed{geom_tag}_trajectory.xyz"
    opt_log_path = layout["logs"] / f"{tag}.adiabatic_{direction}{geom_tag}_opt.log"
    sp_log_path = layout["logs"] / f"{tag}.adiabatic_{direction}{geom_tag}_sp.log"

    retry_start: Optional[Dict[str, Any]] = None
    retry_identity: Optional[Dict[str, Any]] = None
    exact_initial_hessian_request: Optional[Dict[str, Any]] = (
        {
            "requested": True,
            "prepared": False,
            "used": False,
            "mode": "fresh_same_method_exact_hessian",
            "stage": STAGE_NAME,
            "tag": tag,
            "direction": direction,
        }
        if optimizer_exact_initial_hessian
        else None
    )
    exact_initial_hessian_artifact_path: Optional[Path] = None
    linked_initial_hessian_source: Optional[Dict[str, Any]] = None
    opt_info: Optional[Dict[str, Any]] = None
    recovery_request = {
        "policy_version": SCF_RECOVERY_POLICY_VERSION,
        "fresh_initial_guess": initial_guess,
        "density_seed_basis": density_seed_basis,
        "final_density_seed_basis": final_density_seed_basis,
        "initial_solver": scf_solver,
        "apply_to_phase": scf_recovery_phase,
        "final_energy_solver": "diis",
        "production_hamiltonian_cleanup_required": True,
        "lower_basis_energy_accepted": False,
    }
    try:
        if frontier_result.get("status") != "success":
            raise RuntimeError(f"Stage 2 result is not successful: {frontier_json}")
        runtime_versions = require_software_versions_match(
            frontier_result.get("software_versions"), source="stage 2 result"
        )
        require_execution_backend_match(
            frontier_result.get("device"), device, source="stage 2 result"
        )

        stored_final_settings = dict(frontier_result["reference_energy_method"])
        final_signature = str(frontier_result["reference_energy_method_signature"])
        final_settings = require_runtime_method_match(
            stored_final_settings,
            final_signature,
            solvent_model=solvent_model,
            solvent_eps=float(stored_final_settings.get("solvent_eps", 18.5)),
            pcm_method=pcm_method,
            pcm_eps=pcm_eps,
            pcm_lebedev_order=pcm_lebedev_order,
        )
        if str(final_settings.get("level", "final")) != "final":
            raise RuntimeError("Stage 4 requires the stage-2 final-energy method.")

        if initial_geometry == "raw_input":
            opt_json_path = str(frontier_result["input_opt_json"])
            if file_sha256(opt_json_path) != frontier_result.get("input_opt_json_sha256"):
                raise RuntimeError("Stage 1 JSON changed after stage 2.")
            opt_result = load_json(opt_json_path)
            reference_xyz_path = str(opt_result["input_xyz_path"])
            if file_sha256(reference_xyz_path) != opt_result.get("input_xyz_sha256"):
                raise RuntimeError("Raw input XYZ changed after stage 1.")
            elems, xyz = read_xyz(reference_xyz_path)
            input_geom_hash = geometry_sha256(elems, xyz)
        else:
            reference_xyz_path = str(frontier_result["optimized_xyz_path"])
            elems, xyz = read_xyz(reference_xyz_path)
            input_geom_hash = geometry_sha256(elems, xyz)
            if input_geom_hash != frontier_result.get("geometry_sha256"):
                raise RuntimeError("Reference geometry hash does not match stage 2.")

        state_key = (
            "reduction_q_minus_1" if direction == "reduction" else "oxidation_q_plus_1"
        )
        target_state = dict(frontier_result["states"][state_key])
        if charge_override is not None:
            target_state["charge"] = int(charge_override)
            target_state["charge_source"] = "command_line_override"
        if spin_override is not None:
            target_state["spin"] = int(spin_override)
            target_state["spin_source"] = "command_line_override"
        reference_charge = int(frontier_result["reference_state"]["charge"])
        expected_charge = reference_charge + (-1 if direction == "reduction" else 1)
        if int(target_state["charge"]) != expected_charge:
            raise ValueError(
                f"{direction} state must have charge {expected_charge}, "
                f"got {target_state['charge']}"
            )
        if is_extremizing_direction(reference_charge, direction) and not allow_extreme_charge:
            raise RuntimeError(
                f"{direction} drives Q={reference_charge} farther from neutral; pass "
                "--allow-extreme-charge to acknowledge this fragile calculation."
            )

        if opt_level == "low":
            optimization_settings = dict(OPT_SETTINGS)
            if final_settings.get("solvent_eps") is not None:
                optimization_settings["solvent_eps"] = float(
                    final_settings["solvent_eps"]
                )
            if xc is not None:
                optimization_settings["xc"] = str(xc)
            if basis is not None:
                optimization_settings["basis"] = str(basis)
        else:
            optimization_settings = dict(final_settings)
            optimization_settings["max_geometry_steps"] = 200
        if maxsteps is not None:
            optimization_settings["max_geometry_steps"] = int(maxsteps)
        method_settings = dict(optimization_settings)
        if protocol_initial_maxsteps is not None:
            method_settings["max_geometry_steps"] = int(protocol_initial_maxsteps)
        optimization_method = resolved_method_settings(
            method_settings,
            solvent_model=str(final_settings["solvent_model"]),
            solvent_eps=(
                float(final_settings["solvent_eps"])
                if final_settings.get("solvent_eps") is not None
                else None
            ),
            pcm_method=final_settings.get("pcm_method"),
            pcm_eps=final_settings.get("pcm_eps"),
            pcm_lebedev_order=final_settings.get("pcm_lebedev_order"),
        )
        retry_identity = {
            "schema_version": GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION,
            "input_sha256": file_sha256(frontier_json),
            "initial_geometry_source": initial_geometry,
            "reference_geometry_sha256": input_geom_hash,
            "direction": direction,
            "charge": int(target_state["charge"]),
            "spin": int(target_state["spin"]),
            "physical_method_signature": geometry_retry_method_signature(
                optimization_method
            ),
            "device": device,
            "software_versions": runtime_versions,
        }

        start_elems = list(elems)
        start_xyz = np.asarray(xyz, dtype=float)
        frequency_recovery_values = (
            frequency_recovery_diagnostic_json,
            frequency_recovery_seed_xyz,
            frequency_recovery_parent_json,
        )
        if any(value is not None for value in frequency_recovery_values) and not all(
            value is not None for value in frequency_recovery_values
        ):
            raise ValueError(
                "Frequency recovery requires diagnostic JSON, seed XYZ, and parent JSON"
            )
        if optimizer_exact_initial_hessian and not all(
            value is not None for value in frequency_recovery_values
        ):
            raise ValueError(
                "Exact initial Hessian requires an authenticated frequency-recovery seed"
            )
        if all(value is not None for value in frequency_recovery_values) and (
            restart_xyz is not None or restart_checkpoint_json is not None
        ):
            raise ValueError(
                "Frequency recovery and failed-geometry checkpoint restart are mutually exclusive"
            )
        if (restart_xyz is None) != (restart_checkpoint_json is None):
            raise ValueError(
                "--restart-xyz and --restart-checkpoint-json must be provided together"
            )
        if all(value is not None for value in frequency_recovery_values):
            assert frequency_recovery_diagnostic_json is not None
            assert frequency_recovery_seed_xyz is not None
            assert frequency_recovery_parent_json is not None
            parent = load_json(frequency_recovery_parent_json)
            if parent.get("input_frontier_json_sha256") != file_sha256(frontier_json):
                raise RuntimeError("Frequency recovery parent frontier input changed")
            parent_geometry_hash = str(parent.get("relaxed_geometry_sha256") or "")
            start_elems, restart_coords, recovery_record = (
                validate_frequency_recovery_seed(
                    diagnostic_json=frequency_recovery_diagnostic_json,
                    seed_xyz=frequency_recovery_seed_xyz,
                    parent_result_json=frequency_recovery_parent_json,
                    expected_parent_stage=STAGE_NAME,
                    expected_tag=tag,
                    expected_state_label=state_key,
                    expected_state=target_state,
                    expected_geometry_sha256=parent_geometry_hash,
                    expected_method_signature=settings_signature(optimization_method),
                    expected_device=device,
                    expected_direction=direction,
                )
            )
            start_xyz = np.asarray(restart_coords, dtype=float)
            if list(start_elems) != list(elems) or start_xyz.shape != np.asarray(xyz).shape:
                raise RuntimeError("Frequency recovery seed atom ordering mismatch")
            retry_start = {
                **recovery_record,
                "retry_generation_id": retry_generation_id,
                "geometry_attempt_id": geometry_attempt_id,
                "current_attempt_maxsteps": int(
                    optimization_settings.get("max_geometry_steps", 200)
                ),
                "protocol_initial_maxsteps": int(
                    protocol_initial_maxsteps
                    if protocol_initial_maxsteps is not None
                    else optimization_settings.get("max_geometry_steps", 200)
                ),
            }
            if recovery_record.get("source") == "stage5_linked_exact_hessian":
                linked_initial_hessian_source = dict(recovery_record)
        elif restart_xyz is not None and restart_checkpoint_json is not None:
            checkpoint = load_json(restart_checkpoint_json)
            restart_path = Path(restart_xyz).expanduser().resolve()
            checkpoint_path = Path(restart_checkpoint_json).expanduser().resolve()
            attempt_checkpoint = checkpoint.get("attempt_checkpoint_json")
            if (
                attempt_checkpoint
                and Path(str(attempt_checkpoint)).expanduser().resolve()
                != checkpoint_path
            ):
                raise RuntimeError(
                    "Pass the immutable attempt checkpoint, not the mutable active pointer"
                )
            if not allow_legacy_retry_checkpoint:
                if (
                    checkpoint.get("schema_version")
                    != GEOMETRY_RETRY_CHECKPOINT_SCHEMA_VERSION
                ):
                    raise RuntimeError(
                        "Geometry retry checkpoint schema is not current"
                    )
                if not attempt_checkpoint:
                    raise RuntimeError(
                        "Geometry retry requires an immutable attempt checkpoint"
                    )
                if checkpoint.get("compatibility_strength") != "strict_physical_identity":
                    raise RuntimeError(
                        "Legacy geometry retry checkpoint identity is disabled by default"
                    )
                if not geometry_attempt_id or not retry_generation_id:
                    raise RuntimeError(
                        "Strict geometry retry requires attempt and generation IDs"
                    )
            if checkpoint.get("status") != "ready":
                raise RuntimeError("Geometry retry checkpoint is not ready")
            if checkpoint.get("source_stage") != STAGE_NAME:
                raise RuntimeError("Geometry retry checkpoint stage mismatch")
            if checkpoint.get("tag") != tag:
                raise RuntimeError("Geometry retry checkpoint tag mismatch")
            if checkpoint.get("direction") != direction:
                raise RuntimeError("Geometry retry checkpoint direction mismatch")
            if Path(str(checkpoint.get("checkpoint_xyz_path", ""))).resolve() != restart_path:
                raise RuntimeError("Geometry retry checkpoint XYZ path mismatch")
            if file_sha256(restart_path) != checkpoint.get("checkpoint_xyz_sha256"):
                raise RuntimeError("Geometry retry checkpoint XYZ hash mismatch")
            if file_sha256(frontier_json) != checkpoint.get("source_input_sha256"):
                raise RuntimeError("Geometry retry checkpoint input hash mismatch")
            stored_identity = checkpoint.get("geometry_retry_identity")
            stored_identity_is_current = (
                isinstance(stored_identity, dict)
                and stored_identity.get("schema_version")
                == GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION
            )
            if not stored_identity_is_current and not allow_legacy_retry_checkpoint:
                raise RuntimeError("Geometry retry checkpoint has no physical identity")
            if stored_identity_is_current and stored_identity != retry_identity:
                raise RuntimeError("Geometry retry checkpoint physical identity mismatch")
            checkpoint_generation = checkpoint.get("retry_generation_id")
            if (
                checkpoint_generation is not None
                and retry_generation_id != checkpoint_generation
            ):
                raise RuntimeError("Geometry retry checkpoint generation mismatch")
            if checkpoint_generation is None and not allow_legacy_retry_checkpoint:
                raise RuntimeError("Geometry retry checkpoint has no generation identity")
            start_elems, restart_coords = read_xyz(restart_path)
            start_xyz = np.asarray(restart_coords, dtype=float)
            if list(start_elems) != list(elems) or start_xyz.shape != np.asarray(xyz).shape:
                raise RuntimeError("Geometry retry checkpoint atom ordering mismatch")
            retry_start = {
                "source": "validated_failed_geometry_checkpoint",
                "restart_xyz_path": str(restart_path),
                "restart_xyz_sha256": file_sha256(restart_path),
                "checkpoint_json_path": str(checkpoint_path),
                "checkpoint_json_sha256": file_sha256(checkpoint_path),
                "retry_round": checkpoint.get("retry_round"),
                "retry_generation_id": retry_generation_id,
                "geometry_attempt_id": geometry_attempt_id,
                "compatibility_strength": checkpoint.get("compatibility_strength"),
                "legacy_checkpoint_import": not stored_identity_is_current,
                "failure_kind": checkpoint.get("failure_kind"),
                "current_attempt_maxsteps": int(
                    optimization_settings.get("max_geometry_steps", 200)
                ),
                "protocol_initial_maxsteps": int(
                    protocol_initial_maxsteps
                    if protocol_initial_maxsteps is not None
                    else optimization_settings.get("max_geometry_steps", 200)
                ),
                "optimizer_state_restored": False,
                "electronic_density_restored": False,
            }
        else:
            retry_start = {
                "source": initial_geometry,
                "restart_xyz_path": None,
                "restart_xyz_sha256": None,
                "checkpoint_json_path": None,
                "checkpoint_json_sha256": None,
                "retry_round": 0,
                "retry_generation_id": retry_generation_id,
                "geometry_attempt_id": geometry_attempt_id,
                "compatibility_strength": "canonical_initial_geometry",
                "legacy_checkpoint_import": False,
                "current_attempt_maxsteps": int(
                    optimization_settings.get("max_geometry_steps", 200)
                ),
                "protocol_initial_maxsteps": int(
                    protocol_initial_maxsteps
                    if protocol_initial_maxsteps is not None
                    else optimization_settings.get("max_geometry_steps", 200)
                ),
                "optimizer_state_restored": False,
                "electronic_density_restored": False,
            }

        if optimizer_exact_initial_hessian:
            start_geometry_hash = geometry_sha256(start_elems, start_xyz)
            optimization_method_signature = settings_signature(
                optimization_method
            )
            exact_attempt_identity = str(
                geometry_attempt_id or retry_generation_id or "direct-stage4"
            )
            exact_attempt_token = hashlib.sha256(
                exact_attempt_identity.encode("utf-8")
            ).hexdigest()[:16]
            exact_initial_hessian_artifact_path = (
                layout["root"]
                / "hessian"
                / (
                    f"{tag}.{state_key}.{start_geometry_hash[:16]}."
                    f"{optimization_method_signature[:16]}."
                    f"{exact_attempt_token}."
                    "exact_initial_hessian.txt"
                )
            )
            exact_initial_hessian_request = {
                "requested": True,
                "prepared": False,
                "used": False,
                "mode": (
                    LINKED_INITIAL_HESSIAN_MODE
                    if linked_initial_hessian_source is not None
                    else "fresh_same_method_exact_hessian"
                ),
                "policy_version": (
                    LINKED_INITIAL_HESSIAN_POLICY_VERSION
                    if linked_initial_hessian_source is not None
                    else "exact-initial-hessian-v1"
                ),
                "stage": STAGE_NAME,
                "tag": tag,
                "state_label": state_key,
                "state": dict(target_state),
                "method_signature": optimization_method_signature,
                "starting_geometry_sha256": start_geometry_hash,
                "calculation_attempt_identity": exact_attempt_identity,
                "calculation_attempt_token": exact_attempt_token,
                "frequency_recovery": dict(retry_start or {}),
                "direction": direction,
                "expected_artifact_path": str(
                    exact_initial_hessian_artifact_path.resolve()
                ),
            }

        mol_target = build_mol(
            start_elems,
            start_xyz,
            charge=int(target_state["charge"]),
            spin=int(target_state["spin"]),
            basis=str(optimization_method["basis"]),
            log_path=opt_log_path,
        )
        mf_target_opt = make_mf(
            mol_target,
            settings=optimization_method,
            device=device,
            solvent_eps=(
                float(optimization_method["solvent_eps"])
                if optimization_method.get("solvent_eps") is not None
                else None
            ),
            solvent_model=str(optimization_method["solvent_model"]),
            pcm_method=optimization_method.get("pcm_method"),
            pcm_eps=optimization_method.get("pcm_eps"),
            pcm_lebedev_order=optimization_method.get("pcm_lebedev_order"),
        )
        geometry_fresh_density = None
        geometry_fresh_density_provenance = None
        if initial_guess is not None and apply_geometry_recovery:
            (
                geometry_fresh_density,
                geometry_fresh_density_provenance,
            ) = _build_fresh_initial_density(
                mf_target_opt,
                mol_target,
                str(initial_guess),
                phase="geometry_evaluation",
            )
        geometry_density_seed = None
        geometry_density_seed_log_path = opt_log_path.with_name(
            f"{opt_log_path.stem}.density_seed.log"
        )
        if density_seed_basis is not None and apply_geometry_recovery:
            try:
                geometry_density_seed = build_lower_basis_density_seed(
                    elements=start_elems,
                    xyz_angstrom=start_xyz,
                    charge=int(target_state["charge"]),
                    spin=int(target_state["spin"]),
                    seed_basis=str(density_seed_basis),
                    target_basis=str(optimization_method["basis"]),
                    target_mol=mol_target,
                    production_settings=optimization_method,
                    device=device,
                    solvent_model=str(optimization_method["solvent_model"]),
                    pcm_method=optimization_method.get("pcm_method"),
                    pcm_eps=optimization_method.get("pcm_eps"),
                    pcm_lebedev_order=optimization_method.get("pcm_lebedev_order"),
                    log_path=geometry_density_seed_log_path,
                    geometry_sha256=geometry_sha256(start_elems, start_xyz),
                    build_mol_fn=build_mol,
                    make_mf_fn=make_mf,
                    run_scf_fn=run_scf_with_retry,
                )
            except Exception as exc:
                raise _stage4_scf_recovery_error(
                    exc,
                    phase="geometry_evaluation",
                    strategy="lower_basis_density_projection",
                ) from exc
        callback = (
            make_trajectory_callback(
                trajectory_path, tag, geometry_attempt_id=geometry_attempt_id
            )
            if save_trajectory
            else None
        )
        mol_relaxed, opt_info = run_geometry_optimization(
            mf_target_opt,
            maxsteps=int(optimization_settings.get("max_geometry_steps", 200)),
            callback=callback,
            optimizer_options={
                key: value
                for key, value in {
                    "trust": optimizer_trust,
                    "tmax": optimizer_tmax,
                    "coordsys": optimizer_coordinate_system,
                }.items()
                if value is not None
            },
            initial_density=(
                geometry_density_seed.density_matrix
                if geometry_density_seed is not None
                else geometry_fresh_density
            ),
            initial_density_provenance=(
                geometry_density_seed.provenance
                if geometry_density_seed is not None
                else geometry_fresh_density_provenance
            ),
            initial_scf_solver=(scf_solver if apply_geometry_recovery else "diis"),
            exact_initial_hessian=optimizer_exact_initial_hessian,
            initial_hessian_artifact_path=exact_initial_hessian_artifact_path,
            initial_hessian_context=(
                {
                    "stage": STAGE_NAME,
                    "tag": tag,
                    "state_label": state_key,
                    "state": dict(target_state),
                    "method_signature": settings_signature(optimization_method),
                    "starting_geometry_sha256": geometry_sha256(
                        start_elems, start_xyz
                    ),
                    "calculation_attempt_identity": exact_attempt_identity,
                    "calculation_attempt_token": exact_attempt_token,
                    "frequency_recovery": dict(retry_start or {}),
                    "direction": direction,
                }
                if optimizer_exact_initial_hessian
                else None
            ),
            linked_initial_hessian_source=linked_initial_hessian_source,
        )
        elems_relaxed = [mol_relaxed.atom_symbol(i) for i in range(mol_relaxed.natm)]
        xyz_relaxed = np.asarray(mol_relaxed.atom_coords(unit="Angstrom"), dtype=float)
        relaxed_hash = geometry_sha256(elems_relaxed, xyz_relaxed)
        integrity = fragment_integrity_report(elems, xyz, xyz_relaxed)
        write_xyz(
            xyz_path,
            elems_relaxed,
            xyz_relaxed,
            comment=(
                f"schema-v2 relaxed {direction}; charge={target_state['charge']} "
                f"spin={target_state['spin']}; phase={optimization_method['phase']}"
            ),
        )

        mol_sp = build_mol(
            elems_relaxed,
            xyz_relaxed,
            charge=int(target_state["charge"]),
            spin=int(target_state["spin"]),
            basis=str(final_settings["basis"]),
            log_path=sp_log_path,
        )
        mf_sp = make_mf(
            mol_sp,
            settings=final_settings,
            device=device,
            solvent_eps=(
                float(final_settings["solvent_eps"])
                if final_settings.get("solvent_eps") is not None
                else None
            ),
            solvent_model=str(final_settings["solvent_model"]),
            pcm_method=final_settings.get("pcm_method"),
            pcm_eps=final_settings.get("pcm_eps"),
            pcm_lebedev_order=final_settings.get("pcm_lebedev_order"),
        )
        final_fresh_density = None
        final_fresh_density_provenance = None
        if initial_guess is not None and apply_final_sp_recovery:
            final_fresh_density, final_fresh_density_provenance = (
                _build_fresh_initial_density(
                    mf_sp,
                    mol_sp,
                    str(initial_guess),
                    phase="final_single_point",
                )
            )
        final_density_seed = None
        effective_final_density_seed_basis = None
        if (
            density_seed_basis is not None or final_density_seed_basis is not None
        ) and apply_final_sp_recovery:
            # Prefer an explicitly configured same-cardinality seed basis
            # (for example TZVP -> TZVPD).  Falling back to the optimization
            # basis keeps older manifests usable, but the strict projected
            # electron-count gate may reject that projection and move the
            # handler to the next recovery action.
            opt_basis_for_seed = str(optimization_method["basis"])
            final_target_basis = str(final_settings["basis"])
            effective_final_density_seed_basis = (
                str(final_density_seed_basis)
                if final_density_seed_basis is not None
                else opt_basis_for_seed
                if opt_basis_for_seed.strip().lower()
                != final_target_basis.strip().lower()
                else str(density_seed_basis)
            )
            final_density_seed_log_path = sp_log_path.with_name(
                f"{sp_log_path.stem}.density_seed.log"
            )
            try:
                final_density_seed = build_lower_basis_density_seed(
                    elements=elems_relaxed,
                    xyz_angstrom=xyz_relaxed,
                    charge=int(target_state["charge"]),
                    spin=int(target_state["spin"]),
                    seed_basis=effective_final_density_seed_basis,
                    target_basis=final_target_basis,
                    target_mol=mol_sp,
                    production_settings=final_settings,
                    device=device,
                    solvent_model=str(final_settings["solvent_model"]),
                    pcm_method=final_settings.get("pcm_method"),
                    pcm_eps=final_settings.get("pcm_eps"),
                    pcm_lebedev_order=final_settings.get("pcm_lebedev_order"),
                    log_path=final_density_seed_log_path,
                    geometry_sha256=relaxed_hash,
                    build_mol_fn=build_mol,
                    make_mf_fn=make_mf,
                    run_scf_fn=run_scf_with_retry,
                )
            except Exception as exc:
                raise _stage4_scf_recovery_error(
                    exc,
                    phase="final_single_point",
                    strategy="lower_basis_density_projection",
                ) from exc
        try:
            target_energy, scf_summary = run_scf_with_retry(
                mf_sp,
                initial_dm=(
                    final_density_seed.density_matrix
                    if final_density_seed is not None
                    else final_fresh_density
                ),
                solver=(scf_solver if apply_final_sp_recovery else "diis"),
            )
        except SCFConvergenceError as exc:
            raise _stage4_scf_recovery_error(
                exc,
                phase="final_single_point",
                strategy=(
                    "lower_basis_density_projection"
                    if final_density_seed is not None
                    else "newton_ciah_then_target_cleanup"
                    if scf_solver == "newton" and apply_final_sp_recovery
                    else "fresh_backend_guess"
                    if initial_guess is not None and apply_final_sp_recovery
                    else "canonical_stabilization_ladder"
                ),
            ) from exc
        if not bool(getattr(mf_sp, "converged", False)):
            raise RuntimeError(
                "Final target-state SCF is unconverged; radical artifacts cannot be exported."
            )
        reference_energy = float(frontier_result["reference_energy_hartree"])
        reaction_delta_e = (target_energy - reference_energy) * HARTREE2EV
        if direction == "reduction":
            alias_name = "adiabatic_ea_eV"
            alias_value = -reaction_delta_e
            quantity = "adiabatic_electronic_ea"
        else:
            alias_name = "adiabatic_ip_eV"
            alias_value = reaction_delta_e
            quantity = "adiabatic_electronic_ip"

        radical_analysis_summary: Optional[Dict[str, Any]] = None
        if save_radical_analysis:
            if int(target_state["spin"]) == 0:
                radical_analysis_summary = {
                    "status": "skipped",
                    "reason": (
                        "Target state has spin=0; there is no net-spin radical to assign."
                    ),
                }
            else:
                analysis_root = (
                    Path(radical_output_dir).expanduser().resolve()
                    if radical_output_dir is not None
                    else layout["root"] / "radical_analysis"
                )
                radical_result = analyze_converged_radical(
                    mf_sp,
                    frontier_result.get("fragments", []),
                    analysis_root,
                    tag,
                    xyz_path=xyz_path,
                    direction=direction,
                    cube_resolution_bohr=radical_cube_resolution_bohr,
                    cube_margin_bohr=radical_cube_margin_bohr,
                    localization_threshold=radical_localization_threshold,
                    localization_margin=radical_localization_margin,
                    write_cubes=True,
                    provenance={
                        "execution_mode": "stage4_in_process_final_scf_reuse",
                        "input_frontier_json": str(Path(frontier_json).resolve()),
                        "input_frontier_json_sha256": file_sha256(frontier_json),
                        "relaxed_geometry_sha256": relaxed_hash,
                        "target_state": target_state,
                        "method": final_settings,
                        "method_signature": final_signature,
                        "target_energy_hartree": float(target_energy),
                        "scf": scf_summary,
                        "spin_square": spin_square_summary(mf_sp),
                        "device": device,
                        "source_sp_log_path": str(sp_log_path.resolve()),
                    },
                )
                assignment = radical_result["radical_fragment_assignment"]
                primary_assignment = radical_result.get(
                    "standard_lowdin_primary_assignment", assignment
                )
                meta_crosscheck = radical_result.get("population_crosschecks", {}).get(
                    "meta_lowdin", {}
                )
                meta_assignment = meta_crosscheck.get(
                    "radical_fragment_assignment", {}
                )
                radical_analysis_summary = {
                    "status": str(radical_result["status"]),
                    "analysis_json_path": str(radical_result["analysis_json_path"]),
                    "classification": assignment.get("classification"),
                    "confidence": assignment.get("confidence"),
                    "dominant_radical_fragment": assignment.get(
                        "dominant_radical_fragment"
                    ),
                    "spin_density_cube": radical_result.get("spin_density_cube"),
                    "somo_cubes": radical_result.get("somo_cubes", []),
                    "visualization": radical_result.get("visualization"),
                    "population_method": "standard_symmetric_lowdin_primary",
                    "primary_standard_lowdin_classification": primary_assignment.get(
                        "classification"
                    ),
                    "meta_lowdin_crosscheck_status": meta_crosscheck.get("status"),
                    "meta_lowdin_crosscheck_classification": meta_assignment.get(
                        "classification"
                    ),
                    "standard_meta_lowdin_agreement": radical_result.get(
                        "lowdin_method_agreement"
                    ),
                    "meta_lowdin_conservative_veto_applied": assignment.get(
                        "meta_lowdin_conservative_veto_applied"
                    ),
                }

        result: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION_V2,
            "stage": STAGE_NAME,
            "tag": tag,
            "status": "success",
            "geometry_attempt_id": geometry_attempt_id,
            "retry_generation_id": retry_generation_id,
            "direction": direction,
            "input_frontier_json": str(Path(frontier_json).resolve()),
            "input_frontier_json_sha256": file_sha256(frontier_json),
            "reference_xyz_path": str(Path(reference_xyz_path).resolve()),
            "reference_geometry_sha256": input_geom_hash,
            "initial_geometry_source": initial_geometry,
            "relaxed_xyz_path": str(xyz_path.resolve()),
            "relaxed_geometry_trajectory_xyz_path": (
                str(trajectory_path.resolve()) if save_trajectory else None
            ),
            "relaxed_geometry_sha256": relaxed_hash,
            "geometry_optimization": opt_info,
            "geometry_optimization_start": retry_start,
            "integrity": integrity,
            "reference_state": frontier_result["reference_state"],
            "target_state": target_state,
            "reference_energy_hartree": reference_energy,
            "reference_energy_reused_from_stage2": True,
            "target_relaxed_energy_hartree": float(target_energy),
            "reaction_delta_e_eV": float(reaction_delta_e),
            alias_name: float(alias_value),
            "reported_quantity": {"name": quantity, "value": float(alias_value), "unit": "eV"},
            "corrections": electronic_only_correction_status(quantity),
            "geometry_optimization_method": optimization_method,
            "geometry_optimization_method_signature": settings_signature(optimization_method),
            "final_energy_method": final_settings,
            "final_energy_method_signature": final_signature,
            "software_versions": runtime_versions,
            "analysis_scope": (
                "gas_phase_relaxation_and_electronic_energy"
                if final_settings.get("solvent_model") == "gas"
                else "implicit_solution_relaxation_and_electronic_energy"
            ),
            "scf": scf_summary,
            "target_initial_guess": initial_guess or "backend_default",
            "target_initial_guess_by_phase": {
                "geometry": (
                    initial_guess
                    if initial_guess is not None and apply_geometry_recovery
                    else "backend_default"
                ),
                "final_sp": (
                    initial_guess
                    if initial_guess is not None and apply_final_sp_recovery
                    else "backend_default"
                ),
            },
            "scf_recovery": {
                **recovery_request,
                "strategy": (
                    "lower_basis_density_projection"
                    if density_seed_basis is not None
                    or final_density_seed_basis is not None
                    else "newton_ciah_then_target_cleanup"
                    if scf_solver == "newton"
                    else "fresh_backend_guess"
                    if initial_guess is not None
                    else "canonical_stabilization_ladder"
                ),
                "density_seed_provenance": (
                    dict(geometry_density_seed.provenance)
                    if geometry_density_seed is not None
                    else dict(final_density_seed.provenance)
                    if final_density_seed is not None
                    else None
                ),
                "density_seed_provenance_by_phase": {
                    "geometry": (
                        dict(geometry_density_seed.provenance)
                        if geometry_density_seed is not None
                        else None
                    ),
                    "final_sp": (
                        dict(final_density_seed.provenance)
                        if final_density_seed is not None
                        else None
                    ),
                },
                "fresh_density_provenance_by_phase": {
                    "geometry": geometry_fresh_density_provenance,
                    "final_sp": final_fresh_density_provenance,
                },
                "final_sp_effective_seed_basis": effective_final_density_seed_basis,
            },
            "spin_square": spin_square_summary(mf_sp),
            "radical_analysis_requested": bool(save_radical_analysis),
            "radical_analysis": radical_analysis_summary,
            "phase": str(final_settings["phase"]),
            "solvent_model": str(final_settings["solvent_model"]),
            "separate_solvation_free_energy_added": False,
            "device": device,
            "opt_log_path": str(opt_log_path.resolve()),
            "sp_log_path": str(sp_log_path.resolve()),
            "wall_time_sec": time.time() - started_at,
        }
        atomic_write_json(json_path, result)
        append_catalog_entry(output_dir, result, json_path)
        return result
    except Exception as exc:
        failed = result_failure(
            STAGE_NAME,
            tag,
            str(Path(frontier_json).resolve()),
            started_at,
            exc,
        )
        failed.update({"schema_version": SCHEMA_VERSION_V2, "direction": direction})
        if retry_start is not None:
            failed["geometry_optimization_start"] = retry_start
        if retry_identity is not None:
            failed["geometry_retry_identity"] = retry_identity
        if exact_initial_hessian_request is not None:
            hessian_failure = getattr(
                exc, "exact_initial_hessian_provenance", None
            )
            if isinstance(opt_info, dict):
                failed["geometry_optimization"] = dict(opt_info)
                hessian_failure = opt_info.get("initial_hessian")
            if not isinstance(hessian_failure, dict):
                hessian_failure = dict(exact_initial_hessian_request)
                if (
                    exact_initial_hessian_artifact_path is not None
                    and exact_initial_hessian_artifact_path.is_file()
                ):
                    hessian_failure.update(
                        {
                            "prepared": True,
                            "artifact": {
                                "path": str(
                                    exact_initial_hessian_artifact_path.resolve()
                                ),
                                "sha256": file_sha256(
                                    exact_initial_hessian_artifact_path
                                ),
                            },
                        }
                    )
            if "geometry_optimization" not in failed:
                failed["geometry_optimization"] = {
                    "initial_hessian": hessian_failure
                }
        failed["geometry_attempt_id"] = geometry_attempt_id
        failed["retry_generation_id"] = retry_generation_id
        failed["scf_recovery"] = recovery_request
        atomic_write_json(json_path, failed)
        append_catalog_entry(output_dir, failed, json_path)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Schema-v2 implicit-solvent adiabatic target-state relaxation."
    )
    parser.add_argument("frontier_json", help="Stage 2 *.frontier_q.json")
    parser.add_argument("--direction", choices=["reduction", "oxidation"], required=True)
    parser.add_argument("--output-dir", default=str(default_v2_stage_output_dir(4)))
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--opt-level", choices=["low", "high"], default="low")
    parser.add_argument("--charge", type=int, default=None)
    parser.add_argument("--spin", type=int, default=None, help="Override target spin=2S")
    parser.add_argument(
        "--target-initial-guess",
        choices=("minao", "atom", "huckel", "hcore", "1e", "sap", "vsap"),
        default=None,
        help="Bounded ElectronicStateHandler fallback; final state validation remains mandatory.",
    )
    parser.add_argument(
        "--target-density-seed-basis",
        default=None,
        help=(
            "Converge the target state in this cheaper basis, project only its "
            "density to the production optimization basis, and require a fresh "
            "production-Hamiltonian SCF before any gradient."
        ),
    )
    parser.add_argument(
        "--target-final-density-seed-basis",
        default=None,
        help=(
            "Cheaper same-family basis used only for the final single-point "
            "density seed (for example def2-TZVP -> def2-TZVPD)."
        ),
    )
    parser.add_argument(
        "--target-scf-solver",
        choices=("diis", "newton"),
        default="diis",
        help=(
            "Initial target-state solver. Newton/CIAH is a bounded last-resort "
            "seed and is always followed by zero-shift target cleanup."
        ),
    )
    parser.add_argument(
        "--target-scf-recovery-phase",
        choices=("geometry", "final_sp", "both"),
        default="both",
        help=(
            "Apply the selected numerical SCF remedy only to the failed Stage-4 "
            "subphase; legacy unclassified failures use both."
        ),
    )
    parser.add_argument("--maxsteps", type=int, default=None)
    parser.add_argument(
        "--restart-xyz",
        default=None,
        help="Validated retry seed XYZ selected from a prior failed optimization.",
    )
    parser.add_argument(
        "--restart-checkpoint-json",
        default=None,
        help="Checkpoint manifest authenticating --restart-xyz.",
    )
    parser.add_argument("--optimizer-trust", type=float, default=None)
    parser.add_argument("--optimizer-tmax", type=float, default=None)
    parser.add_argument(
        "--optimizer-coordinate-system",
        choices=("tric", "cart"),
        default=None,
        help="geomeTRIC coordinate system; cart is a retry fallback for internal-coordinate failures.",
    )
    parser.add_argument(
        "--geometry-attempt-id",
        default=None,
        help="Unique ID for binding failure/trajectory artifacts to this invocation.",
    )
    parser.add_argument(
        "--retry-generation-id",
        default=None,
        help="Stable ID shared by all attempts in one bounded retry generation.",
    )
    parser.add_argument(
        "--allow-legacy-retry-checkpoint",
        action="store_true",
        help="Explicitly admit a legacy checkpoint without strict identity fields.",
    )
    parser.add_argument(
        "--frequency-recovery-diagnostic-json",
        default=None,
        help="Authenticated Stage-5 non-positive-frequency diagnostic JSON.",
    )
    parser.add_argument(
        "--frequency-recovery-seed-xyz",
        default=None,
        help=(
            "The authenticated Stage-5 center XYZ for linked exact-Hessian "
            "recovery, or a legacy displaced seed listed in the diagnostic."
        ),
    )
    parser.add_argument(
        "--frequency-recovery-parent-json",
        default=None,
        help="Immutable successful Stage-4 result whose target minimum produced the Hessian.",
    )
    parser.add_argument(
        "--optimizer-exact-initial-hessian",
        action="store_true",
        help=(
            "Use the exact Hessian stored in the authenticated Stage-5 diagnostic "
            "when the center XYZ is selected. A legacy displaced seed retains the "
            "fresh same-method Hessian path."
        ),
    )
    parser.add_argument(
        "--protocol-initial-maxsteps",
        type=int,
        default=None,
        help=(
            "Canonical attempt-0 step cap recorded in method provenance when the "
            "current invocation is a shorter continuation chunk."
        ),
    )
    parser.add_argument("--xc", default=None, help="Low-level relaxation XC only")
    parser.add_argument("--basis", default=None, help="Low-level relaxation basis only")
    parser.add_argument(
        "--initial-geometry",
        choices=["stage1_optimized", "raw_input"],
        default="stage1_optimized",
    )
    parser.add_argument(
        "--solvent-model", choices=["gas", "smd", "pcm"], default="smd"
    )
    parser.add_argument("--pcm-method", default=None)
    parser.add_argument("--pcm-eps", type=float, default=None)
    parser.add_argument("--pcm-lebedev-order", type=int, default=None)
    parser.add_argument("--no-trajectory", action="store_true")
    parser.add_argument("--allow-extreme-charge", action="store_true")
    parser.add_argument(
        "--save-radical-analysis",
        action="store_true",
        help=(
            "Reuse the converged final SCF to save primary standard-Loewdin and "
            "cross-check meta-Loewdin spin/SOMO populations, SOMO and spin-density "
            "cubes, SVG, and a PyMOL script."
        ),
    )
    parser.add_argument(
        "--radical-output-dir",
        default=None,
        help=(
            "Artifact root; default is <stage4>/<direction>/radical_analysis."
        ),
    )
    parser.add_argument("--radical-cube-resolution-bohr", type=float, default=0.25)
    parser.add_argument("--radical-cube-margin-bohr", type=float, default=5.0)
    parser.add_argument("--radical-localization-threshold", type=float, default=0.55)
    parser.add_argument("--radical-localization-margin", type=float, default=0.15)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = adiabatic_relaxation(
        frontier_json=args.frontier_json,
        output_dir=args.output_dir,
        direction=args.direction,
        device=args.device,
        opt_level=args.opt_level,
        charge_override=args.charge,
        spin_override=args.spin,
        initial_guess=args.target_initial_guess,
        density_seed_basis=args.target_density_seed_basis,
        final_density_seed_basis=args.target_final_density_seed_basis,
        scf_solver=args.target_scf_solver,
        scf_recovery_phase=args.target_scf_recovery_phase,
        maxsteps=args.maxsteps,
        initial_geometry=args.initial_geometry,
        solvent_model=args.solvent_model,
        pcm_method=args.pcm_method,
        pcm_eps=args.pcm_eps,
        pcm_lebedev_order=args.pcm_lebedev_order,
        save_trajectory=not args.no_trajectory,
        xc=args.xc,
        basis=args.basis,
        allow_extreme_charge=args.allow_extreme_charge,
        save_radical_analysis=args.save_radical_analysis,
        radical_output_dir=args.radical_output_dir,
        radical_cube_resolution_bohr=args.radical_cube_resolution_bohr,
        radical_cube_margin_bohr=args.radical_cube_margin_bohr,
        radical_localization_threshold=args.radical_localization_threshold,
        radical_localization_margin=args.radical_localization_margin,
        restart_xyz=args.restart_xyz,
        restart_checkpoint_json=args.restart_checkpoint_json,
        optimizer_trust=args.optimizer_trust,
        optimizer_tmax=args.optimizer_tmax,
        optimizer_coordinate_system=args.optimizer_coordinate_system,
        protocol_initial_maxsteps=args.protocol_initial_maxsteps,
        geometry_attempt_id=args.geometry_attempt_id,
        retry_generation_id=args.retry_generation_id,
        allow_legacy_retry_checkpoint=args.allow_legacy_retry_checkpoint,
        frequency_recovery_diagnostic_json=args.frequency_recovery_diagnostic_json,
        frequency_recovery_seed_xyz=args.frequency_recovery_seed_xyz,
        frequency_recovery_parent_json=args.frequency_recovery_parent_json,
        optimizer_exact_initial_hessian=args.optimizer_exact_initial_hessian,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
