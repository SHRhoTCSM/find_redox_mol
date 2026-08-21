#!/usr/bin/env python3
"""Stage 1: optimize the reference charge state Q.

Production default: wB97X-D3(BJ)/def2-SVPD + custom EC-like SMD(18.5),
grid level 3, SCF tolerance 1e-5.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from direct_solvation_recovery import validate_frequency_recovery_seed
from redox_common import (
    GEOMETRY_RETRY_CHECKPOINT_SCHEMA_VERSION,
    GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION,
    LINKED_INITIAL_HESSIAN_MODE,
    LINKED_INITIAL_HESSIAN_POLICY_VERSION,
    OPT_SETTINGS,
    SCHEMA_VERSION,
    append_catalog_entry,
    atomic_write_json,
    build_mol,
    default_stage_output_dir,
    file_sha256,
    fragment_integrity_report,
    geometry_retry_method_signature,
    geometry_sha256,
    load_json,
    make_mf,
    make_trajectory_callback,
    normalize_metadata,
    prepare_result_layout,
    read_xyz,
    resolved_method_settings,
    result_failure,
    run_geometry_optimization,
    settings_signature,
    software_versions,
    write_xyz,
)


def optimize_reference_q(
    metadata_json: str,
    output_dir: str,
    device: str = "gpu",
    solvent_eps: Optional[float] = None,
    maxsteps: Optional[int] = None,
    solvent_model: str = "smd",
    pcm_method: Optional[str] = None,
    pcm_eps: Optional[float] = None,
    pcm_lebedev_order: Optional[int] = None,
    save_trajectory: bool = True,
    xc: Optional[str] = None,
    basis: Optional[str] = None,
    restart_xyz: Optional[str] = None,
    restart_checkpoint_json: Optional[str] = None,
    optimizer_trust: Optional[float] = None,
    optimizer_tmax: Optional[float] = None,
    optimizer_coordinate_system: Optional[str] = None,
    protocol_initial_maxsteps: Optional[int] = None,
    geometry_attempt_id: Optional[str] = None,
    retry_generation_id: Optional[str] = None,
    allow_legacy_retry_checkpoint: bool = False,
    frequency_recovery_diagnostic_json: Optional[str] = None,
    frequency_recovery_seed_xyz: Optional[str] = None,
    frequency_recovery_parent_json: Optional[str] = None,
    optimizer_exact_initial_hessian: bool = False,
) -> Dict[str, Any]:
    started_at = time.time()
    raw_metadata = load_json(metadata_json)
    normalized = normalize_metadata(raw_metadata, metadata_json)
    tag = normalized["tag"]
    layout = prepare_result_layout(output_dir, include_xyz=True)
    json_path = layout["json"] / f"{tag}.opt_q.json"
    xyz_path = layout["xyz"] / f"{tag}.q_opt.xyz"
    trajectory_xyz_path = layout["xyz"] / f"{tag}.q_opt_trajectory.xyz"
    log_path = layout["logs"] / f"{tag}.opt_q.log"

    settings = dict(OPT_SETTINGS)
    if maxsteps is not None:
        settings["max_geometry_steps"] = int(maxsteps)
    if solvent_eps is not None:
        settings["solvent_eps"] = float(solvent_eps)
    if xc is not None:
        settings["xc"] = str(xc)
    if basis is not None:
        settings["basis"] = str(basis)

    retry_start: Optional[Dict[str, Any]] = None
    retry_identity: Optional[Dict[str, Any]] = None
    exact_initial_hessian_request: Optional[Dict[str, Any]] = (
        {
            "requested": True,
            "prepared": False,
            "used": False,
            "mode": "fresh_same_method_exact_hessian",
            "stage": "stage1_optimize_reference_q",
            "tag": tag,
        }
        if optimizer_exact_initial_hessian
        else None
    )
    exact_initial_hessian_artifact_path: Optional[Path] = None
    linked_initial_hessian_source: Optional[Dict[str, Any]] = None
    geometry_optimization_info: Optional[Dict[str, Any]] = None
    try:
        elems = list(normalized["elements"])
        xyz = np.asarray(normalized["xyz_angstrom"], dtype=float)
        reference_state = normalized["states"]["reference_q"]
        method_settings = dict(settings)
        if protocol_initial_maxsteps is not None:
            method_settings["max_geometry_steps"] = int(protocol_initial_maxsteps)
        method = resolved_method_settings(
            method_settings,
            solvent_model=solvent_model,
            solvent_eps=solvent_eps,
            pcm_method=pcm_method,
            pcm_eps=pcm_eps,
            pcm_lebedev_order=pcm_lebedev_order,
        )
        retry_identity = {
            "schema_version": GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION,
            "input_metadata_sha256": file_sha256(metadata_json),
            "input_xyz_sha256": file_sha256(normalized["xyz_path"]),
            "initial_geometry_sha256": geometry_sha256(elems, xyz),
            "charge": int(reference_state["charge"]),
            "spin": int(reference_state["spin"]),
            "physical_method_signature": geometry_retry_method_signature(method),
            "device": device,
            "software_versions": software_versions(),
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
            if parent.get("input_metadata_sha256") != file_sha256(metadata_json):
                raise RuntimeError("Frequency recovery parent metadata changed")
            parent_geometry_hash = str(parent.get("geometry_sha256") or "")
            start_elems, restart_coords, recovery_record = (
                validate_frequency_recovery_seed(
                    diagnostic_json=frequency_recovery_diagnostic_json,
                    seed_xyz=frequency_recovery_seed_xyz,
                    parent_result_json=frequency_recovery_parent_json,
                    expected_parent_stage="stage1_optimize_reference_q",
                    expected_tag=tag,
                    expected_state_label="reference_q",
                    expected_state=reference_state,
                    expected_geometry_sha256=parent_geometry_hash,
                    expected_method_signature=settings_signature(method),
                    expected_device=device,
                )
            )
            start_xyz = np.asarray(restart_coords, dtype=float)
            if list(start_elems) != elems or start_xyz.shape != xyz.shape:
                raise RuntimeError("Frequency recovery seed atom ordering mismatch")
            retry_start = {
                **recovery_record,
                "retry_generation_id": retry_generation_id,
                "geometry_attempt_id": geometry_attempt_id,
                "current_attempt_maxsteps": int(settings["max_geometry_steps"]),
                "protocol_initial_maxsteps": int(
                    protocol_initial_maxsteps
                    if protocol_initial_maxsteps is not None
                    else settings["max_geometry_steps"]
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
            if checkpoint.get("source_stage") != "stage1_optimize_reference_q":
                raise RuntimeError("Geometry retry checkpoint stage mismatch")
            if checkpoint.get("tag") != tag:
                raise RuntimeError("Geometry retry checkpoint tag mismatch")
            if Path(str(checkpoint.get("checkpoint_xyz_path", ""))).resolve() != restart_path:
                raise RuntimeError("Geometry retry checkpoint XYZ path mismatch")
            if file_sha256(restart_path) != checkpoint.get("checkpoint_xyz_sha256"):
                raise RuntimeError("Geometry retry checkpoint XYZ hash mismatch")
            if file_sha256(metadata_json) != checkpoint.get("source_input_sha256"):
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
            if list(start_elems) != elems or start_xyz.shape != xyz.shape:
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
                "current_attempt_maxsteps": int(settings["max_geometry_steps"]),
                "protocol_initial_maxsteps": int(
                    protocol_initial_maxsteps
                    if protocol_initial_maxsteps is not None
                    else settings["max_geometry_steps"]
                ),
                "optimizer_state_restored": False,
                "electronic_density_restored": False,
            }
        else:
            retry_start = {
                "source": "prepared_initial_geometry",
                "restart_xyz_path": None,
                "restart_xyz_sha256": None,
                "checkpoint_json_path": None,
                "checkpoint_json_sha256": None,
                "retry_round": 0,
                "retry_generation_id": retry_generation_id,
                "geometry_attempt_id": geometry_attempt_id,
                "compatibility_strength": "canonical_initial_geometry",
                "legacy_checkpoint_import": False,
                "current_attempt_maxsteps": int(settings["max_geometry_steps"]),
                "protocol_initial_maxsteps": int(
                    protocol_initial_maxsteps
                    if protocol_initial_maxsteps is not None
                    else settings["max_geometry_steps"]
                ),
                "optimizer_state_restored": False,
                "electronic_density_restored": False,
            }
        if optimizer_exact_initial_hessian:
            start_geometry_hash = geometry_sha256(start_elems, start_xyz)
            method_signature = settings_signature(method)
            exact_attempt_identity = str(
                geometry_attempt_id or retry_generation_id or "direct-stage1"
            )
            exact_attempt_token = hashlib.sha256(
                exact_attempt_identity.encode("utf-8")
            ).hexdigest()[:16]
            exact_initial_hessian_artifact_path = (
                layout["root"]
                / "hessian"
                / (
                    f"{tag}.reference_q.{start_geometry_hash[:16]}."
                    f"{method_signature[:16]}.{exact_attempt_token}."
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
                "stage": "stage1_optimize_reference_q",
                "tag": tag,
                "state_label": "reference_q",
                "state": dict(reference_state),
                "method_signature": method_signature,
                "starting_geometry_sha256": start_geometry_hash,
                "calculation_attempt_identity": exact_attempt_identity,
                "calculation_attempt_token": exact_attempt_token,
                "frequency_recovery": dict(retry_start or {}),
                "expected_artifact_path": str(
                    exact_initial_hessian_artifact_path.resolve()
                ),
            }
        mol = build_mol(
            start_elems,
            start_xyz,
            charge=int(reference_state["charge"]),
            spin=int(reference_state["spin"]),
            basis=str(settings["basis"]),
            log_path=log_path,
        )
        mf = make_mf(
            mol,
            settings=settings,
            device=device,
            solvent_eps=solvent_eps,
            solvent_model=solvent_model,
            pcm_method=pcm_method,
            pcm_eps=pcm_eps,
            pcm_lebedev_order=pcm_lebedev_order,
        )
        trajectory_callback = (
            make_trajectory_callback(
                trajectory_xyz_path, tag, geometry_attempt_id=geometry_attempt_id
            )
            if save_trajectory
            else None
        )
        mol_opt, geometry_optimization_info = run_geometry_optimization(
            mf,
            maxsteps=int(settings["max_geometry_steps"]),
            callback=trajectory_callback,
            optimizer_options={
                key: value
                for key, value in {
                    "trust": optimizer_trust,
                    "tmax": optimizer_tmax,
                    "coordsys": optimizer_coordinate_system,
                }.items()
                if value is not None
            },
            exact_initial_hessian=optimizer_exact_initial_hessian,
            initial_hessian_artifact_path=exact_initial_hessian_artifact_path,
            initial_hessian_context=(
                {
                    "stage": "stage1_optimize_reference_q",
                    "tag": tag,
                    "state_label": "reference_q",
                    "state": dict(reference_state),
                    "method_signature": settings_signature(method),
                    "starting_geometry_sha256": geometry_sha256(
                        start_elems, start_xyz
                    ),
                    "calculation_attempt_identity": exact_attempt_identity,
                    "calculation_attempt_token": exact_attempt_token,
                    "frequency_recovery": dict(retry_start or {}),
                }
                if optimizer_exact_initial_hessian
                else None
            ),
            linked_initial_hessian_source=linked_initial_hessian_source,
        )

        elems_opt = [mol_opt.atom_symbol(i) for i in range(mol_opt.natm)]
        xyz_opt = np.asarray(mol_opt.atom_coords(unit="Angstrom"), dtype=float)
        geom_hash = geometry_sha256(elems_opt, xyz_opt)
        integrity = fragment_integrity_report(elems, xyz, xyz_opt)
        write_xyz(
            xyz_path,
            elems_opt,
            xyz_opt,
            comment=(
                f"reference state Q optimized at {settings['xc']}/{settings['basis']} "
                f"solvent={solvent_model}; Q={reference_state['charge']} spin={reference_state['spin']}"
            ),
        )

        result: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "stage": "stage1_optimize_reference_q",
            "tag": tag,
            "status": "success",
            "geometry_attempt_id": geometry_attempt_id,
            "retry_generation_id": retry_generation_id,
            "input_metadata_json": str(Path(metadata_json).resolve()),
            "input_metadata_sha256": file_sha256(metadata_json),
            "input_xyz_path": normalized["xyz_path"],
            "input_xyz_sha256": file_sha256(normalized["xyz_path"]),
            "reference_state": reference_state,
            "states": normalized["states"],
            "fragments": normalized["fragments"],
            "fragment_warnings": normalized["fragment_warnings"],
            "optimized_xyz_path": str(xyz_path.resolve()),
            "optimization_trajectory_xyz_path": (
                str(trajectory_xyz_path.resolve()) if save_trajectory else None
            ),
            "geometry_sha256": geom_hash,
            "geometry_optimization": geometry_optimization_info,
            "geometry_optimization_start": retry_start,
            "integrity": integrity,
            "elements": elems_opt,
            "method": method,
            "method_signature": settings_signature(method),
            "software_versions": software_versions(),
            "solvent_model": solvent_model,
            "device": device,
            "log_path": str(log_path.resolve()),
            "output_json_path": str(json_path.resolve()),
            "wall_time_sec": time.time() - started_at,
        }
        atomic_write_json(json_path, result)
        append_catalog_entry(output_dir, result, json_path)
        return result
    except Exception as exc:
        failed = result_failure(
            "stage1_optimize_reference_q", tag, str(Path(metadata_json).resolve()), started_at, exc
        )
        failed["output_json_path"] = str(json_path.resolve())
        if retry_start is not None:
            failed["geometry_optimization_start"] = retry_start
        if retry_identity is not None:
            failed["geometry_retry_identity"] = retry_identity
        if exact_initial_hessian_request is not None:
            hessian_failure = getattr(
                exc, "exact_initial_hessian_provenance", None
            )
            if isinstance(geometry_optimization_info, dict):
                failed["geometry_optimization"] = dict(
                    geometry_optimization_info
                )
                hessian_failure = geometry_optimization_info.get(
                    "initial_hessian"
                )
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
        atomic_write_json(json_path, failed)
        append_catalog_entry(output_dir, failed, json_path)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Optimize the reference charge state Q using GPU4PySCF/PySCF."
    )
    parser.add_argument("metadata_json", help="Preprocessed cluster metadata JSON")
    parser.add_argument(
        "--output-dir",
        default=str(default_stage_output_dir(1)),
        help="Stage 1 root; files are placed in json/, xyz/, and logs/",
    )
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--solvent-eps", type=float, default=None)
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
        help="Immutable successful Stage-1 result whose minimum produced the Hessian.",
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
    parser.add_argument(
        "--xc",
        default=None,
        help=f"Exchange-correlation functional (default: {OPT_SETTINGS['xc']!r}).",
    )
    parser.add_argument(
        "--basis",
        default=None,
        help=(
            f"Basis set (default: {OPT_SETTINGS['basis']!r}). Use this instead of "
            "duplicating the project directory to run a different xc/basis condition."
        ),
    )
    parser.add_argument(
        "--solvent-model",
        choices=["gas", "smd", "pcm"],
        default="smd",
        help="Solvent model: 'smd' (default, custom EC descriptors) or 'pcm' (IEF-PCM).",
    )
    parser.add_argument(
        "--pcm-method",
        default=None,
        help="PCM variant when --solvent-model pcm is used (default: IEF-PCM).",
    )
    parser.add_argument(
        "--pcm-eps",
        type=float,
        default=None,
        help="Dielectric constant for PCM (default: 20.0).",
    )
    parser.add_argument(
        "--pcm-lebedev-order",
        type=int,
        default=None,
        help="Lebedev grid order for PCM cavity discretization (default: 29).",
    )
    parser.add_argument(
        "--no-trajectory",
        action="store_true",
        help="Disable saving the geometry optimization trajectory XYZ file.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = optimize_reference_q(
        metadata_json=args.metadata_json,
        output_dir=args.output_dir,
        device=args.device,
        solvent_eps=args.solvent_eps,
        maxsteps=args.maxsteps,
        solvent_model=args.solvent_model,
        pcm_method=args.pcm_method,
        pcm_eps=args.pcm_eps,
        pcm_lebedev_order=args.pcm_lebedev_order,
        save_trajectory=not args.no_trajectory,
        xc=args.xc,
        basis=args.basis,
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
