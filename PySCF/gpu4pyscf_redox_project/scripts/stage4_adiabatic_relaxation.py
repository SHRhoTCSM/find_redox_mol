#!/usr/bin/env python3
"""Schema-v2 stage 4: phase-consistent adiabatic relaxation by direction."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from radical_analysis import analyze_converged_radical
from redox_common import (
    HARTREE2EV,
    OPT_SETTINGS,
    SCHEMA_VERSION_V2,
    append_catalog_entry,
    atomic_write_json,
    build_mol,
    default_v2_stage_output_dir,
    electronic_only_correction_status,
    file_sha256,
    fragment_integrity_report,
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
) -> Dict[str, Any]:
    if direction not in {"reduction", "oxidation"}:
        raise ValueError("direction must be 'reduction' or 'oxidation'")
    if opt_level not in {"low", "high"}:
        raise ValueError("opt_level must be 'low' or 'high'")
    if initial_geometry not in {"stage1_optimized", "raw_input"}:
        raise ValueError("initial_geometry must be 'stage1_optimized' or 'raw_input'")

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
        optimization_method = resolved_method_settings(
            optimization_settings,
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

        mol_target = build_mol(
            elems,
            xyz,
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
        callback = (
            make_trajectory_callback(trajectory_path, tag) if save_trajectory else None
        )
        mol_relaxed, opt_info = run_geometry_optimization(
            mf_target_opt,
            maxsteps=int(optimization_settings.get("max_geometry_steps", 200)),
            callback=callback,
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
        target_energy, scf_summary = run_scf_with_retry(mf_sp)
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
    parser.add_argument("--maxsteps", type=int, default=None)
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
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
