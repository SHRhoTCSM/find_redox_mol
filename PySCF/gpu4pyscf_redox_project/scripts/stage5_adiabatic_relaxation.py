#!/usr/bin/env python3
"""Stage 5: relax Q-1 or Q+1 and calculate an adiabatic redox energy.

Default production protocol
---------------------------
1. Optimize the selected target state with wB97X-D3(BJ)/def2-SVPD + IEF-PCM.
2. Run a final wB97X-D3(BJ)/def2-TZVPD + IEF-PCM single point.
3. Reuse E_Q(R_Q) from stage 2, which was calculated at the same final method.

The default mode is reduction because the intended primary use is a stable
reduction product and adiabatic EA.  Oxidation remains available explicitly.
No fragment or OCR analysis is performed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from redox_common import (
    default_stage_output_dir,
    prepare_result_layout,
    HARTREE2EV,
    OPT_SETTINGS,
    SCHEMA_VERSION,
    append_catalog_entry,
    atomic_write_json,
    build_mol,
    electronic_only_correction_status,
    file_sha256,
    fragment_integrity_report,
    geometry_sha256,
    is_extremizing_direction,
    load_json,
    make_mf,
    make_trajectory_callback,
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


def adiabatic_relaxation(
    frontier_json: str,
    output_dir: str,
    mode: str = "reduction",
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
) -> Dict[str, Any]:
    if mode not in {"reduction", "oxidation"}:
        raise ValueError("mode must be 'reduction' or 'oxidation'")
    if opt_level not in {"low", "high"}:
        raise ValueError("opt_level must be 'low' or 'high'")
    if initial_geometry not in {"stage1_optimized", "raw_input"}:
        raise ValueError("initial_geometry must be 'stage1_optimized' or 'raw_input'")

    started_at = time.time()
    frontier_result = load_json(frontier_json)
    tag = str(frontier_result.get("tag", Path(frontier_json).stem))
    suffix = "reduction" if mode == "reduction" else "oxidation"
    # Keep default filenames unchanged for backward compatibility; only tag
    # the raw_input variant so it cannot silently overwrite (or be skipped
    # as equivalent to) the stage1_optimized-initial-geometry output.
    geom_tag = "" if initial_geometry == "stage1_optimized" else f"_{initial_geometry}"
    layout = prepare_result_layout(output_dir, include_xyz=True, mode=suffix)
    json_path = layout["json"] / f"{tag}.adiabatic_{suffix}{geom_tag}.json"
    xyz_path = layout["xyz"] / f"{tag}.{suffix}_relaxed{geom_tag}.xyz"
    trajectory_xyz_path = layout["xyz"] / f"{tag}.{suffix}_relaxed{geom_tag}_trajectory.xyz"
    opt_log_path = layout["logs"] / f"{tag}.adiabatic_{suffix}{geom_tag}_opt.log"
    sp_log_path = layout["logs"] / f"{tag}.adiabatic_{suffix}{geom_tag}_sp.log"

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
        # Absent "level" means a pre-existing stage2 result computed before the
        # level tag was introduced; those were always the final-tier energy, so
        # default to "final" for backward compatibility rather than rejecting them.
        if str(final_settings.get("level", "final")) != "final":
            raise RuntimeError(
                "Adiabatic final energy requires the stage 2 final-energy (level='final') reference energy."
            )

        if initial_geometry == "raw_input":
            opt_result = load_json(str(frontier_result["input_opt_json"]))
            reference_xyz_path = str(opt_result["input_xyz_path"])
            if file_sha256(reference_xyz_path) != opt_result.get("input_xyz_sha256"):
                raise RuntimeError(
                    f"Raw input XYZ has changed since stage 1 ran: {reference_xyz_path}"
                )
            elems, xyz = read_xyz(reference_xyz_path)
            input_geom_hash = geometry_sha256(elems, xyz)
        else:
            reference_xyz_path = str(frontier_result["optimized_xyz_path"])
            elems, xyz = read_xyz(reference_xyz_path)
            input_geom_hash = geometry_sha256(elems, xyz)
            if input_geom_hash != frontier_result.get("geometry_sha256"):
                raise RuntimeError("Reference geometry hash does not match the stage 2 JSON.")

        state_key = "reduction_q_minus_1" if mode == "reduction" else "oxidation_q_plus_1"
        target_state = dict(frontier_result["states"][state_key])
        if charge_override is not None:
            target_state["charge"] = int(charge_override)
            target_state["charge_source"] = "command_line_override"
        if spin_override is not None:
            target_state["spin"] = int(spin_override)
            target_state["spin_source"] = "command_line_override"
        reference_charge = int(frontier_result["reference_state"]["charge"])
        expected_charge = reference_charge + (-1 if mode == "reduction" else 1)
        if int(target_state["charge"]) != expected_charge:
            raise ValueError(
                f"{mode} state must have charge {expected_charge}, got {target_state['charge']}"
            )
        if is_extremizing_direction(reference_charge, mode) and not allow_extreme_charge:
            raise RuntimeError(
                f"{mode} of a cluster with reference charge Q={reference_charge} pushes the "
                f"charge further from neutral (Q={expected_charge}); this is the fragile, "
                "poorly-convergent direction and is disabled by default. Pass "
                "--allow-extreme-charge to run it anyway."
            )

        if opt_level == "low":
            optimization_settings = dict(OPT_SETTINGS)
            optimization_settings["solvent_eps"] = float(final_settings.get("solvent_eps", 18.5))
            # --xc/--basis only apply to the low-level relaxation step; opt_level
            # "high" already inherits stage 2's own xc/basis via final_settings.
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
            solvent_eps=float(final_settings["solvent_eps"]),
            pcm_method=final_settings.get("pcm_method"),
            pcm_eps=final_settings.get("pcm_eps"),
            pcm_lebedev_order=final_settings.get("pcm_lebedev_order"),
        )

        mol_target = build_mol(
            elems,
            xyz,
            charge=int(target_state["charge"]),
            spin=int(target_state["spin"]),
            basis=str(optimization_settings["basis"]),
            log_path=opt_log_path,
        )
        mf_target_opt = make_mf(
            mol_target,
            settings=optimization_method,
            device=device,
            solvent_eps=float(optimization_method["solvent_eps"]),
            solvent_model=str(optimization_method["solvent_model"]),
            pcm_method=optimization_method.get("pcm_method"),
            pcm_eps=optimization_method.get("pcm_eps"),
            pcm_lebedev_order=optimization_method.get("pcm_lebedev_order"),
        )
        trajectory_callback = (
            make_trajectory_callback(trajectory_xyz_path, tag) if save_trajectory else None
        )
        mol_relaxed, geometry_optimization_info = run_geometry_optimization(
            mf_target_opt,
            maxsteps=int(optimization_settings.get("max_geometry_steps", 200)),
            callback=trajectory_callback,
        )
        elems_relaxed = [mol_relaxed.atom_symbol(index) for index in range(mol_relaxed.natm)]
        xyz_relaxed = np.asarray(mol_relaxed.atom_coords(unit="Angstrom"), dtype=float)
        relaxed_geom_hash = geometry_sha256(elems_relaxed, xyz_relaxed)
        # Compare covalent connectivity of the reference-Q geometry against the
        # relaxed target-state geometry: reduction/oxidation can drive real bond
        # cleavage (e.g. PF6- + e- -> PF5 + F-), and a fragmented structure can
        # still converge cleanly, so record an intact flag for later filtering.
        integrity = fragment_integrity_report(elems, xyz, xyz_relaxed)
        write_xyz(
            xyz_path,
            elems_relaxed,
            xyz_relaxed,
            comment=(
                f"relaxed {suffix} state; charge={target_state['charge']} spin={target_state['spin']}; "
                f"geometry={optimization_method['xc']}/{optimization_method['basis']} "
                f"solvent={optimization_method['solvent']}"
            ),
        )

        mol_target_sp = build_mol(
            elems_relaxed,
            xyz_relaxed,
            charge=int(target_state["charge"]),
            spin=int(target_state["spin"]),
            basis=str(final_settings["basis"]),
            log_path=sp_log_path,
        )
        mf_target_sp = make_mf(
            mol_target_sp,
            settings=final_settings,
            device=device,
            solvent_eps=float(final_settings.get("solvent_eps", 18.5)),
            solvent_model=str(final_settings["solvent_model"]),
            pcm_method=final_settings.get("pcm_method"),
            pcm_eps=final_settings.get("pcm_eps"),
            pcm_lebedev_order=final_settings.get("pcm_lebedev_order"),
        )
        target_energy, scf_summary = run_scf_with_retry(mf_target_sp)
        reference_energy = float(frontier_result["reference_energy_hartree"])

        if mode == "reduction":
            energy_name = "adiabatic_ea_eV"
            redox_energy = (reference_energy - target_energy) * HARTREE2EV
        else:
            energy_name = "adiabatic_ip_eV"
            redox_energy = (target_energy - reference_energy) * HARTREE2EV

        result: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "stage": "stage5_adiabatic_relaxation",
            "tag": tag,
            "status": "success",
            "mode": mode,
            "input_frontier_json": str(Path(frontier_json).resolve()),
            "reference_xyz_path": str(Path(reference_xyz_path).resolve()),
            "reference_geometry_sha256": input_geom_hash,
            "initial_geometry_source": initial_geometry,
            "relaxed_xyz_path": str(xyz_path.resolve()),
            "relaxed_geometry_trajectory_xyz_path": (
                str(trajectory_xyz_path.resolve()) if save_trajectory else None
            ),
            "relaxed_geometry_sha256": relaxed_geom_hash,
            "geometry_optimization": geometry_optimization_info,
            "integrity": integrity,
            "reference_state": frontier_result["reference_state"],
            "target_state": target_state,
            "reference_energy_hartree": reference_energy,
            "reference_energy_reused_from_stage2": True,
            "target_relaxed_energy_hartree": float(target_energy),
            energy_name: float(redox_energy),
            "corrections": electronic_only_correction_status(
                "adiabatic_electronic_ea" if mode == "reduction" else "adiabatic_electronic_ip"
            ),
            "geometry_optimization_method": optimization_method,
            "geometry_optimization_method_signature": settings_signature(optimization_method),
            "final_energy_method": final_settings,
            "final_energy_method_signature": final_signature,
            "software_versions": runtime_versions,
            "adiabatic_protocol": (
                "same_final_method_energy_difference_with_target_geometry_relaxed_at_"
                + ("lower_level" if opt_level == "low" else "final_level")
            ),
            "analysis_scope": "relaxed_geometry_and_electronic_energy_only_no_stability_no_frequency",
            "scf": scf_summary,
            "spin_square": spin_square_summary(mf_target_sp),
            "solvent_model": solvent_model,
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
            "stage5_adiabatic_relaxation",
            tag,
            str(Path(frontier_json).resolve()),
            started_at,
            exc,
        )
        failed["mode"] = mode
        atomic_write_json(json_path, failed)
        append_catalog_entry(output_dir, failed, json_path)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Relax Q-1 or Q+1 and calculate adiabatic EA/IP without fragment/OCR analysis."
    )
    parser.add_argument("frontier_json", help="Stage 2 *.frontier_q.json")
    parser.add_argument("--output-dir", default=str(default_stage_output_dir(5)),
                        help="Stage 5 root; reduction/ and oxidation/ are created automatically")
    parser.add_argument("--mode", choices=["reduction", "oxidation"], default="reduction")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument(
        "--opt-level",
        choices=["low", "high"],
        default="low",
        help=(
            f"low={OPT_SETTINGS['xc']}/{OPT_SETTINGS['basis']}; "
            "high=stage-2 final method"
        ),
    )
    parser.add_argument("--charge", type=int, default=None, help="Override target-state charge")
    parser.add_argument("--spin", type=int, default=None, help="Override target-state spin=2S")
    parser.add_argument("--maxsteps", type=int, default=None)
    parser.add_argument(
        "--xc",
        default=None,
        help=(
            f"Exchange-correlation functional for the low-level relaxation step "
            f"(default: {OPT_SETTINGS['xc']!r}); ignored when --opt-level high."
        ),
    )
    parser.add_argument(
        "--basis",
        default=None,
        help=(
            f"Basis set for the low-level relaxation step (default: {OPT_SETTINGS['basis']!r}); "
            "ignored when --opt-level high."
        ),
    )
    parser.add_argument(
        "--initial-geometry",
        choices=["stage1_optimized", "raw_input"],
        default="stage1_optimized",
        help=(
            "stage1_optimized (default): start relaxation from the stage 1/2 optimized "
            "geometry. raw_input: start from the original inputs/xyz file recorded in "
            "stage 1's input_xyz_path."
        ),
    )
    parser.add_argument(
        "--solvent-model",
        choices=["smd", "pcm"],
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
    parser.add_argument(
        "--allow-extreme-charge",
        action="store_true",
        help=(
            "Allow the charge-extremizing direction (reducing an anion Q<0 or "
            "oxidizing a cation Q>0). Disabled by default because it is the "
            "fragile, poorly-convergent direction prone to fragmentation."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = adiabatic_relaxation(
        frontier_json=args.frontier_json,
        output_dir=args.output_dir,
        mode=args.mode,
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
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
