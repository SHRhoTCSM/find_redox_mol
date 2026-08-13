#!/usr/bin/env python3
"""Stage 5: relax Q-1 or Q+1 and calculate an adiabatic redox energy.

Default production protocol
---------------------------
1. Optimize the selected target state with PBE-D3(BJ)/def2-SVP + SMD(EC).
2. Run a final wB97X-D3(BJ)/def2-SVPD + SMD(EC) single point.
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
from pyscf.geomopt.geometric_solver import optimize

from redox_common import (
    default_stage_output_dir,
    prepare_result_layout,
    HARTREE2EV,
    OPT_SETTINGS,
    SCHEMA_VERSION,
    atomic_write_json,
    build_mol,
    geometry_sha256,
    load_json,
    make_mf,
    read_xyz,
    result_failure,
    run_scf_with_retry,
    settings_signature,
    spin_square_summary,
    write_spin_density_cube,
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
    write_spin_cube: bool = False,
    cube_resolution_bohr: float = 0.25,
    cube_margin_bohr: float = 5.0,
) -> Dict[str, Any]:
    if mode not in {"reduction", "oxidation"}:
        raise ValueError("mode must be 'reduction' or 'oxidation'")
    if opt_level not in {"low", "high"}:
        raise ValueError("opt_level must be 'low' or 'high'")

    started_at = time.time()
    frontier_result = load_json(frontier_json)
    tag = str(frontier_result.get("tag", Path(frontier_json).stem))
    suffix = "reduction" if mode == "reduction" else "oxidation"
    layout = prepare_result_layout(output_dir, include_xyz=True, mode=suffix)
    json_path = layout["json"] / f"{tag}.adiabatic_{suffix}.json"
    xyz_path = layout["xyz"] / f"{tag}.{suffix}_relaxed.xyz"
    opt_log_path = layout["logs"] / f"{tag}.adiabatic_{suffix}_opt.log"
    sp_log_path = layout["logs"] / f"{tag}.adiabatic_{suffix}_sp.log"

    try:
        if frontier_result.get("status") != "success":
            raise RuntimeError(f"Stage 2 result is not successful: {frontier_json}")

        final_settings = dict(frontier_result["reference_energy_method"])
        final_signature = str(frontier_result["reference_energy_method_signature"])
        if settings_signature(final_settings) != final_signature:
            raise RuntimeError("Stage 2 reference-energy method signature is internally inconsistent.")
        if str(final_settings.get("basis", "")).lower() != "def2-svpd":
            raise RuntimeError("Adiabatic final energy requires the stage 2 def2-SVPD reference energy.")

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
        expected_charge = int(frontier_result["reference_state"]["charge"]) + (-1 if mode == "reduction" else 1)
        if int(target_state["charge"]) != expected_charge:
            raise ValueError(
                f"{mode} state must have charge {expected_charge}, got {target_state['charge']}"
            )

        if opt_level == "low":
            optimization_settings = dict(OPT_SETTINGS)
            optimization_settings["solvent_eps"] = float(final_settings.get("solvent_eps", 18.5))
        else:
            optimization_settings = dict(final_settings)
            optimization_settings["max_geometry_steps"] = 100
        if maxsteps is not None:
            optimization_settings["max_geometry_steps"] = int(maxsteps)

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
            settings=optimization_settings,
            device=device,
            solvent_eps=float(optimization_settings.get("solvent_eps", 18.5)),
        )
        mol_relaxed = optimize(
            mf_target_opt,
            maxsteps=int(optimization_settings.get("max_geometry_steps", 100)),
        )
        elems_relaxed = [mol_relaxed.atom_symbol(index) for index in range(mol_relaxed.natm)]
        xyz_relaxed = np.asarray(mol_relaxed.atom_coords(unit="Angstrom"), dtype=float)
        relaxed_geom_hash = geometry_sha256(elems_relaxed, xyz_relaxed)
        write_xyz(
            xyz_path,
            elems_relaxed,
            xyz_relaxed,
            comment=(
                f"relaxed {suffix} state; charge={target_state['charge']} spin={target_state['spin']}; "
                f"geometry={optimization_settings['xc']}/{optimization_settings['basis']} SMD(EC)"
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
        )
        target_energy, scf_summary = run_scf_with_retry(mf_target_sp)

        spin_cube_summary: Optional[Dict[str, Any]] = None
        if write_spin_cube:
            if int(target_state["spin"]) == 0:
                spin_cube_summary = {
                    "status": "skipped",
                    "reason": "target state has spin=0; rho_alpha-rho_beta is identically zero",
                }
            else:
                cube_dir = layout["root"] / "cube"
                cube_dir.mkdir(parents=True, exist_ok=True)
                cube_path = cube_dir / f"{tag}.adiabatic_{suffix}_spin_density.cube"
                spin_cube_summary = write_spin_density_cube(
                    mf_target_sp,
                    cube_path,
                    resolution_bohr=cube_resolution_bohr,
                    margin_bohr=cube_margin_bohr,
                )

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
            "relaxed_xyz_path": str(xyz_path.resolve()),
            "relaxed_geometry_sha256": relaxed_geom_hash,
            "reference_state": frontier_result["reference_state"],
            "target_state": target_state,
            "reference_energy_hartree": reference_energy,
            "reference_energy_reused_from_stage2": True,
            "target_relaxed_energy_hartree": float(target_energy),
            energy_name: float(redox_energy),
            "geometry_optimization_method": optimization_settings,
            "geometry_optimization_method_signature": settings_signature(optimization_settings),
            "final_energy_method": final_settings,
            "final_energy_method_signature": final_signature,
            "adiabatic_protocol": (
                "same_final_method_energy_difference_with_target_geometry_relaxed_at_"
                + ("lower_level" if opt_level == "low" else "final_level")
            ),
            "analysis_scope": "stable_relaxed_geometry_and_energy_only_no_fragment_no_ocr",
            "scf": scf_summary,
            "spin_square": spin_square_summary(mf_target_sp),
            "spin_density_cube": spin_cube_summary,
            "device": device,
            "opt_log_path": str(opt_log_path.resolve()),
            "sp_log_path": str(sp_log_path.resolve()),
            "wall_time_sec": time.time() - started_at,
        }
        atomic_write_json(json_path, result)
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
        help="low=PBE-D3BJ/def2-SVP; high=stage-2 final method",
    )
    parser.add_argument("--charge", type=int, default=None, help="Override target-state charge")
    parser.add_argument("--spin", type=int, default=None, help="Override target-state spin=2S")
    parser.add_argument("--maxsteps", type=int, default=None)
    parser.add_argument(
        "--write-spin-cube",
        action="store_true",
        help="Write rho_alpha-rho_beta from the converged final high-level UKS result",
    )
    parser.add_argument(
        "--cube-resolution-bohr",
        type=float,
        default=0.25,
        help="Real-space cube spacing in Bohr; default 0.25",
    )
    parser.add_argument(
        "--cube-margin-bohr",
        type=float,
        default=5.0,
        help="Cube-box margin around the molecule in Bohr; default 5.0",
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
        write_spin_cube=args.write_spin_cube,
        cube_resolution_bohr=args.cube_resolution_bohr,
        cube_margin_bohr=args.cube_margin_bohr,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
