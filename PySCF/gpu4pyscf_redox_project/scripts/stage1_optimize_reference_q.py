#!/usr/bin/env python3
"""Stage 1: optimize the reference charge state Q.

Production default: PBE-D3(BJ)/def2-SVP + IEF-PCM(18.5), grid level 3,
SCF tolerance 1e-7.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from redox_common import (
    OPT_SETTINGS,
    SCHEMA_VERSION,
    append_catalog_entry,
    atomic_write_json,
    build_mol,
    default_stage_output_dir,
    file_sha256,
    fragment_integrity_report,
    geometry_sha256,
    load_json,
    make_mf,
    make_trajectory_callback,
    normalize_metadata,
    prepare_result_layout,
    result_failure,
    run_geometry_optimization,
    settings_signature,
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

    try:
        elems = list(normalized["elements"])
        xyz = np.asarray(normalized["xyz_angstrom"], dtype=float)
        reference_state = normalized["states"]["reference_q"]
        mol = build_mol(
            elems,
            xyz,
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
            make_trajectory_callback(trajectory_xyz_path, tag) if save_trajectory else None
        )
        mol_opt, geometry_optimization_info = run_geometry_optimization(
            mf,
            maxsteps=int(settings["max_geometry_steps"]),
            callback=trajectory_callback,
        )

        method = dict(settings)
        method["solvent_model"] = solvent_model
        if solvent_model == "pcm":
            pcm_eps_value = float(
                pcm_eps if pcm_eps is not None else (solvent_eps if solvent_eps is not None else 20.0)
            )
            method["solvent"] = f"PCM({pcm_method or 'IEF-PCM'})"
            method["solvent_eps"] = pcm_eps_value
            method["pcm_method"] = pcm_method or "IEF-PCM"
            method["pcm_eps"] = pcm_eps_value
            method["pcm_lebedev_order"] = int(
                pcm_lebedev_order if pcm_lebedev_order is not None else 29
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
            "integrity": integrity,
            "elements": elems_opt,
            "method": method,
            "method_signature": settings_signature(method),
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
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
