#!/usr/bin/env python3
"""Stage 3: vertical reduction energy at the fixed reference-Q geometry.

Only the Q-1 total energy is calculated.  The reference-Q energy is reused from
stage 2 after method-signature and geometry-hash validation.  No fragment,
SOMO, spin-density, difference-density, or OCR analysis is performed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from redox_common import (
    default_stage_output_dir,
    prepare_result_layout,
    HARTREE2EV,
    SCHEMA_VERSION,
    append_catalog_entry,
    atomic_write_json,
    build_mol,
    electronic_only_correction_status,
    geometry_sha256,
    is_extremizing_direction,
    load_json,
    make_mf,
    read_xyz,
    require_execution_backend_match,
    require_runtime_method_match,
    require_software_versions_match,
    result_failure,
    run_scf_with_retry,
    spin_square_summary,
)


def vertical_reduction_qm1(
    frontier_json: str,
    output_dir: str,
    device: str = "gpu",
    charge_override: Optional[int] = None,
    spin_override: Optional[int] = None,
    solvent_model: str = "smd",
    pcm_method: Optional[str] = None,
    pcm_eps: Optional[float] = None,
    pcm_lebedev_order: Optional[int] = None,
    allow_extreme_charge: bool = False,
) -> Dict[str, Any]:
    started_at = time.time()
    frontier_result = load_json(frontier_json)
    tag = str(frontier_result.get("tag", Path(frontier_json).stem))
    layout = prepare_result_layout(output_dir)
    json_path = layout["json"] / f"{tag}.vertical_qm1.json"
    log_path = layout["logs"] / f"{tag}.vertical_qm1.log"

    try:
        if frontier_result.get("status") != "success":
            raise RuntimeError(f"Stage 2 result is not successful: {frontier_json}")
        runtime_versions = require_software_versions_match(
            frontier_result.get("software_versions"), source="stage 2 result"
        )
        require_execution_backend_match(
            frontier_result.get("device"), device, source="stage 2 result"
        )

        stored_settings = dict(frontier_result["reference_energy_method"])
        stored_signature = str(frontier_result["reference_energy_method_signature"])
        settings = require_runtime_method_match(
            stored_settings,
            stored_signature,
            solvent_model=solvent_model,
            solvent_eps=float(stored_settings.get("solvent_eps", 18.5)),
            pcm_method=pcm_method,
            pcm_eps=pcm_eps,
            pcm_lebedev_order=pcm_lebedev_order,
        )
        # Absent "level" means a pre-existing stage2 result computed before the
        # level tag was introduced; those were always the final-tier energy, so
        # default to "final" for backward compatibility rather than rejecting them.
        if str(settings.get("level", "final")) != "final":
            raise RuntimeError(
                "Vertical reduction requires the stage 2 final-energy (level='final') reference energy."
            )

        xyz_path = str(frontier_result["optimized_xyz_path"])
        elems, xyz = read_xyz(xyz_path)
        geom_hash = geometry_sha256(elems, xyz)
        if geom_hash != frontier_result.get("geometry_sha256"):
            raise RuntimeError("Reference geometry hash does not match the stage 2 JSON.")

        target_state = dict(frontier_result["states"]["reduction_q_minus_1"])
        if charge_override is not None:
            target_state["charge"] = int(charge_override)
            target_state["charge_source"] = "command_line_override"
        if spin_override is not None:
            target_state["spin"] = int(spin_override)
            target_state["spin_source"] = "command_line_override"
        reference_charge = int(frontier_result["reference_state"]["charge"])
        expected_charge = reference_charge - 1
        if int(target_state["charge"]) != expected_charge:
            raise ValueError(
                f"Reduction state must be Q-1={expected_charge}, got {target_state['charge']}"
            )
        if is_extremizing_direction(reference_charge, "reduction") and not allow_extreme_charge:
            raise RuntimeError(
                f"Reducing a cluster with reference charge Q={reference_charge} drives it to "
                f"Q={expected_charge}, further from neutral; this fragile direction is disabled "
                "by default. Pass --allow-extreme-charge to run it anyway."
            )

        mol = build_mol(
            elems,
            xyz,
            charge=int(target_state["charge"]),
            spin=int(target_state["spin"]),
            basis=str(settings["basis"]),
            log_path=log_path,
        )
        mf = make_mf(
            mol,
            settings=settings,
            device=device,
            solvent_eps=float(settings["solvent_eps"]),
            solvent_model=str(settings["solvent_model"]),
            pcm_method=settings.get("pcm_method"),
            pcm_eps=settings.get("pcm_eps"),
            pcm_lebedev_order=settings.get("pcm_lebedev_order"),
        )
        target_energy, scf_summary = run_scf_with_retry(mf)
        reference_energy = float(frontier_result["reference_energy_hartree"])
        vertical_ea = (reference_energy - target_energy) * HARTREE2EV

        result: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "stage": "stage3_vertical_reduction_qm1",
            "tag": tag,
            "status": "success",
            "input_frontier_json": str(Path(frontier_json).resolve()),
            "optimized_xyz_path": str(Path(xyz_path).resolve()),
            "geometry_sha256": geom_hash,
            "reference_state": frontier_result["reference_state"],
            "target_state": target_state,
            "reference_energy_hartree": reference_energy,
            "reference_energy_reused_from_stage2": True,
            "target_energy_hartree": float(target_energy),
            "vertical_ea_eV": float(vertical_ea),
            "corrections": electronic_only_correction_status(
                "equilibrium_solvent_fixed_geometry_electronic_ea"
            ),
            "method": settings,
            "method_signature": stored_signature,
            "software_versions": runtime_versions,
            "analysis_scope": "energy_only_no_fragment_no_ocr",
            "scf": scf_summary,
            "spin_square": spin_square_summary(mf),
            "solvent_model": solvent_model,
            "device": device,
            "log_path": str(log_path.resolve()),
            "wall_time_sec": time.time() - started_at,
        }
        atomic_write_json(json_path, result)
        append_catalog_entry(output_dir, result, json_path)
        return result
    except Exception as exc:
        failed = result_failure(
            "stage3_vertical_reduction_qm1",
            tag,
            str(Path(frontier_json).resolve()),
            started_at,
            exc,
        )
        atomic_write_json(json_path, failed)
        append_catalog_entry(output_dir, failed, json_path)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calculate vertical EA using the reused Q energy.")
    parser.add_argument("frontier_json", help="Stage 2 *.frontier_q.json")
    parser.add_argument("--output-dir", default=str(default_stage_output_dir(3)),
                        help="Stage 3 root; files are organized into json/ and logs/")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--charge", type=int, default=None, help="Override Q-1 charge")
    parser.add_argument("--spin", type=int, default=None, help="Override Q-1 spin=2S")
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
        "--allow-extreme-charge",
        action="store_true",
        help=(
            "Allow reducing an already-anionic cluster (Q<0). Disabled by default "
            "because it is the fragile, poorly-convergent direction."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = vertical_reduction_qm1(
        frontier_json=args.frontier_json,
        output_dir=args.output_dir,
        device=args.device,
        charge_override=args.charge,
        spin_override=args.spin,
        solvent_model=args.solvent_model,
        pcm_method=args.pcm_method,
        pcm_eps=args.pcm_eps,
        pcm_lebedev_order=args.pcm_lebedev_order,
        allow_extreme_charge=args.allow_extreme_charge,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
