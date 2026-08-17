#!/usr/bin/env python3
"""Schema-v2 stage 3: one fixed-geometry redox direction.

The reference-state energy E(Q,R_Q) is reused from stage 2 and exactly one
target-state implicit-solvent energy is evaluated at R_Q.  ``direction`` is an
explicit input so reduction and oxidation share one implementation without
sharing an artifact or restart decision.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from redox_common import (
    HARTREE2EV,
    SCHEMA_VERSION_V2,
    append_catalog_entry,
    atomic_write_json,
    build_mol,
    default_v2_stage_output_dir,
    electronic_only_correction_status,
    file_sha256,
    geometry_sha256,
    is_extremizing_direction,
    load_json,
    make_mf,
    prepare_result_layout,
    read_xyz,
    require_execution_backend_match,
    require_runtime_method_match,
    require_software_versions_match,
    result_failure,
    run_scf_with_retry,
    spin_square_summary,
)


STAGE_NAME = "stage3_fixed_geometry_redox"


def fixed_geometry_redox(
    frontier_json: str,
    output_dir: str,
    direction: str,
    device: str = "gpu",
    charge_override: Optional[int] = None,
    spin_override: Optional[int] = None,
    solvent_model: str = "smd",
    pcm_method: Optional[str] = None,
    pcm_eps: Optional[float] = None,
    pcm_lebedev_order: Optional[int] = None,
    allow_extreme_charge: bool = False,
) -> Dict[str, Any]:
    if direction not in {"reduction", "oxidation"}:
        raise ValueError("direction must be 'reduction' or 'oxidation'")

    started_at = time.time()
    frontier_result = load_json(frontier_json)
    tag = str(frontier_result.get("tag", Path(frontier_json).stem))
    layout = prepare_result_layout(output_dir, mode=direction)
    json_path = layout["json"] / f"{tag}.fixed_geometry_{direction}.json"
    log_path = layout["logs"] / f"{tag}.fixed_geometry_{direction}.log"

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
        if str(settings.get("level", "final")) != "final":
            raise RuntimeError("Stage 3 requires the stage-2 final-energy method.")

        xyz_path = str(frontier_result["optimized_xyz_path"])
        elems, xyz = read_xyz(xyz_path)
        geom_hash = geometry_sha256(elems, xyz)
        if geom_hash != frontier_result.get("geometry_sha256"):
            raise RuntimeError("Reference geometry hash does not match the stage 2 JSON.")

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
        charge_delta = -1 if direction == "reduction" else 1
        expected_charge = reference_charge + charge_delta
        if int(target_state["charge"]) != expected_charge:
            raise ValueError(
                f"{direction} state must have charge {expected_charge}, "
                f"got {target_state['charge']}"
            )
        if is_extremizing_direction(reference_charge, direction) and not allow_extreme_charge:
            raise RuntimeError(
                f"{direction} drives reference charge Q={reference_charge} farther from "
                "neutral. Pass --allow-extreme-charge to acknowledge this fragile direction."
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
            solvent_eps=(
                float(settings["solvent_eps"])
                if settings.get("solvent_eps") is not None
                else None
            ),
            solvent_model=str(settings["solvent_model"]),
            pcm_method=settings.get("pcm_method"),
            pcm_eps=settings.get("pcm_eps"),
            pcm_lebedev_order=settings.get("pcm_lebedev_order"),
        )
        target_energy, scf_summary = run_scf_with_retry(mf)
        reference_energy = float(frontier_result["reference_energy_hartree"])
        reaction_delta_e = (target_energy - reference_energy) * HARTREE2EV

        if direction == "reduction":
            alias_name = "fixed_geometry_ea_eV"
            legacy_alias_name = "vertical_ea_eV"
            alias_value = -reaction_delta_e
            reported_name = (
                "gas_fixed_geometry_electronic_ea"
                if settings.get("solvent_model") == "gas"
                else "equilibrium_solvent_fixed_geometry_electronic_ea"
            )
        else:
            alias_name = "fixed_geometry_ip_eV"
            legacy_alias_name = "vertical_ip_eV"
            alias_value = reaction_delta_e
            reported_name = (
                "gas_fixed_geometry_electronic_ip"
                if settings.get("solvent_model") == "gas"
                else "equilibrium_solvent_fixed_geometry_electronic_ip"
            )

        result: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION_V2,
            "stage": STAGE_NAME,
            "tag": tag,
            "status": "success",
            "direction": direction,
            "input_frontier_json": str(Path(frontier_json).resolve()),
            "input_frontier_json_sha256": file_sha256(frontier_json),
            "optimized_xyz_path": str(Path(xyz_path).resolve()),
            "geometry_sha256": geom_hash,
            "reference_state": frontier_result["reference_state"],
            "target_state": target_state,
            "reference_energy_hartree": reference_energy,
            "reference_energy_reused_from_stage2": True,
            "target_energy_hartree": float(target_energy),
            "reaction_delta_e_eV": float(reaction_delta_e),
            alias_name: float(alias_value),
            legacy_alias_name: float(alias_value),
            "legacy_alias_note": (
                "vertical_* is retained for schema-v1 reader compatibility; this is a "
                + (
                    "gas-phase fixed-geometry electronic delta-SCF observable."
                    if settings.get("solvent_model") == "gas"
                    else "fixed-geometry equilibrium-solvent delta-SCF observable, not a "
                    "validated nonequilibrium vertical-solvation observable."
                )
            ),
            "reported_quantity": {
                "name": reported_name,
                "value": float(alias_value),
                "unit": "eV",
            },
            "corrections": electronic_only_correction_status(reported_name),
            "method": settings,
            "method_signature": stored_signature,
            "software_versions": runtime_versions,
            "analysis_scope": (
                "fixed_geometry_gas_electronic_energy_only"
                if settings.get("solvent_model") == "gas"
                else "fixed_geometry_solution_electronic_energy_only"
            ),
            "scf": scf_summary,
            "spin_square": spin_square_summary(mf),
            "phase": str(settings["phase"]),
            "solvent_model": str(settings["solvent_model"]),
            "separate_solvation_free_energy_added": False,
            "device": device,
            "log_path": str(log_path.resolve()),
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
        description="Schema-v2 fixed-geometry implicit-solvent redox energy."
    )
    parser.add_argument("frontier_json", help="Stage 2 *.frontier_q.json")
    parser.add_argument(
        "--direction", choices=["reduction", "oxidation"], required=True
    )
    parser.add_argument(
        "--output-dir",
        default=str(default_v2_stage_output_dir(3)),
        help="Schema-v2 stage-3 root; <direction>/json and logs are created.",
    )
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--charge", type=int, default=None)
    parser.add_argument("--spin", type=int, default=None, help="Override target spin=2S")
    parser.add_argument(
        "--solvent-model", choices=["gas", "smd", "pcm"], default="smd"
    )
    parser.add_argument("--pcm-method", default=None)
    parser.add_argument("--pcm-eps", type=float, default=None)
    parser.add_argument("--pcm-lebedev-order", type=int, default=None)
    parser.add_argument("--allow-extreme-charge", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = fixed_geometry_redox(
        frontier_json=args.frontier_json,
        output_dir=args.output_dir,
        direction=args.direction,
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
