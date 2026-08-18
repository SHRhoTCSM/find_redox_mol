#!/usr/bin/env python3
"""Post-process a schema-v2 stage-4 state into radical-analysis artifacts.

The preferred execution path calls ``analyze_converged_radical`` inside stage
4 and reuses its final SCF object.  This standalone command exists for old
stage-4 results and reproducibility checks.  It reruns only the final
single-point calculation, requires the energy to reproduce the stored state,
and never writes cubes from an unconverged SCF.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from radical_analysis import analyze_converged_radical
from redox_common import (
    SCHEMA_VERSION_V2,
    atomic_write_json,
    build_mol,
    file_sha256,
    geometry_sha256,
    load_json,
    make_mf,
    read_xyz,
    require_execution_backend_match,
    require_software_versions_match,
    run_scf_with_retry,
    settings_signature,
    spin_square_summary,
)


def _default_output_dir(stage4_json: str | Path) -> Path:
    path = Path(stage4_json).expanduser().resolve()
    # Canonical layout: results_stage4/<direction>/json/result.json
    if path.parent.name == "json":
        return path.parent.parent / "radical_analysis"
    return path.parent / "radical_analysis"


def _failure_path(output_dir: Path, tag: str) -> Path:
    return output_dir / "json" / f"{tag}.radical_analysis.json"


def analyze_stage4_artifact(
    stage4_json: str,
    *,
    output_dir: Optional[str] = None,
    device: str = "gpu",
    cube_resolution_bohr: float = 0.25,
    cube_margin_bohr: float = 5.0,
    localization_threshold: float = 0.55,
    localization_margin: float = 0.15,
    energy_tolerance_hartree: float = 1.0e-6,
    write_cubes: bool = True,
) -> Dict[str, Any]:
    started_at = time.time()
    stage4_path = Path(stage4_json).expanduser().resolve()
    root = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else _default_output_dir(stage4_path)
    )
    tag = stage4_path.stem
    direction: Optional[str] = None
    try:
        stage4 = load_json(stage4_path)
        tag = str(stage4.get("tag", tag))
        if stage4.get("status") != "success":
            raise RuntimeError(f"Stage-4 result is not successful: {stage4_path}")
        if stage4.get("stage") != "stage4_adiabatic_relaxation":
            raise ValueError(f"Not a schema-v2 stage-4 adiabatic result: {stage4_path}")
        direction = str(stage4.get("direction"))
        if direction not in {"reduction", "oxidation"}:
            raise ValueError(f"Invalid stage-4 direction: {direction!r}")
        require_software_versions_match(stage4.get("software_versions"), source="stage 4")
        require_execution_backend_match(stage4.get("device"), device, source="stage 4")

        settings = dict(stage4["final_energy_method"])
        stored_signature = str(stage4["final_energy_method_signature"])
        if settings_signature(settings) != stored_signature:
            raise RuntimeError("Stored stage-4 final method/signature is inconsistent.")

        frontier_path = Path(str(stage4["input_frontier_json"])).expanduser().resolve()
        if file_sha256(frontier_path) != stage4.get("input_frontier_json_sha256"):
            raise RuntimeError("Stage-2 frontier JSON changed after stage 4.")
        frontier = load_json(frontier_path)
        if frontier.get("status") != "success":
            raise RuntimeError("Stage-4 input frontier result is no longer successful.")
        fragments = frontier.get("fragments")
        if not isinstance(fragments, list):
            fragments = []

        xyz_path = Path(str(stage4["relaxed_xyz_path"])).expanduser().resolve()
        elements, coordinates = read_xyz(xyz_path)
        actual_hash = geometry_sha256(elements, coordinates)
        if actual_hash != stage4.get("relaxed_geometry_sha256"):
            raise RuntimeError("Relaxed XYZ geometry hash does not match stage 4.")

        target_state = dict(stage4["target_state"])
        log_path = root / "logs" / f"{tag}.radical_analysis_sp.log"
        mol = build_mol(
            elements,
            coordinates,
            charge=int(target_state["charge"]),
            spin=int(target_state["spin"]),
            basis=str(settings["basis"]),
            log_path=log_path,
        )
        solvent_eps = settings.get("solvent_eps")
        mf = make_mf(
            mol,
            settings=settings,
            device=device,
            solvent_eps=float(solvent_eps) if solvent_eps is not None else None,
            solvent_model=str(settings.get("solvent_model", "gas")),
            pcm_method=settings.get("pcm_method"),
            pcm_eps=settings.get("pcm_eps"),
            pcm_lebedev_order=settings.get("pcm_lebedev_order"),
        )
        energy, scf_summary = run_scf_with_retry(mf)
        if not bool(getattr(mf, "converged", False)):
            # Defensive check: run_scf_with_retry already raises, but this keeps
            # the no-unconverged-artifact contract local and explicit.
            raise RuntimeError("Final post-processing SCF is unconverged.")
        stored_energy = float(stage4["target_relaxed_energy_hartree"])
        delta_energy = float(energy - stored_energy)
        if not math.isfinite(delta_energy) or abs(delta_energy) > float(
            energy_tolerance_hartree
        ):
            raise RuntimeError(
                "Post-processing SCF did not reproduce the stored electronic state: "
                f"delta={delta_energy:.3e} Ha; tolerance={energy_tolerance_hartree:.3e} Ha. "
                "Run analysis in-process from stage 4 to preserve the exact root."
            )

        result = analyze_converged_radical(
            mf,
            fragments,
            root,
            tag,
            xyz_path=xyz_path,
            direction=direction,
            cube_resolution_bohr=cube_resolution_bohr,
            cube_margin_bohr=cube_margin_bohr,
            localization_threshold=localization_threshold,
            localization_margin=localization_margin,
            write_cubes=write_cubes,
            provenance={
                "execution_mode": "standalone_stage4_final_scf_replay",
                "input_stage4_json": str(stage4_path),
                "input_stage4_json_sha256": file_sha256(stage4_path),
                "input_frontier_json": str(frontier_path),
                "input_frontier_json_sha256": file_sha256(frontier_path),
                "relaxed_geometry_sha256": actual_hash,
                "target_state": target_state,
                "method": settings,
                "method_signature": stored_signature,
                "stored_energy_hartree": stored_energy,
                "recomputed_energy_hartree": float(energy),
                "energy_difference_hartree": delta_energy,
                "energy_tolerance_hartree": float(energy_tolerance_hartree),
                "scf": scf_summary,
                "spin_square": spin_square_summary(mf),
                "device": device,
                "log_path": str(log_path.resolve()),
                "wall_time_sec_before_cube_export": time.time() - started_at,
            },
        )
        return result
    except Exception as exc:
        failure = {
            "schema_version": SCHEMA_VERSION_V2,
            "stage": "radical_fragment_analysis",
            "tag": str(tag),
            "status": "failed",
            "direction": direction,
            "input_stage4_json": str(stage4_path),
            "no_cubes_written_from_unconverged_scf": True,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
            "wall_time_sec": time.time() - started_at,
        }
        atomic_write_json(_failure_path(root, str(tag)), failure)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage4_json", help="Successful schema-v2 stage-4 JSON")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--cube-resolution-bohr", type=float, default=0.25)
    parser.add_argument("--cube-margin-bohr", type=float, default=5.0)
    parser.add_argument("--localization-threshold", type=float, default=0.55)
    parser.add_argument("--localization-margin", type=float, default=0.15)
    parser.add_argument("--energy-tolerance-hartree", type=float, default=1.0e-6)
    parser.add_argument("--no-cubes", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = analyze_stage4_artifact(
        args.stage4_json,
        output_dir=args.output_dir,
        device=args.device,
        cube_resolution_bohr=args.cube_resolution_bohr,
        cube_margin_bohr=args.cube_margin_bohr,
        localization_threshold=args.localization_threshold,
        localization_margin=args.localization_margin,
        energy_tolerance_hartree=args.energy_tolerance_hartree,
        write_cubes=not args.no_cubes,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

