#!/usr/bin/env python3
"""Generate a reduced/oxidized-state spin-density cube from an existing stage-5 JSON.

This utility is intended for calculations that finished before cube export was
added to stage 5.  It does not repeat geometry optimization.  It reruns only
the final single-point calculation using the exact method saved in the stage-5
JSON, checks the recomputed energy against the stored value, and writes
rho_alpha-rho_beta.
"""

from __future__ import annotations
import os

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict

from redox_common import (
    SCHEMA_VERSION,
    atomic_write_json,
    build_mol,
    geometry_sha256,
    load_json,
    make_mf,
    read_xyz,
    require_execution_backend_match,
    require_software_versions_match,
    resolved_method_settings,
    run_scf_with_retry,
    settings_signature,
    spin_square_summary,
    write_spin_density_cube,
)
CUDA_COMPAT_DEFAULT = "/usr/local/cuda-12.8/compat"


def build_subprocess_env(
    cuda_compat: str | None = CUDA_COMPAT_DEFAULT,
) -> dict[str, str]:

    env = os.environ.copy()

    if cuda_compat:
        compat_path = Path(cuda_compat).expanduser().resolve()

        if compat_path.is_dir():
            current = env.get("LD_LIBRARY_PATH", "")

            entries = [str(compat_path)]
            if current:
                entries.append(current)

            env["LD_LIBRARY_PATH"] = os.pathsep.join(entries)

    env["PYTHONUTF8"] = "1"
    env["OMP_NUM_THREADS"] = "6"
    env["MKL_NUM_THREADS"] = "6"
    env["NUMEXPR_NUM_THREADS"] = "6"
    env["OPENBLAS_NUM_THREADS"] = "6"

    return env

def generate_from_stage5(
    stage5_json: str,
    *,
    device: str = "gpu",
    output_cube: str | None = None,
    resolution_bohr: float = 0.25,
    margin_bohr: float = 5.0,
    energy_tolerance_hartree: float = 1e-6,
) -> Dict[str, Any]:
    started = time.time()
    result = load_json(stage5_json)
    if result.get("status") != "success":
        raise RuntimeError(f"Stage-5 result is not successful: {stage5_json}")
    if result.get("stage") != "stage5_adiabatic_relaxation":
        raise ValueError(f"Not a stage-5 adiabatic result: {stage5_json}")
    runtime_versions = require_software_versions_match(
        result.get("software_versions"), source="stage 5 result"
    )
    require_execution_backend_match(result.get("device"), device, source="stage 5 result")

    tag = str(result["tag"])
    mode = str(result["mode"])
    target_state = dict(result["target_state"])
    if int(target_state["spin"]) == 0:
        raise ValueError(
            "The target state has spin=0. A spin-density cube would be identically zero."
        )

    settings = dict(result["final_energy_method"])
    stored_signature = str(result["final_energy_method_signature"])
    solvent_model = str(settings.get("solvent_model", "smd"))
    settings = resolved_method_settings(
        settings,
        solvent_model=solvent_model,
        solvent_eps=float(settings.get("solvent_eps", 18.5)),
        pcm_method=settings.get("pcm_method"),
        pcm_eps=settings.get("pcm_eps"),
        pcm_lebedev_order=settings.get("pcm_lebedev_order"),
    )
    actual_signature = settings_signature(settings)
    if actual_signature != stored_signature:
        raise RuntimeError("Stored final-energy method signature is internally inconsistent.")

    xyz_path = Path(str(result["relaxed_xyz_path"])).resolve()
    elements, coordinates = read_xyz(xyz_path)
    actual_geometry_hash = geometry_sha256(elements, coordinates)
    if actual_geometry_hash != result.get("relaxed_geometry_sha256"):
        raise RuntimeError("Relaxed XYZ geometry hash does not match the stage-5 JSON.")

    stage5_path = Path(stage5_json).resolve()
    mode_root = stage5_path.parent.parent
    if output_cube is None:
        cube_path = mode_root / "cube" / f"{tag}.adiabatic_{mode}_spin_density.cube"
    else:
        cube_path = Path(output_cube).expanduser().resolve()
    cube_path.parent.mkdir(parents=True, exist_ok=True)

    log_path = mode_root / "logs" / f"{tag}.spin_density_cube_sp.log"
    mol = build_mol(
        elements,
        coordinates,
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
        solvent_model=solvent_model,
        pcm_method=settings.get("pcm_method"),
        pcm_eps=settings.get("pcm_eps"),
        pcm_lebedev_order=settings.get("pcm_lebedev_order"),
    )
    energy, scf_summary = run_scf_with_retry(mf)
    stored_energy = float(result["target_relaxed_energy_hartree"])
    energy_difference = float(energy - stored_energy)
    energy_match = math.isfinite(energy_difference) and abs(energy_difference) <= float(
        energy_tolerance_hartree
    )
    if not energy_match:
        raise RuntimeError(
            "Recomputed final SPE energy does not match the stored stage-5 value: "
            f"delta={energy_difference:.3e} Ha, tolerance={energy_tolerance_hartree:.3e} Ha"
        )

    cube_summary = write_spin_density_cube(
        mf,
        cube_path,
        resolution_bohr=resolution_bohr,
        margin_bohr=margin_bohr,
    )
    summary: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage": "postprocess_spin_density_cube",
        "tag": tag,
        "status": "success",
        "mode": mode,
        "input_stage5_json": str(stage5_path),
        "relaxed_xyz_path": str(xyz_path),
        "relaxed_geometry_sha256": actual_geometry_hash,
        "target_state": target_state,
        "method": settings,
        "method_signature": stored_signature,
        "software_versions": runtime_versions,
        "stored_energy_hartree": stored_energy,
        "recomputed_energy_hartree": float(energy),
        "energy_difference_hartree": energy_difference,
        "energy_tolerance_hartree": float(energy_tolerance_hartree),
        "scf": scf_summary,
        "spin_square": spin_square_summary(mf),
        "spin_density_cube": cube_summary,
        "device": device,
        "log_path": str(log_path.resolve()),
        "wall_time_sec": time.time() - started,
    }
    sidecar = cube_path.with_suffix(cube_path.suffix + ".json")
    atomic_write_json(sidecar, summary)
    summary["sidecar_json_path"] = str(sidecar.resolve())
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage5_json", help="Existing *.adiabatic_reduction/oxidation.json")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--output-cube", default=None)
    parser.add_argument("--resolution-bohr", type=float, default=0.25)
    parser.add_argument("--margin-bohr", type=float, default=5.0)
    parser.add_argument("--energy-tolerance-hartree", type=float, default=1e-6)
    return parser


def main() -> None:
    os.environ.update(build_subprocess_env(CUDA_COMPAT_DEFAULT))
    args = build_parser().parse_args()
    summary = generate_from_stage5(
        args.stage5_json,
        device=args.device,
        output_cube=args.output_cube,
        resolution_bohr=args.resolution_bohr,
        margin_bohr=args.margin_bohr,
        energy_tolerance_hartree=args.energy_tolerance_hartree,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
