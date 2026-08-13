#!/usr/bin/env python3
"""SevenNet-Omni additional cluster relaxation vs. DFT-optimized reference.

Pipeline
--------
1. Read a raw (pre-DFT) cluster snapshot xyz (``mlip_cluster_snap_input_path/
   {base}.xyz``, the same file used as the DFT geometry-optimization input,
   e.g. produced by ``extract_clusters_radius.py``).
2. Relax it with SevenNet-Omni (default modal ``omol25_low``) using a
   two-stage FIRE -> LBFGS optimizer with a tight final ``fmax`` so the
   result is precise enough to compare against a DFT-optimized geometry.
3. Verify that the xyz atom ordering (element sequence) is identical across
   the raw snapshot, the SevenNet-relaxed output, and the DFT-side files
   (``*.q_opt.xyz`` final geometry and ``*.q_opt_trajectory.xyz`` first
   frame), since a silent atom reordering would make RMSD meaningless.
4. Compute the same-atom-order Kabsch RMSD (rotation/translation removed)
   of the DFT-optimized geometry against (a) the raw snapshot ("before") and
   (b) the SevenNet-relaxed structure ("after"), to quantify whether the
   additional MLIP relaxation moves the structure closer to the DFT result.
5. Time the SevenNet relaxation of each cluster (wall-clock seconds) so the
   cost of the extra relaxation can be weighed against the RMSD gain.

Only clusters that already have a DFT final geometry
(``--dft-calculated-input-path/*.q_opt.xyz``) are processed; clusters with a
trajectory but no converged final geometry are skipped.

Input files (read only, never modified)
----------------------------------------
- ``{mlip_cluster_snap_input_path}/{base}.xyz``
  raw (pre-DFT-optimization) cluster snapshot; the "before" geometry.
- ``{dft_calculated_input_path}/{base}.q_opt.xyz``
  DFT-optimized final geometry; the reference geometry RMSD is measured
  against.
- ``{dft_calculated_input_path}/{base}.q_opt_trajectory.xyz`` (optional)
  DFT optimization trajectory; only its first frame is used, to cross-check
  atom ordering against the raw snapshot.

Output files (written under --output-dir)
------------------------------------------
- ``xyz/{base}.mlip_opt.xyz``
  SevenNet-relaxed final geometry for each cluster.
- ``traj/{base}.stage1.traj``, ``traj/{base}.stage2.traj``
  ASE optimizer trajectories for the FIRE (stage 1) and LBFGS (stage 2)
  relaxation stages.
- ``logs/{base}.stage1.log``, ``logs/{base}.stage2.log``
  ASE optimizer step logs for each stage.
- ``rmsd_summary.csv``
  one row per cluster with ``rmsd_before_A`` (raw snapshot vs. DFT),
  ``rmsd_after_A`` (SevenNet-relaxed vs. DFT), ``rmsd_improvement_A``, and
  ``mlip_relax_elapsed_sec`` (SevenNet relaxation wall-clock time).
- ``rmsd_summary.json``
  aggregate stats over all clusters (mean/median RMSD before/after, mean/
  median/total relaxation elapsed time, total run elapsed time).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

try:
    from ase.io import read, write
    from ase.optimize import BFGS, FIRE, LBFGS
    from sevenn.calculator import SevenNetCalculator
except ImportError as exc:
    raise SystemExit(
        "Missing runtime dependency. Activate the SevenNet environment and "
        "install ase, sevenn, torch, and numpy. Original error: " + str(exc)
    ) from exc


OPTIMIZERS = {"fire": FIRE, "bfgs": BFGS, "lbfgs": LBFGS}
DFT_FINAL_SUFFIX = ".q_opt.xyz"
DFT_TRAJECTORY_SUFFIX = ".q_opt_trajectory.xyz"


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and > 0")
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return number


def fraction_0_1(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not (0.0 < number <= 1.0):
        raise argparse.ArgumentTypeError("value must be in (0, 1]")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Additionally relax raw MLIP cluster snapshots with "
        "SevenNet-Omni and compare the result against DFT-optimized "
        "geometries via same-atom-order Kabsch RMSD."
    )
    parser.add_argument(
        "mlip_cluster_snap_input_path", type=Path,
        help="Directory containing the raw (pre-optimization) cluster "
        "snapshot xyz files, e.g. results/run_{sys}/prod/cluster_radius/"
        "{radius}_{center}/ (the same files listed as 'cluster_file' in "
        "PySCF/results_cluster_fragments/.../over_threshold_*_representative_"
        "carbonyl_li_distance.csv, and used as the DFT input).",
    )
    parser.add_argument(
        "--dft-calculated-input-path", type=Path, required=True,
        help="Directory containing DFT results, e.g. PySCF/"
        "results_cluster_fragments/{sys}/{radius}_{center}/results_stage1/xyz "
        "(must contain '{base}.q_opt.xyz' final geometries and, optionally, "
        "'{base}.q_opt_trajectory.xyz' optimization trajectories).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("mlip_additional_rlx"),
        help="Directory to write SevenNet-relaxed xyz/trajectory files and "
        "the RMSD comparison summary (csv + json).",
    )
    parser.add_argument(
        "--pattern", default="*" + DFT_FINAL_SUFFIX,
        help="Glob pattern (relative to --dft-calculated-input-path) "
        "selecting which DFT final geometries to process.",
    )

    # Calculator
    parser.add_argument("--model", default="7net-omni")
    parser.add_argument("--modal", default="omol25_low")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--disable-cueq", action="store_true")
    parser.add_argument("--enable-oeq", action="store_true",
                        help="Use OpenEquivariance TP accelerator instead of "
                        "cuEquivariance (works under MIG, where "
                        "cuEquivariance's cudaMallocAsync is unsupported)")
    parser.add_argument(
        "--gpu-memory-fraction", type=fraction_0_1, default=None,
        help="Cap this process's CUDA caching allocator to this fraction "
        "(0-1] of total device memory via "
        "torch.cuda.set_per_process_memory_fraction.",
    )

    # Two-stage optimization: FIRE is robust far from the minimum, LBFGS
    # gives tighter quasi-Newton convergence near it -- combined this gets
    # close enough to a local minimum to be meaningfully compared to a
    # DFT-optimized geometry. Set --stage1-optimizer none to skip stage 1.
    parser.add_argument("--stage1-optimizer", choices=[*OPTIMIZERS, "none"],
                        default="fire")
    parser.add_argument("--stage1-fmax", type=positive_float, default=0.05,
                        help="Loose force threshold (eV/Angstrom) for the "
                        "robust first-stage optimizer")
    parser.add_argument("--stage1-max-steps", type=positive_int, default=300)
    parser.add_argument("--stage2-optimizer", choices=list(OPTIMIZERS),
                        default="lbfgs")
    parser.add_argument("--stage2-fmax", type=positive_float, default=0.01,
                        help="Tight force threshold (eV/Angstrom) for the "
                        "final-stage optimizer; small enough to be a fair "
                        "comparison against a DFT-optimized geometry")
    parser.add_argument("--stage2-max-steps", type=positive_int, default=1000)
    parser.add_argument("--maxstep", type=positive_float, default=0.02,
                        help="Maximum per-step displacement in Angstrom, "
                        "passed to both optimizer stages")
    parser.add_argument("--allow-unconverged", action="store_true",
                        help="Keep and report a cluster's result even if "
                        "neither stage reaches its --fmax within its "
                        "step budget, instead of raising")
    parser.add_argument("--skip-atom-order-mismatch", action="store_true",
                        help="Skip (instead of raising) a cluster whose "
                        "snapshot/DFT/trajectory xyz atom ordering disagrees")
    return parser


def make_calculator(args: argparse.Namespace):
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "--device requests CUDA, but torch.cuda.is_available() is False"
        )
    if args.gpu_memory_fraction is not None and torch.cuda.is_available():
        device_index = (
            int(args.device.split(":", 1)[1])
            if ":" in args.device
            else torch.cuda.current_device()
        )
        torch.cuda.set_per_process_memory_fraction(
            args.gpu_memory_fraction, device_index
        )
    return SevenNetCalculator(
        model=args.model,
        modal=args.modal,
        device=args.device,
        enable_cueq=not args.disable_cueq and not args.enable_oeq,
        enable_oeq=args.enable_oeq,
    )


def kabsch_rmsd(mobile: np.ndarray, reference: np.ndarray) -> float:
    """Same-atom-order RMSD after optimally superposing ``mobile`` onto
    ``reference`` (Kabsch algorithm: centroid removal + optimal rotation).
    Both arrays must have identical shape (N, 3) and matching atom order.
    """
    p = mobile - mobile.mean(axis=0)
    q = reference - reference.mean(axis=0)
    covariance = p.T @ q
    u, _, vt = np.linalg.svd(covariance)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, d])
    rotation = vt.T @ correction @ u.T
    p_rotated = p @ rotation.T
    diff = p_rotated - q
    return float(np.sqrt((diff ** 2).sum() / len(mobile)))


def run_optimizer_stage(name: str, atoms, trajectory: Path, logfile: Path,
                         fmax: float, max_steps: int, maxstep: float) -> tuple[bool, int]:
    optimizer = OPTIMIZERS[name](
        atoms, trajectory=str(trajectory), logfile=str(logfile), maxstep=maxstep,
    )
    converged = bool(optimizer.run(fmax=fmax, steps=max_steps))
    return converged, int(optimizer.get_number_of_steps())


def relax_cluster(atoms, calc, args: argparse.Namespace, base: str):
    atoms = atoms.copy()
    atoms.pbc = False
    atoms.calc = calc

    traj_dir = args.output_dir / "traj"
    log_dir = args.output_dir / "logs"
    traj_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    converged = True
    total_steps = 0
    if args.stage1_optimizer != "none":
        converged_1, steps_1 = run_optimizer_stage(
            args.stage1_optimizer, atoms,
            traj_dir / f"{base}.stage1.traj", log_dir / f"{base}.stage1.log",
            args.stage1_fmax, args.stage1_max_steps, args.maxstep,
        )
        converged = converged and converged_1
        total_steps += steps_1

    converged_2, steps_2 = run_optimizer_stage(
        args.stage2_optimizer, atoms,
        traj_dir / f"{base}.stage2.traj", log_dir / f"{base}.stage2.log",
        args.stage2_fmax, args.stage2_max_steps, args.maxstep,
    )
    converged = converged and converged_2
    total_steps += steps_2

    energy = float(atoms.get_potential_energy())
    return atoms, converged, total_steps, energy


def process_one(dft_final_path: Path, args: argparse.Namespace, calc) -> dict | None:
    base = dft_final_path.name[: -len(DFT_FINAL_SUFFIX)]
    snap_path = args.mlip_cluster_snap_input_path / f"{base}.xyz"
    if not snap_path.exists():
        print(f"[SKIP] {base}: no raw snapshot at {snap_path}", file=sys.stderr)
        return None

    snap_atoms = read(snap_path)
    dft_atoms = read(dft_final_path)
    symbols_snap = snap_atoms.get_chemical_symbols()
    symbols_dft = dft_atoms.get_chemical_symbols()

    atom_order_snap_vs_dft_ok = symbols_snap == symbols_dft
    traj_path = dft_final_path.with_name(base + DFT_TRAJECTORY_SUFFIX)
    atom_order_traj_vs_snap_ok: bool | None = None
    if traj_path.exists():
        traj_first = read(traj_path, index=0)
        atom_order_traj_vs_snap_ok = (
            traj_first.get_chemical_symbols() == symbols_snap
        )

    order_ok = atom_order_snap_vs_dft_ok and (
        atom_order_traj_vs_snap_ok is not False
    )
    if not order_ok:
        message = (
            f"{base}: xyz atom order mismatch "
            f"(snap_vs_dft_ok={atom_order_snap_vs_dft_ok}, "
            f"traj_vs_snap_ok={atom_order_traj_vs_snap_ok})"
        )
        if args.skip_atom_order_mismatch:
            print(f"[SKIP] {message}", file=sys.stderr)
            return None
        raise RuntimeError(
            message + "; pass --skip-atom-order-mismatch to skip such "
            "clusters instead of aborting"
        )

    relax_start = time.perf_counter()
    relaxed_atoms, converged, total_steps, energy = relax_cluster(
        snap_atoms, calc, args, base
    )
    relax_elapsed_sec = time.perf_counter() - relax_start

    atom_order_mlip_vs_snap_ok = (
        relaxed_atoms.get_chemical_symbols() == symbols_snap
    )
    if not atom_order_mlip_vs_snap_ok:
        raise RuntimeError(
            f"{base}: SevenNet relaxation changed xyz atom order "
            "unexpectedly; this indicates a bug, not a data issue"
        )

    if not converged and not args.allow_unconverged:
        raise RuntimeError(
            f"{base}: optimizer did not reach --stage2-fmax={args.stage2_fmax} "
            f"within the step budget; pass --allow-unconverged to keep the "
            "result anyway"
        )

    xyz_dir = args.output_dir / "xyz"
    xyz_dir.mkdir(parents=True, exist_ok=True)
    write(xyz_dir / f"{base}.mlip_opt.xyz", relaxed_atoms, format="xyz")

    rmsd_before = kabsch_rmsd(snap_atoms.get_positions(), dft_atoms.get_positions())
    rmsd_after = kabsch_rmsd(
        relaxed_atoms.get_positions(), dft_atoms.get_positions()
    )

    row = {
        "cluster_base": base,
        "n_atoms": len(symbols_snap),
        "rmsd_before_A": rmsd_before,
        "rmsd_after_A": rmsd_after,
        "rmsd_improvement_A": rmsd_before - rmsd_after,
        "mlip_converged": converged,
        "mlip_total_steps": total_steps,
        "mlip_final_energy_eV": energy,
        "mlip_relax_elapsed_sec": relax_elapsed_sec,
        "atom_order_snap_vs_dft_ok": atom_order_snap_vs_dft_ok,
        "atom_order_traj_vs_snap_ok": atom_order_traj_vs_snap_ok,
        "atom_order_mlip_vs_snap_ok": atom_order_mlip_vs_snap_ok,
    }
    print(
        f"[DONE] {base}: rmsd_before={rmsd_before:.4f} A, "
        f"rmsd_after={rmsd_after:.4f} A, "
        f"improvement={row['rmsd_improvement_A']:+.4f} A, "
        f"elapsed={relax_elapsed_sec:.1f} s"
    )
    return row


def write_summary(rows: list[dict], output_dir: Path, total_elapsed_sec: float) -> None:
    csv_path = output_dir / "rmsd_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    before = np.array([row["rmsd_before_A"] for row in rows])
    after = np.array([row["rmsd_after_A"] for row in rows])
    elapsed = np.array([row["mlip_relax_elapsed_sec"] for row in rows])
    summary = {
        "n_clusters": len(rows),
        "n_improved": int(np.sum(after < before)),
        "mean_rmsd_before_A": float(before.mean()),
        "mean_rmsd_after_A": float(after.mean()),
        "median_rmsd_before_A": float(np.median(before)),
        "median_rmsd_after_A": float(np.median(after)),
        "mean_cluster_relax_elapsed_sec": float(elapsed.mean()),
        "median_cluster_relax_elapsed_sec": float(np.median(elapsed)),
        "total_cluster_relax_elapsed_sec": float(elapsed.sum()),
        "total_run_elapsed_sec": total_elapsed_sec,
    }
    (output_dir / "rmsd_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def main() -> None:
    run_start = time.perf_counter()
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dft_final_paths = sorted(args.dft_calculated_input_path.glob(args.pattern))
    if not dft_final_paths:
        raise SystemExit(
            f"No files matching {args.pattern!r} under "
            f"{args.dft_calculated_input_path}"
        )

    calc = make_calculator(args)
    rows: list[dict] = []
    for dft_final_path in dft_final_paths:
        row = process_one(dft_final_path, args, calc)
        if row is not None:
            rows.append(row)

    if not rows:
        raise SystemExit("No clusters were successfully processed.")
    total_run_elapsed_sec = time.perf_counter() - run_start
    write_summary(rows, args.output_dir, total_run_elapsed_sec)


if __name__ == "__main__":
    main()
