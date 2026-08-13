#!/usr/bin/env python3
"""SevenNet-Omni/ASE electrolyte equilibration and production workflow.

Pipeline
--------
periodic extxyz -> fixed-cell FIRE minimization -> Langevin NVT temperature
ramp -> selectable isotropic NPT.

Use ``--npt-integrator berendsen`` for robust initial density equilibration.
Use ``--npt-integrator nose-hoover`` for production sampling with ASE's
isotropic Martyna-Tobias-Klein (MTK) Nosé-Hoover-chain NPT integrator.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

try:
    import torch
    from ase import units
    from ase.constraints import FixCom
    from ase.io import read, write
    from ase.md.langevin import Langevin
    from ase.md.nptberendsen import NPTBerendsen
    from ase.md.velocitydistribution import (
        MaxwellBoltzmannDistribution,
        Stationary,
    )
    from ase.optimize import FIRE
    from ase.io.trajectory import Trajectory
    from sevenn.calculator import SevenNetCalculator
except ImportError as exc:
    raise SystemExit(
        "Missing runtime dependency. Activate the SevenNet environment and "
        "install ase, sevenn, torch, and numpy. Original error: " + str(exc)
    ) from exc

try:
    from ase.md.nose_hoover_chain import IsotropicMTKNPT
except ImportError:
    # Keep the Berendsen path usable with older ASE releases.  The
    # nose-hoover branch below raises a targeted compatibility error.
    IsotropicMTKNPT = None


STAGES = ("minimize", "nvt", "npt")
NPT_INTEGRATORS = ("berendsen", "nose-hoover")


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


def duration_to_steps(duration_ps: float, timestep_fs: float) -> int:
    """Convert duration to an integer step count without silently returning 0."""
    steps = int(round(1000.0 * duration_ps / timestep_fs))
    if steps < 1:
        raise ValueError(
            f"duration {duration_ps} ps is shorter than one {timestep_fs} fs step"
        )
    return steps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Minimize, NVT-ramp, and run selectable Berendsen or "
        "MTK Nosé-Hoover-chain NPT for a periodic extxyz with SevenNet-Omni "
        "through ASE."
    )
    parser.add_argument("input", type=Path, help="Periodic input .extxyz")
    parser.add_argument("--output-dir", type=Path, default=Path("sevennet_md"))
    parser.add_argument(
        "--start-stage",
        choices=STAGES,
        default="minimize",
        help="Start the workflow at this stage, using positional input directly",
    )

    # Calculator
    parser.add_argument("--model", default="7net-omni")
    parser.add_argument("--modal", default="omol25_low")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--disable-cueq", action="store_true")
    parser.add_argument("--enable-oeq", action="store_true",
                        help="Use OpenEquivariance TP accelerator instead of cuEquivariance "
                        "(works under MIG, where cuEquivariance's cudaMallocAsync is unsupported)")
    parser.add_argument(
        "--gpu-memory-fraction", type=fraction_0_1, default=None,
        help="Cap this process's CUDA caching allocator to this fraction (0-1] "
        "of total device memory via torch.cuda.set_per_process_memory_fraction. "
        "Once the cap is hit, PyTorch raises CUDA OOM instead of letting "
        "gpu_reserved_MiB grow further; sized this way to bound multiple "
        "concurrent jobs sharing one GPU/MIG slice.",
    )
    parser.add_argument(
        "--gpu-reserved-flush-mib", type=positive_float, default=None,
        help="Call torch.cuda.empty_cache() whenever gpu_reserved_MiB exceeds "
        "this threshold (checked every --log-interval steps). The caching "
        "allocator's reserved high-water mark otherwise only grows as neighbor-"
        "list edge counts change (e.g. box shrinking under NPT), since it never "
        "returns freed blocks to the driver on its own. This does not raise an "
        "error; combine with --gpu-memory-fraction for a hard cap.",
    )

    # Minimization
    parser.add_argument("--fmax", type=positive_float, default=0.10,
                        help="FIRE force threshold in eV/Angstrom")
    parser.add_argument("--min-steps", type=positive_int, default=1000)
    parser.add_argument("--maxstep", type=positive_float, default=0.03,
                        help="Maximum FIRE displacement in Angstrom")
    parser.add_argument("--allow-unconverged", action="store_true",
                        help="Proceed to the next stage even if FIRE does not "
                        "reach --fmax within --min-steps, instead of raising")

    # MD
    parser.add_argument("--temperature-k", type=positive_float, default=298.15)
    parser.add_argument("--nvt-start-temperature-k", type=positive_float,
                        default=200.0)
    parser.add_argument("--nvt-ps", type=positive_float, default=5.0)
    parser.add_argument("--npt-ps", type=positive_float, default=100.0)
    parser.add_argument("--timestep-fs", type=positive_float, default=0.5)
    parser.add_argument(
        "--npt-integrator", choices=NPT_INTEGRATORS, default="berendsen",
        help="berendsen for density equilibration; nose-hoover for production "
        "using isotropic MTK Nosé-Hoover-chain NPT",
    )
    parser.add_argument("--langevin-friction-fs-inv", type=positive_float,
                        default=0.01)
    parser.add_argument("--thermostat-time-fs", type=positive_float, default=100.0)
    parser.add_argument("--pressure-bar", type=positive_float, default=1.0)
    parser.add_argument("--barostat-time-fs", type=positive_float, default=1000.0)
    parser.add_argument(
        "--compressibility-bar-inv", type=positive_float, default=1.0e-4,
        help="Berendsen only; ignored by the nose-hoover MTK integrator",
    )
    parser.add_argument("--nhc-tchain", type=positive_int, default=3,
                        help="Nosé-Hoover thermostat chain length")
    parser.add_argument("--nhc-pchain", type=positive_int, default=3,
                        help="MTK barostat chain length")
    parser.add_argument("--nhc-tloop", type=positive_int, default=1,
                        help="Thermostat-chain substeps per integration call")
    parser.add_argument("--nhc-ploop", type=positive_int, default=1,
                        help="Barostat-chain substeps per integration call")

    # Output and safety
    parser.add_argument("--log-interval", type=positive_int, default=100)
    parser.add_argument("--checkpoint-interval", type=positive_int, default=5000)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--max-initial-force", type=positive_float, default=1.0e4,
                        help="Abort if initial max |F| exceeds this eV/Angstrom")
    parser.add_argument("--min-cell-length", type=positive_float, default=5.0,
                        help="Reject suspicious periodic cells shorter than this Angstrom")
    return parser


def check_periodic_input(atoms, min_cell_length: float) -> None:
    if len(atoms) == 0:
        raise ValueError("input contains no atoms")
    if not bool(np.all(atoms.pbc)):
        raise ValueError("input must have pbc=\"T T T\"")
    volume = float(atoms.get_volume())
    lengths = np.asarray(atoms.cell.lengths(), dtype=float)
    if not math.isfinite(volume) or volume <= 0.0:
        raise ValueError("input cell volume must be finite and positive")
    if np.any(~np.isfinite(lengths)) or float(lengths.min()) < min_cell_length:
        raise ValueError(
            f"cell lengths {lengths.tolist()} are invalid or below "
            f"--min-cell-length={min_cell_length} Angstrom"
        )
    positions = np.asarray(atoms.positions)
    if not np.all(np.isfinite(positions)):
        raise ValueError("input positions contain NaN/Inf")


def make_calculator(args: argparse.Namespace):
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device requests CUDA, but torch.cuda.is_available() is False")
    if args.gpu_memory_fraction is not None and torch.cuda.is_available():
        device_index = (
            int(args.device.split(":", 1)[1])
            if ":" in args.device
            else torch.cuda.current_device()
        )
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device_index)
        print(
            f"GPU memory cap: {args.gpu_memory_fraction:.4f} fraction of total "
            f"device {device_index} memory (torch.cuda.set_per_process_memory_fraction)"
        )
    return SevenNetCalculator(
        model=args.model,
        modal=args.modal,
        device=args.device,
        enable_cueq=not args.disable_cueq and not args.enable_oeq,
        enable_oeq=args.enable_oeq,
    )


def check_tp_accelerator(calc, args: argparse.Namespace) -> None:
    """Report which tensor-product accelerator (if any) is actually wired into
    the loaded model, since sevenn silently falls back to e3nn (with only a
    ``warnings.warn``, easy to miss) when the requested backend is unavailable.
    """
    backend_classes = sorted({
        type(module).__name__
        for module in calc.model.modules()
        if type(module).__name__.endswith("Convolution")
    })
    active_oeq = any("OEQ" in name for name in backend_classes)
    active_cueq = any("Cue" in name or "CUE" in name for name in backend_classes)
    print(f"TP accelerator convolution classes: {backend_classes}")
    if args.enable_oeq and not active_oeq:
        print(
            "WARNING: --enable-oeq was requested but no OEQ convolution layer "
            "is present in the model; sevenn fell back to e3nn (check for a "
            "'OpenEquivariance (oeq) is requested...' UserWarning above). "
            "GPU acceleration is NOT using OpenEquivariance.",
            file=sys.stderr,
        )
    elif args.enable_oeq and active_oeq:
        print("OpenEquivariance backend confirmed active.")
    elif not args.disable_cueq and not args.enable_oeq and not active_cueq:
        print(
            "WARNING: cuEquivariance was requested (default) but no cuEquivariance "
            "convolution layer is present in the model; sevenn fell back to e3nn.",
            file=sys.stderr,
        )


def gpu_mem_mb() -> tuple[float, float, float]:
    """Return (allocated, reserved, max_allocated) GPU memory in MiB.

    ``allocated`` tracks live tensors (a genuine leak grows this without bound).
    ``reserved`` tracks memory the caching allocator holds for reuse; it
    commonly grows and plateaus when tensor shapes vary step to step (e.g. a
    changing neighbor-list edge count) and is not itself a leak.
    """
    if not torch.cuda.is_available():
        return (0.0, 0.0, 0.0)
    mib = 1024.0 * 1024.0
    return (
        torch.cuda.memory_allocated() / mib,
        torch.cuda.memory_reserved() / mib,
        torch.cuda.max_memory_allocated() / mib,
    )


def evaluate_sanity(atoms, max_initial_force: float) -> tuple[float, float]:
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    max_force = float(np.linalg.norm(forces, axis=1).max())
    if not math.isfinite(energy) or not np.all(np.isfinite(forces)):
        raise RuntimeError("calculator returned NaN/Inf energy or forces")
    if max_force > max_initial_force:
        raise RuntimeError(
            f"initial max force {max_force:.6g} eV/Angstrom exceeds "
            f"--max-initial-force={max_initial_force:.6g}; rebuild a looser "
            "PACKMOL box or increase tolerance"
        )
    return energy, max_force


def density_g_cm3(atoms) -> float:
    # ASE mass is in atomic mass units. Numerically, 1 amu/Angstrom^3 =
    # 1.66053906660 g/cm^3.
    return float(atoms.get_masses().sum() / atoms.get_volume() * 1.66053906660)


class MDCSVLogger:
    def __init__(
        self, atoms, path: Path, timestep_fs: float, append: bool = False,
        gpu_reserved_flush_mib: float | None = None,
    ):
        self.atoms = atoms
        self.path = path
        self.timestep_fs = timestep_fs
        self.gpu_reserved_flush_mib = gpu_reserved_flush_mib
        self.step = 0
        self.start = time.monotonic()
        mode = "a" if append and path.exists() else "w"
        self.handle = path.open(mode, newline="", encoding="utf-8")
        self.writer = csv.writer(self.handle)
        if mode == "w":
            self.writer.writerow([
                "step", "time_ps", "temperature_K", "epot_eV",
                "ekin_eV", "etot_eV", "volume_A3", "density_g_cm3",
                "max_force_eV_A", "wall_s",
                "gpu_alloc_MiB", "gpu_reserved_MiB", "gpu_max_alloc_MiB",
            ])

    def __call__(self) -> None:
        epot = float(self.atoms.get_potential_energy())
        ekin = float(self.atoms.get_kinetic_energy())
        temperature = float(self.atoms.get_temperature())
        forces = np.asarray(self.atoms.get_forces(), dtype=float)
        max_force = float(np.linalg.norm(forces, axis=1).max())
        values = (epot, ekin, temperature, max_force)
        if not all(math.isfinite(x) for x in values):
            raise RuntimeError("MD produced NaN/Inf; latest state is not valid")
        gpu_alloc, gpu_reserved, gpu_max_alloc = gpu_mem_mb()
        self.writer.writerow([
            self.step,
            f"{self.step * self.timestep_fs / 1000.0:.8f}",
            f"{temperature:.6f}", f"{epot:.12f}", f"{ekin:.12f}",
            f"{epot + ekin:.12f}", f"{self.atoms.get_volume():.8f}",
            f"{density_g_cm3(self.atoms):.8f}", f"{max_force:.8f}",
            f"{time.monotonic() - self.start:.3f}",
            f"{gpu_alloc:.3f}", f"{gpu_reserved:.3f}", f"{gpu_max_alloc:.3f}",
        ])
        self.handle.flush()
        if (
            self.gpu_reserved_flush_mib is not None
            and gpu_reserved > self.gpu_reserved_flush_mib
            and torch.cuda.is_available()
        ):
            torch.cuda.empty_cache()
            _, gpu_reserved_after, _ = gpu_mem_mb()
            print(
                f"[step {self.step}] gpu_reserved_MiB {gpu_reserved:.1f} exceeded "
                f"--gpu-reserved-flush-mib={self.gpu_reserved_flush_mib:.1f}; "
                f"called torch.cuda.empty_cache() -> {gpu_reserved_after:.1f} MiB",
                file=sys.stderr,
            )

    def advance(self, interval: int) -> None:
        self.step += interval

    def close(self) -> None:
        self.handle.close()


def write_checkpoint(atoms, path: Path) -> None:
    write(path, atoms, format="extxyz", write_results=True)


def run_minimization(atoms, args: argparse.Namespace) -> Path:
    out = args.output_dir
    trajectory_path = out / "minimize.traj"
    log_path = out / "minimize.log"
    checkpoint_path = out / "minimize_checkpoint.extxyz"
    optimizer = FIRE(
        atoms,
        trajectory=str(trajectory_path),
        logfile=str(log_path),
        maxstep=args.maxstep,
    )
    optimizer.attach(
        lambda: write_checkpoint(atoms, checkpoint_path),
        interval=args.checkpoint_interval,
    )
    converged = bool(optimizer.run(fmax=args.fmax, steps=args.min_steps))
    final_path = out / "minimize_final.extxyz"
    write_checkpoint(atoms, final_path)
    summary = {
        "converged": converged,
        "optimizer_steps": int(optimizer.get_number_of_steps()),
        "potential_energy_eV": float(atoms.get_potential_energy()),
        "max_force_eV_A": float(np.linalg.norm(atoms.get_forces(), axis=1).max()),
    }
    (out / "minimize_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if not converged:
        message = (
            f"FIRE did not reach fmax={args.fmax} eV/Angstrom in "
            f"{args.min_steps} steps; inspect {log_path} and resume minimization"
        )
        if args.allow_unconverged:
            print(f"WARNING: {message}; continuing because --allow-unconverged is set",
                  file=sys.stderr)
        else:
            raise RuntimeError(message)
    return final_path


def attach_md_outputs(dyn, atoms, stage: str, args: argparse.Namespace):
    out = args.output_dir
    traj = Trajectory(str(out / f"{stage}.traj"), mode="w", atoms=atoms)
    logger = MDCSVLogger(
        atoms, out / f"{stage}.csv", args.timestep_fs,
        gpu_reserved_flush_mib=args.gpu_reserved_flush_mib,
    )

    def log_callback() -> None:
        logger.advance(args.log_interval)
        logger()

    dyn.attach(traj.write, interval=args.log_interval)
    dyn.attach(log_callback, interval=args.log_interval)
    dyn.attach(
        lambda: write_checkpoint(atoms, out / f"{stage}_checkpoint.extxyz"),
        interval=args.checkpoint_interval,
    )
    logger()  # step zero
    return traj, logger


def run_nvt(atoms, args: argparse.Namespace) -> Path:
    steps = duration_to_steps(args.nvt_ps, args.timestep_fs)
    rng = np.random.default_rng(args.seed)
    # Recent ASE versions recommend an explicit FixCom constraint instead of
    # Langevin(fixcm=True), whose stochastic correction is deprecated.
    if not any(isinstance(constraint, FixCom) for constraint in atoms.constraints):
        atoms.set_constraint([*atoms.constraints, FixCom()])
    MaxwellBoltzmannDistribution(
        atoms,
        temperature_K=args.nvt_start_temperature_k,
        force_temp=True,
        rng=rng,
    )
    Stationary(atoms, preserve_temperature=True)
    dyn = Langevin(
        atoms,
        timestep=args.timestep_fs * units.fs,
        temperature_K=args.nvt_start_temperature_k,
        friction=args.langevin_friction_fs_inv / units.fs,
        fixcm=False,
        rng=rng,
    )
    traj, logger = attach_md_outputs(dyn, atoms, "nvt", args)
    completed = 0
    block = args.log_interval
    try:
        while completed < steps:
            take = min(block, steps - completed)
            # Linear thermostat ramp; final block reaches target temperature.
            fraction = (completed + take) / steps
            target = (
                args.nvt_start_temperature_k
                + fraction * (args.temperature_k - args.nvt_start_temperature_k)
            )
            dyn.set_temperature(temperature_K=target)
            dyn.run(take)
            completed += take
    finally:
        logger.close()
        traj.close()
    final_path = args.output_dir / "nvt_final.extxyz"
    write_checkpoint(atoms, final_path)
    return final_path


def npt_stage_name(args: argparse.Namespace) -> str:
    return "npt_berendsen" if args.npt_integrator == "berendsen" else "npt_nose_hoover"


def prepare_nose_hoover_constraints(atoms) -> None:
    """Remove only FixCom, which IsotropicMTKNPT does not support.

    Langevin NVT in this workflow installs FixCom.  Deterministic MTK dynamics
    does not need that stochastic center-of-mass correction.  Any other
    constraint is retained as a hard error rather than being silently dropped.
    """
    constraints = list(atoms.constraints)
    unsupported = [item for item in constraints if not isinstance(item, FixCom)]
    if unsupported:
        names = ", ".join(type(item).__name__ for item in unsupported)
        raise ValueError(
            "ASE IsotropicMTKNPT does not support constraints; input contains: "
            + names
        )
    if constraints:
        atoms.set_constraint()
        print("Removed FixCom before deterministic MTK Nosé-Hoover NPT.")


def validate_npt_restart_state(atoms, args: argparse.Namespace) -> None:
    if args.start_stage == "npt" and not atoms.has("momenta"):
        raise ValueError(
            "--start-stage npt requires momenta in the input extxyz so the "
            "Berendsen trajectory continues without reinitializing velocities. "
            "Use the *_final.extxyz written by this workflow."
        )


def run_npt(atoms, args: argparse.Namespace) -> Path:
    steps = duration_to_steps(args.npt_ps, args.timestep_fs)
    # units.bar is pressure in ASE internal units (eV/Angstrom^3).
    pressure_au = args.pressure_bar * units.bar
    stage = npt_stage_name(args)

    # Both NPT implementations require calculator stress.  Evaluate once here
    # to fail before writing an apparently valid production trajectory.
    stress = np.asarray(atoms.get_stress(voigt=False), dtype=float)
    if stress.shape != (3, 3) or not np.all(np.isfinite(stress)):
        raise RuntimeError("calculator returned invalid 3x3 stress for NPT")

    if args.npt_integrator == "berendsen":
        compressibility_au = args.compressibility_bar_inv / units.bar
        dyn = NPTBerendsen(
            atoms,
            timestep=args.timestep_fs * units.fs,
            temperature_K=args.temperature_k,
            taut=args.thermostat_time_fs * units.fs,
            pressure_au=pressure_au,
            taup=args.barostat_time_fs * units.fs,
            compressibility_au=compressibility_au,
        )
    else:
        if IsotropicMTKNPT is None:
            ase_version = getattr(__import__("ase"), "__version__", "unknown")
            raise RuntimeError(
                "--npt-integrator nose-hoover requires an ASE release that "
                "provides ase.md.nose_hoover_chain.IsotropicMTKNPT; installed "
                f"ASE version is {ase_version}. Update ASE in the SevenNet "
                "environment and retest calculator compatibility."
            )
        prepare_nose_hoover_constraints(atoms)
        dyn = IsotropicMTKNPT(
            atoms,
            timestep=args.timestep_fs * units.fs,
            temperature_K=args.temperature_k,
            pressure_au=pressure_au,
            tdamp=args.thermostat_time_fs * units.fs,
            pdamp=args.barostat_time_fs * units.fs,
            tchain=args.nhc_tchain,
            pchain=args.nhc_pchain,
            tloop=args.nhc_tloop,
            ploop=args.nhc_ploop,
        )
    traj, logger = attach_md_outputs(dyn, atoms, stage, args)
    try:
        dyn.run(steps)
    finally:
        logger.close()
        traj.close()
    final_path = args.output_dir / f"{stage}_final.extxyz"
    write_checkpoint(atoms, final_path)
    return final_path


def stage_input(args: argparse.Namespace) -> Path:
    """The positional file is always the state used by the selected stage."""
    if not args.input.exists():
        raise FileNotFoundError(f"input file does not exist: {args.input}")
    return args.input


def save_run_config(args: argparse.Namespace, actual_input: Path) -> None:
    data = vars(args).copy()
    data["input"] = str(args.input.resolve())
    data["actual_stage_input"] = str(actual_input.resolve())
    data["output_dir"] = str(args.output_dir.resolve())
    data["nvt_steps"] = duration_to_steps(args.nvt_ps, args.timestep_fs)
    data["npt_steps"] = duration_to_steps(args.npt_ps, args.timestep_fs)
    data["versions"] = {
        "ase": __import__("ase").__version__,
        "torch": torch.__version__,
        "sevenn": getattr(__import__("sevenn"), "__version__", "unknown"),
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8"
    )


def main() -> int:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    actual_input = stage_input(args)
    atoms = read(actual_input, index=-1)
    check_periodic_input(atoms, args.min_cell_length)
    validate_npt_restart_state(atoms, args)
    atoms.calc = make_calculator(args)
    check_tp_accelerator(atoms.calc, args)
    save_run_config(args, actual_input)

    energy, max_force = evaluate_sanity(atoms, args.max_initial_force)
    print(f"Input: {actual_input}")
    print(f"Atoms: {len(atoms)}")
    print(f"Cell lengths [A]: {atoms.cell.lengths()}")
    print(f"Initial density [g/cm^3]: {density_g_cm3(atoms):.6f}")
    print(f"Initial energy [eV]: {energy:.12f}")
    print(f"Initial max force [eV/A]: {max_force:.6f}")

    stage_functions: dict[str, Callable] = {
        "minimize": run_minimization,
        "nvt": run_nvt,
        "npt": run_npt,
    }
    start_index = STAGES.index(args.start_stage)
    latest = actual_input
    for stage in STAGES[start_index:]:
        print(f"\n=== {stage.upper()} ===", flush=True)
        latest = stage_functions[stage](atoms, args)
        print(
            f"Finished {stage}: {latest} | T={atoms.get_temperature():.3f} K | "
            f"rho={density_g_cm3(atoms):.6f} g/cm^3",
            flush=True,
        )
    print(f"\nWorkflow completed: {latest}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted; use the latest *_checkpoint.extxyz to recover manually.",
              file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
