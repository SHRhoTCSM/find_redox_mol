#!/usr/bin/env python
"""Convert an ASE .traj trajectory into a single .extxyz file, keeping every
`stride`-th frame.

Usage:
    python traj_to_extxyz.py results/run_mix_EC_DMC_1to1/nvt.traj --stride 10
    python traj_to_extxyz.py results/run_mix_EC_DMC_1to1/nvt.traj -o nvt_stride10.extxyz -s 10
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ase.io import write
from ase.io.trajectory import Trajectory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an ASE .traj file to .extxyz, keeping every Nth frame."
    )
    parser.add_argument("input", type=Path, help="Path to the input .traj file")
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output .extxyz path (default: <input_stem>_stride<stride>.extxyz next to input)",
    )
    parser.add_argument(
        "-s", "--stride", type=int, default=1,
        help="Keep every Nth frame (default: 1, i.e. keep all frames)",
    )
    parser.add_argument(
        "--start", type=int, default=0,
        help="Index of the first frame to include (default: 0)",
    )
    parser.add_argument(
        "--end", type=int, default=None,
        help="Index (exclusive) of the last frame to consider (default: end of trajectory)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Input trajectory not found: {args.input}")
    if args.stride < 1:
        raise ValueError("--stride must be a positive integer")

    output = args.output
    if output is None:
        output = args.input.with_name(f"{args.input.stem}_stride{args.stride}.extxyz")

    traj = Trajectory(str(args.input), mode="r")
    n_frames = len(traj)
    end = args.end if args.end is not None else n_frames

    indices = range(args.start, min(end, n_frames), args.stride)

    n_written = 0
    for i in indices:
        atoms = traj[i]
        write(output, atoms, format="extxyz", append=n_written > 0, write_results=True)
        n_written += 1

    traj.close()
    print(f"Read {n_frames} frames from {args.input}")
    print(f"Wrote {n_written} frames (stride={args.stride}) to {output}")


if __name__ == "__main__":
    main()
