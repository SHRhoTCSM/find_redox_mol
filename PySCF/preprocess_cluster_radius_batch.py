"""
preprocess_cluster_radius_batch.py

Runs preprocess_fragment_v3.py over every XYZ file in a directory,
saving the results as JSON files in an output directory.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path("/home/rhosh/find_redox_mol/PySCF")
DEFAULT_SOURCE_DIR = Path("/home/rhosh/find_redox_mol/cluster_classification/cluster_share/clusters_radius")
SCRIPT_PATH = BASE_DIR / "preprocess_fragment_v3.py"
DEFAULT_OUTPUT_DIR = BASE_DIR / "cluster_radius_preprocessed_results"


def iter_xyz_files(source_dir: Path):
    for path in sorted(source_dir.glob("*.xyz")):
        if path.is_file():
            yield path


def run_preprocess(script_path: Path, xyz_path: Path) -> dict:
    completed = subprocess.run(
        [sys.executable, str(script_path), str(xyz_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run preprocess_fragment_v3.py over every XYZ file in a directory."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Directory that contains the .xyz cluster files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the JSON outputs will be written.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N XYZ files for a quick test run.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source_dir = args.source_dir
    output_dir = args.output_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    batch_start = time.perf_counter()
    processed = []
    for index, xyz_path in enumerate(iter_xyz_files(source_dir), start=1):
        if args.limit is not None and index > args.limit:
            break

        file_start = time.perf_counter()
        result = run_preprocess(SCRIPT_PATH, xyz_path)
        walltime_seconds = time.perf_counter() - file_start
        output_path = output_dir / f"{xyz_path.stem}.json"
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        processed.append(
            {
                "input": str(xyz_path),
                "output": str(output_path),
                "walltime_seconds": walltime_seconds,
            }
        )
    batch_walltime_seconds = time.perf_counter() - batch_start

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "source_dir": str(source_dir),
                "script": str(SCRIPT_PATH),
                "output_dir": str(output_dir),
                "limit": args.limit,
                "file_count": len(processed),
                "walltime_seconds": batch_walltime_seconds,
                "files": processed,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )

    print(
        f"Processed {len(processed)} xyz files into {output_dir} "
        f"in {batch_walltime_seconds:.3f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
