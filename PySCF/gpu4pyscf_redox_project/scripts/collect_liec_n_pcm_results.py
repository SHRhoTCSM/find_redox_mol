#!/usr/bin/env python3
"""Collect run_liec_n_pcm.sh stage-5 results and compare against benchmark_cases.csv.

See ../plan_Li_EC_n.md for the full background. Only the CPCM rows of the
MULTI_LI_EC_PCM_SMD_6 set (pcm_smd_liec1..4_cpcm) are single-Li Li+(EC)n cases
(n=1..4); Li2EC4/Li2EC5 are two-Li clusters and are out of scope here. n=5 is
out of scope for run_liec_n_pcm.sh (see plan_Li_EC_n.md section 11).

Usage:
    python collect_liec_n_pcm_results.py --project-root runs/liec_n_pcm \
        --benchmark-csv ../validation_data/benchmark_cases.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional


BENCHMARK_CASE_ID_BY_N = {
    1: "pcm_smd_liec1_cpcm",
    2: "pcm_smd_liec2_cpcm",
    3: "pcm_smd_liec3_cpcm",
    4: "pcm_smd_liec4_cpcm",
}


def _load_benchmark_rows(benchmark_csv: Path) -> Dict[str, Dict[str, str]]:
    rows: Dict[str, Dict[str, str]] = {}
    with benchmark_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[row["case_id"]] = row
    return rows


def _find_stage5_json(project_root: Path, n: int, direction: str) -> Optional[Path]:
    pattern = str(project_root / f"n{n}" / "results_stage5" / direction / "json" / "*.direct_solution_*.json")
    matches = sorted(glob.glob(pattern))
    return Path(matches[0]) if matches else None


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default="runs/liec_n_pcm")
    parser.add_argument(
        "--benchmark-csv",
        default=str(Path(__file__).resolve().parents[1] / "validation_data" / "benchmark_cases.csv"),
    )
    parser.add_argument("--direction", default="reduction")
    parser.add_argument("--n-values", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--output-json", default=None, help="Optional path to also dump the table as JSON")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    benchmark_csv = Path(args.benchmark_csv).resolve()
    benchmark_rows = _load_benchmark_rows(benchmark_csv)

    table = []
    for n in sorted(args.n_values):
        stage5_json = _find_stage5_json(project_root, n, args.direction)
        row: Dict[str, Any] = {"n": n, "case_id": BENCHMARK_CASE_ID_BY_N.get(n)}

        if stage5_json is None:
            row["status"] = "no_stage5_result"
        else:
            data = _load_json(stage5_json)
            row["status"] = data.get("status", "unknown")
            row["stage5_json"] = str(stage5_json)
            potentials = (
                data.get("reference_electrode_calibration", {}).get("electrode_potential_V_by_model")
                or data.get("electrode_potential_V_by_model")
                or {}
            )
            row["computed_V_vs_Li_rrho"] = potentials.get("rrho")
            row["computed_V_vs_Li_qrrho"] = potentials.get("qrrho")

        if row["case_id"] and row["case_id"] in benchmark_rows:
            bench = benchmark_rows[row["case_id"]]
            paper_v = float(bench["reference_value"])
            row["paper_V_vs_Li"] = paper_v
            row["source_doi"] = bench["source_doi"]
            row["audit_note"] = bench["audit_note"]
            for model_key in ("rrho", "qrrho"):
                computed = row.get(f"computed_V_vs_Li_{model_key}")
                row[f"delta_V_{model_key}"] = (
                    round(computed - paper_v, 4) if isinstance(computed, (int, float)) else None
                )
        else:
            row["paper_V_vs_Li"] = None
            row["note"] = "No CPCM benchmark row for this n (reference-only)"

        table.append(row)

    header = [
        "n", "case_id", "status",
        "computed_V_vs_Li_rrho", "computed_V_vs_Li_qrrho",
        "paper_V_vs_Li", "delta_V_rrho", "delta_V_qrrho",
    ]
    widths = {key: max(len(key), *(len(str(r.get(key, ""))) for r in table)) for key in header}
    print(" | ".join(key.ljust(widths[key]) for key in header))
    print("-+-".join("-" * widths[key] for key in header))
    for row in table:
        print(" | ".join(str(row.get(key, "")).ljust(widths[key]) for key in header))

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(table, indent=2), encoding="utf-8")
        print(f"\nWrote {args.output_json}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
