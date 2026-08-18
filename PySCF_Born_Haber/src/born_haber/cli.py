"""Born-Haber contract inspection and executable pure-EC workflow CLI."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from .config import load_config
from .dag import CALIBRATION_DEPENDENCIES_BY_MODE, TASK_DEPENDENCIES, topological_task_order


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate Born-Haber workflow contracts")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate-config", help="hard-fail incomplete scientific config")
    validate.add_argument("config", help="JSON configuration path")
    subparsers.add_parser("show-dag", help="print the static task-type DAG")
    profile = subparsers.add_parser("validate-liec-profile")
    profile.add_argument("profile")
    prepare = subparsers.add_parser("prepare-liec")
    prepare.add_argument("--source-stage1-json", action="append", required=True)
    prepare.add_argument("--output-root", required=True)
    prepare.add_argument("--expected-source-count", type=int, default=3)
    prepare.add_argument("--force", action="store_true")
    prepare.add_argument("--reuse-valid", action="store_true")
    run = subparsers.add_parser("run-conformer")
    run.add_argument("metadata_json"); run.add_argument("--profile", required=True); run.add_argument("--output-dir", required=True); run.add_argument("--device", choices=("cpu", "gpu"), default="gpu"); run.add_argument("--force", action="store_true")
    collect = subparsers.add_parser("collect-liec")
    collect.add_argument("--project-root", required=True); collect.add_argument("--profile", required=True); collect.add_argument("--reference-csv", required=True); collect.add_argument("--strict-reference-tolerance-v", type=float, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate-config":
        validated = load_config(args.config)
        print(json.dumps({"status": "valid", "run_id": validated["run_id"]}, sort_keys=True))
        return 0
    if args.command == "show-dag":
        print(
            json.dumps(
                {
                    "order": topological_task_order(),
                    "dependencies": TASK_DEPENDENCIES,
                    "calibration_input_roles_by_mode": CALIBRATION_DEPENDENCIES_BY_MODE,
                },
                indent=2,
            )
        )
        return 0
    if args.command == "validate-liec-profile":
        from .workflow import load_liec_profile
        profile = load_liec_profile(args.profile); print(json.dumps({"status": "valid", "schema_version": profile["schema_version"]}, sort_keys=True)); return 0
    if args.command == "prepare-liec":
        from .liec_inputs import prepare_liec_conformers
        print(prepare_liec_conformers(args.source_stage1_json, args.output_root, expected_source_count=args.expected_source_count, force=args.force, reuse_valid=args.reuse_valid)); return 0
    if args.command == "run-conformer":
        from .workflow import run_conformer
        result = run_conformer(args.metadata_json, args.profile, args.output_dir, device=args.device, force=args.force); print(json.dumps({"status": result["status"], "tag": result["tag"], "n": result["n"]}, sort_keys=True)); return 0
    if args.command == "collect-liec":
        from .collect import collect_liec_results
        result = collect_liec_results(args.project_root, args.profile, args.reference_csv, strict_reference_tolerance_V=args.strict_reference_tolerance_v); print(json.dumps({"status": result["status"], "files": result["files"]}, sort_keys=True)); return 0 if result["status"] == "success" else 1
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
