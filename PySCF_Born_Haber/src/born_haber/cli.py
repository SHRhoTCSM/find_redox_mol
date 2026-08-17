"""Inspection-only CLI for the scaffold.

Scientific execution subcommands are intentionally not exposed until their
backend and validation contracts are implemented.
"""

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
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
