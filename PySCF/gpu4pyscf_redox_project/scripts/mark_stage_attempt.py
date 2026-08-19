#!/usr/bin/env python3
"""Atomically mark a pipeline stage as running before launching it.

The stage scripts normally replace their canonical result JSON on success or a
caught failure.  A process killed by the OS/GPU driver cannot do that, so an old
success/failure JSON would otherwise remain and could be mistaken for the new
attempt.  This helper first archives any existing JSON and then replaces the
canonical path with a small ``status=running`` marker.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from redox_common import atomic_write_json, file_sha256


_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


def _validated_identifier(value: str, label: str) -> str:
    normalized = str(value)
    if _IDENTIFIER.fullmatch(normalized) is None:
        raise ValueError(
            f"{label} must match [A-Za-z0-9][A-Za-z0-9._:-]{{0,127}}"
        )
    return normalized


def mark_stage_attempt(
    *,
    result_json: Path,
    history_dir: Path,
    stage: str,
    tag: str,
    run_id: str,
    attempt_id: str,
    direction: Optional[str] = None,
) -> Dict[str, Any]:
    """Archive the previous canonical JSON and install a running marker."""
    if not stage.strip() or not tag.strip():
        raise ValueError("stage, tag, run_id, and attempt_id must be non-empty")
    run_id = _validated_identifier(run_id, "run_id")
    attempt_id = _validated_identifier(attempt_id, "attempt_id")

    result_path = result_json.expanduser().resolve()
    history_root = history_dir.expanduser().resolve()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    history_root.mkdir(parents=True, exist_ok=True)

    previous: Optional[Dict[str, Any]] = None
    if result_path.is_file():
        previous_sha = file_sha256(result_path)
        # IDs may contain ':' (safe in JSON and on Linux, but not in Windows
        # filenames), so keep them in the marker payload rather than the path.
        archive_name = f"{result_path.stem}.{uuid.uuid4().hex}.json"
        archived = history_root / archive_name
        # Copy before replacing the canonical result.  If the process stops
        # between these two operations, the prior result is still canonical;
        # no user data has been lost.
        shutil.copy2(result_path, archived)
        previous = {
            "path": str(result_path),
            "sha256": previous_sha,
            "archived_path": str(archived),
            "archived_sha256": file_sha256(archived),
        }

    marker: Dict[str, Any] = {
        "schema_version": 1,
        "stage": stage,
        "tag": tag,
        "status": "running",
        "run_id": run_id,
        "attempt_id": attempt_id,
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "result_json_path": str(result_path),
        "previous_result": previous,
        "purpose": (
            "fail_closed_marker_prevents_stale_result_reuse_after_abrupt_exit"
        ),
    }
    if direction:
        marker["direction"] = direction
    atomic_write_json(result_path, marker)
    return marker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--history-dir", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--direction", choices=["reduction", "oxidation"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--attempt-id", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    mark_stage_attempt(
        result_json=args.result_json,
        history_dir=args.history_dir,
        stage=args.stage,
        tag=args.tag,
        direction=args.direction,
        run_id=args.run_id,
        attempt_id=args.attempt_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
