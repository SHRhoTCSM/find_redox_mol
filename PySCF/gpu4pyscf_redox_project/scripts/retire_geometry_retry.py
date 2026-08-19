#!/usr/bin/env python3
"""Retire the mutable geometry-retry pointer after a successful stage.

The immutable attempt manifests remain in their generation/attempt directories.
Only the mutable active pointer is moved into a recovery-friendly retired area so
that a later FORCE=0 calculation may start a new retry generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_CHECKPOINT_SCHEMA_VERSION = 2


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _validated_identifier(value: Any, label: str) -> str:
    normalized = str(value or "").strip()
    if not _IDENTIFIER_PATTERN.fullmatch(normalized):
        raise ValueError(f"{label} is missing or contains unsupported characters")
    return normalized


def retire_active_checkpoint(
    *,
    active_checkpoint: Path,
    success_json: Path,
    retired_dir: Path,
    expected_stage: str,
    expected_tag: str,
    expected_direction: Optional[str] = None,
    expected_attempt_id: Optional[str] = None,
    expected_generation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Move a matching active pointer aside after authenticating stage success."""

    expected_tag = _validated_identifier(expected_tag, "expected_tag")
    success_json = success_json.expanduser().resolve()
    active_checkpoint = active_checkpoint.expanduser().resolve()
    retired_dir = retired_dir.expanduser().resolve()
    success = _load_json(success_json)
    if success.get("status") != "success":
        raise ValueError("Geometry retry retirement requires a successful result")
    if success.get("stage") != expected_stage or success.get("tag") != expected_tag:
        raise ValueError("Successful result stage/tag does not match retirement request")
    if expected_stage == "stage4_adiabatic_relaxation":
        if expected_direction not in {"reduction", "oxidation"}:
            raise ValueError("Stage 4 retirement requires an expected direction")
        if success.get("direction") != expected_direction:
            raise ValueError("Successful result direction does not match retirement request")

    success_attempt = success.get("geometry_attempt_id")
    success_generation = success.get("retry_generation_id")
    if success_attempt is not None:
        success_attempt = _validated_identifier(success_attempt, "geometry_attempt_id")
    if success_generation is not None:
        success_generation = _validated_identifier(
            success_generation, "retry_generation_id"
        )
    if expected_attempt_id is not None:
        expected_attempt_id = _validated_identifier(
            expected_attempt_id, "expected_attempt_id"
        )
        if success_attempt != expected_attempt_id:
            raise ValueError("Successful result belongs to a different geometry attempt")
    if expected_generation_id is not None:
        expected_generation_id = _validated_identifier(
            expected_generation_id, "expected_generation_id"
        )
        if success_generation != expected_generation_id:
            raise ValueError("Successful result belongs to a different retry generation")

    base_record: Dict[str, Any] = {
        "schema_version": 1,
        "stage": "geometry_retry_retirement",
        "status": "success",
        "source_stage": expected_stage,
        "tag": expected_tag,
        "direction": expected_direction,
        "successful_result_json": str(success_json),
        "successful_result_json_sha256": _sha256(success_json),
        "successful_geometry_attempt_id": success_attempt,
        "successful_retry_generation_id": success_generation,
        "active_checkpoint_original_path": str(active_checkpoint),
        "retired_at": datetime.now(timezone.utc).isoformat(),
    }
    if not active_checkpoint.is_file():
        base_record.update(
            {
                "retirement_action": "no_active_checkpoint",
                "retired_checkpoint_json": None,
                "retired_checkpoint_json_sha256": None,
            }
        )
        return base_record

    if success_attempt is None or success_generation is None:
        raise ValueError(
            "A successful result with an active checkpoint must carry geometry "
            "attempt and retry generation identifiers"
        )

    active = _load_json(active_checkpoint)
    if (
        active.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION
        or active.get("stage") != "geometry_retry_checkpoint"
        or active.get("status") != "ready"
        or active.get("source_stage") != expected_stage
        or active.get("tag") != expected_tag
    ):
        raise ValueError("Active checkpoint does not match the retry retirement contract")
    if active.get("direction") != expected_direction:
        raise ValueError("Active checkpoint direction does not match retirement request")
    active_generation = _validated_identifier(
        active.get("retry_generation_id"), "active retry_generation_id"
    )
    retry_round = active.get("retry_round")
    if isinstance(retry_round, bool) or not isinstance(retry_round, int) or retry_round < 1:
        raise ValueError("Active checkpoint has an invalid retry_round")

    retired_dir.mkdir(parents=True, exist_ok=True)
    retirement_id = uuid.uuid4().hex
    retired_checkpoint = retired_dir / (
        f"{expected_tag}.{retirement_id}.geometry_retry_checkpoint.json"
    )
    active_sha256 = _sha256(active_checkpoint)
    os.replace(active_checkpoint, retired_checkpoint)
    if _sha256(retired_checkpoint) != active_sha256:
        raise RuntimeError("Retired checkpoint checksum changed during atomic move")

    relation = (
        "completed_generation"
        if active_generation == success_generation
        else "superseded_by_successful_generation"
    )
    base_record.update(
        {
            "retirement_action": relation,
            "active_retry_generation_id": active_generation,
            "active_retry_round": retry_round,
            "retired_checkpoint_json": str(retired_checkpoint),
            "retired_checkpoint_json_sha256": active_sha256,
        }
    )
    retirement_record = retired_dir / (
        f"{expected_tag}.{retirement_id}.geometry_retry_retirement.json"
    )
    base_record["retirement_record_json"] = str(retirement_record)
    _atomic_write_json(retirement_record, base_record)
    return base_record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active-checkpoint", type=Path, required=True)
    parser.add_argument("--success-json", type=Path, required=True)
    parser.add_argument("--retired-dir", type=Path, required=True)
    parser.add_argument(
        "--expected-stage",
        choices=["stage1_optimize_reference_q", "stage4_adiabatic_relaxation"],
        required=True,
    )
    parser.add_argument("--expected-tag", required=True)
    parser.add_argument("--expected-direction", choices=["reduction", "oxidation"])
    parser.add_argument("--expected-attempt-id")
    parser.add_argument("--expected-generation-id")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = retire_active_checkpoint(
        active_checkpoint=args.active_checkpoint,
        success_json=args.success_json,
        retired_dir=args.retired_dir,
        expected_stage=args.expected_stage,
        expected_tag=args.expected_tag,
        expected_direction=args.expected_direction,
        expected_attempt_id=args.expected_attempt_id,
        expected_generation_id=args.expected_generation_id,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
