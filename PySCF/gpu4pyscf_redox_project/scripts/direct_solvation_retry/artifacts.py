"""Artifact declaration and integrity helpers for the retry engine."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .models import ArtifactIssue, ArtifactRecord


def file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON without exposing a partially written state file."""
    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def inspect_artifact(record: ArtifactRecord) -> Tuple[ArtifactIssue, ...]:
    path = Path(record.path).expanduser()
    declaration_issues: List[ArtifactIssue] = []
    if "invalid_declared_sha256" in record.metadata:
        declaration_issues.append(
            ArtifactIssue(
                code="invalid_sha256_declaration",
                role=record.role,
                path=str(path),
                message="declared SHA-256 is not a 64-character hexadecimal digest",
                expected="64-character hexadecimal digest",
                observed=str(record.metadata["invalid_declared_sha256"]),
            )
        )
    if not path.exists():
        if not record.required:
            return tuple(declaration_issues)
        return tuple(declaration_issues) + (
            ArtifactIssue(
                code="missing",
                role=record.role,
                path=str(path),
                message="required artifact does not exist",
                expected="file",
                observed="missing",
            ),
        )
    if not path.is_file():
        return tuple(declaration_issues) + (
            ArtifactIssue(
                code="not_a_file",
                role=record.role,
                path=str(path),
                message="artifact path is not a regular file",
                expected="file",
                observed="other",
            ),
        )
    try:
        observed_size = path.stat().st_size
    except OSError as exc:
        return tuple(declaration_issues) + (
            ArtifactIssue(
                code="unreadable",
                role=record.role,
                path=str(path),
                message=f"cannot stat artifact: {type(exc).__name__}: {exc}",
            ),
        )
    issues: List[ArtifactIssue] = list(declaration_issues)
    if record.size_bytes is not None and observed_size != record.size_bytes:
        issues.append(
            ArtifactIssue(
                code="size_mismatch",
                role=record.role,
                path=str(path),
                message="artifact size differs from its declaration",
                expected=record.size_bytes,
                observed=observed_size,
            )
        )
    if record.sha256 is not None:
        try:
            observed_sha = file_sha256(path)
        except OSError as exc:
            issues.append(
                ArtifactIssue(
                    code="unreadable",
                    role=record.role,
                    path=str(path),
                    message=f"cannot hash artifact: {type(exc).__name__}: {exc}",
                )
            )
        else:
            if observed_sha != record.sha256:
                issues.append(
                    ArtifactIssue(
                        code="sha256_mismatch",
                        role=record.role,
                        path=str(path),
                        message="artifact content hash differs from its declaration",
                        expected=record.sha256,
                        observed=observed_sha,
                    )
                )
    return tuple(issues)


def inspect_artifacts(records: Iterable[ArtifactRecord]) -> Tuple[ArtifactIssue, ...]:
    return tuple(issue for record in records for issue in inspect_artifact(record))


def _resolved_path(value: str, base_dir: Optional[Path]) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return str(path.resolve())


def declared_artifacts(
    result: Mapping[str, Any],
    *,
    base_dir: Optional[Path] = None,
) -> Tuple[ArtifactRecord, ...]:
    """Discover path/checksum pairs used by the existing stage JSON schemas.

    Both ``input_xyz_path``/``input_xyz_sha256`` and nested
    ``{"path": ..., "sha256": ...}`` forms are supported.  The dotted JSON
    location becomes the role; no fragment, element, or composition names are
    interpreted.
    """
    found: Dict[Tuple[str, str], ArtifactRecord] = {}

    def visit(value: Any, prefix: str) -> None:
        if isinstance(value, Mapping):
            keys = set(value)
            for raw_key, child in value.items():
                key = str(raw_key)
                dotted = f"{prefix}.{key}" if prefix else key
                if isinstance(child, str) and child.strip():
                    sha_key: Optional[str] = None
                    if key == "path":
                        sha_key = "sha256"
                    elif key.endswith("_path"):
                        sha_key = f"{key[:-5]}_sha256"
                    elif f"{key}_sha256" in keys:
                        sha_key = f"{key}_sha256"
                    if sha_key is not None:
                        raw_sha = value.get(sha_key)
                        sha_declared = sha_key in value
                        sha = (
                            str(raw_sha).lower()
                            if isinstance(raw_sha, str) and raw_sha.strip()
                            else None
                        )
                        try:
                            if sha_declared and sha is None:
                                raise ValueError("declared SHA-256 is empty or not text")
                            record = ArtifactRecord(
                                role=dotted,
                                path=_resolved_path(child, base_dir),
                                sha256=sha,
                                required=True,
                                metadata={"json_location": dotted},
                            )
                        except ValueError:
                            # An invalid digest is itself provenance evidence;
                            # keep the path declaration and expose the raw value.
                            record = ArtifactRecord(
                                role=dotted,
                                path=_resolved_path(child, base_dir),
                                required=True,
                                metadata={
                                    "json_location": dotted,
                                    "invalid_declared_sha256": raw_sha,
                                },
                            )
                        found[(record.role, record.path)] = record
                visit(child, dotted)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, f"{prefix}[{index}]")

    visit(result, "")
    return tuple(found[key] for key in sorted(found))


def merge_artifacts(*groups: Sequence[ArtifactRecord]) -> Tuple[ArtifactRecord, ...]:
    merged: Dict[Tuple[str, str], ArtifactRecord] = {}
    for group in groups:
        for record in group:
            key = (record.role, str(Path(record.path).expanduser()))
            previous = merged.get(key)
            # Explicit declarations carrying a checksum win over a discovered
            # path-only record.
            if previous is None or (previous.sha256 is None and record.sha256 is not None):
                merged[key] = record
    return tuple(merged[key] for key in sorted(merged))
