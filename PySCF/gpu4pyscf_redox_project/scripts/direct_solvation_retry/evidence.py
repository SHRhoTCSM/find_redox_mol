"""Normalized evidence consumed by retry error handlers."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

from .artifacts import declared_artifacts, inspect_artifacts, merge_artifacts
from .models import ArtifactIssue, ArtifactRecord, FrozenDict


def _tail_text(path: Path, max_bytes: int = 256 * 1024) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        handle.seek(max(0, size - max_bytes))
        data = handle.read()
    return data.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class StageEvidence:
    """Backend-neutral snapshot of one failed or interrupted stage."""

    result: FrozenDict = field(default_factory=FrozenDict)
    log_tail: Tuple[str, ...] = ()
    artifacts: Tuple[ArtifactRecord, ...] = ()
    artifact_issues: Tuple[ArtifactIssue, ...] = ()
    parse_errors: Tuple[str, ...] = ()
    runtime: FrozenDict = field(default_factory=FrozenDict)
    metadata: FrozenDict = field(default_factory=FrozenDict)
    capabilities: FrozenDict = field(default_factory=FrozenDict)
    trajectory_summary: FrozenDict = field(default_factory=FrozenDict)
    result_path: Optional[str] = None
    log_path: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "result", FrozenDict(self.result))
        object.__setattr__(self, "log_tail", tuple(str(line) for line in self.log_tail))
        artifacts = tuple(self.artifacts)
        if any(not isinstance(item, ArtifactRecord) for item in artifacts):
            raise TypeError("evidence artifacts must contain ArtifactRecord values")
        object.__setattr__(self, "artifacts", artifacts)
        artifact_issues = tuple(self.artifact_issues)
        if any(not isinstance(item, ArtifactIssue) for item in artifact_issues):
            raise TypeError("evidence artifact_issues must contain ArtifactIssue values")
        object.__setattr__(self, "artifact_issues", artifact_issues)
        object.__setattr__(self, "parse_errors", tuple(str(item) for item in self.parse_errors))
        object.__setattr__(self, "runtime", FrozenDict(self.runtime))
        object.__setattr__(self, "metadata", FrozenDict(self.metadata))
        object.__setattr__(self, "capabilities", FrozenDict(self.capabilities))
        object.__setattr__(self, "trajectory_summary", FrozenDict(self.trajectory_summary))

    @property
    def status(self) -> str:
        return str(self.result.get("status", "unknown"))

    @property
    def error(self) -> Mapping[str, Any]:
        value = self.result.get("error")
        return value if isinstance(value, Mapping) else FrozenDict()

    @property
    def error_type(self) -> str:
        return str(self.error.get("type", ""))

    @property
    def error_message(self) -> str:
        return str(self.error.get("message", ""))

    @property
    def primary_text(self) -> str:
        return " ".join((self.error_type, self.error_message)).lower()

    @property
    def all_text(self) -> str:
        return "\n".join((self.error_type, self.error_message, *self.log_tail)).lower()

    @classmethod
    def from_result(
        cls,
        result: Mapping[str, Any],
        *,
        log_text: str = "",
        artifacts: Sequence[ArtifactRecord] = (),
        verify_artifacts: bool = False,
        discover_artifacts: bool = True,
        base_dir: Optional[Path] = None,
        runtime: Optional[Mapping[str, Any]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        capabilities: Optional[Mapping[str, Any]] = None,
        trajectory_summary: Optional[Mapping[str, Any]] = None,
        parse_errors: Sequence[str] = (),
        result_path: Optional[str] = None,
        log_path: Optional[str] = None,
    ) -> "StageEvidence":
        discovered = declared_artifacts(result, base_dir=base_dir) if discover_artifacts else ()
        merged = merge_artifacts(discovered, tuple(artifacts))
        issues = inspect_artifacts(merged) if verify_artifacts else ()
        return cls(
            result=FrozenDict(result),
            log_tail=tuple(log_text.splitlines()),
            artifacts=merged,
            artifact_issues=issues,
            parse_errors=tuple(parse_errors),
            runtime=FrozenDict(runtime),
            metadata=FrozenDict(metadata),
            capabilities=FrozenDict(capabilities),
            trajectory_summary=FrozenDict(trajectory_summary),
            result_path=result_path,
            log_path=log_path,
        )

    @classmethod
    def from_files(
        cls,
        result_json: Path,
        *,
        log_path: Optional[Path] = None,
        artifacts: Sequence[ArtifactRecord] = (),
        verify_artifacts: bool = True,
        discover_artifacts: bool = True,
        runtime: Optional[Mapping[str, Any]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        capabilities: Optional[Mapping[str, Any]] = None,
        trajectory_summary: Optional[Mapping[str, Any]] = None,
    ) -> "StageEvidence":
        result_path = result_json.expanduser().resolve()
        errors = []
        result: Mapping[str, Any] = {}
        if not result_path.is_file():
            errors.append(f"result JSON is missing: {result_path}")
        else:
            try:
                loaded = json.loads(result_path.read_text(encoding="utf-8"))
                if not isinstance(loaded, Mapping):
                    raise TypeError("top-level result JSON is not an object")
                result = loaded
            except (OSError, UnicodeError, json.JSONDecodeError, TypeError) as exc:
                errors.append(f"cannot parse result JSON: {type(exc).__name__}: {exc}")
        resolved_log = log_path.expanduser().resolve() if log_path is not None else None
        try:
            log_text = _tail_text(resolved_log) if resolved_log is not None else ""
        except OSError as exc:
            errors.append(f"cannot read log: {type(exc).__name__}: {exc}")
            log_text = ""
        return cls.from_result(
            result,
            log_text=log_text,
            artifacts=artifacts,
            verify_artifacts=verify_artifacts,
            discover_artifacts=discover_artifacts,
            base_dir=result_path.parent,
            runtime=runtime,
            metadata=metadata,
            capabilities=capabilities,
            trajectory_summary=trajectory_summary,
            parse_errors=errors,
            result_path=str(result_path),
            log_path=str(resolved_log) if resolved_log is not None else None,
        )
