"""Pure attempt lifecycle and resume eligibility contracts.

Filesystem layout and atomic directory finalization remain TO-BE.  These pure
rules prevent a caller from treating an incomplete attempt as an artifact.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Optional


class AttemptStatus(str, Enum):
    RUNNING = "running"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    SUCCEEDED = "succeeded"


_TERMINAL = {AttemptStatus.FAILED, AttemptStatus.INTERRUPTED, AttemptStatus.SUCCEEDED}


@dataclass(frozen=True)
class AttemptRecord:
    task_id: str
    attempt_id: str
    status: AttemptStatus
    artifact_id: Optional[str] = None
    completion_marker: Optional[str] = None
    error: Optional[str] = None

    def finish(
        self,
        status: AttemptStatus,
        *,
        artifact_id: Optional[str] = None,
        completion_marker: Optional[str] = None,
        error: Optional[str] = None,
    ) -> "AttemptRecord":
        if self.status in _TERMINAL:
            raise ValueError("terminal attempts are immutable")
        if status not in _TERMINAL:
            raise ValueError("finish status must be failed, interrupted, or succeeded")
        if status is AttemptStatus.SUCCEEDED:
            if not artifact_id or not completion_marker or error:
                raise ValueError("succeeded attempt requires artifact_id/completion_marker and no error")
        elif artifact_id or completion_marker or not error:
            raise ValueError("non-success attempt requires error and cannot have an artifact")
        return replace(
            self,
            status=status,
            artifact_id=artifact_id,
            completion_marker=completion_marker,
            error=error,
        )


def resume_eligible(
    attempt: AttemptRecord,
    *,
    result_schema_valid: bool,
    output_checksums_valid: bool,
    upstream_artifacts_current: bool,
    environment_compatible: bool,
) -> bool:
    return bool(
        attempt.status is AttemptStatus.SUCCEEDED
        and attempt.artifact_id
        and attempt.completion_marker
        and result_schema_valid
        and output_checksums_valid
        and upstream_artifacts_current
        and environment_compatible
    )
