from __future__ import annotations

import unittest

import _bootstrap  # noqa: F401

from born_haber.store import AttemptRecord, AttemptStatus, resume_eligible


class AttemptLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.running = AttemptRecord("sha256:task", "attempt-1", AttemptStatus.RUNNING)

    def test_success_requires_atomic_completion_identity(self) -> None:
        with self.assertRaises(ValueError):
            self.running.finish(AttemptStatus.SUCCEEDED)
        succeeded = self.running.finish(
            AttemptStatus.SUCCEEDED,
            artifact_id="sha256:artifact",
            completion_marker="sha256:marker",
        )
        self.assertTrue(
            resume_eligible(
                succeeded,
                result_schema_valid=True,
                output_checksums_valid=True,
                upstream_artifacts_current=True,
                environment_compatible=True,
            )
        )

    def test_failed_attempt_is_not_resumable(self) -> None:
        failed = self.running.finish(AttemptStatus.FAILED, error="test failure")
        self.assertFalse(
            resume_eligible(
                failed,
                result_schema_valid=True,
                output_checksums_valid=True,
                upstream_artifacts_current=True,
                environment_compatible=True,
            )
        )

    def test_checksum_or_environment_mismatch_invalidates_resume(self) -> None:
        succeeded = self.running.finish(
            AttemptStatus.SUCCEEDED,
            artifact_id="sha256:artifact",
            completion_marker="sha256:marker",
        )
        self.assertFalse(
            resume_eligible(
                succeeded,
                result_schema_valid=True,
                output_checksums_valid=False,
                upstream_artifacts_current=True,
                environment_compatible=True,
            )
        )
        self.assertFalse(
            resume_eligible(
                succeeded,
                result_schema_valid=True,
                output_checksums_valid=True,
                upstream_artifacts_current=True,
                environment_compatible=False,
            )
        )


if __name__ == "__main__":
    unittest.main()
