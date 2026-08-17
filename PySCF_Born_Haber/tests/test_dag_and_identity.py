from __future__ import annotations

import unittest

import _bootstrap  # noqa: F401

from born_haber.dag import (
    CALIBRATION_DEPENDENCIES_BY_MODE,
    TASK_DEPENDENCIES,
    topological_task_order,
)
from born_haber.models import ArtifactRef, TaskSpec, artifact_id_for_result
from born_haber.provenance import canonical_sha256, geometry_sha256


class DagAndIdentityTests(unittest.TestCase):
    def test_dag_is_acyclic_and_dependencies_precede_consumers(self) -> None:
        order = topological_task_order()
        positions = {task: index for index, task in enumerate(order)}
        self.assertEqual(set(order), set(TASK_DEPENDENCIES))
        for task, dependencies in TASK_DEPENDENCIES.items():
            for dependency in dependencies:
                self.assertLess(positions[dependency], positions[task])

    def test_canonical_hash_ignores_mapping_insertion_order(self) -> None:
        self.assertEqual(canonical_sha256({"a": 1, "b": 2}), canonical_sha256({"b": 2, "a": 1}))

    def test_calibration_dependency_roles_are_mode_specific(self) -> None:
        self.assertEqual(
            CALIBRATION_DEPENDENCIES_BY_MODE["computed_reference_cycle"],
            ("reference_oxidized_ensemble", "reference_reduced_ensemble"),
        )
        self.assertEqual(
            CALIBRATION_DEPENDENCIES_BY_MODE["experimental_reference"], ()
        )
        self.assertIn("ensemble", TASK_DEPENDENCIES["calibration"])

    def test_task_id_changes_with_upstream_artifact(self) -> None:
        common = {
            "task_type": "gas_sp",
            "identity": {"case_id": "c", "state_id": "s"},
            "scientific_config": {"phase": "gas"},
        }
        first = TaskSpec(**common, inputs=(ArtifactRef("geometry", "sha256:a", "a"),))
        second = TaskSpec(**common, inputs=(ArtifactRef("geometry", "sha256:b", "b"),))
        self.assertNotEqual(first.task_id, second.task_id)

    def test_task_id_ignores_input_listing_order(self) -> None:
        first_input = ArtifactRef("a", "sha256:a", "a")
        second_input = ArtifactRef("b", "sha256:b", "b")
        common = {
            "task_type": "test",
            "identity": {"case_id": "c"},
            "scientific_config": {"explicit": True},
        }
        first = TaskSpec(**common, inputs=(first_input, second_input))
        second = TaskSpec(**common, inputs=(second_input, first_input))
        self.assertEqual(first.task_id, second.task_id)

    def test_artifact_id_rejects_self_reference(self) -> None:
        with self.assertRaises(ValueError):
            artifact_id_for_result({"artifact_id": "sha256:x"})
        self.assertTrue(artifact_id_for_result({"status": "succeeded"}).startswith("sha256:"))

    def test_geometry_hash_validates_shape(self) -> None:
        with self.assertRaises(ValueError):
            geometry_sha256(["H"], [[0.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
