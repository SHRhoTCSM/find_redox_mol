from __future__ import annotations

import unittest

import _bootstrap  # noqa: F401

from born_haber.models import ArtifactRef
from born_haber.tasks import (
    calibration,
    cycle,
    ensemble,
    gas_frequency,
    gas_opt,
    gas_sp,
    ingest,
    solution_sp,
    solvation_pair,
    thermo,
)
from born_haber.tasks._base import TaskBackendNotImplemented


class TaskContractTests(unittest.TestCase):
    @staticmethod
    def ref(role: str, suffix: str = "a") -> ArtifactRef:
        return ArtifactRef(role, f"sha256:{suffix}", suffix)

    def test_missing_identity_hard_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "conformer_id"):
            gas_opt.build_task(
                {"case_id": "c", "state_id": "s"},
                {"method": "explicit-test"},
                (ArtifactRef("ingest", "sha256:a", "a"),),
            )

    def test_solvation_pair_requires_both_roles(self) -> None:
        identity = {
            "case_id": "c",
            "state_id": "s",
            "conformer_id": "i",
            "geometry_sha256": "g",
        }
        with self.assertRaisesRegex(ValueError, "exact input roles"):
            solvation_pair.build_task(
                identity,
                {"pair_policy": "exact"},
                (ArtifactRef("gas_sp", "sha256:a", "a"),),
            )

    def test_every_linear_dag_edge_requires_its_exact_role(self) -> None:
        cases = (
            (
                ingest.build_task,
                {"case_id": "c", "structure_id": "s"},
                {"source": "explicit"},
                (),
            ),
            (
                gas_opt.build_task,
                {"case_id": "c", "state_id": "s", "conformer_id": "i"},
                {"method": "explicit"},
                (self.ref("ingest"),),
            ),
            (
                gas_frequency.build_task,
                {"case_id": "c", "state_id": "s", "conformer_id": "i"},
                {"method": "explicit"},
                (self.ref("gas_opt"),),
            ),
            (
                gas_sp.build_task,
                {
                    "case_id": "c",
                    "state_id": "s",
                    "conformer_id": "i",
                    "geometry_sha256": "g",
                },
                {"method": "explicit"},
                (self.ref("gas_opt"),),
            ),
            (
                solution_sp.build_task,
                {
                    "case_id": "c",
                    "state_id": "s",
                    "conformer_id": "i",
                    "geometry_sha256": "g",
                },
                {"method": "explicit"},
                (self.ref("gas_opt"),),
            ),
            (
                thermo.build_task,
                {
                    "case_id": "c",
                    "state_id": "s",
                    "conformer_id": "i",
                    "thermo_model_id": "q",
                },
                {"model": "explicit"},
                (self.ref("gas_frequency"),),
            ),
        )
        for builder, identity, config, inputs in cases:
            with self.subTest(builder=builder.__module__):
                builder(identity, config, inputs)
                with self.assertRaisesRegex(ValueError, "input roles"):
                    builder(identity, config, (*inputs, self.ref("unexpected", "x")))

    def test_ensemble_requires_balanced_conformer_triplets_and_no_extras(self) -> None:
        identity = {"case_id": "c", "state_id": "oxidized"}
        config = {"ensemble": "explicit"}
        valid = (
            self.ref("thermo", "t1"),
            self.ref("gas_sp", "g1"),
            self.ref("solvation_pair", "s1"),
            self.ref("thermo", "t2"),
            self.ref("gas_sp", "g2"),
            self.ref("solvation_pair", "s2"),
        )
        ensemble.build_task(identity, config, valid)
        with self.assertRaisesRegex(ValueError, "equal positive counts"):
            ensemble.build_task(identity, config, valid[:-1])
        with self.assertRaisesRegex(ValueError, "accepts only"):
            ensemble.build_task(identity, config, (*valid, self.ref("other")))
        duplicated_triplet = (
            self.ref("thermo", "t1"),
            self.ref("gas_sp", "g1"),
            self.ref("solvation_pair", "s1"),
            self.ref("thermo", "t1"),
            self.ref("gas_sp", "g1"),
            self.ref("solvation_pair", "s1"),
        )
        with self.assertRaisesRegex(ValueError, "duplicate upstream artifact_id"):
            ensemble.build_task(identity, config, duplicated_triplet)

    def test_calibration_roles_are_conditional_and_exact(self) -> None:
        identity = {"calibration_id": "cal", "reference_scale": "scale"}
        computed_inputs = (
            self.ref("reference_oxidized_ensemble", "ox"),
            self.ref("reference_reduced_ensemble", "red"),
        )
        calibration.build_task(
            identity, {"mode": "computed_reference_cycle"}, computed_inputs
        )
        with self.assertRaisesRegex(ValueError, "exact input roles"):
            calibration.build_task(
                identity, {"mode": "computed_reference_cycle"}, computed_inputs[:1]
            )
        calibration.build_task(identity, {"mode": "experimental_reference"}, ())
        with self.assertRaisesRegex(ValueError, "exact input roles"):
            calibration.build_task(
                identity, {"mode": "experimental_reference"}, computed_inputs
            )

    def test_cycle_rejects_duplicate_or_extra_ensemble_edges(self) -> None:
        identity = {"case_id": "c", "transition_id": "red"}
        config = {"cycle": "explicit"}
        valid = (
            self.ref("oxidized_ensemble", "ox"),
            self.ref("reduced_ensemble", "red"),
            self.ref("calibration", "cal"),
        )
        cycle.build_task(identity, config, valid)
        with self.assertRaisesRegex(ValueError, "exact input roles"):
            cycle.build_task(identity, config, (*valid, self.ref("calibration", "cal2")))
        with self.assertRaisesRegex(ValueError, "duplicate upstream artifact_id"):
            cycle.build_task(
                identity,
                config,
                (
                    self.ref("oxidized_ensemble", "same"),
                    self.ref("reduced_ensemble", "same"),
                    self.ref("calibration", "cal"),
                ),
            )

    def test_metadata_compatibility_remains_an_execution_hard_block(self) -> None:
        identity = {
            "case_id": "c",
            "state_id": "s",
            "conformer_id": "i",
            "geometry_sha256": "g",
        }
        task = solvation_pair.build_task(
            identity,
            {"pair_policy": "exact"},
            (self.ref("gas_sp", "g"), self.ref("solution_sp", "s")),
        )
        with self.assertRaisesRegex(TaskBackendNotImplemented, "same geometry checksum"):
            solvation_pair.execute(task)

    def test_execution_stub_fails_closed(self) -> None:
        task = gas_opt.build_task(
            {"case_id": "c", "state_id": "s", "conformer_id": "i"},
            {"method": "explicit-test"},
            (ArtifactRef("ingest", "sha256:a", "a"),),
        )
        with self.assertRaises(TaskBackendNotImplemented):
            gas_opt.execute(task)


if __name__ == "__main__":
    unittest.main()
