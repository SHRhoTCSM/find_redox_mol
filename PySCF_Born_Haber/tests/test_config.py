from __future__ import annotations

import copy
import unittest

import _bootstrap  # noqa: F401

from born_haber.config import ConfigError, validate_config


def complete_test_config() -> dict:
    """Return artificial values for contract tests, not a production profile."""

    method = {
        "xc": "wb97x-d3bj",
        "basis": "def2-svpd",
        "dispersion": "d3bj-test-resolution",
        "grid_level": 3,
        "scf_conv_tol": 1e-8,
        "scf_max_cycle": 100,
        "density_fitting": False,
        "auxbasis": "explicit-none",
    }
    return {
        "schema_name": "born_haber.run_config",
        "schema_version": "test",
        "run_id": "test-run",
        "case": {
            "case_id": "test-case",
            "structure_id": "sha256:" + "a" * 64,
            "states": {
                "oxidized": {"charge": 0, "spin_2s": 0},
                "reduced": {"charge": -1, "spin_2s": 1},
            },
            "transition": {"direction": "reduction", "n_electrons": 1},
            "structure_provenance": {
                "status": "reconstructed",
                "source_record": "unit-test",
                "source_sha256": "sha256:" + "b" * 64,
            },
        },
        "methods": {
            "geometry": copy.deepcopy(method),
            "frequency": copy.deepcopy(method),
            "energy": {**copy.deepcopy(method), "basis": "def2-tzvpd"},
        },
        "phases": {
            "gas": {"kind": "gas"},
            "solution": {
                "kind": "smd",
                "parameters": {
                    "solvent_name": "test-solvent",
                    "solvent_descriptors": [1.0, 1.0, 0.0, 0.5, 10.0, 20.0, 0.0, 0.0],
                    "lebedev_order": 29,
                    "cavity_radii_set": "test-radii",
                    "surface_discretization": "test-surface",
                },
            },
        },
        "conformers": {
            "mode": "provided",
            "sampling_phase": "test-declared-phase",
            "energy_window_kcal_mol": 5.0,
            "dedup_rmsd_angstrom": 0.25,
            "minimum_retained": 1,
        },
        "thermochemistry": {
            "temperature_K": 300.0,
            "pressure_Pa": 100000.0,
            "primary_model": "qrrho",
            "qrrho_implementation": "test-implementation",
            "qrrho_damping_exponent": 4.0,
            "qrrho_rotor_inertia_kg_m2": 1e-44,
            "frequency_scale": 1.0,
            "numerical_cutoff_cm1": 1.0,
            "qrrho_reference_frequencies_cm1": [50.0, 100.0, 150.0],
            "standard_state": "1m",
        },
        "calibration": {
            "mode": "computed_reference_cycle",
            "reference_scale": "test-scale",
            "source_citation": "unit-test-source",
            "equation_id": "relative_reduction",
            "reference_case_id": "test-reference",
            "reference_experimental_potential_V": 0.0,
            "reference_n_electrons": 1,
        },
        "execution": {
            "backend": "cpu",
            "environment_reuse_policy": "exact",
            "frequency_derivative_mode": "analytic",
        },
    }


class ConfigValidationTests(unittest.TestCase):
    def test_complete_explicit_config_passes(self) -> None:
        validated = validate_config(complete_test_config())
        self.assertEqual(validated["case"]["states"]["reduced"], {"charge": -1, "spin_2s": 1})

    def test_missing_scientific_field_hard_fails(self) -> None:
        config = complete_test_config()
        del config["thermochemistry"]["qrrho_implementation"]
        with self.assertRaisesRegex(ConfigError, "qrrho_implementation"):
            validate_config(config)

    def test_null_solvent_descriptor_hard_fails(self) -> None:
        config = complete_test_config()
        config["phases"]["solution"]["parameters"]["solvent_descriptors"][5] = None
        with self.assertRaisesRegex(ConfigError, "solvent_descriptors"):
            validate_config(config)

    def test_placeholder_hard_fails(self) -> None:
        config = complete_test_config()
        config["calibration"]["reference_scale"] = "__REQUIRED__"
        with self.assertRaisesRegex(ConfigError, "reference_scale"):
            validate_config(config)

    def test_pcm_requires_explicit_cavity_controls(self) -> None:
        config = complete_test_config()
        config["phases"]["solution"] = {
            "kind": "pcm",
            "parameters": {
                "method": "test-pcm",
                "epsilon": 20.0,
                "cavity_radii_set": "test-radii",
                "surface_discretization": "test-surface",
            },
        }
        with self.assertRaisesRegex(ConfigError, "lebedev_order"):
            validate_config(config)

    def test_schema_scalar_types_are_not_coerced(self) -> None:
        for path, value in (
            (("run_id",), 7),
            (("methods", "geometry", "grid_level"), -1.5),
            (("methods", "geometry", "scf_max_cycle"), 0.5),
            (("methods", "geometry", "density_fitting"), "false"),
            (("methods", "geometry", "auxbasis"), ["not", "a", "string"]),
            (("conformers", "minimum_retained"), 1.5),
            (("calibration", "reference_n_electrons"), 1.5),
        ):
            with self.subTest(path=path):
                config = complete_test_config()
                target = config
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                with self.assertRaises(ConfigError):
                    validate_config(config)

    def test_nan_qrrho_reference_frequency_hard_fails(self) -> None:
        config = complete_test_config()
        config["thermochemistry"]["qrrho_reference_frequencies_cm1"] = [float("nan")]
        with self.assertRaisesRegex(ConfigError, "reference frequency"):
            validate_config(config)

    def test_unknown_field_hard_fails(self) -> None:
        config = complete_test_config()
        config["methods"]["geometry"]["grdi_level"] = 3
        with self.assertRaisesRegex(ConfigError, "unknown configuration fields"):
            validate_config(config)

    def test_oxidation_direction_is_not_yet_an_approved_cycle_contract(self) -> None:
        config = complete_test_config()
        config["case"]["transition"]["direction"] = "oxidation"
        with self.assertRaisesRegex(ConfigError, "direction"):
            validate_config(config)

    def test_finite_difference_requires_explicit_positive_step(self) -> None:
        config = complete_test_config()
        config["execution"]["frequency_derivative_mode"] = "finite_difference_gradient"
        with self.assertRaisesRegex(ConfigError, "finite_difference_step_bohr"):
            validate_config(config)
        config["execution"]["finite_difference_step_bohr"] = 0.002
        validated = validate_config(config)
        self.assertEqual(validated["execution"]["finite_difference_step_bohr"], 0.002)

    def test_analytic_derivative_rejects_inapplicable_fd_step(self) -> None:
        config = complete_test_config()
        config["execution"]["finite_difference_step_bohr"] = 0.002
        with self.assertRaisesRegex(ConfigError, "unknown configuration fields"):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
