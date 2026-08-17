from __future__ import annotations

import math
import unittest

import _bootstrap  # noqa: F401

from born_haber.energy import (
    composite_conformer_free_energy_eV,
    conformer_ensemble_free_energy_eV,
    reaction_standard_state_correction_eV,
    reduction_delta_g_eV,
    relative_reduction_potential_V,
    solvation_delta_eV,
    standard_state_correction_kcal_mol,
    thermal_correction_eV,
)


class EnergyConventionTests(unittest.TestCase):
    def test_component_signs_and_no_double_count(self) -> None:
        d_solv = solvation_delta_eV(-10.2, -10.0)
        d_thermal = thermal_correction_eV(-9.9, -10.0)
        total = composite_conformer_free_energy_eV(-20.0, d_thermal, d_solv, 0.05)
        self.assertAlmostEqual(d_solv, -0.2)
        self.assertAlmostEqual(d_thermal, 0.1)
        self.assertAlmostEqual(total, -20.05)

    def test_reduction_sign(self) -> None:
        self.assertAlmostEqual(reduction_delta_g_eV(-100.5, -100.0), -0.5)

    def test_relative_reference_equation(self) -> None:
        potential = relative_reduction_potential_V(
            target_delta_g_red_eV=-1.0,
            target_n_electrons=1,
            reference_delta_g_red_eV=-0.2,
            reference_n_electrons=1,
            reference_experimental_potential_V=0.5,
        )
        self.assertAlmostEqual(potential, 1.3)

    def test_ensemble_log_sum_exp_and_degeneracy(self) -> None:
        ensemble = conformer_ensemble_free_energy_eV([0.0, 0.0], [1.0, 1.0], 298.15)
        self.assertLess(ensemble, 0.0)
        self.assertAlmostEqual(ensemble, -0.02569258 * math.log(2.0), places=5)

    def test_standard_state_definition(self) -> None:
        per_species = standard_state_correction_kcal_mol(298.15, 1.0, 1.0)
        self.assertAlmostEqual(per_species, 1.894, places=3)
        reaction = reaction_standard_state_correction_eV(-1, 298.15, 1.0, 1.0)
        self.assertLess(reaction, 0.0)

    def test_invalid_electron_count_fails(self) -> None:
        with self.assertRaises(ValueError):
            relative_reduction_potential_V(0.0, 0, 0.0, 1, 0.0)


if __name__ == "__main__":
    unittest.main()
