from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from redox_common import HARTREE2EV, electronic_only_correction_status
from redox_frequency import rotational_data
from redox_thermo import (
    classify_imaginary_frequencies,
    conformer_ensemble_free_energy_eV,
    reaction_standard_state_correction_eV,
    standard_state_correction_kcal_mol,
)


@pytest.mark.unit
def test_reduction_and_oxidation_signs() -> None:
    reference = -100.0
    reduced = -100.1
    oxidized = -99.6
    ea = (reference - reduced) * HARTREE2EV
    ip = (oxidized - reference) * HARTREE2EV
    assert ea == pytest.approx(0.1 * HARTREE2EV)
    assert ip == pytest.approx(0.4 * HARTREE2EV)


@pytest.mark.unit
def test_standard_state_constant_at_298K() -> None:
    correction = standard_state_correction_kcal_mol(298.15)
    assert correction == pytest.approx(1.894, abs=0.002)
    assert reaction_standard_state_correction_eV(-1, 298.15) == pytest.approx(
        -1.894 / 23.06055, abs=2e-4
    )


@pytest.mark.unit
def test_conformer_ensemble_and_frequency_policy() -> None:
    ensemble = conformer_ensemble_free_energy_eV([0.0, 0.0], degeneracies=[1, 1])
    assert ensemble < 0.0
    assert classify_imaginary_frequencies([100.0, 500.0]) == "minimum"
    assert classify_imaginary_frequencies([-10.0, 100.0]) == "warning_floppy_or_numerical"
    assert classify_imaginary_frequencies([-30.0, 100.0]) == "reoptimize"
    assert classify_imaginary_frequencies([-80.0, 100.0]) == "fail_not_minimum"


@pytest.mark.unit
def test_electronic_results_explicitly_disclaim_unapplied_corrections() -> None:
    status = electronic_only_correction_status("adiabatic_electronic_ea")
    assert status["electronic_energy_only"] is True
    assert status["frequency_hessian_computed"] is False
    assert status["qrrho_applied"] is False
    assert status["conformer_ensemble_applied"] is False
    assert status["reference_electrode_correction_applied"] is False


@pytest.mark.unit
def test_rotor_classification_is_relative_to_molecular_inertia_scale() -> None:
    nonlinear_mol = SimpleNamespace(
        atom_mass_list=lambda isotope_avg=True: [15.999, 1.008, 1.008],
        atom_coords=lambda unit="Angstrom": np.asarray(
            [
                [0.0000, 0.0000, 0.0000],
                [0.9572, 0.0000, 0.0000],
                [-0.2390, 0.9270, 0.0000],
            ]
        ),
    )
    linear_mol = SimpleNamespace(
        atom_mass_list=lambda isotope_avg=True: [15.999, 12.011, 15.999],
        atom_coords=lambda unit="Angstrom": np.asarray(
            [
                [-1.1600, 0.0000, 0.0000],
                [0.0000, 0.0000, 0.0000],
                [1.1600, 0.0000, 0.0000],
            ]
        ),
    )

    nonlinear = rotational_data(nonlinear_mol)
    linear = rotational_data(linear_mol)

    assert nonlinear["rotor_type"] == "nonlinear"
    assert (
        nonlinear["linearity_ratio_min_over_max"]
        > nonlinear["linearity_ratio_threshold"]
    )
    assert linear["rotor_type"] == "linear"
    assert linear["linearity_ratio_min_over_max"] == pytest.approx(
        0.0, abs=1.0e-15
    )
