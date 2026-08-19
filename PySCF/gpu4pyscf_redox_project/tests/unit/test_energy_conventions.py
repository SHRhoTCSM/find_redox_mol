from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from redox_common import HARTREE2EV, electronic_only_correction_status
from redox_frequency import (
    ImaginaryFrequencyError,
    normal_mode_displacement_seeds,
    rotational_data,
)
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


@pytest.mark.unit
def test_normal_mode_displacement_seeds_scale_both_signs_to_point_one_angstrom() -> None:
    xyz = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    mode = np.asarray(
        [
            [2.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 0.5],
        ]
    )

    plus, minus, displacement, info = normal_mode_displacement_seeds(xyz, mode)

    assert np.allclose(plus - xyz, displacement)
    assert np.allclose(minus - xyz, -displacement)
    assert np.max(np.linalg.norm(displacement, axis=1)) == pytest.approx(0.10)
    assert info["applied_max_atom_displacement_angstrom"] == pytest.approx(0.10)
    assert info["mode_scale_factor"] == pytest.approx(0.05)


@pytest.mark.unit
def test_normal_mode_displacement_seeds_reject_zero_direction() -> None:
    with pytest.raises(ValueError, match="zero or non-finite norm"):
        normal_mode_displacement_seeds(np.zeros((2, 3)), np.zeros((2, 3)))


@pytest.mark.unit
def test_imaginary_frequency_error_preserves_structured_diagnostics() -> None:
    error = ImaginaryFrequencyError(
        state_label="reduction_q_minus_1",
        classification="warning_floppy_or_numerical",
        frequencies_cm1=[-12.0, 25.0],
        negative_mode_indices=[0],
        diagnostic_json_path="/tmp/diagnostic.json",
        diagnostic_npz_path="/tmp/diagnostic.npz",
        displaced_seed_xyz=[{"mode_index_zero_based": 0}],
    )

    assert error.diagnostics["state_label"] == "reduction_q_minus_1"
    assert error.diagnostics["negative_frequencies_cm1"] == [-12.0]
    assert error.diagnostics["nonpositive_mode_abs_or_drop_applied"] is False
    assert error.diagnostics["negative_mode_abs_or_drop_applied"] is False
    assert "never absolute-valued or dropped" in str(error)


@pytest.mark.unit
def test_imaginary_frequency_error_marks_exact_zero_as_nonpositive() -> None:
    error = ImaginaryFrequencyError(
        state_label="reference_q",
        classification="fail_exact_zero_projected_vibrational_frequency",
        frequencies_cm1=[0.0, 25.0],
        negative_mode_indices=[],
        nonpositive_mode_indices=[0],
        gate_reason="exact_zero_projected_vibrational_frequency",
        diagnostic_json_path="/tmp/diagnostic.json",
        diagnostic_npz_path="/tmp/diagnostic.npz",
        displaced_seed_xyz=[{"mode_index_zero_based": 0}],
    )

    assert error.diagnostics["negative_mode_indices"] == []
    assert error.diagnostics["zero_mode_indices"] == [0]
    assert error.diagnostics["nonpositive_frequencies_cm1"] == [0.0]
    assert "exact_zero_projected_vibrational_frequency" in str(error)
