"""Pure Born-Haber energy, sign, standard-state, and ensemble operations.

The standard-state and log-sum-exp helpers are adapted from
``gpu4pyscf_redox_project/scripts/redox_thermo.py`` (reviewed 2026-08-17).
They do not calculate a Hessian or manufacture RRHO/qRRHO data.
"""

from __future__ import annotations

import math
from typing import Sequence


R_KCAL_MOL_K = 1.98720425864083e-3
R_L_ATM_MOL_K = 0.082057366080960
KCAL_MOL_PER_EV = 23.060547830619
HARTREE_TO_EV = 27.211386245988

SOURCE_PROVENANCE = {
    "source_project": "gpu4pyscf_redox_project",
    "source_file": "scripts/redox_thermo.py",
    "source_functions": [
        "standard_state_correction_kcal_mol",
        "reaction_standard_state_correction_eV",
        "conformer_ensemble_free_energy_eV",
    ],
    "adapted_on": "2026-08-17",
}


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def standard_state_correction_kcal_mol(
    temperature_K: float,
    concentration_mol_L: float,
    pressure_atm: float,
) -> float:
    temperature = _finite(temperature_K, "temperature_K")
    concentration = _finite(concentration_mol_L, "concentration_mol_L")
    pressure = _finite(pressure_atm, "pressure_atm")
    if temperature <= 0 or concentration <= 0 or pressure <= 0:
        raise ValueError("temperature, concentration, and pressure must be positive")
    volume_ratio = concentration * R_L_ATM_MOL_K * temperature / pressure
    return R_KCAL_MOL_K * temperature * math.log(volume_ratio)


def reaction_standard_state_correction_eV(
    delta_molecularity: int,
    temperature_K: float,
    concentration_mol_L: float,
    pressure_atm: float,
) -> float:
    if isinstance(delta_molecularity, bool) or not isinstance(delta_molecularity, int):
        raise ValueError("delta_molecularity must be an explicit integer")
    return (
        delta_molecularity
        * standard_state_correction_kcal_mol(temperature_K, concentration_mol_L, pressure_atm)
        / KCAL_MOL_PER_EV
    )


def solvation_delta_eV(solution_energy_eV: float, gas_energy_eV: float) -> float:
    """Return E(solution, Rgas) - E(gas, Rgas)."""
    return _finite(solution_energy_eV, "solution_energy_eV") - _finite(gas_energy_eV, "gas_energy_eV")


def thermal_correction_eV(g_low_eV: float, electronic_low_eV: float) -> float:
    """Return G_low(gas,T) - E_low(gas) from one declared thermo model."""
    return _finite(g_low_eV, "g_low_eV") - _finite(electronic_low_eV, "electronic_low_eV")


def composite_conformer_free_energy_eV(
    high_level_gas_energy_eV: float,
    thermal_correction_gas_eV: float,
    solvation_free_energy_eV: float,
    standard_state_correction_eV: float,
) -> float:
    return sum(
        _finite(value, name)
        for value, name in (
            (high_level_gas_energy_eV, "high_level_gas_energy_eV"),
            (thermal_correction_gas_eV, "thermal_correction_gas_eV"),
            (solvation_free_energy_eV, "solvation_free_energy_eV"),
            (standard_state_correction_eV, "standard_state_correction_eV"),
        )
    )


def conformer_ensemble_free_energy_eV(
    free_energies_eV: Sequence[float],
    degeneracies: Sequence[float],
    temperature_K: float,
) -> float:
    if not free_energies_eV:
        raise ValueError("at least one conformer free energy is required")
    temperature = _finite(temperature_K, "temperature_K")
    if temperature <= 0:
        raise ValueError("temperature_K must be positive")
    energies = [_finite(value, "free_energy") for value in free_energies_eV]
    weights = [_finite(value, "degeneracy") for value in degeneracies]
    if len(weights) != len(energies) or any(value <= 0 for value in weights):
        raise ValueError("degeneracies must be positive and match the energy list")
    kbt_eV = R_KCAL_MOL_K * temperature / KCAL_MOL_PER_EV
    minimum = min(energies)
    partition = sum(
        degeneracy * math.exp(-(energy - minimum) / kbt_eV)
        for energy, degeneracy in zip(energies, weights)
    )
    return minimum - kbt_eV * math.log(partition)


def reduction_delta_g_eV(reduced_ensemble_g_eV: float, oxidized_ensemble_g_eV: float) -> float:
    """Return DeltaG_red = G_Red - G_Ox for Ox + n e- -> Red."""
    return _finite(reduced_ensemble_g_eV, "reduced_ensemble_g_eV") - _finite(
        oxidized_ensemble_g_eV, "oxidized_ensemble_g_eV"
    )


def absolute_reference_reduction_potential_V(
    delta_g_red_eV: float,
    n_electrons: int,
    absolute_reference_potential_V: float,
) -> float:
    """Return ``E(vs reference) = -DeltaG_red/n - E_abs(reference)``.

    The traditional Li/Li+ constant is **+1.4 V**. Passing -1.4 V adds rather
    than subtracts the offset and shifts every potential upward by 2.8 V.
    """
    if isinstance(n_electrons, bool) or not isinstance(n_electrons, int) or n_electrons <= 0:
        raise ValueError("n_electrons must be a positive integer")
    return (
        -_finite(delta_g_red_eV, "delta_g_red_eV") / n_electrons
        - _finite(absolute_reference_potential_V, "absolute_reference_potential_V")
    )


def relative_reduction_potential_V(
    target_delta_g_red_eV: float,
    target_n_electrons: int,
    reference_delta_g_red_eV: float,
    reference_n_electrons: int,
    reference_experimental_potential_V: float,
) -> float:
    """Apply E_t = E_ref - dG_t/n_t + dG_ref/n_ref.

    Energies are in eV per molecular event, so division by electron count has
    the numerical unit V.  This function implements only the declared relative
    reduction convention; it does not assume an absolute electrode constant.
    """
    for value, name in (
        (target_n_electrons, "target_n_electrons"),
        (reference_n_electrons, "reference_n_electrons"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    return (
        _finite(reference_experimental_potential_V, "reference_experimental_potential_V")
        - _finite(target_delta_g_red_eV, "target_delta_g_red_eV") / target_n_electrons
        + _finite(reference_delta_g_red_eV, "reference_delta_g_red_eV") / reference_n_electrons
    )
