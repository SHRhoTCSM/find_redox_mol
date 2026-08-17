#!/usr/bin/env python3
"""Pure thermochemistry helpers used by validation and future frequency stages.

This module deliberately does not manufacture Hessian/RRHO data.  It only
implements definition-level operations that can be unit-tested independently:
1 atm -> 1 M standard-state corrections, conformer Gibbs ensembles, and the
project's imaginary-frequency triage policy.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Sequence


R_KCAL_MOL_K = 1.98720425864083e-3
R_L_ATM_MOL_K = 0.082057366080960
KCAL_MOL_PER_EV = 23.060547830619
KB_HARTREE_PER_K = 3.166811563e-6
PLANCK_J_S = 6.62607015e-34
KB_J_K = 1.380649e-23
LIGHT_CM_S = 2.99792458e10
HC_OVER_K_CM_K = 1.4387768775039338
QRRHO_IMPLEMENTATION_ID = "project_grimme_entropy_postprocessor_v1"


def standard_state_correction_kcal_mol(
    temperature_K: float = 298.15,
    concentration_mol_L: float = 1.0,
    pressure_atm: float = 1.0,
) -> float:
    """Return G(1 M)-G(ideal gas at pressure) per molecular species."""
    if temperature_K <= 0 or concentration_mol_L <= 0 or pressure_atm <= 0:
        raise ValueError("temperature, concentration, and pressure must be positive")
    volume_ratio = concentration_mol_L * R_L_ATM_MOL_K * temperature_K / pressure_atm
    return R_KCAL_MOL_K * temperature_K * math.log(volume_ratio)


def reaction_standard_state_correction_eV(
    delta_molecularity: int,
    temperature_K: float = 298.15,
    concentration_mol_L: float = 1.0,
    pressure_atm: float = 1.0,
) -> float:
    """Return the reaction correction for Δν=sum(products)-sum(reactants)."""
    per_species = standard_state_correction_kcal_mol(
        temperature_K, concentration_mol_L, pressure_atm
    )
    return float(delta_molecularity) * per_species / KCAL_MOL_PER_EV


def conformer_ensemble_free_energy_eV(
    free_energies_eV: Sequence[float],
    degeneracies: Sequence[float] | None = None,
    temperature_K: float = 298.15,
) -> float:
    """Return ``-RT ln(sum_i g_i exp(-G_i/RT))`` using a stable energy shift."""
    if not free_energies_eV:
        raise ValueError("at least one conformer free energy is required")
    if temperature_K <= 0:
        raise ValueError("temperature_K must be positive")
    energies = [float(value) for value in free_energies_eV]
    weights = [1.0] * len(energies) if degeneracies is None else [float(v) for v in degeneracies]
    if len(weights) != len(energies) or any(value <= 0 for value in weights):
        raise ValueError("degeneracies must be positive and match the energy list")
    if not all(math.isfinite(value) for value in energies + weights):
        raise ValueError("energies and degeneracies must be finite")
    kbt_eV = R_KCAL_MOL_K * temperature_K / KCAL_MOL_PER_EV
    minimum = min(energies)
    partition = sum(
        degeneracy * math.exp(-(energy - minimum) / kbt_eV)
        for energy, degeneracy in zip(energies, weights)
    )
    return minimum - kbt_eV * math.log(partition)


def classify_imaginary_frequencies(frequencies_cm1: Iterable[float]) -> str:
    """Classify a stationary point using the documented 20/50 cm-1 thresholds."""
    imaginary_magnitudes = [-float(value) for value in frequencies_cm1 if float(value) < 0]
    if not imaginary_magnitudes:
        return "minimum"
    largest = max(imaginary_magnitudes)
    if largest < 20.0:
        return "warning_floppy_or_numerical"
    if largest <= 50.0:
        return "reoptimize"
    return "fail_not_minimum"


def grimme_qrrho_correction_hartree(
    rrho_g_minus_e_hartree: float,
    frequencies_cm1: Sequence[float],
    temperature_K: float,
    reference_frequency_cm1: float,
    alpha: float,
    state_isotropic_rotor_inertia_kg_m2: float,
    numerical_frequency_cutoff_cm1: float,
) -> Dict[str, Any]:
    """Apply the Grimme entropy interpolation to an RRHO G-E correction.

    The caller must provide an RRHO correction computed from the same frequency
    list after excluding modes below ``numerical_frequency_cutoff_cm1``.  Its
    harmonic ZPE/enthalpy is retained. Only each included positive mode's
    harmonic-oscillator entropy is blended with the free-rotor entropy, using
    ``w=1/(1+(reference_frequency/frequency)**alpha)`` and the capped effective
    rotor inertia from Grimme's quasi-RRHO model. The molecular rotor inertia
    is the state-specific ORCA convention, ``trace(I_principal)/3``, supplied
    by the caller from the actual optimized geometry. A fixed/manual inertia
    is not accepted by the canonical stage-5 path.
    """
    if temperature_K <= 0:
        raise ValueError("temperature_K must be positive")
    if (
        reference_frequency_cm1 <= 0
        or alpha <= 0
        or state_isotropic_rotor_inertia_kg_m2 <= 0
        or numerical_frequency_cutoff_cm1 <= 0
    ):
        raise ValueError(
            "qRRHO reference frequency, alpha, state rotor inertia, and numerical cutoff "
            "must be positive"
        )
    if not math.isfinite(float(rrho_g_minus_e_hartree)):
        raise ValueError("qRRHO base RRHO correction must be finite")

    mode_records = []
    excluded_mode_records = []
    entropy_change_hartree_per_K = 0.0
    for mode_index, raw_frequency in enumerate(frequencies_cm1):
        frequency = float(raw_frequency)
        if not math.isfinite(frequency) or frequency <= 0:
            raise ValueError("qRRHO requires finite, strictly positive frequencies")
        if frequency < float(numerical_frequency_cutoff_cm1):
            excluded_mode_records.append(
                {
                    "mode_index": mode_index,
                    "frequency_cm1": frequency,
                    "reason": "below_numerical_frequency_cutoff",
                }
            )
            continue
        x = HC_OVER_K_CM_K * frequency / float(temperature_K)
        if x > 700.0:
            s_ho_over_k = 0.0
        else:
            s_ho_over_k = x / math.expm1(x) - math.log1p(-math.exp(-x))

        frequency_hz = LIGHT_CM_S * frequency
        mode_inertia = PLANCK_J_S / (8.0 * math.pi**2 * frequency_hz)
        effective_inertia = (
            mode_inertia * state_isotropic_rotor_inertia_kg_m2
            / (mode_inertia + state_isotropic_rotor_inertia_kg_m2)
        )
        rotor_argument = (
            8.0
            * math.pi**3
            * effective_inertia
            * KB_J_K
            * float(temperature_K)
            / PLANCK_J_S**2
        )
        s_rotor_over_k = 0.5 + 0.5 * math.log(rotor_argument)
        weight = 1.0 / (
            1.0 + (float(reference_frequency_cm1) / frequency) ** float(alpha)
        )
        s_qrrho_over_k = weight * s_ho_over_k + (1.0 - weight) * s_rotor_over_k
        delta_s = KB_HARTREE_PER_K * (s_qrrho_over_k - s_ho_over_k)
        entropy_change_hartree_per_K += delta_s
        mode_records.append(
            {
                "mode_index": mode_index,
                "frequency_cm1": frequency,
                "weight_harmonic": weight,
                "harmonic_entropy_over_kB": s_ho_over_k,
                "free_rotor_entropy_over_kB": s_rotor_over_k,
                "qrrho_entropy_over_kB": s_qrrho_over_k,
                "mode_inertia_kg_m2": mode_inertia,
                "effective_inertia_kg_m2": effective_inertia,
            }
        )

    qrrho = float(rrho_g_minus_e_hartree) - float(temperature_K) * entropy_change_hartree_per_K
    return {
        "model": "orca6_grimme_entropy_interpolation",
        "implementation_id": QRRHO_IMPLEMENTATION_ID,
        "qrrho_g_minus_e_hartree": qrrho,
        "cutoff_filtered_rrho_g_minus_e_hartree": float(rrho_g_minus_e_hartree),
        "entropy_change_qrrho_minus_rrho_hartree_per_K": entropy_change_hartree_per_K,
        "reference_frequency_cm1": float(reference_frequency_cm1),
        "alpha": float(alpha),
        "state_isotropic_rotor_inertia_kg_m2": float(
            state_isotropic_rotor_inertia_kg_m2
        ),
        "rotor_inertia_definition": "trace_principal_moments_over_3",
        "numerical_frequency_cutoff_cm1": float(numerical_frequency_cutoff_cm1),
        "cutoff_policy": "exclude_modes_below_cutoff_from_rrho_base_and_qrrho_interpolation",
        "enthalpy_and_zpe_treatment": "retained_from_cutoff_filtered_rrho_base",
        "mode_records": mode_records,
        "excluded_mode_records": excluded_mode_records,
    }
