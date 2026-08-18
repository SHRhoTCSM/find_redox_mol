#!/usr/bin/env python3
"""Basis-generic radical localization analysis for converged PySCF states.

The analysis is deliberately fragment-name agnostic.  It uses the atom mapping
already carried by the redox pipeline, standard symmetric Loewdin populations,
and the majority-spin frontier orbital(s).  A PySCF meta-Loewdin population is
also reported as a cross-check, but it never replaces the standard-Loewdin
primary assignment.  If fragment metadata is absent, a covalent-connectivity
fallback is used; alkali cations remain singleton fragments because their
coordination contacts are not covalent bonds.

The public :func:`analyze_converged_radical` entry point is intended to be
called directly from stage 4 while its final single-point ``mf`` object is
still in memory.  The standalone ``analyze_radical_state.py`` wrapper uses the
same function when post-processing an existing stage-4 artifact.
"""

from __future__ import annotations

import html
import math
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


LOWDIN_EIGENVALUE_CUTOFF = 1.0e-10
META_LOWDIN_PRE_ORTH_METHOD = "ANO"
DEFAULT_LOCALIZATION_THRESHOLD = 0.55
DEFAULT_LOCALIZATION_MARGIN = 0.15


def _cpu_array(value: Any) -> np.ndarray:
    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value)


def _spin_array(value: Any) -> np.ndarray:
    """Copy a two-channel CPU/GPU tuple or array to one NumPy array."""
    if isinstance(value, (tuple, list)):
        return np.stack([_cpu_array(channel) for channel in value], axis=0)
    return _cpu_array(value)


def _json_scalar(value: Any) -> Any:
    """Return a stable JSON scalar for user- or NumPy-supplied identifiers."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def hill_formula(elements: Sequence[str]) -> str:
    """Return a Hill-system formula without relying on a molecule-name table."""
    counts = Counter(str(element) for element in elements)
    order: List[str] = []
    if "C" in counts:
        order.append("C")
        if "H" in counts:
            order.append("H")
    order.extend(sorted(element for element in counts if element not in order))
    return "".join(
        element + (str(counts[element]) if counts[element] != 1 else "")
        for element in order
    )


def symmetric_lowdin_sqrt(
    overlap: np.ndarray,
    *,
    eigenvalue_cutoff: float = LOWDIN_EIGENVALUE_CUTOFF,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Return ``S**(1/2)`` used by standard symmetric Loewdin populations.

    For AO density ``D``, the orthonormal-basis density is
    ``S**(1/2) D S**(1/2)``.  For an AO MO coefficient ``c``, the corresponding
    coefficient is ``S**(1/2) c``.  Rejecting a near-singular overlap is safer
    than silently producing basis-dependent nonsense for a diffuse cluster.
    """
    matrix = np.asarray(overlap)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"AO overlap must be a square matrix; got {matrix.shape}.")
    hermitian = 0.5 * (matrix + matrix.conj().T)
    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
    minimum = float(np.min(eigenvalues))
    maximum = float(np.max(eigenvalues))
    if not math.isfinite(minimum) or minimum <= float(eigenvalue_cutoff):
        raise RuntimeError(
            "Standard Loewdin analysis requires a positive-definite AO overlap; "
            f"minimum eigenvalue={minimum:.3e}, cutoff={eigenvalue_cutoff:.3e}."
        )
    root = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.conj().T
    return root, {
        "minimum_overlap_eigenvalue": minimum,
        "maximum_overlap_eigenvalue": maximum,
        "overlap_condition_number": maximum / minimum,
        "eigenvalue_cutoff": float(eigenvalue_cutoff),
    }


def _connected_components(natm: int, bonds: Sequence[Tuple[int, int]]) -> List[List[int]]:
    adjacency = [set() for _ in range(int(natm))]
    for left, right in bonds:
        adjacency[int(left)].add(int(right))
        adjacency[int(right)].add(int(left))
    components: List[List[int]] = []
    visited = set()
    for start in range(int(natm)):
        if start in visited:
            continue
        queue = deque([start])
        component: List[int] = []
        while queue:
            atom = queue.popleft()
            if atom in visited:
                continue
            visited.add(atom)
            component.append(atom)
            queue.extend(sorted(adjacency[atom] - visited))
        components.append(sorted(component))
    return components


def prepare_analysis_fragments(
    elements: Sequence[str],
    xyz_angstrom: np.ndarray,
    fragments: Optional[Sequence[Mapping[str, Any]]],
) -> Tuple[List[Dict[str, Any]], List[str], str]:
    """Validate supplied fragments and complete any missing atom ownership.

    Stage-1/2 fragment metadata is preferred because it preserves stable IDs
    across geometries.  Connectivity inference is only a fallback and is
    recorded in provenance.  Overlapping supplied fragments are rejected:
    double-counting an atom would make radical localization uninterpretable.
    """
    natm = len(elements)
    warnings: List[str] = []
    prepared: List[Dict[str, Any]] = []
    owner: Dict[int, int] = {}
    fragment_id_keys = set()

    if fragments:
        for position, raw in enumerate(fragments):
            indices = sorted(set(int(index) for index in raw.get("atom_indices", [])))
            if not indices:
                warnings.append(f"Supplied fragment {position} has no atoms and was skipped.")
                continue
            for atom_index in indices:
                if not 0 <= atom_index < natm:
                    raise ValueError(
                        f"Fragment {position} has out-of-range atom index {atom_index}."
                    )
                if atom_index in owner:
                    raise ValueError(
                        f"Atom {atom_index} occurs in supplied fragments "
                        f"{owner[atom_index]} and {position}."
                    )
                owner[atom_index] = position
            fragment_elements = [str(elements[index]) for index in indices]
            formula = str(raw.get("formula") or hill_formula(fragment_elements))
            name = str(raw.get("name") or raw.get("fragment_name") or formula)
            fragment_id = _json_scalar(raw.get("fragment_id", position))
            # The classifier deliberately uses string lookup keys so JSON IDs
            # round-trip reliably.  Reject e.g. integer 1 plus string "1"
            # instead of silently merging their populations.
            fragment_id_key = str(fragment_id)
            if fragment_id_key in fragment_id_keys:
                raise ValueError(
                    f"Fragment ID collision after JSON/string normalization: "
                    f"{fragment_id!r}."
                )
            fragment_id_keys.add(fragment_id_key)
            prepared.append(
                {
                    "fragment_id": fragment_id,
                    "name": name,
                    "formula": formula,
                    "atom_indices": indices,
                    "source": "supplied_metadata",
                }
            )

    missing = sorted(set(range(natm)) - set(owner))
    if missing:
        # Reuse the pipeline's covalent-bond contract.  Li/Na/K coordination is
        # excluded there, so those ions naturally become singleton fragments.
        from redox_common import detect_covalent_bonds

        all_bonds = detect_covalent_bonds(elements, np.asarray(xyz_angstrom, dtype=float))
        missing_set = set(missing)
        missing_bonds = [
            (left, right)
            for left, right in all_bonds
            if left in missing_set and right in missing_set
        ]
        # Components must be calculated in the original atom-index space.
        adjacency = {index: set() for index in missing}
        for left, right in missing_bonds:
            adjacency[left].add(right)
            adjacency[right].add(left)
        inferred_components: List[List[int]] = []
        visited = set()
        for start in missing:
            if start in visited:
                continue
            queue = deque([start])
            component: List[int] = []
            while queue:
                atom = queue.popleft()
                if atom in visited:
                    continue
                visited.add(atom)
                component.append(atom)
                queue.extend(sorted(adjacency[atom] - visited))
            inferred_components.append(sorted(component))

        next_position = len(prepared)
        for offset, indices in enumerate(inferred_components):
            formula = hill_formula([str(elements[index]) for index in indices])
            fragment_id = f"auto_{next_position + offset}"
            if fragment_id in fragment_id_keys:
                raise ValueError(
                    f"Automatically generated fragment ID collides with supplied ID: "
                    f"{fragment_id!r}."
                )
            fragment_id_keys.add(fragment_id)
            prepared.append(
                {
                    "fragment_id": fragment_id,
                    "name": formula,
                    "formula": formula,
                    "atom_indices": indices,
                    "source": "covalent_connectivity_fallback",
                }
            )
        warnings.append(
            f"Covalent connectivity supplied ownership for {len(missing)} missing atoms."
        )

    source = (
        "supplied_metadata"
        if prepared and all(item["source"] == "supplied_metadata" for item in prepared)
        else (
            "covalent_connectivity_fallback"
            if prepared and all(
                item["source"] == "covalent_connectivity_fallback" for item in prepared
            )
            else "supplied_metadata_plus_connectivity_completion"
        )
    )
    return prepared, warnings, source


def _unrestricted_channels(mf) -> List[Dict[str, Any]]:
    coefficients = _spin_array(mf.mo_coeff)
    occupations = _spin_array(mf.mo_occ)
    energies = _spin_array(mf.mo_energy)
    if coefficients.ndim != 3 or coefficients.shape[0] != 2:
        raise ValueError(
            "Radical SOMO analysis requires unrestricted MO coefficients with "
            f"shape (2, nao, nmo); got {coefficients.shape}."
        )
    if occupations.ndim != 2 or occupations.shape[0] != 2:
        raise ValueError(
            "Radical SOMO analysis requires unrestricted occupations with "
            f"shape (2, nmo); got {occupations.shape}."
        )
    if energies.ndim != 2 or energies.shape[0] != 2:
        raise ValueError(
            "Radical SOMO analysis requires unrestricted MO energies with "
            f"shape (2, nmo); got {energies.shape}."
        )
    return [
        {
            "label": label,
            "coefficient": coefficients[channel],
            "occupation": occupations[channel],
            "energy": energies[channel],
        }
        for channel, label in enumerate(("alpha", "beta"))
    ]


def _atom_values(mol, matrix_diagonal: np.ndarray) -> np.ndarray:
    values = np.zeros(int(mol.natm), dtype=float)
    diagonal = np.asarray(matrix_diagonal)
    for atom_index, (_, _, ao_start, ao_stop) in enumerate(mol.aoslice_by_atom()):
        values[atom_index] = float(np.sum(diagonal[ao_start:ao_stop]).real)
    return values


def _aggregate_fragment_values(
    values: np.ndarray,
    fragments: Sequence[Mapping[str, Any]],
    *,
    signed_spin: bool,
    expected_spin: float = 1.0,
) -> List[Dict[str, Any]]:
    array = np.asarray(values, dtype=float)
    total = float(np.sum(array))
    absolute_total = float(np.sum(np.abs(array)))
    sign = 1.0 if expected_spin >= 0.0 else -1.0
    aligned_positive_total = float(np.sum(np.clip(sign * array, 0.0, None)))
    records: List[Dict[str, Any]] = []
    for fragment in fragments:
        indices = [int(index) for index in fragment["atom_indices"]]
        value = float(sum(array[index] for index in indices))
        record: Dict[str, Any] = {
            "fragment_id": _json_scalar(fragment["fragment_id"]),
            "name": str(fragment["name"]),
            "formula": str(fragment["formula"]),
            "atom_indices": indices,
            "population": value,
        }
        if signed_spin:
            record.update(
                {
                    "fraction_of_expected_spin": (
                        value / float(expected_spin)
                        if abs(float(expected_spin)) > 1.0e-14
                        else None
                    ),
                    "absolute_population_fraction": (
                        abs(value) / absolute_total if absolute_total > 0.0 else None
                    ),
                    "aligned_positive_fraction": (
                        max(sign * value, 0.0) / aligned_positive_total
                        if aligned_positive_total > 0.0
                        else None
                    ),
                }
            )
        else:
            record["normalized_population"] = value / total if total > 0.0 else None
        records.append(record)
    return records


def lowdin_radical_populations(
    mf,
    fragments: Sequence[Mapping[str, Any]],
    *,
    eigenvalue_cutoff: float = LOWDIN_EIGENVALUE_CUTOFF,
) -> Dict[str, Any]:
    """Compute standard Loewdin atomic/fragment spin and SOMO populations."""
    if not bool(getattr(mf, "converged", False)):
        raise RuntimeError("Radical analysis requires a converged SCF object.")

    density = _spin_array(mf.make_rdm1())
    if density.ndim != 3 or density.shape[0] != 2:
        raise ValueError(
            "Loewdin spin analysis requires alpha/beta density matrices with "
            f"shape (2, nao, nao); got {density.shape}."
        )
    overlap = _cpu_array(mf.mol.intor_symmetric("int1e_ovlp"))
    overlap_sqrt, overlap_diagnostics = symmetric_lowdin_sqrt(
        overlap, eigenvalue_cutoff=eigenvalue_cutoff
    )
    spin_density_ao = np.asarray(density[0]) - np.asarray(density[1])
    spin_density_lowdin = overlap_sqrt @ spin_density_ao @ overlap_sqrt
    atomic_spin = _atom_values(mf.mol, np.diag(spin_density_lowdin))
    expected_spin = float(np.einsum("ij,ji->", spin_density_ao, overlap).real)
    atomic_spin_sum = float(np.sum(atomic_spin))
    declared_spin = float(getattr(mf.mol, "spin", expected_spin))
    if abs(expected_spin - declared_spin) > 1.0e-5:
        raise RuntimeError(
            "Alpha/beta density trace is inconsistent with the declared target spin: "
            f"Tr[(D_alpha-D_beta)S]={expected_spin:.8f}, mol.spin={declared_spin:.8f}."
        )
    if abs(atomic_spin_sum - expected_spin) > 1.0e-8:
        raise RuntimeError(
            "Standard Loewdin atomic populations do not conserve the AO spin trace: "
            f"atoms={atomic_spin_sum:.8f}, AO trace={expected_spin:.8f}."
        )

    atoms = [
        {
            "atom_index": int(index),
            "element": str(mf.mol.atom_symbol(index)),
            "population": float(value),
            "fraction_of_expected_spin": (
                float(value / expected_spin) if abs(expected_spin) > 1.0e-14 else None
            ),
        }
        for index, value in enumerate(atomic_spin)
    ]
    fragment_spin = _aggregate_fragment_values(
        atomic_spin, fragments, signed_spin=True, expected_spin=expected_spin
    )

    channels = _unrestricted_channels(mf)
    electron_counts = [float(np.sum(channel["occupation"])) for channel in channels]
    majority_channel_index = 0 if electron_counts[0] >= electron_counts[1] else 1
    minority_channel_index = 1 - majority_channel_index
    n_excess = int(round(abs(electron_counts[0] - electron_counts[1])))
    if n_excess <= 0:
        somo_indices: List[int] = []
    else:
        occupied = np.where(
            channels[majority_channel_index]["occupation"] > 1.0e-8
        )[0]
        if occupied.size < n_excess:
            raise RuntimeError(
                f"Cannot select {n_excess} majority-spin SOMO(s) from "
                f"{occupied.size} occupied orbitals."
            )
        somo_indices = [int(index) for index in occupied[-n_excess:]]

    somo_orbitals: List[Dict[str, Any]] = []
    somo_atom_sum = np.zeros(int(mf.mol.natm), dtype=float)
    majority = channels[majority_channel_index]
    for mo_index in somo_indices:
        coefficient = np.asarray(majority["coefficient"][:, mo_index])
        coefficient_lowdin = overlap_sqrt @ coefficient
        ao_population = np.abs(coefficient_lowdin) ** 2
        atom_population = _atom_values(mf.mol, ao_population)
        somo_atom_sum += atom_population
        total = float(np.sum(atom_population))
        if abs(total - 1.0) > 1.0e-6:
            raise RuntimeError(
                f"Standard Loewdin SOMO population is not normalized for {majority['label']} "
                f"MO {mo_index}: sum={total:.8f}."
            )
        somo_orbitals.append(
            {
                "channel": str(majority["label"]),
                "mo_index": int(mo_index),
                "energy_hartree": float(majority["energy"][mo_index]),
                "occupation": float(majority["occupation"][mo_index]),
                "population_sum": total,
                "atom_populations": [
                    {
                        "atom_index": int(atom_index),
                        "element": str(mf.mol.atom_symbol(atom_index)),
                        "population": float(value),
                        "normalized_population": (
                            float(value / total) if total > 0.0 else None
                        ),
                    }
                    for atom_index, value in enumerate(atom_population)
                ],
                "fragment_populations": _aggregate_fragment_values(
                    atom_population, fragments, signed_spin=False
                ),
            }
        )

    somo_set_fragments = _aggregate_fragment_values(
        somo_atom_sum, fragments, signed_spin=False
    )
    return {
        "method": "standard_symmetric_lowdin",
        "ao_transform": "S^(1/2) D_spin S^(1/2); c_lowdin = S^(1/2) c_AO",
        "not_meta_lowdin": True,
        "overlap_diagnostics": overlap_diagnostics,
        "expected_spin_trace_from_ao_density": expected_spin,
        "declared_mol_spin": declared_spin,
        "atomic_spin_population_sum": atomic_spin_sum,
        "spin_trace_absolute_error": abs(atomic_spin_sum - expected_spin),
        "atomic_spin_populations": atoms,
        "fragment_spin_populations": fragment_spin,
        "somo_definition": (
            "highest occupied majority-spin canonical UKS orbital(s), with count "
            "equal to |N_alpha-N_beta|; spin density remains the primary radical metric"
        ),
        "majority_spin_channel": str(majority["label"]),
        "minority_spin_channel": str(channels[minority_channel_index]["label"]),
        "electron_counts_by_channel": {
            "alpha": electron_counts[0],
            "beta": electron_counts[1],
        },
        "somo_count": len(somo_orbitals),
        "somo_orbitals": somo_orbitals,
        "somo_set_fragment_populations": somo_set_fragments,
    }


def meta_lowdin_radical_populations(
    mf,
    fragments: Sequence[Mapping[str, Any]],
    *,
    pre_orth_method: str = META_LOWDIN_PRE_ORTH_METHOD,
    orthogonalization_coefficients: Optional[np.ndarray] = None,
    primary_population_analysis: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute PySCF meta-Loewdin spin and SOMO populations as a cross-check.

    PySCF defines the meta-Loewdin orthogonal AOs as ``chi_meta = chi_AO C``.
    Consequently, an AO density and an AO MO coefficient are transformed with
    ``C_inv = C^H S`` as ``C_inv D C_inv^H`` and ``C_inv c`` respectively.
    ``orthogonalization_coefficients`` exists only to make this numerical
    contract unit-testable without constructing a full PySCF molecule.
    """
    if not bool(getattr(mf, "converged", False)):
        raise RuntimeError("Radical analysis requires a converged SCF object.")

    density = _spin_array(mf.make_rdm1())
    if density.ndim != 3 or density.shape[0] != 2:
        raise ValueError(
            "Meta-Loewdin spin analysis requires alpha/beta density matrices with "
            f"shape (2, nao, nao); got {density.shape}."
        )
    overlap = _cpu_array(mf.mol.intor_symmetric("int1e_ovlp"))
    pyscf_version: Optional[str] = None
    coefficients_source = "caller_supplied_for_numerical_contract_test"
    if orthogonalization_coefficients is None:
        import pyscf
        from pyscf.lo import orth

        pyscf_version = str(getattr(pyscf, "__version__", "unknown"))
        orthogonalization_coefficients = orth.orth_ao(
            mf.mol,
            "meta_lowdin",
            pre_orth_ao=str(pre_orth_method),
            s=overlap,
        )
        coefficients_source = "pyscf.lo.orth.orth_ao"
    orth_coeff = _cpu_array(orthogonalization_coefficients)
    if orth_coeff.shape != overlap.shape:
        raise RuntimeError(
            "Meta-Loewdin atom populations require one orthogonal AO per input AO; "
            f"orthogonalization shape={orth_coeff.shape}, overlap shape={overlap.shape}."
        )
    orthonormality = orth_coeff.conj().T @ overlap @ orth_coeff
    identity = np.eye(orthonormality.shape[0], dtype=orthonormality.dtype)
    maximum_orthonormality_error = float(
        np.max(np.abs(orthonormality - identity))
    )
    if (
        not math.isfinite(maximum_orthonormality_error)
        or maximum_orthonormality_error > 1.0e-7
    ):
        raise RuntimeError(
            "PySCF meta-Loewdin AOs are not sufficiently orthonormal for population "
            f"analysis; max|C^H S C-I|={maximum_orthonormality_error:.3e}."
        )

    ao_to_meta = orth_coeff.conj().T @ overlap
    spin_density_ao = np.asarray(density[0]) - np.asarray(density[1])
    spin_density_meta = ao_to_meta @ spin_density_ao @ ao_to_meta.conj().T
    atomic_spin = _atom_values(mf.mol, np.diag(spin_density_meta))
    expected_spin = float(np.einsum("ij,ji->", spin_density_ao, overlap).real)
    atomic_spin_sum = float(np.sum(atomic_spin))
    declared_spin = float(getattr(mf.mol, "spin", expected_spin))
    if abs(expected_spin - declared_spin) > 1.0e-5:
        raise RuntimeError(
            "Alpha/beta density trace is inconsistent with the declared target spin: "
            f"Tr[(D_alpha-D_beta)S]={expected_spin:.8f}, mol.spin={declared_spin:.8f}."
        )
    if abs(atomic_spin_sum - expected_spin) > 1.0e-8:
        raise RuntimeError(
            "Meta-Loewdin atomic populations do not conserve the AO spin trace: "
            f"atoms={atomic_spin_sum:.8f}, AO trace={expected_spin:.8f}."
        )

    atoms = [
        {
            "atom_index": int(index),
            "element": str(mf.mol.atom_symbol(index)),
            "population": float(value),
            "fraction_of_expected_spin": (
                float(value / expected_spin) if abs(expected_spin) > 1.0e-14 else None
            ),
        }
        for index, value in enumerate(atomic_spin)
    ]
    fragment_spin = _aggregate_fragment_values(
        atomic_spin, fragments, signed_spin=True, expected_spin=expected_spin
    )

    channels = _unrestricted_channels(mf)
    electron_counts = [float(np.sum(channel["occupation"])) for channel in channels]
    majority_channel_index = 0 if electron_counts[0] >= electron_counts[1] else 1
    minority_channel_index = 1 - majority_channel_index
    n_excess = int(round(abs(electron_counts[0] - electron_counts[1])))
    if primary_population_analysis is not None:
        primary_orbitals = list(
            primary_population_analysis.get("somo_orbitals", [])
        )
        primary_channel = primary_population_analysis.get("majority_spin_channel")
        if primary_channel != channels[majority_channel_index]["label"]:
            raise RuntimeError(
                "Primary standard-Loewdin and meta-Loewdin majority-spin channels "
                f"differ: primary={primary_channel!r}, current="
                f"{channels[majority_channel_index]['label']!r}."
            )
        somo_indices = [int(orbital["mo_index"]) for orbital in primary_orbitals]
        if any(
            orbital.get("channel") != primary_channel
            for orbital in primary_orbitals
        ):
            raise RuntimeError(
                "Primary standard-Loewdin SOMO records contain a channel other "
                "than their declared majority-spin channel."
            )
        if len(somo_indices) != int(primary_population_analysis.get("somo_count", -1)):
            raise RuntimeError(
                "Primary standard-Loewdin SOMO count does not match its orbital list."
            )
        if len(somo_indices) != n_excess:
            raise RuntimeError(
                "Primary standard-Loewdin SOMO count is inconsistent with "
                f"|N_alpha-N_beta|: SOMOs={len(somo_indices)}, excess={n_excess}."
            )
        somo_selection_source = (
            "exact_channel_and_mo_indices_from_standard_symmetric_lowdin_primary"
        )
    elif n_excess <= 0:
        somo_indices = []
        somo_selection_source = "derived_from_current_majority_spin_occupations"
    else:
        occupied = np.where(
            channels[majority_channel_index]["occupation"] > 1.0e-8
        )[0]
        if occupied.size < n_excess:
            raise RuntimeError(
                f"Cannot select {n_excess} majority-spin SOMO(s) from "
                f"{occupied.size} occupied orbitals."
            )
        somo_indices = [int(index) for index in occupied[-n_excess:]]
        somo_selection_source = "derived_from_current_majority_spin_occupations"

    somo_orbitals: List[Dict[str, Any]] = []
    somo_atom_sum = np.zeros(int(mf.mol.natm), dtype=float)
    majority = channels[majority_channel_index]
    for mo_index in somo_indices:
        coefficient = np.asarray(majority["coefficient"][:, mo_index])
        coefficient_meta = ao_to_meta @ coefficient
        ao_population = np.abs(coefficient_meta) ** 2
        atom_population = _atom_values(mf.mol, ao_population)
        somo_atom_sum += atom_population
        total = float(np.sum(atom_population))
        if abs(total - 1.0) > 1.0e-6:
            raise RuntimeError(
                f"Meta-Loewdin SOMO population is not normalized for "
                f"{majority['label']} MO {mo_index}: sum={total:.8f}."
            )
        somo_orbitals.append(
            {
                "channel": str(majority["label"]),
                "mo_index": int(mo_index),
                "energy_hartree": float(majority["energy"][mo_index]),
                "occupation": float(majority["occupation"][mo_index]),
                "population_sum": total,
                "atom_populations": [
                    {
                        "atom_index": int(atom_index),
                        "element": str(mf.mol.atom_symbol(atom_index)),
                        "population": float(value),
                        "normalized_population": (
                            float(value / total) if total > 0.0 else None
                        ),
                    }
                    for atom_index, value in enumerate(atom_population)
                ],
                "fragment_populations": _aggregate_fragment_values(
                    atom_population, fragments, signed_spin=False
                ),
            }
        )

    somo_set_fragments = _aggregate_fragment_values(
        somo_atom_sum, fragments, signed_spin=False
    )
    return {
        "method": "pyscf_meta_lowdin",
        "role": "crosscheck_only_standard_symmetric_lowdin_remains_primary",
        "implementation": coefficients_source,
        "pyscf_version": pyscf_version,
        "pre_orthogonalization_method": str(pre_orth_method),
        "ao_transform": "C_meta^H S D_spin S C_meta; c_meta = C_meta^H S c_AO",
        "orthogonalization_diagnostics": {
            "maximum_abs_Cdagger_S_C_minus_I": maximum_orthonormality_error,
            "coefficient_shape": [int(value) for value in orth_coeff.shape],
        },
        "expected_spin_trace_from_ao_density": expected_spin,
        "declared_mol_spin": declared_spin,
        "atomic_spin_population_sum": atomic_spin_sum,
        "spin_trace_absolute_error": abs(atomic_spin_sum - expected_spin),
        "atomic_spin_populations": atoms,
        "fragment_spin_populations": fragment_spin,
        "somo_definition": (
            "same canonical majority-spin SOMO set used by the primary standard-"
            "Loewdin analysis, repartitioned in PySCF meta-Loewdin AOs"
            if primary_population_analysis is not None
            else "canonical majority-spin SOMO set repartitioned in PySCF meta-Loewdin AOs"
        ),
        "somo_selection_source": somo_selection_source,
        "majority_spin_channel": str(majority["label"]),
        "minority_spin_channel": str(channels[minority_channel_index]["label"]),
        "electron_counts_by_channel": {
            "alpha": electron_counts[0],
            "beta": electron_counts[1],
        },
        "somo_count": len(somo_orbitals),
        "somo_orbitals": somo_orbitals,
        "somo_set_fragment_populations": somo_set_fragments,
    }


def classify_radical_fragment(
    population_analysis: Mapping[str, Any],
    *,
    localization_threshold: float = DEFAULT_LOCALIZATION_THRESHOLD,
    margin_threshold: float = DEFAULT_LOCALIZATION_MARGIN,
) -> Dict[str, Any]:
    """Classify localization using independent spin-density and SOMO rankings."""
    if not 0.0 < float(localization_threshold) <= 1.0:
        raise ValueError("localization_threshold must lie in (0, 1].")
    if not 0.0 <= float(margin_threshold) <= 1.0:
        raise ValueError("margin_threshold must lie in [0, 1].")
    spin_records = list(population_analysis.get("fragment_spin_populations", []))
    somo_records = list(population_analysis.get("somo_set_fragment_populations", []))
    if not spin_records:
        return {
            "classification": "unavailable",
            "reason": "No fragment spin populations were available.",
            "dominant_radical_fragment": None,
        }
    if not somo_records:
        ranked_spin = sorted(
            spin_records,
            key=lambda record: float(record.get("aligned_positive_fraction") or 0.0),
            reverse=True,
        )
        dominant = dict(ranked_spin[0])
        return {
            "classification": "spin_only_somo_unavailable",
            "reason": "No unpaired majority-spin SOMO was identifiable.",
            "dominant_radical_fragment": dominant,
            "confidence": float(dominant.get("aligned_positive_fraction") or 0.0),
        }

    spin_by_id = {
        str(record["fragment_id"]): float(record.get("aligned_positive_fraction") or 0.0)
        for record in spin_records
    }
    somo_by_id = {
        str(record["fragment_id"]): float(record.get("normalized_population") or 0.0)
        for record in somo_records
    }
    metadata = {str(record["fragment_id"]): record for record in spin_records}
    scores: List[Dict[str, Any]] = []
    for fragment_id in metadata:
        spin_fraction = spin_by_id.get(fragment_id, 0.0)
        somo_fraction = somo_by_id.get(fragment_id, 0.0)
        scores.append(
            {
                "fragment_id": _json_scalar(metadata[fragment_id]["fragment_id"]),
                "name": str(metadata[fragment_id]["name"]),
                "formula": str(metadata[fragment_id]["formula"]),
                "atom_indices": [int(value) for value in metadata[fragment_id]["atom_indices"]],
                "lowdin_aligned_spin_fraction": spin_fraction,
                "somo_population_fraction": somo_fraction,
                "combined_score": 0.5 * (spin_fraction + somo_fraction),
            }
        )
    scores.sort(key=lambda record: float(record["combined_score"]), reverse=True)
    dominant = scores[0]
    runner_up = scores[1] if len(scores) > 1 else None
    combined_margin = float(dominant["combined_score"]) - (
        float(runner_up["combined_score"]) if runner_up else 0.0
    )
    spin_winner = max(scores, key=lambda record: float(record["lowdin_aligned_spin_fraction"]))
    somo_winner = max(scores, key=lambda record: float(record["somo_population_fraction"]))
    metrics_agree = spin_winner["fragment_id"] == somo_winner["fragment_id"]
    both_above = (
        float(dominant["lowdin_aligned_spin_fraction"]) >= float(localization_threshold)
        and float(dominant["somo_population_fraction"]) >= float(localization_threshold)
    )
    if metrics_agree and both_above and combined_margin >= float(margin_threshold):
        classification = "localized"
        reason = "Loewdin spin and SOMO independently identify the same dominant fragment."
    elif float(dominant["combined_score"]) < float(localization_threshold):
        classification = "delocalized"
        reason = "No fragment exceeds the localization threshold in the combined metrics."
    else:
        classification = "ambiguous_or_mixed"
        reason = (
            "Spin and SOMO rankings disagree, a metric is below threshold, or the "
            "dominant-to-runner-up margin is too small."
        )
    confidence = max(0.0, min(1.0, float(dominant["combined_score"])))
    return {
        "classification": classification,
        "reason": reason,
        "dominant_radical_fragment": dominant,
        "runner_up_fragment": runner_up,
        "confidence": confidence,
        "metrics_agree_on_dominant_fragment": bool(metrics_agree),
        "spin_winner_fragment_id": spin_winner["fragment_id"],
        "somo_winner_fragment_id": somo_winner["fragment_id"],
        "dominant_to_runner_up_combined_margin": combined_margin,
        "thresholds": {
            "per_metric_localization_fraction": float(localization_threshold),
            "combined_score_margin": float(margin_threshold),
        },
        "fragment_rankings": scores,
        "interpretation_note": (
            "This is an automated assignment, not proof of an electronic state. "
            "Inspect the cubes when classification is ambiguous or chemistry changes."
        ),
    }


def compare_lowdin_assignments(
    standard_assignment: Mapping[str, Any],
    meta_assignment: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compare primary standard- and cross-check meta-Loewdin assignments."""
    standard_dominant = standard_assignment.get("dominant_radical_fragment") or {}
    meta_dominant = meta_assignment.get("dominant_radical_fragment") or {}
    axes = {
        "dominant_fragment": (
            standard_dominant.get("fragment_id"),
            meta_dominant.get("fragment_id"),
        ),
        "spin_winner": (
            standard_assignment.get("spin_winner_fragment_id"),
            meta_assignment.get("spin_winner_fragment_id"),
        ),
        "somo_winner": (
            standard_assignment.get("somo_winner_fragment_id"),
            meta_assignment.get("somo_winner_fragment_id"),
        ),
    }
    comparisons: Dict[str, Optional[bool]] = {}
    disagreements: List[str] = []
    for name, (standard_id, meta_id) in axes.items():
        if standard_id is None or meta_id is None:
            comparisons[name] = None
        else:
            agrees = str(standard_id) == str(meta_id)
            comparisons[name] = agrees
            if not agrees:
                disagreements.append(
                    f"{name}: standard={standard_id!r}, meta={meta_id!r}"
                )

    comparable = [value for value in comparisons.values() if value is not None]
    if not comparable:
        diagnostic = "unavailable"
        all_agree: Optional[bool] = None
        reason = "No comparable standard/meta-Loewdin fragment winners were available."
    elif all(comparable):
        diagnostic = "agreement"
        all_agree = True
        reason = (
            "Standard symmetric Loewdin and meta-Loewdin identify the same "
            "available dominant, spin-winner, and SOMO-winner fragments."
        )
    else:
        diagnostic = "disagreement"
        all_agree = False
        reason = "Population partitions disagree: " + "; ".join(disagreements)

    standard_rankings = {
        str(record.get("fragment_id")): record
        for record in standard_assignment.get("fragment_rankings", [])
    }
    meta_rankings = {
        str(record.get("fragment_id")): record
        for record in meta_assignment.get("fragment_rankings", [])
    }
    per_fragment: List[Dict[str, Any]] = []
    for fragment_id in sorted(set(standard_rankings) | set(meta_rankings)):
        standard = standard_rankings.get(fragment_id, {})
        meta = meta_rankings.get(fragment_id, {})
        standard_spin = standard.get("lowdin_aligned_spin_fraction")
        meta_spin = meta.get("lowdin_aligned_spin_fraction")
        standard_somo = standard.get("somo_population_fraction")
        meta_somo = meta.get("somo_population_fraction")
        per_fragment.append(
            {
                "fragment_id": _json_scalar(
                    standard.get("fragment_id", meta.get("fragment_id", fragment_id))
                ),
                "name": str(standard.get("name", meta.get("name", ""))),
                "formula": str(standard.get("formula", meta.get("formula", ""))),
                "standard_symmetric_lowdin_aligned_spin_fraction": standard_spin,
                "meta_lowdin_aligned_spin_fraction": meta_spin,
                "meta_minus_standard_aligned_spin_fraction": (
                    float(meta_spin) - float(standard_spin)
                    if isinstance(standard_spin, (int, float))
                    and isinstance(meta_spin, (int, float))
                    else None
                ),
                "standard_symmetric_lowdin_somo_population_fraction": standard_somo,
                "meta_lowdin_somo_population_fraction": meta_somo,
                "meta_minus_standard_somo_population_fraction": (
                    float(meta_somo) - float(standard_somo)
                    if isinstance(standard_somo, (int, float))
                    and isinstance(meta_somo, (int, float))
                    else None
                ),
            }
        )

    return {
        "diagnostic": diagnostic,
        "all_available_winner_assignments_agree": all_agree,
        "dominant_fragment_agrees": comparisons["dominant_fragment"],
        "spin_winner_agrees": comparisons["spin_winner"],
        "somo_winner_agrees": comparisons["somo_winner"],
        "standard_primary_classification": standard_assignment.get("classification"),
        "meta_lowdin_crosscheck_classification": meta_assignment.get("classification"),
        "standard_primary_dominant_fragment_id": standard_dominant.get("fragment_id"),
        "meta_lowdin_dominant_fragment_id": meta_dominant.get("fragment_id"),
        "reason": reason,
        "disagreements": disagreements,
        "per_fragment_population_differences": per_fragment,
        "interpretation_note": (
            "Agreement increases confidence in the population assignment. "
            "Disagreement flags the result for cube inspection; it does not select "
            "a different SCF state or override the primary standard-Loewdin result."
        ),
    }


def apply_meta_lowdin_conservative_veto(
    standard_assignment: Mapping[str, Any],
    meta_assignment: Optional[Mapping[str, Any]],
    agreement: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Return the final assignment without ever upgrading the primary result.

    The meta-Loewdin check can only veto a primary ``localized`` assignment,
    and only when meta-Loewdin itself confidently classifies a *different*
    fragment as localized.  An unavailable or merely ambiguous meta result is
    diagnostic and does not erase a valid standard-Loewdin result.
    """
    final = dict(standard_assignment)
    primary_classification = standard_assignment.get("classification")
    meta_classification = (
        meta_assignment.get("classification") if meta_assignment is not None else None
    )
    dominant_agrees = (
        agreement.get("dominant_fragment_agrees") if agreement is not None else None
    )
    veto_applied = bool(
        primary_classification == "localized"
        and meta_classification == "localized"
        and dominant_agrees is False
    )
    final.update(
        {
            "standard_lowdin_primary_classification": primary_classification,
            "meta_lowdin_crosscheck_classification": meta_classification,
            "meta_lowdin_crosscheck_available": meta_assignment is not None,
            "meta_lowdin_conservative_veto_applied": veto_applied,
            "classification_policy": (
                "standard_symmetric_lowdin_primary_meta_lowdin_can_only_veto_"
                "confident_different_localized_fragment"
            ),
        }
    )
    if veto_applied:
        primary_reason = standard_assignment.get("reason")
        final["classification"] = "ambiguous_or_mixed"
        final["reason"] = (
            "Primary standard symmetric Loewdin and confident meta-Loewdin "
            "assign different localized fragments; inspect the spin-density and "
            "SOMO cubes before using a radical-fragment label."
        )
        final["primary_standard_lowdin_reason"] = primary_reason
    return final


def write_somo_cubes(
    mf,
    output_dir: Path,
    tag: str,
    population_analysis: Mapping[str, Any],
    *,
    resolution_bohr: float,
    margin_bohr: float,
) -> List[Dict[str, Any]]:
    """Write canonical majority-spin SOMO amplitude cubes in AO-grid chunks."""
    from pyscf import lib
    from pyscf.pbc.gto import Cell
    from pyscf.tools import cubegen

    channels = {channel["label"]: channel for channel in _unrestricted_channels(mf)}
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: List[Dict[str, Any]] = []
    for ordinal, orbital in enumerate(population_analysis.get("somo_orbitals", []), start=1):
        channel = str(orbital["channel"])
        mo_index = int(orbital["mo_index"])
        coefficient = np.asarray(channels[channel]["coefficient"][:, mo_index])
        maximum_imaginary = (
            float(np.max(np.abs(coefficient.imag)))
            if np.iscomplexobj(coefficient)
            else 0.0
        )
        if maximum_imaginary > 1.0e-10:
            raise RuntimeError(
                "PySCF cube export is real-valued, but the selected SOMO has a "
                f"non-negligible imaginary coefficient ({maximum_imaginary:.3e})."
            )
        coefficient = np.asarray(coefficient.real, dtype=float)
        path = output_dir / f"{tag}.somo_{ordinal}_{channel}_mo{mo_index}.cube"
        cube = cubegen.Cube(
            mf.mol,
            resolution=float(resolution_bohr),
            margin=float(margin_bohr),
        )
        coordinates = cube.get_coords()
        grid_point_count = int(cube.get_ngrids())
        orbital_values = np.empty(grid_point_count, dtype=float)
        gto_value = "PBCGTOval" if isinstance(mf.mol, Cell) else "GTOval"
        for start, stop in lib.prange(0, grid_point_count, min(8000, grid_point_count)):
            atomic_orbitals = mf.mol.eval_gto(gto_value, coordinates[start:stop])
            orbital_values[start:stop] = np.asarray(atomic_orbitals) @ coefficient
        orbital_values = orbital_values.reshape(cube.nx, cube.ny, cube.nz)
        cube.write(
            orbital_values,
            str(path),
            comment=(
                f"Canonical {channel} SOMO amplitude, MO index {mo_index}; "
                "positive/negative values are orbital phase"
            ),
        )
        summaries.append(
            {
                "status": "written",
                "path": str(path.resolve()),
                "field": "canonical_majority_spin_somo_amplitude",
                "channel": channel,
                "mo_index": mo_index,
                "energy_hartree": float(orbital["energy_hartree"]),
                "resolution_bohr": float(resolution_bohr),
                "margin_bohr": float(margin_bohr),
                "grid_shape": [int(cube.nx), int(cube.ny), int(cube.nz)],
                "grid_point_count": grid_point_count,
                "orbital_amplitude_min": float(np.min(orbital_values)),
                "orbital_amplitude_max": float(np.max(orbital_values)),
                "file_size_bytes": int(path.stat().st_size),
                "maximum_discarded_imaginary_coefficient": maximum_imaginary,
                "positive_and_negative_lobes_are_orbital_phase_not_spin_sign": True,
            }
        )
    return summaries


def write_population_svg(
    path: Path,
    tag: str,
    classification: Mapping[str, Any],
) -> None:
    """Write a dependency-free SVG comparison of fragment spin and SOMO metrics."""
    rankings = list(classification.get("fragment_rankings", []))
    row_height = 54
    width = 1050
    height = max(250, 155 + row_height * len(rankings))
    label_x = 20
    chart_x = 285
    chart_width = 690
    spin_color = "#2563eb"
    somo_color = "#f97316"
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#111827}.small{font-size:12px}'
        '.label{font-size:14px}.title{font-size:20px;font-weight:700}</style>',
        f'<text x="20" y="32" class="title">{html.escape(tag)} radical-fragment analysis</text>',
        f'<text x="20" y="57" class="label">classification: '
        f'{html.escape(str(classification.get("classification", "unknown")))}</text>',
        f'<rect x="20" y="76" width="16" height="12" fill="{spin_color}"/>',
        '<text x="43" y="87" class="small">standard Löwdin aligned spin fraction</text>',
        f'<rect x="335" y="76" width="16" height="12" fill="{somo_color}"/>',
        '<text x="358" y="87" class="small">SOMO population fraction</text>',
        f'<line x1="{chart_x}" y1="105" x2="{chart_x}" y2="{height - 30}" stroke="#9ca3af"/>',
    ]
    for tick in range(6):
        fraction = tick / 5.0
        x = chart_x + fraction * chart_width
        lines.append(
            f'<line x1="{x:.1f}" y1="105" x2="{x:.1f}" y2="{height - 30}" '
            'stroke="#e5e7eb"/>'
        )
        lines.append(
            f'<text x="{x:.1f}" y="118" text-anchor="middle" class="small">{fraction:.1f}</text>'
        )
    for row, record in enumerate(rankings):
        y = 138 + row * row_height
        name = (
            f'{record.get("name", "fragment")}#{record.get("fragment_id", "?")} '
            f'[{record.get("formula", "")}]'
        )
        spin = max(0.0, min(1.0, float(record.get("lowdin_aligned_spin_fraction", 0.0))))
        somo = max(0.0, min(1.0, float(record.get("somo_population_fraction", 0.0))))
        lines.extend(
            [
                f'<text x="{label_x}" y="{y + 20}" class="label">{html.escape(name)}</text>',
                f'<rect x="{chart_x}" y="{y + 2}" width="{spin * chart_width:.1f}" '
                f'height="17" fill="{spin_color}" rx="2"/>',
                f'<rect x="{chart_x}" y="{y + 23}" width="{somo * chart_width:.1f}" '
                f'height="17" fill="{somo_color}" rx="2"/>',
                f'<text x="{chart_x + spin * chart_width + 6:.1f}" y="{y + 16}" '
                f'class="small">{spin:.3f}</text>',
                f'<text x="{chart_x + somo * chart_width + 6:.1f}" y="{y + 37}" '
                f'class="small">{somo:.3f}</text>',
            ]
        )
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _pymol_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace('"', '\\"')


def write_pymol_script(
    path: Path,
    *,
    xyz_path: Path,
    spin_cube: Optional[Mapping[str, Any]],
    somo_cubes: Sequence[Mapping[str, Any]],
    classification: Mapping[str, Any],
    png_path: Path,
) -> None:
    """Write a headless-capable PyMOL script for spin/SOMO isosurfaces."""
    dominant = classification.get("dominant_radical_fragment") or {}
    atom_ids = [int(index) + 1 for index in dominant.get("atom_indices", [])]
    lines = [
        "reinitialize",
        f'load "{_pymol_path(xyz_path)}", molecule',
        "hide everything, all",
        "show sticks, molecule",
        "set stick_radius, 0.16",
        "color gray70, elem C",
        "color red, elem O",
        "color blue, elem N",
        "color white, elem H",
        "color violet, elem Li",
    ]
    if atom_ids:
        selector = "+".join(str(value) for value in atom_ids)
        lines.extend(
            [
                f"select dominant_radical_fragment, molecule and id {selector}",
                "show spheres, dominant_radical_fragment",
                "set sphere_scale, 0.28, dominant_radical_fragment",
                "color yellow, dominant_radical_fragment",
            ]
        )
    if spin_cube and spin_cube.get("status") == "written":
        spin_path = Path(str(spin_cube["path"]))
        lines.extend(
            [
                f'load "{_pymol_path(spin_path)}", spin_density_map',
                "isosurface spin_positive, spin_density_map, 0.002",
                "isosurface spin_negative, spin_density_map, -0.002",
                "color marine, spin_positive",
                "color tv_red, spin_negative",
                "set transparency, 0.18, spin_positive",
                "set transparency, 0.18, spin_negative",
            ]
        )
    for ordinal, cube in enumerate(somo_cubes, start=1):
        cube_path = Path(str(cube["path"]))
        lines.extend(
            [
                f'load "{_pymol_path(cube_path)}", somo_map_{ordinal}',
                f"isosurface somo_{ordinal}_positive, somo_map_{ordinal}, 0.03",
                f"isosurface somo_{ordinal}_negative, somo_map_{ordinal}, -0.03",
                f"color cyan, somo_{ordinal}_positive",
                f"color magenta, somo_{ordinal}_negative",
                f"set transparency, 0.35, somo_{ordinal}_positive",
                f"set transparency, 0.35, somo_{ordinal}_negative",
            ]
        )
    lines.extend(
        [
            "bg_color white",
            "set ray_opaque_background, off",
            "set surface_quality, 1",
            "orient molecule",
            f'png "{_pymol_path(png_path)}", width=1600, height=1200, dpi=200, ray=1',
            "# Render with: pymol -cq this_script.pml",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_converged_radical(
    mf,
    fragments: Optional[Sequence[Mapping[str, Any]]],
    output_dir: str | Path,
    tag: str,
    *,
    xyz_path: str | Path,
    direction: str,
    cube_resolution_bohr: float = 0.25,
    cube_margin_bohr: float = 5.0,
    localization_threshold: float = DEFAULT_LOCALIZATION_THRESHOLD,
    localization_margin: float = DEFAULT_LOCALIZATION_MARGIN,
    write_cubes: bool = True,
    provenance: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Analyze a converged final state and persist JSON/cube/SVG/PyMOL artifacts.

    No directory or partial artifact is created when the supplied SCF object is
    unconverged.  This makes it safe to call immediately after stage-4 final
    SCF and prevents a visually plausible cube from legitimizing a failed SCF.
    """
    if not bool(getattr(mf, "converged", False)):
        raise RuntimeError(
            "Refusing radical analysis/artifact export because final SCF is unconverged."
        )
    if float(cube_resolution_bohr) <= 0.0:
        raise ValueError("cube_resolution_bohr must be positive.")
    if float(cube_margin_bohr) < 0.0:
        raise ValueError("cube_margin_bohr must be non-negative.")

    elements = [str(mf.mol.atom_symbol(index)) for index in range(int(mf.mol.natm))]
    coordinates = np.asarray(mf.mol.atom_coords(unit="Angstrom"), dtype=float)
    analysis_fragments, fragment_warnings, fragment_source = prepare_analysis_fragments(
        elements, coordinates, fragments
    )
    populations = lowdin_radical_populations(mf, analysis_fragments)
    primary_classification = classify_radical_fragment(
        populations,
        localization_threshold=localization_threshold,
        margin_threshold=localization_margin,
    )
    meta_classification: Optional[Dict[str, Any]] = None
    method_agreement: Dict[str, Any]
    try:
        meta_populations = meta_lowdin_radical_populations(
            mf,
            analysis_fragments,
            primary_population_analysis=populations,
        )
        meta_classification = classify_radical_fragment(
            meta_populations,
            localization_threshold=localization_threshold,
            margin_threshold=localization_margin,
        )
        method_agreement = compare_lowdin_assignments(
            primary_classification, meta_classification
        )
        meta_crosscheck: Dict[str, Any] = {
            "status": "success",
            "role": "crosscheck_only",
            "population_analysis": meta_populations,
            "radical_fragment_assignment": meta_classification,
            "agreement_with_standard_primary": method_agreement,
        }
    except Exception as exc:
        # Meta-Loewdin is deliberately a diagnostic.  Failure of ANO projection
        # for an unusual basis/ECP must not discard the converged SCF, standard
        # Loewdin populations, or real-space cube artifacts.
        method_agreement = {
            "diagnostic": "unavailable",
            "all_available_winner_assignments_agree": None,
            "dominant_fragment_agrees": None,
            "spin_winner_agrees": None,
            "somo_winner_agrees": None,
            "reason": f"Meta-Loewdin cross-check unavailable: {exc}",
            "interpretation_note": (
                "The standard symmetric Loewdin primary assignment is unchanged."
            ),
        }
        meta_crosscheck = {
            "status": "unavailable",
            "role": "crosscheck_only",
            "failure_is_nonfatal": True,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
            "agreement_with_standard_primary": method_agreement,
        }
    classification = apply_meta_lowdin_conservative_veto(
        primary_classification,
        meta_classification,
        method_agreement,
    )

    root = Path(output_dir).expanduser().resolve()
    json_path = root / "json" / f"{tag}.radical_analysis.json"
    cube_dir = root / "cube"
    visualization_dir = root / "visualization"
    svg_path = visualization_dir / f"{tag}.fragment_radical_populations.svg"
    pymol_path = visualization_dir / f"{tag}.spin_somo_isosurfaces.pml"
    png_path = visualization_dir / f"{tag}.spin_somo_isosurfaces.png"

    spin_cube: Optional[Dict[str, Any]] = None
    somo_cubes: List[Dict[str, Any]] = []
    if write_cubes:
        from redox_common import write_spin_density_cube

        if int(getattr(mf.mol, "spin", 0)) == 0:
            spin_cube = {
                "status": "skipped",
                "reason": "Target state has spin=0; rho_alpha-rho_beta is nominally zero.",
            }
        else:
            spin_cube = write_spin_density_cube(
                mf,
                cube_dir / f"{tag}.spin_density.cube",
                resolution_bohr=float(cube_resolution_bohr),
                margin_bohr=float(cube_margin_bohr),
            )
            somo_cubes = write_somo_cubes(
                mf,
                cube_dir,
                str(tag),
                populations,
                resolution_bohr=float(cube_resolution_bohr),
                margin_bohr=float(cube_margin_bohr),
            )

    write_population_svg(svg_path, str(tag), classification)
    write_pymol_script(
        pymol_path,
        xyz_path=Path(xyz_path),
        spin_cube=spin_cube,
        somo_cubes=somo_cubes,
        classification=classification,
        png_path=png_path,
    )

    result: Dict[str, Any] = {
        "schema_version": 2,
        "stage": "radical_fragment_analysis",
        "tag": str(tag),
        "status": "success",
        "direction": str(direction),
        "scope": (
            "final_converged_state_standard_lowdin_primary_meta_lowdin_crosscheck_"
            "somo_and_real_space_cubes"
        ),
        "fragment_definition": {
            "source": fragment_source,
            "fragments": analysis_fragments,
            "warnings": fragment_warnings,
            "name_agnostic": True,
        },
        "population_analysis": populations,
        "standard_lowdin_primary_assignment": primary_classification,
        "population_crosschecks": {"meta_lowdin": meta_crosscheck},
        "lowdin_method_agreement": method_agreement,
        "radical_fragment_assignment": classification,
        "dominant_radical_fragment": classification.get("dominant_radical_fragment"),
        "spin_density_cube": spin_cube,
        "somo_cubes": somo_cubes,
        "visualization": {
            "fragment_population_svg": str(svg_path.resolve()),
            "pymol_script": str(pymol_path.resolve()),
            "pymol_expected_png": str(png_path.resolve()),
            "pymol_png_status": "render_pending_run_pymol_script",
            "pymol_isovalues": {
                "spin_density_e_per_bohr3": [0.002, -0.002],
                "somo_amplitude": [0.03, -0.03],
            },
        },
        "xyz_path": str(Path(xyz_path).expanduser().resolve()),
        "cube_resolution_bohr": float(cube_resolution_bohr),
        "cube_margin_bohr": float(cube_margin_bohr),
        "analysis_json_path": str(json_path.resolve()),
        "provenance": dict(provenance or {}),
    }
    from redox_common import atomic_write_json

    atomic_write_json(json_path, result)
    return result
