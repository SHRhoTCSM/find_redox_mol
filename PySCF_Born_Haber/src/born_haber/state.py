"""Pure charge/spin parity validation with direct-project provenance.

Adapted from ``redox_common.py::validate_charge_spin`` on 2026-08-17.
The caller supplies total nuclear charge so this module remains independent of
PySCF and periodic-table packages.
"""

from __future__ import annotations


SOURCE_PROVENANCE = {
    "source_project": "gpu4pyscf_redox_project",
    "source_file": "scripts/redox_common.py",
    "source_function": "validate_charge_spin",
    "adapted_on": "2026-08-17",
}


def electron_count(total_nuclear_charge: int, molecular_charge: int) -> int:
    if isinstance(total_nuclear_charge, bool) or not isinstance(total_nuclear_charge, int):
        raise ValueError("total_nuclear_charge must be an integer")
    if isinstance(molecular_charge, bool) or not isinstance(molecular_charge, int):
        raise ValueError("molecular_charge must be an integer")
    count = total_nuclear_charge - molecular_charge
    if count <= 0:
        raise ValueError("electron count must be positive")
    return count


def validate_charge_spin_parity(
    total_nuclear_charge: int,
    molecular_charge: int,
    spin_2s: int,
) -> int:
    if isinstance(spin_2s, bool) or not isinstance(spin_2s, int) or spin_2s < 0:
        raise ValueError("spin_2s must be a nonnegative integer")
    electrons = electron_count(total_nuclear_charge, molecular_charge)
    if spin_2s > electrons or electrons % 2 != spin_2s % 2:
        raise ValueError(
            f"charge/spin parity is invalid: electrons={electrons}, spin_2s={spin_2s}"
        )
    return electrons
