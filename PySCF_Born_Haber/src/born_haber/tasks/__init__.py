"""Task constructors for the immutable Born-Haber DAG.

Each module exposes ``build_task`` and an execution stub.  Stubs fail loudly so
the scaffold cannot be mistaken for a functioning PySCF calculation engine.
"""

from . import (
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

__all__ = [
    "calibration",
    "cycle",
    "ensemble",
    "gas_frequency",
    "gas_opt",
    "gas_sp",
    "ingest",
    "solution_sp",
    "solvation_pair",
    "thermo",
]
