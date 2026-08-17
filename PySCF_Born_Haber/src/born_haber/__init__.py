"""Born-Haber redox workflow contracts.

The package currently provides validated configuration, immutable identities,
pure thermodynamic assembly, and task specifications.  It intentionally does
not claim that PySCF execution tasks are implemented.
"""

from .config import ConfigError, load_config, validate_config
from .dag import CALIBRATION_DEPENDENCIES_BY_MODE, TASK_DEPENDENCIES, topological_task_order
from .energy import (
    composite_conformer_free_energy_eV,
    conformer_ensemble_free_energy_eV,
    reduction_delta_g_eV,
    relative_reduction_potential_V,
    solvation_delta_eV,
    thermal_correction_eV,
)

__all__ = [
    "ConfigError",
    "CALIBRATION_DEPENDENCIES_BY_MODE",
    "TASK_DEPENDENCIES",
    "composite_conformer_free_energy_eV",
    "conformer_ensemble_free_energy_eV",
    "load_config",
    "reduction_delta_g_eV",
    "relative_reduction_potential_V",
    "solvation_delta_eV",
    "thermal_correction_eV",
    "topological_task_order",
    "validate_config",
]

__version__ = "0.1.0"
