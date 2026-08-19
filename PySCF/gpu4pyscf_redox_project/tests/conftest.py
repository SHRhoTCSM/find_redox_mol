from __future__ import annotations

import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = str(PROJECT_ROOT / "scripts")
VALIDATION_DIR = str(PROJECT_ROOT / "scripts" / "validations")
for value in (SCRIPT_DIR, VALIDATION_DIR):
    while value in sys.path:
        sys.path.remove(value)
sys.path.insert(0, VALIDATION_DIR)
sys.path.insert(0, SCRIPT_DIR)

# Production modules take precedence over validation-only helper modules.
assert sys.path.index(SCRIPT_DIR) < sys.path.index(VALIDATION_DIR)


def pytest_configure(config: pytest.Config) -> None:
    """Register project markers even when pytest starts above this directory."""
    for marker in (
        "unit: no electronic-structure calculation",
        "smoke: small CPU PySCF calculation",
        "integration: multi-stage pipeline calculation",
        "gpu: CPU/GPU parity calculation",
        "benchmark: literature-data regression",
    ):
        config.addinivalue_line("markers", marker)
