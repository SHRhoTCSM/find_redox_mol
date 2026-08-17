from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = str(PROJECT_ROOT / "scripts")
VALIDATION_DIR = str(PROJECT_ROOT / "scripts" / "validations")
for value in (SCRIPT_DIR, VALIDATION_DIR):
    while value in sys.path:
        sys.path.remove(value)
sys.path.insert(0, VALIDATION_DIR)
sys.path.insert(0, SCRIPT_DIR)

# The production scripts directory must win over the intentionally retained
# stale copies under scripts/validations.
assert sys.path.index(SCRIPT_DIR) < sys.path.index(VALIDATION_DIR)
