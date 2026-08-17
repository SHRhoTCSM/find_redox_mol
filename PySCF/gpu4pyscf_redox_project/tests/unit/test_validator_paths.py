from __future__ import annotations

from pathlib import Path

import pytest

import validate_redox_outputs


@pytest.mark.unit
def test_default_validator_root_is_project_root() -> None:
    parser = validate_redox_outputs.build_parser()
    args = parser.parse_args([])
    expected = Path(validate_redox_outputs.__file__).resolve().parent.parent.parent
    assert Path(args.project_root).resolve() == expected
