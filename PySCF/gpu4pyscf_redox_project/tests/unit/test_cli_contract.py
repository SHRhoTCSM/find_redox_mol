from __future__ import annotations

import re

import pytest

from run_redox_pipeline import build_parser
from conftest import PROJECT_ROOT


EXPECTED_DRIVER_OPTIONS = {
    "--input-csv", "--metadata-dir", "--metadata-glob", "--project-root",
    "--stages", "--device", "--python", "--solvent-eps", "--frontier-window",
    "--xc", "--basis", "--solvent-model", "--pcm-method", "--pcm-eps",
    "--pcm-lebedev-order", "--no-trajectory", "--vertical-reduction-fraction",
    "--vertical-reduction-top-n", "--lumo-max", "--vertical-oxidation-fraction",
    "--vertical-oxidation-top-n", "--homo-min", "--adiabatic-mode",
    "--adiabatic-fraction", "--adiabatic-top-n", "--adiabatic-ea-min",
    "--adiabatic-ip-max", "--adiabatic-opt-level", "--force",
    "--allow-extreme-charge", "--dry-run", "--stop-on-error",
    "--max-jobs-per-stage", "--adiabatic-source",
}


@pytest.mark.unit
def test_readme_cli_inventory_guard() -> None:
    parser_options = {
        option
        for action in build_parser()._actions
        for option in action.option_strings
        if option.startswith("--") and option != "--help"
    }
    assert parser_options == EXPECTED_DRIVER_OPTIONS

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    driver_section = readme.split("## Main driver의 모든 argument", 1)[1].split(
        "## Direct stage와 검증 도구의 모든 argument", 1
    )[0]
    documented_options = set(re.findall(r"`(--[a-z0-9-]+)`", driver_section))
    assert documented_options == EXPECTED_DRIVER_OPTIONS
