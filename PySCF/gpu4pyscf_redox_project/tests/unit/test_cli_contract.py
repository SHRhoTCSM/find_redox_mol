from __future__ import annotations

import pytest

from run_direct_solvation_pipeline import build_parser as build_direct_parser
from run_redox_pipeline import build_parser as build_legacy_parser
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

REQUIRED_DIRECT_SOLVATION_OPTIONS = {
    "--manifest",
    "--project-root",
    "--python",
    "--device",
    "--force",
    "--max-parallel",
    "--pcm-eps",
    "--reference-profile-json",
    "--geometry-retry-max",
    "--geometry-retry-steps",
    "--scf-recovery-fresh-guesses",
    "--scf-recovery-seed-basis",
    "--scf-recovery-final-seed-basis",
    "--scf-recovery-newton",
    "--no-scf-recovery-newton",
    "--dry-run",
}


@pytest.mark.unit
def test_cli_and_readme_help_contract() -> None:
    legacy_parser_options = {
        option
        for action in build_legacy_parser()._actions
        for option in action.option_strings
        if option.startswith("--") and option != "--help"
    }
    assert legacy_parser_options == EXPECTED_DRIVER_OPTIONS

    direct_parser_options = {
        option
        for action in build_direct_parser()._actions
        for option in action.option_strings
        if option.startswith("--") and option != "--help"
    }
    assert REQUIRED_DIRECT_SOLVATION_OPTIONS <= direct_parser_options

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "python scripts/run_direct_solvation_pipeline.py --help" in readme
    assert "python scripts/collect_direct_solvation_results.py --help" in readme
    assert "authoritative source" in readme
