from __future__ import annotations

import json
from pathlib import Path

import pytest

from direct_solvation_recovery import validate_frequency_recovery_seed
from redox_common import file_sha256


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    seed = tmp_path / "mode.plus.xyz"
    seed.write_text("2\nseed\nLi 0 0 0\nO 2.1 0 0\n", encoding="utf-8")
    parent = tmp_path / "parent.json"
    _write(
        parent,
        {
            "stage": "stage1_optimize_reference_q",
            "status": "success",
            "tag": "case_conf01",
            "geometry_sha256": "geometry-hash",
            "method_signature": "method-hash",
            "device": "gpu",
        },
    )
    diagnostic = tmp_path / "diagnostic.json"
    _write(
        diagnostic,
        {
            "stage": "stage5_imaginary_frequency_diagnostic",
            "status": "failed_nonpositive_frequency_hard_gate",
            "tag": "case_conf01",
            "state_label": "reference_q",
            "state": {"charge": 1, "spin": 0},
            "geometry_sha256": "geometry-hash",
            "method_signature": "method-hash",
            "device": "gpu",
            "displaced_seed_xyz": [
                {
                    "mode_index_zero_based": 0,
                    "frequency_cm1": -12.0,
                    "plus_xyz_path": str(seed),
                    "plus_xyz_sha256": file_sha256(seed),
                }
            ],
        },
    )
    return diagnostic, seed, parent


def test_authenticates_frequency_seed_against_parent_and_diagnostic(
    tmp_path: Path,
) -> None:
    diagnostic, seed, parent = _fixture(tmp_path)
    elements, coordinates, provenance = validate_frequency_recovery_seed(
        diagnostic_json=str(diagnostic),
        seed_xyz=str(seed),
        parent_result_json=str(parent),
        expected_parent_stage="stage1_optimize_reference_q",
        expected_tag="case_conf01",
        expected_state_label="reference_q",
        expected_state={"charge": 1, "spin": 0},
        expected_geometry_sha256="geometry-hash",
        expected_method_signature="method-hash",
        expected_device="gpu",
    )

    assert list(elements) == ["Li", "O"]
    assert coordinates.shape == (2, 3)
    assert provenance["selected_sign"] == "plus"
    assert provenance["seed_xyz_sha256"] == file_sha256(seed)
    assert provenance["optimizer_state_restored"] is False


def test_rejects_seed_changed_after_diagnostic(tmp_path: Path) -> None:
    diagnostic, seed, parent = _fixture(tmp_path)
    seed.write_text("2\nchanged\nLi 0 0 0\nO 2.2 0 0\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="seed hash mismatch"):
        validate_frequency_recovery_seed(
            diagnostic_json=str(diagnostic),
            seed_xyz=str(seed),
            parent_result_json=str(parent),
            expected_parent_stage="stage1_optimize_reference_q",
            expected_tag="case_conf01",
            expected_state_label="reference_q",
            expected_state={"charge": 1, "spin": 0},
            expected_geometry_sha256="geometry-hash",
            expected_method_signature="method-hash",
            expected_device="gpu",
        )
