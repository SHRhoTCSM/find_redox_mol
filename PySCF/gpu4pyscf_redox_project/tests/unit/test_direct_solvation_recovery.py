from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from direct_solvation_recovery import validate_frequency_recovery_seed
from redox_common import file_sha256, geometry_sha256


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


def _linked_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    center = tmp_path / "center.xyz"
    center.write_text("2\ncenter\nLi 0 0 0\nO 2.1 0 0\n", encoding="utf-8")
    elements = ["Li", "O"]
    coordinates = np.asarray([[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]])
    geometry_hash = geometry_sha256(elements, coordinates)
    method_hash = "a" * 64
    parent = tmp_path / "linked-parent.json"
    _write(
        parent,
        {
            "stage": "stage1_optimize_reference_q",
            "status": "success",
            "tag": "case_conf01",
            "geometry_sha256": geometry_hash,
            "method_signature": method_hash,
            "device": "gpu",
        },
    )
    diagnostic_npz = tmp_path / "diagnostic.npz"
    hessian = np.eye(6).reshape(2, 3, 2, 3).transpose(0, 2, 1, 3)
    np.savez_compressed(
        diagnostic_npz,
        hessian_hartree_per_bohr2=hessian,
        center_coordinates_angstrom=coordinates,
        center_elements=np.asarray(elements),
    )
    diagnostic = tmp_path / "linked-diagnostic.json"
    _write(
        diagnostic,
        {
            "stage": "stage5_imaginary_frequency_diagnostic",
            "status": "failed_nonpositive_frequency_hard_gate",
            "tag": "case_conf01",
            "state_label": "reference_q",
            "state": {"charge": 1, "spin": 0},
            "geometry_sha256": geometry_hash,
            "method_signature": method_hash,
            "device": "gpu",
            "center_electronic_energy_hartree": -7.25,
            "center_scf": {"converged": True, "attempts": []},
            "center_geometry_xyz": {
                "path": str(center),
                "sha256": file_sha256(center),
                "geometry_sha256": geometry_hash,
                "purpose": "stage5_linked_exact_hessian_initial_geometry",
            },
            "diagnostic_array_artifact": {
                "path": str(diagnostic_npz),
                "sha256": file_sha256(diagnostic_npz),
            },
            "displaced_seed_xyz": [],
        },
    )
    return diagnostic, center, parent, diagnostic_npz


def test_authenticates_linked_center_and_returns_npz_binding(
    tmp_path: Path,
) -> None:
    diagnostic, center, parent, diagnostic_npz = _linked_fixture(tmp_path)
    elements, coordinates, provenance = validate_frequency_recovery_seed(
        diagnostic_json=str(diagnostic),
        seed_xyz=str(center),
        parent_result_json=str(parent),
        expected_parent_stage="stage1_optimize_reference_q",
        expected_tag="case_conf01",
        expected_state_label="reference_q",
        expected_state={"charge": 1, "spin": 0},
        expected_geometry_sha256=geometry_sha256(
            ["Li", "O"], np.asarray([[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]])
        ),
        expected_method_signature="a" * 64,
        expected_device="gpu",
    )

    assert list(elements) == ["Li", "O"]
    assert np.asarray(coordinates).shape == (2, 3)
    assert provenance["source"] == "stage5_linked_exact_hessian"
    assert provenance["selected_sign"] == "center"
    assert provenance["diagnostic_npz_path"] == str(diagnostic_npz.resolve())
    assert provenance["diagnostic_npz_sha256"] == file_sha256(diagnostic_npz)
    assert provenance["hessian_recomputed"] is False


def test_rejects_linked_npz_changed_after_diagnostic(tmp_path: Path) -> None:
    diagnostic, center, parent, diagnostic_npz = _linked_fixture(tmp_path)
    diagnostic_npz.write_bytes(b"changed")

    with pytest.raises(RuntimeError, match="NPZ hash mismatch"):
        validate_frequency_recovery_seed(
            diagnostic_json=str(diagnostic),
            seed_xyz=str(center),
            parent_result_json=str(parent),
            expected_parent_stage="stage1_optimize_reference_q",
            expected_tag="case_conf01",
            expected_state_label="reference_q",
            expected_state={"charge": 1, "spin": 0},
            expected_geometry_sha256=json.loads(
                diagnostic.read_text(encoding="utf-8")
            )["geometry_sha256"],
            expected_method_signature="a" * 64,
            expected_device="gpu",
        )
