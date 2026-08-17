from __future__ import annotations

import json

import numpy as np
import pytest

from redox_common import geometry_sha256, settings_signature
from run_redox_pipeline import valid_vertical


def write_xyz(path) -> str:
    path.write_text("1\nfixture\nH 0.0 0.0 0.0\n", encoding="utf-8")
    return geometry_sha256(["H"], np.asarray([[0.0, 0.0, 0.0]]))


@pytest.mark.unit
def test_vertical_resume_invalidates_changed_target_spin(tmp_path) -> None:
    xyz_path = tmp_path / "fixture.xyz"
    geometry_hash = write_xyz(xyz_path)
    method = {"method_schema_version": 2, "level": "final", "solvent_model": "smd"}
    signature = settings_signature(method)
    versions = {
        "pyscf": {"distribution": "pyscf", "version": "2.9.0"},
        "gpu4pyscf": {"distribution": "gpu4pyscf-cuda12x", "version": "1.4.0"},
        "numpy": {"distribution": "numpy", "version": "2.0.0"},
    }
    frontier = {
        "geometry_sha256": geometry_hash,
        "reference_state": {"charge": 0, "spin": 0},
        "states": {
            "reduction_q_minus_1": {"charge": -1, "spin": 1},
            "oxidation_q_plus_1": {"charge": 1, "spin": 1},
        },
        "reference_energy_hartree": -1.0,
        "reference_energy_method": method,
        "reference_energy_method_signature": signature,
        "software_versions": versions,
        "device": "gpu",
    }
    result = {
        "status": "success",
        "optimized_xyz_path": str(xyz_path),
        "geometry_sha256": geometry_hash,
        "reference_state": frontier["reference_state"],
        "target_state": frontier["states"]["reduction_q_minus_1"],
        "reference_energy_hartree": -1.0,
        "method": method,
        "method_signature": signature,
        "software_versions": versions,
        "device": "gpu",
        "solvent_model": "smd",
        "reference_energy_reused_from_stage2": True,
        "vertical_ea_eV": 1.0,
    }
    result_path = tmp_path / "vertical.json"
    result_path.write_text(json.dumps(result), encoding="utf-8")
    assert valid_vertical(frontier, result_path, "vertical_ea_eV", versions, "gpu")

    frontier["states"]["reduction_q_minus_1"] = {"charge": -1, "spin": 3}
    assert not valid_vertical(frontier, result_path, "vertical_ea_eV", versions, "gpu")

    frontier["states"]["reduction_q_minus_1"] = {"charge": -1, "spin": 1}
    assert not valid_vertical(frontier, result_path, "vertical_ea_eV", versions, "cpu")


@pytest.mark.unit
def test_vertical_resume_invalidates_changed_software_version(tmp_path) -> None:
    xyz_path = tmp_path / "fixture.xyz"
    geometry_hash = write_xyz(xyz_path)
    method = {"method_schema_version": 4, "level": "final", "solvent_model": "smd"}
    signature = settings_signature(method)
    upstream_versions = {
        "pyscf": {"distribution": "pyscf", "version": "2.9.0"},
        "gpu4pyscf": {"distribution": "gpu4pyscf-cuda12x", "version": "1.4.0"},
        "numpy": {"distribution": "numpy", "version": "2.0.0"},
    }
    downstream_versions = json.loads(json.dumps(upstream_versions))
    downstream_versions["pyscf"]["version"] = "2.10.0"
    frontier = {
        "geometry_sha256": geometry_hash,
        "reference_state": {"charge": 0, "spin": 0},
        "states": {"reduction_q_minus_1": {"charge": -1, "spin": 1}},
        "reference_energy_hartree": -1.0,
        "reference_energy_method": method,
        "reference_energy_method_signature": signature,
        "software_versions": upstream_versions,
        "device": "gpu",
    }
    result = {
        "status": "success",
        "optimized_xyz_path": str(xyz_path),
        "geometry_sha256": geometry_hash,
        "reference_state": frontier["reference_state"],
        "target_state": frontier["states"]["reduction_q_minus_1"],
        "reference_energy_hartree": -1.0,
        "method": method,
        "method_signature": signature,
        "software_versions": downstream_versions,
        "device": "gpu",
        "solvent_model": "smd",
        "reference_energy_reused_from_stage2": True,
        "vertical_ea_eV": 1.0,
    }
    result_path = tmp_path / "vertical-version-mismatch.json"
    result_path.write_text(json.dumps(result), encoding="utf-8")
    assert not valid_vertical(
        frontier, result_path, "vertical_ea_eV", upstream_versions, "gpu"
    )
