from __future__ import annotations

import json
from pathlib import Path

import pytest

from direct_solvation_metadata import (
    MANIFEST_SCHEMA,
    MetadataContractError,
    load_workflow_manifest,
    validate_cluster_metadata,
)


def _write_xyz(path: Path) -> None:
    path.write_text(
        "3\nexample\nLi 0 0 0\nO 1.8 0 0\nC 2.9 0 0\n",
        encoding="utf-8",
    )


def _metadata(path: Path) -> dict:
    return {
        "schema_version": "direct-solution-cluster-v1",
        "tag": "mixed_conf01",
        "xyz_path": "./input.xyz",
        "reference_charge": 1,
        "reference_spin": 0,
        "reduction": {"charge": 0, "spin": 1},
        "oxidation": {"charge": 2, "spin": 1},
        "fragments": [
            {"fragment_id": "li1", "name": "Li", "atom_indices": [0]},
            {"fragment_id": "solvent1", "name": "generic", "atom_indices": [1, 2]},
        ],
        "composition": {"components": {"Li": 1, "solvent": 1}},
    }


def _write_manifest(tmp_path: Path, metadata_path: Path) -> Path:
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "workflow_id": "generic_test",
        "directions": ["reduction"],
        "jobs": [
            {
                "case_id": "mixed_case",
                "conformer_id": "conf01",
                "tag": "mixed_conf01",
                "metadata_json": str(metadata_path),
            }
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_generic_manifest_and_complete_fragment_ownership(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(_metadata(metadata_path)), encoding="utf-8")
    manifest = load_workflow_manifest(_write_manifest(tmp_path, metadata_path))
    assert manifest.workflow_id == "generic_test"
    assert manifest.jobs[0].case_id == "mixed_case"
    assert manifest.jobs[0].conformer_id == "conf01"
    assert manifest.jobs[0].directions == ("reduction",)
    assert manifest.jobs[0].xyz_path == (tmp_path / "input.xyz").resolve()


def test_missing_fragment_atom_fails_before_qc(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata = _metadata(tmp_path / "metadata.json")
    metadata["fragments"][1]["atom_indices"] = [1]
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(MetadataContractError, match="unassigned atom"):
        validate_cluster_metadata(metadata_path)


def test_numeric_fragment_identifier_fails_before_qc(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata = _metadata(tmp_path / "metadata.json")
    metadata["fragments"][0]["fragment_id"] = 1
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(MetadataContractError, match="must be a string"):
        validate_cluster_metadata(metadata_path)


def test_implicit_spin_inference_is_rejected_for_generic_runner(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata = _metadata(tmp_path / "metadata.json")
    del metadata["reduction"]["spin"]
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(MetadataContractError, match="Explicit integer charge and spin"):
        validate_cluster_metadata(metadata_path)


def test_impossible_charge_spin_parity_fails_before_qc(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata = _metadata(tmp_path / "metadata.json")
    metadata["reduction"]["spin"] = 0
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(MetadataContractError, match="parity is impossible"):
        validate_cluster_metadata(metadata_path)


def test_legacy_liec_manifest_maps_n_to_case_without_chemistry_in_core(
    tmp_path: Path,
) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(_metadata(metadata_path)), encoding="utf-8")
    legacy = {
        "schema_version": "liec-multiconformer-manifest-v1",
        "jobs": [
            {
                "n": 4,
                "conformer_index": 1,
                "tag": "mixed_conf01",
                "metadata_json": str(metadata_path),
            }
        ],
    }
    manifest_path = tmp_path / "legacy.json"
    manifest_path.write_text(json.dumps(legacy), encoding="utf-8")
    manifest = load_workflow_manifest(manifest_path)
    assert manifest.jobs[0].case_id == "LiEC4"
    assert manifest.jobs[0].conformer_id == "conf01"


def test_state_policy_rejects_unknown_fragment_before_qc(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata = _metadata(tmp_path / "metadata.json")
    metadata["electronic_state_policy"] = {
        "reduction": {"allowed_dominant_fragment_ids": ["missing_fragment"]}
    }
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(MetadataContractError, match="unknown fragment IDs"):
        validate_cluster_metadata(metadata_path)


def test_state_policy_rejects_unsupported_guess_before_qc(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata = _metadata(tmp_path / "metadata.json")
    metadata["electronic_state_policy"] = {
        "reduction": {"electronic_guesses": ["composition_specific_magic"]}
    }
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(MetadataContractError, match="unsupported values"):
        validate_cluster_metadata(metadata_path)


def test_state_policy_rejects_unknown_key_before_qc(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata = _metadata(tmp_path / "metadata.json")
    metadata["electronic_state_policy"] = {
        "reduction": {"allowed_dominant_fragment_id": "solvent1"}
    }
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(MetadataContractError, match="unsupported keys"):
        validate_cluster_metadata(metadata_path)


def test_cluster_metadata_rejects_unknown_schema_before_qc(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata = _metadata(tmp_path / "metadata.json")
    metadata["schema_version"] = "composition-specific-unversioned"
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(MetadataContractError, match="Unsupported cluster metadata"):
        validate_cluster_metadata(metadata_path)


def test_cluster_metadata_accepts_liec_compatibility_schema(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata = _metadata(tmp_path / "metadata.json")
    metadata["schema_version"] = "liec-multiconformer-seed-v1"
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    validated = validate_cluster_metadata(metadata_path)
    assert validated["schema_version"] == "direct-solution-cluster-v1"


def test_state_policy_rejects_closed_shell_target_before_qc(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata = _metadata(tmp_path / "metadata.json")
    metadata["reference_charge"] = 0
    metadata["reference_spin"] = 1
    metadata["reduction"] = {"charge": -1, "spin": 0}
    metadata["electronic_state_policy"] = {
        "reduction": {"allowed_classifications": ["localized"]}
    }
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(MetadataContractError, match="open-shell target"):
        validate_cluster_metadata(metadata_path)


def test_manifest_override_rejects_closed_shell_target_before_qc(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata = _metadata(tmp_path / "metadata.json")
    metadata["reference_charge"] = 0
    metadata["reference_spin"] = 1
    metadata["reduction"] = {"charge": -1, "spin": 0}
    metadata["oxidation"] = {"charge": 1, "spin": 0}
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    manifest_path = _write_manifest(tmp_path, metadata_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["jobs"][0]["electronic_state_policy"] = {
        "reduction": {"allowed_classifications": ["localized"]}
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(MetadataContractError, match="open-shell target"):
        load_workflow_manifest(manifest_path)


def test_manifest_rejects_malformed_settings_and_composition(tmp_path: Path) -> None:
    _write_xyz(tmp_path / "input.xyz")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(_metadata(metadata_path)), encoding="utf-8")
    manifest_path = _write_manifest(tmp_path, metadata_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["protocol"] = "wb97x"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(MetadataContractError, match="protocol must be an object"):
        load_workflow_manifest(manifest_path)

    manifest.pop("protocol")
    manifest["jobs"][0]["composition"] = ["Li", "EC"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(MetadataContractError, match="composition must be an object"):
        load_workflow_manifest(manifest_path)
