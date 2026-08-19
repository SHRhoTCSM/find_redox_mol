from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import prepare_liec_n_conformers as prepare  # noqa: E402


def _source_stage1(tmp_path: Path, source_index: int) -> Path:
    static_root = PROJECT_ROOT / "inputs" / "liec_n_pcm" / "n4_source"
    xyz_source = static_root / "LiEC4_source.xyz"
    metadata = json.loads((static_root / "LiEC4_source.json").read_text(encoding="utf-8"))
    xyz_path = tmp_path / f"source_{source_index}.xyz"
    xyz_path.write_bytes(xyz_source.read_bytes())
    elements, _ = prepare._read_xyz(xyz_path)
    stage1 = {
        "stage": "stage1_optimize_reference_q",
        "status": "success",
        "tag": f"SSIP_test_{source_index:02d}",
        "input_xyz_path": str(xyz_path),
        "elements": elements,
        "reference_state": {"charge": 1, "spin": 0},
        "states": {
            "reference_q": {"charge": 1, "spin": 0},
            "reduction_q_minus_1": {"charge": 0, "spin": 1},
            "oxidation_q_plus_1": {"charge": 2, "spin": 1},
        },
        "fragments": metadata["fragments"],
    }
    json_path = tmp_path / f"source_{source_index}.opt_q.json"
    json_path.write_text(json.dumps(stage1), encoding="utf-8")
    return json_path


def test_prepare_three_sources_generates_twelve_collision_free_jobs(tmp_path: Path) -> None:
    sources = [_source_stage1(tmp_path, index) for index in range(1, 4)]
    output_root = tmp_path / "prepared"
    jobs = []
    for conformer_index, source in enumerate(sources, start=1):
        jobs.extend(prepare._prepare_source(source, output_root, conformer_index))

    assert len(jobs) == 12
    assert len({job["tag"] for job in jobs}) == 12
    assert Counter(job["n"] for job in jobs) == Counter({1: 3, 2: 3, 3: 3, 4: 3})
    for job in jobs:
        assert job["case_id"] == f"LiEC{job['n']}"
        assert job["conformer_id"] == f"conf{job['conformer_index']:02d}"
        assert job["directions"] == ["reduction"]
        metadata = json.loads(Path(job["metadata_json"]).read_text(encoding="utf-8"))
        xyz_path = Path(job["xyz_path"])
        elements, _ = prepare._read_xyz(xyz_path)
        n_ec = job["n"]
        assert Counter(elements) == Counter(
            {"Li": 1, "C": 3 * n_ec, "H": 4 * n_ec, "O": 3 * n_ec}
        )
        assert len(metadata["fragments"]) == n_ec + 1
        assert metadata["structure_provenance"]["coordinates_modified"] is False
        assert metadata["structure_provenance"]["source_input_xyz_path"]


def test_prepare_records_requested_generic_workflow_direction(tmp_path: Path) -> None:
    source = _source_stage1(tmp_path, 1)
    jobs = prepare._prepare_source(
        source,
        tmp_path / "prepared",
        1,
        directions=("oxidation",),
    )

    assert {job["case_id"] for job in jobs} == {"LiEC1", "LiEC2", "LiEC3", "LiEC4"}
    assert {job["conformer_id"] for job in jobs} == {"conf01"}
    assert all(job["directions"] == ["oxidation"] for job in jobs)


def test_rejects_non_success_source(tmp_path: Path) -> None:
    source = _source_stage1(tmp_path, 1)
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["status"] = "failed"
    source.write_text(json.dumps(payload), encoding="utf-8")

    try:
        prepare._prepare_source(source, tmp_path / "prepared", 1)
    except ValueError as exc:
        assert "did not succeed" in str(exc)
    else:
        raise AssertionError("A failed source stage-1 artifact must be rejected")


def test_rejects_source_without_explicit_charge_state_contract(tmp_path: Path) -> None:
    source = _source_stage1(tmp_path, 1)
    payload = json.loads(source.read_text(encoding="utf-8"))
    del payload["states"]["reduction_q_minus_1"]
    source.write_text(json.dumps(payload), encoding="utf-8")

    try:
        prepare._prepare_source(source, tmp_path / "prepared", 1)
    except ValueError as exc:
        assert "explicit reference/reduction/oxidation state" in str(exc)
    else:
        raise AssertionError("A source with an implicit redox state must be rejected")
