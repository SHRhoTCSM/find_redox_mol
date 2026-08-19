from __future__ import annotations

import copy
import csv
import json

import pytest

from redox_common import normalize_metadata
from validate_benchmark_manifest import (
    DEFAULT_MANIFEST,
    select_compatibility,
    validate_manifest,
)


def _payload():
    with DEFAULT_MANIFEST.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.mark.unit
def test_manifest_is_cluster_focused_and_has_primary_minimum() -> None:
    payload = _payload()
    errors, counts = validate_manifest(payload, minimum_cases=10)
    assert errors == []
    assert counts == {
        "sets": 3,
        "cases": 31,
        "pair_or_cluster": 31,
        "primary_cases": 11,
        "monomers": 0,
    }


@pytest.mark.unit
def test_primary_smd_set_has_ten_clusters_plus_one_pair() -> None:
    payload = _payload()
    primary = next(item for item in payload["sets"] if item.get("primary"))
    kinds = [case["system_kind"] for case in primary["cases"]]
    assert primary["set_id"] == "MULTI_LI_EC_SMD_11"
    assert kinds.count("cluster") == 10
    assert kinds.count("pair") == 1
    assert "molecule" not in kinds


@pytest.mark.unit
def test_only_requested_functionals_and_basis_sets_are_retained() -> None:
    payload = _payload()
    profiles = payload["method_profiles"].values()
    assert {profile["xc"] for profile in profiles} <= {"wb97x-d3bj", "b3lyp"}
    used_basis = {
        profile[key]
        for profile in profiles
        for key in ("geometry_basis", "energy_basis")
    }
    assert used_basis <= {"def2-svpd", "def2-tzvpd", "6-311++G(d,p)"}


@pytest.mark.unit
def test_eclipf6_uses_published_article_title_without_adopting_its_method() -> None:
    source = _payload()["references"]["eclipf6_paired_gas_candidate"]
    assert source["title"] == (
        "An Accurate Charge-Aware Machine-Learning Interatomic Potential for the "
        "Reduction of Li-Ion Battery Electrolytes in Solution"
    )
    assert source["doi"] == "10.1021/acs.jctc.5c01735"
    assert source["citation_source_pdf_sha256"] == (
        "34f1af990e463debd0246d12574a9cc9d8482b6ca5c3fdc3c26402e6dc423a7b"
    )
    assert "not adopted" in source["protocol_use_note"]


@pytest.mark.unit
def test_method_solvent_compatibility_matrix_is_explicit() -> None:
    payload = _payload()
    wb_smd = select_compatibility(payload, "wb97x_tzvpd_paper", "smd")
    wb_pcm = select_compatibility(payload, "wb97x_tzvpd_paper", "pcm")
    b3_pcm = select_compatibility(payload, "b3lyp_6311ppgdp", "pcm")
    b3_smd = select_compatibility(payload, "b3lyp_6311ppgdp", "smd")
    assert wb_smd is not None and wb_smd["case_count"] == 11
    assert wb_pcm is not None and wb_pcm["case_count"] == 6
    assert b3_pcm is not None and b3_pcm["case_count"] == 14
    assert b3_smd is not None and b3_smd["case_count"] == 0


@pytest.mark.unit
def test_manifest_scope_minimum_cannot_be_lowered_by_cli() -> None:
    payload = _payload()
    payload["sets"][0]["cases"] = payload["sets"][0]["cases"][:9]
    payload["compatibility_matrix"][0]["case_count"] = 9
    payload["compatibility_matrix"][1]["case_count"] = 9
    errors, _ = validate_manifest(payload, minimum_cases=1)
    assert any("primary cases; at least 10" in error for error in errors)


@pytest.mark.unit
def test_solvent_profile_and_matrix_model_must_agree() -> None:
    payload = copy.deepcopy(_payload())
    payload["compatibility_matrix"][0]["solvent_model"] = "pcm"
    errors, _ = validate_manifest(payload, minimum_cases=10)
    assert any("duplicate lane" in error for error in errors)
    assert any("does not reference a pcm solvent profile" in error for error in errors)


@pytest.mark.unit
def test_redox_metadata_and_paper_values_are_mandatory() -> None:
    payload = copy.deepcopy(_payload())
    case = payload["sets"][0]["cases"][0]
    case.pop("direction")
    case["paper_E1_V_vs_Li"] = float("nan")
    errors, _ = validate_manifest(payload, minimum_cases=10)
    assert any("requires a valid direction" in error for error in errors)
    assert any("must be a finite numeric value" in error for error in errors)


@pytest.mark.unit
def test_liec3pf6_manifest_uses_composition_total_charge() -> None:
    payload = _payload()
    primary = next(item for item in payload["sets"] if item.get("primary"))
    case = next(
        item for item in primary["cases"] if item["case_id"] == "smd_liec3pf6_e1"
    )
    assert (
        case["reference_charge"],
        case["reference_spin_2S"],
        case["target_charge"],
        case["target_spin_2S"],
    ) == (0, 0, -1, 1)
    assert case["charge_assignment_status"].startswith("project_composition_convention")


@pytest.mark.unit
def test_liec3pf6_metadata_default_reduction_is_q0_to_qm1(tmp_path) -> None:
    # Li(EC)3PF6 = Li C9 H12 O9 P F6. Geometry quality is irrelevant to this
    # metadata/state-contract test; distinct coordinates keep the XYZ well formed.
    elements = ["Li", "P", *(["F"] * 6), *(["C"] * 9), *(["H"] * 12), *(["O"] * 9)]
    xyz_path = tmp_path / "liec3pf6.xyz"
    xyz_lines = [str(len(elements)), "LiEC3PF6 charge-state fixture"]
    xyz_lines.extend(
        f"{element} {index * 0.2:.6f} 0.000000 0.000000"
        for index, element in enumerate(elements)
    )
    xyz_path.write_text("\n".join(xyz_lines) + "\n", encoding="utf-8")

    normalized = normalize_metadata(
        {
            "tag": "liec3pf6_q0_default_reduction",
            "xyz_path": str(xyz_path),
            "reference_charge": 0,
            "reference_spin": 0,
        },
        tmp_path / "liec3pf6.json",
    )
    states = normalized["states"]
    assert states["reference_q"]["charge"] == 0
    assert states["reference_q"]["spin"] == 0
    assert states["reduction_q_minus_1"]["charge"] == -1
    assert states["reduction_q_minus_1"]["spin"] == 1


@pytest.mark.unit
def test_nested_generic_metadata_is_consumed_by_stage_core(tmp_path) -> None:
    xyz_path = tmp_path / "nested.xyz"
    xyz_path.write_text(
        "3\nnested generic metadata\nLi 0 0 0\nO 1.8 0 0\nC 2.9 0 0\n",
        encoding="utf-8",
    )
    normalized = normalize_metadata(
        {
            "tag": "nested_generic",
            "geometry": {
                "xyz_path": str(xyz_path),
                "fragments": [
                    {"fragment_id": "li1", "atom_indices": [0]},
                    {"fragment_id": "solvent1", "atom_indices": [1, 2]},
                ],
            },
            "states": {
                "reference": {"charge": 1, "spin": 0},
                "reduction": {"charge": 0, "spin": 1},
                "oxidation": {"charge": 2, "spin": 1},
            },
        },
        tmp_path / "nested.json",
    )

    assert normalized["xyz_path"] == str(xyz_path.resolve())
    assert normalized["states"]["reference_q"]["charge"] == 1
    assert normalized["states"]["reduction_q_minus_1"]["charge"] == 0
    assert normalized["states"]["oxidation_q_plus_1"]["charge"] == 2
    assert [fragment["fragment_id"] for fragment in normalized["fragments"]] == [
        "li1",
        "solvent1",
    ]


@pytest.mark.unit
def test_benchmark_csv_is_normalized_and_matches_manifest_values() -> None:
    payload = _payload()
    csv_path = DEFAULT_MANIFEST.with_name("benchmark_cases.csv")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    assert reader.fieldnames is not None
    expected_columns = {
        "row_id", "set_id", "case_id", "primary", "system_kind",
        "validation_structure", "observable_variant", "reference_value", "unit",
        "reference_charge", "reference_spin_2S", "target_charge", "target_spin_2S",
        "paper_geometry_method", "paper_energy_method", "solvent_model",
        "solvent_parameters", "thermal_and_reference", "structure_status",
        "reference_structure_locator", "seed_structure_locator",
        "expected_local_xyz_glob", "source_review_status", "source_doi",
        "source_url", "source_table_locator", "match_level", "audit_note",
    }
    assert set(reader.fieldnames) == expected_columns
    assert len(rows) == 41
    assert len({row["row_id"] for row in rows}) == 41
    assert len({row["case_id"] for row in rows}) == 31
    assert all(None not in row and set(row) == expected_columns for row in rows)
    assert {row["solvent_model"] for row in rows} == {"smd", "pcm"}
    row_values = {
        (row["case_id"], row["observable_variant"]): float(row["reference_value"])
        for row in rows
    }
    field_to_variant = {
        "paper_E1_V_vs_Li": "E1",
        "paper_E2_V_vs_Li": "E2",
        "paper_wb97x_cpcm_V": "CPCM",
        "paper_wb97x_smd_V": "SMD",
        "paper_lumo_eV": "KS_LUMO",
    }
    for benchmark_set in payload["sets"]:
        for case in benchmark_set["cases"]:
            for field, variant in field_to_variant.items():
                if field in case:
                    assert row_values[(case["case_id"], variant)] == pytest.approx(case[field])

    liec3pf6 = next(row for row in rows if row["case_id"] == "smd_liec3pf6_e1")
    assert (
        int(liec3pf6["reference_charge"]),
        int(liec3pf6["reference_spin_2S"]),
        int(liec3pf6["target_charge"]),
        int(liec3pf6["target_spin_2S"]),
    ) == (0, 0, -1, 1)
