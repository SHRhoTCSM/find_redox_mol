from __future__ import annotations

import builtins
import csv
import json
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import render_liec_n_pcm_summary as render  # noqa: E402


def _valid_comparability() -> dict[str, object]:
    return {
        "status": "valid",
        "message": "All successful per-n aggregation contracts are valid.",
        "cross_n_comparison_status": (
            "same_physical_methods_and_thermal_protocol"
        ),
        "warnings": [],
        "error": None,
        "aggregation_scope": "independent_state_minima_within_each_n_only",
        "cross_n_energy_combination_performed": False,
    }


def test_main_accepts_schema_v2_summary(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "summary.json"
    report = _valid_comparability()
    row_annotations = {
        "collection_comparability_status": report["status"],
        "collection_comparability_message": report["message"],
        "cross_n_comparison_status": report["cross_n_comparison_status"],
    }
    source.write_text(
        json.dumps(
            {
                "schema_version": render.SUMMARY_SCHEMA_VERSION,
                "collection_comparability": report,
                "conformer_results": [
                    {
                        "n": 1,
                        "conformer": "conf01",
                        "tag": "LiEC1_conf01",
                        "status": "success",
                        **row_annotations,
                    }
                ],
                "sampled_state_minima": [
                    {"n": 1, "status": "success", **row_annotations}
                ],
            }
        ),
        encoding="utf-8",
    )
    conformers = tmp_path / "conformers.csv"
    minima = tmp_path / "minima.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "render_liec_n_pcm_summary.py",
            "--input-json",
            str(source),
            "--output-csv",
            str(conformers),
            "--output-minima-csv",
            str(minima),
        ],
    )

    assert render.main() == 0
    assert conformers.is_file()
    assert minima.is_file()


def test_schema_v2_requires_comparability_before_writing_outputs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "summary.json"
    source.write_text(
        json.dumps(
            {
                "schema_version": render.SUMMARY_SCHEMA_VERSION,
                "conformer_results": [],
                "sampled_state_minima": [],
            }
        ),
        encoding="utf-8",
    )
    conformers = tmp_path / "conformers.csv"
    minima = tmp_path / "minima.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "render_liec_n_pcm_summary.py",
            "--input-json",
            str(source),
            "--output-csv",
            str(conformers),
            "--output-minima-csv",
            str(minima),
        ],
    )

    with pytest.raises(ValueError, match="requires collection_comparability"):
        render.main()

    assert not conformers.exists()
    assert not minima.exists()


@pytest.mark.parametrize("version", [1, 3, "2", None, True, 2.0])
def test_summary_schema_rejects_unsupported_or_mistyped_versions(version) -> None:
    with pytest.raises(ValueError, match="Unsupported LiEC summary schema_version"):
        render._summary_schema_mode(
            {
                "schema_version": version,
                "collection_comparability": _valid_comparability(),
            }
        )


def test_summary_schema_accepts_absent_version_as_explicit_legacy_fallback() -> None:
    assert render._summary_schema_mode({}) == "legacy_unversioned"


def test_png_is_optional_only_when_top_level_matplotlib_is_absent(
    tmp_path: Path,
    monkeypatch,
) -> None:
    original_import = builtins.__import__

    def missing_matplotlib(name, *args, **kwargs):
        if name == "matplotlib":
            raise ModuleNotFoundError(
                "No module named 'matplotlib'",
                name="matplotlib",
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_matplotlib)

    assert render.write_png(tmp_path / "status.png", []) is False


def test_png_propagates_missing_transitive_renderer_dependency(
    tmp_path: Path,
    monkeypatch,
) -> None:
    original_import = builtins.__import__

    def broken_matplotlib(name, *args, **kwargs):
        if name == "matplotlib":
            raise ModuleNotFoundError("No module named 'numpy'", name="numpy")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_matplotlib)

    with pytest.raises(ModuleNotFoundError, match="numpy"):
        render.write_png(tmp_path / "status.png", [])


def test_stale_png_cleanup_refuses_directory(tmp_path: Path) -> None:
    output_directory = tmp_path / "status.png"
    output_directory.mkdir()

    assert render._remove_requested_output_entry(output_directory) is False
    assert output_directory.is_dir()


def test_csv_tables_preserve_stage_statuses_results_and_warnings(tmp_path: Path) -> None:
    conformers = [
        {
            "n": 2,
            "conformer": "conf01",
            "tag": "case_conf01",
            "direction": "reduction",
            "status": "failed",
            "stale_upstream_reason": "selected Stage 2 changed",
            "stage5_contract_error": "",
            "stage1_status": "success",
            "stage2_status": "success",
            "stage3_status": "optional_not_requested_or_missing",
            "stage4_status": "failed",
            "stage5_status": "missing",
            "failure_stage": "stage4",
            "failure_category": "scf_convergence",
            "failure_error_message": "SCF did not converge",
            "radical_analysis_error": "ValueError: corrupt radical sidecar",
            "computed_V_vs_Li_qrrho": None,
        }
    ]
    minima = [
        {
            "n": 2,
            "direction": "reduction",
            "status": "partial_success",
            "successful_conformer_count": 2,
            "expected_conformer_count": 3,
            "aggregation_error": "",
            "warnings": ["not_all_expected_conformers_succeeded"],
            "models": {
                "rrho": {
                    "reference_selected_tag": "case_conf02",
                    "target_selected_tag": "case_conf03",
                }
            },
        }
    ]
    conformer_csv = tmp_path / "conformers.csv"
    minima_csv = tmp_path / "minima.csv"

    render.write_csv(conformer_csv, conformers, render.CONFORMER_COLUMNS)
    render.write_csv(
        minima_csv,
        render.minima_csv_rows(minima),
        render.MINIMA_COLUMNS,
    )

    with conformer_csv.open(newline="", encoding="utf-8-sig") as handle:
        row = next(csv.DictReader(handle))
    assert row["stage1_status"] == "success"
    assert row["stale_upstream_reason"] == "selected Stage 2 changed"
    assert row["stage3_status"] == "optional_not_requested_or_missing"
    assert row["stage4_status"] == "failed"
    assert row["stage5_status"] == "missing"
    assert row["failure_category"] == "scf_convergence"
    assert row["radical_analysis_error"] == "ValueError: corrupt radical sidecar"
    assert row["computed_V_vs_Li_qrrho"] == ""

    with minima_csv.open(newline="", encoding="utf-8-sig") as handle:
        minimum = next(csv.DictReader(handle))
    assert minimum["status"] == "partial_success"
    assert minimum["direction"] == "reduction"
    assert minimum["rrho_reference_selected_tag"] == "case_conf02"
    assert minimum["rrho_target_selected_tag"] == "case_conf03"
    assert minimum["warnings"] == '["not_all_expected_conformers_succeeded"]'


def test_png_failure_cell_falls_back_to_provenance_reason() -> None:
    _, rows = render.png_table_data(
        [
            {
                "n": 2,
                "conformer": "conf01",
                "tag": "case_conf01",
                "status": "stale_upstream",
                "stale_upstream_reason": "Stage 4 points to a different Stage 2",
            }
        ]
    )

    assert rows[0][-1].startswith("Stage 4 points")


def test_png_failure_cell_exposes_isolated_radical_artifact_error() -> None:
    _, rows = render.png_table_data(
        [
            {
                "n": 2,
                "conformer": "conf01",
                "tag": "case_conf01",
                "status": "success",
                "radical_analysis_status": "invalid_artifact",
                "radical_analysis_error": "ValueError: radical schema is corrupt",
            }
        ]
    )

    assert rows[0][-1].startswith("ValueError: radical")
    assert "radical_analysis_error" in render.CONFORMER_COLUMNS


def test_png_table_data_has_blocking_stages_and_potentials() -> None:
    headers, rows = render.png_table_data(
        [
            {
                "n": 1,
                "conformer": "conf01",
                "tag": "LiEC1_conf01",
                "stage1_status": "success",
                "stage2_status": "success",
                "stage3_status": "optional_not_requested_or_missing",
                "stage4_status": "success",
                "stage5_status": "success",
                "status": "success",
                "computed_V_vs_Li_electronic": 0.612345,
                "computed_V_vs_Li_rrho": 0.61,
                "computed_V_vs_Li_qrrho": 0.60,
            }
        ]
    )

    assert headers == [
        "n",
        "conf",
        "tag",
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
        "overall",
        "V elec",
        "V RRHO",
        "V qRRHO",
        "failure",
    ]
    assert rows[0][3:5] == ["success", "success"]
    assert rows[0][5] == "optional/missing"
    assert rows[0][6:9] == ["success", "success", "success"]
    assert rows[0][9:12] == ["0.6123", "0.6100", "0.6000"]


def test_main_keeps_json_derived_csv_when_png_backend_is_unavailable(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    source = tmp_path / "summary.json"
    source.write_text(
        json.dumps(
            {
                "collection_contract": {
                    "cross_n_comparison_status": (
                        "physical_method_mismatch_reported_"
                        "no_cross_n_energy_combination"
                    ),
                    "warnings": ["method signatures differ across cluster sizes"],
                },
                "collection_contract_error": None,
                "conformer_results": [
                    {
                        "n": 1,
                        "conformer": "conf01",
                        "tag": "LiEC1_conf01",
                        "status": "success",
                    }
                ],
                "sampled_state_minima": [{"n": 1, "status": "success"}],
            }
        ),
        encoding="utf-8",
    )
    conformers = tmp_path / "conformers.csv"
    minima = tmp_path / "minima.csv"
    png = tmp_path / "status.png"
    monkeypatch.setattr(render, "write_png", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "render_liec_n_pcm_summary.py",
            "--input-json",
            str(source),
            "--output-csv",
            str(conformers),
            "--output-minima-csv",
            str(minima),
            "--output-png",
            str(png),
        ],
    )

    assert render.main() == 0
    assert conformers.is_file()
    assert minima.is_file()
    assert not png.exists()
    assert "CSV tables were written" in capsys.readouterr().err
    with conformers.open(newline="", encoding="utf-8-sig") as handle:
        conformer_row = next(csv.DictReader(handle))
    with minima.open(newline="", encoding="utf-8-sig") as handle:
        minimum_row = next(csv.DictReader(handle))
    assert conformer_row["collection_comparability_status"] == "warning"
    assert minimum_row["collection_comparability_status"] == "warning"
    assert "method signatures differ" in minimum_row["collection_contract_warnings"]
    assert "WARNING" in render._collection_report_banner(
        render.collection_report(json.loads(source.read_text(encoding="utf-8")))
    )


def test_collection_report_marks_collector_contract_error() -> None:
    report = render.collection_report(
        {
            "collection_contract": None,
            "collection_contract_error": "ValueError: incompatible calibration",
        }
    )

    assert report == {
        "status": "error",
        "message": "ValueError: incompatible calibration",
        "warnings": [],
        "error": "ValueError: incompatible calibration",
        "cross_n_comparison_status": "",
        "aggregation_scope": None,
        "cross_n_energy_combination_performed": False,
    }
    assert "ERROR" in render._collection_report_banner(report)
    assert "incompatible calibration" in render._collection_report_banner(report)


def test_collection_report_prefers_and_validates_authoritative_comparability() -> None:
    comparability = {
        "status": "warning",
        "message": "physical methods differ across n",
        "cross_n_comparison_status": (
            "physical_method_mismatch_reported_no_cross_n_energy_combination"
        ),
        "warnings": ["physical methods differ across n"],
        "error": None,
        "aggregation_scope": "within_n_only",
        "cross_n_energy_combination_performed": False,
    }
    report = render.collection_report(
        {
            "collection_comparability": comparability,
            # Contradictory legacy fields must not be independently re-derived.
            "collection_contract": None,
            "collection_contract_error": "legacy error that must be ignored",
        }
    )

    assert report == comparability
    rows = render._collection_annotated_rows(
        [
            {
                "collection_comparability_status": "warning",
                "collection_comparability_message": (
                    "physical methods differ across n"
                ),
                "cross_n_comparison_status": (
                    "physical_method_mismatch_reported_"
                    "no_cross_n_energy_combination"
                ),
            }
        ],
        report,
        require_annotations=True,
    )
    assert rows[0]["collection_comparability_status"] == "warning"

    with pytest.raises(ValueError, match="differs from collection_comparability"):
        render._collection_annotated_rows(
            [
                {
                    "collection_comparability_status": "valid",
                    "collection_comparability_message": (
                        "physical methods differ across n"
                    ),
                    "cross_n_comparison_status": (
                        "physical_method_mismatch_reported_"
                        "no_cross_n_energy_combination"
                    ),
                }
            ],
            report,
            require_annotations=True,
        )


def test_collection_report_rejects_malformed_authoritative_comparability() -> None:
    with pytest.raises(ValueError, match="missing required fields"):
        render.collection_report(
            {
                "collection_comparability": {
                    "status": "valid",
                    "message": "valid",
                }
            }
        )


def test_collection_report_marks_missing_successful_contract_not_applicable() -> None:
    report = render.collection_report(
        {
            "collection_contract": None,
            "collection_contract_error": None,
        }
    )

    assert report["status"] == "not_applicable"
    assert report["warnings"] == []
    assert report["error"] is None
    minimum = render.minima_csv_rows(
        [{"n": 1, "status": "no_successful_conformers"}],
        collection_report=report,
    )[0]
    assert minimum["collection_comparability_status"] == "not_applicable"
    assert "No successful Stage-5 result" in minimum[
        "collection_comparability_message"
    ]
    banner = render._collection_report_banner(report)
    assert "NOT_APPLICABLE" in banner
    assert "No successful Stage-5 result" in banner


def test_main_propagates_unexpected_png_failure_and_removes_stale_png(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "summary.json"
    source.write_text(
        json.dumps(
            {
                "conformer_results": [
                    {
                        "n": 1,
                        "conformer": "conf01",
                        "tag": "LiEC1_conf01",
                        "status": "failed",
                    }
                ],
                "sampled_state_minima": [
                    {
                        "n": 1,
                        "status": "no_successful_conformers",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    conformers = tmp_path / "conformers.csv"
    minima = tmp_path / "minima.csv"
    png = tmp_path / "status.png"
    external_sentinel = tmp_path / "external-sentinel.png"
    external_sentinel.write_bytes(b"external-sentinel")
    try:
        png.symlink_to(external_sentinel)
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    def fail_png(*args, **kwargs):
        raise RuntimeError("renderer backend failed")

    monkeypatch.setattr(render, "write_png", fail_png)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "render_liec_n_pcm_summary.py",
            "--input-json",
            str(source),
            "--output-csv",
            str(conformers),
            "--output-minima-csv",
            str(minima),
            "--output-png",
            str(png),
        ],
    )

    with pytest.raises(RuntimeError, match="renderer backend failed"):
        render.main()

    assert conformers.is_file()
    assert minima.is_file()
    assert not png.exists()
    assert not png.is_symlink()
    assert external_sentinel.read_bytes() == b"external-sentinel"
