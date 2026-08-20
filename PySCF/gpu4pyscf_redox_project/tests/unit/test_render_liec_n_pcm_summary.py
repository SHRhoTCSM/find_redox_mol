from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import render_liec_n_pcm_summary as render  # noqa: E402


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
