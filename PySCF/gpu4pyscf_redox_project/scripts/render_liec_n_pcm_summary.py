#!/usr/bin/env python3
"""Render the Li+(EC)n collector JSON as auditable CSV and a compact PNG table."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence


CONFORMER_COLUMNS = (
    "n",
    "conformer",
    "tag",
    "case_id",
    "direction",
    "status",
    "stale_upstream_reason",
    "stage5_contract_error",
    "stage1_status",
    "stage2_status",
    "stage3_status",
    "stage4_status",
    "stage5_status",
    "failure_stage",
    "failure_category",
    "failure_error_type",
    "failure_error_message",
    "failure_scf_attempt_count",
    "failure_min_frequency_cm1",
    "failure_imaginary_frequency_classification",
    "computed_V_vs_Li_electronic",
    "computed_V_vs_Li_rrho",
    "computed_V_vs_Li_qrrho",
    "paper_V_vs_Li",
    "delta_V_electronic",
    "frequency_recovery_partial_sign_success",
    "frequency_recovery_minimum_not_guaranteed",
    "frequency_recovery_minimum_validated",
    "frequency_recovery_exact_hessian_status",
    "frequency_recovery_exact_hessian_corrections_used",
    "radical_analysis_status",
    "radical_classification",
    "radical_dominant_fragment_id",
    "radical_dominant_fragment_label",
    "stage5_json",
    "radical_analysis_json",
)

MINIMA_COLUMNS = (
    "n",
    "direction",
    "status",
    "successful_conformer_count",
    "expected_conformer_count",
    "sampled_minimum_not_guaranteed",
    "computed_V_vs_Li_electronic",
    "electronic_reference_selected_tag",
    "electronic_target_selected_tag",
    "computed_V_vs_Li_rrho",
    "rrho_reference_selected_tag",
    "rrho_target_selected_tag",
    "computed_V_vs_Li_qrrho",
    "qrrho_reference_selected_tag",
    "qrrho_target_selected_tag",
    "paper_V_vs_Li_electronic_CPCM_Table4",
    "delta_V_electronic",
    "aggregation_error",
    "warnings",
)

PNG_COLUMNS = (
    ("n", "n"),
    ("conformer", "conf"),
    ("tag", "tag"),
    ("stage1_status", "S1"),
    ("stage2_status", "S2"),
    ("stage3_status", "S3"),
    ("stage4_status", "S4"),
    ("stage5_status", "S5"),
    ("status", "overall"),
    ("computed_V_vs_Li_electronic", "V elec"),
    ("computed_V_vs_Li_rrho", "V RRHO"),
    ("computed_V_vs_Li_qrrho", "V qRRHO"),
    ("failure_category", "failure"),
)


def _json_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(columns),
                extrasaction="ignore",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {column: _json_cell(row.get(column)) for column in columns}
                )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _short_value(value: Any, *, width: int = 26) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        text = "yes" if value else "no"
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        text = f"{number:.4f}" if math.isfinite(number) else "invalid"
    else:
        text = " ".join(str(value).split())
    return text if len(text) <= width else text[: width - 3] + "..."


def _png_value(key: str, value: Any) -> str:
    compact_statuses = {
        "optional_not_requested_or_missing": "optional/missing",
        "skipped_current": "current",
        "not_locatable": "unknown",
    }
    if key in {
        "stage1_status",
        "stage2_status",
        "stage3_status",
        "stage4_status",
        "stage5_status",
        "status",
    }:
        normalized = str(value or "")
        if normalized in compact_statuses:
            return compact_statuses[normalized]
    return _short_value(value, width=42 if key == "tag" else 24)


def png_table_data(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[list[str]]]:
    headers = [label for _, label in PNG_COLUMNS]
    values = [
        [
            _png_value(
                key,
                (
                    row.get(key)
                    if key != "failure_category" or row.get(key)
                    else row.get("stage5_contract_error")
                    or row.get("stale_upstream_reason")
                    or row.get("failure_error_type")
                ),
            )
            for key, _ in PNG_COLUMNS
        ]
        for row in rows
    ]
    return headers, values


def minima_csv_rows(
    minima: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten selected-state tags kept inside each thermal model."""

    flattened: list[dict[str, Any]] = []
    for source in minima:
        row = dict(source)
        models = source.get("models")
        if isinstance(models, Mapping):
            for model in ("electronic", "rrho", "qrrho"):
                model_data = models.get(model)
                if not isinstance(model_data, Mapping):
                    continue
                row.setdefault(
                    f"{model}_reference_selected_tag",
                    model_data.get("reference_selected_tag"),
                )
                row.setdefault(
                    f"{model}_target_selected_tag",
                    model_data.get("target_selected_tag"),
                )
        flattened.append(row)
    return flattened


def _status_color(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"success", "skipped_current"}:
        return "#c6efce"
    if normalized in {"", "none", "not_requested"}:
        return "#eeeeee"
    if any(token in normalized for token in ("fail", "block", "exhaust", "stale", "invalid")):
        return "#ffc7ce"
    if any(token in normalized for token in ("missing", "unknown", "not_locatable")):
        return "#ffeb9c"
    return "#ddebf7"


def write_png(path: Path, rows: Sequence[Mapping[str, Any]]) -> bool:
    """Write a colored status table, returning False only if matplotlib is absent."""

    try:
        import matplotlib
    except ModuleNotFoundError:
        return False
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    headers, values = png_table_data(rows)
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.png")
    height = max(3.0, 0.48 * (len(values) + 3))
    figure, axis = plt.subplots(figsize=(24, height))
    try:
        axis.axis("off")
        table = axis.table(
            cellText=values,
            colLabels=headers,
            loc="center",
            cellLoc="center",
            colWidths=[
                0.035,
                0.055,
                0.20,
                0.042,
                0.042,
                0.042,
                0.042,
                0.042,
                0.07,
                0.062,
                0.062,
                0.062,
                0.17,
            ],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1.0, 1.45)
        for column in range(len(headers)):
            header = table[(0, column)]
            header.set_facecolor("#1f4e78")
            header.get_text().set_color("white")
            header.get_text().set_weight("bold")
        status_keys = {
            "stage1_status",
            "stage2_status",
            "stage3_status",
            "stage4_status",
            "stage5_status",
            "status",
        }
        for row_index, source in enumerate(rows, start=1):
            for column_index, (key, _) in enumerate(PNG_COLUMNS):
                if key in status_keys:
                    table[(row_index, column_index)].set_facecolor(
                        _status_color(str(source.get(key, "")))
                    )
        directions = sorted(
            {
                str(row.get("direction"))
                for row in rows
                if row.get("direction")
            }
        )
        direction_label = ", ".join(directions) if directions else "unspecified"
        axis.set_title(
            "Li+(EC)n direct-solution workflow: "
            f"{direction_label} stage status and potentials",
            fontsize=13,
            fontweight="bold",
            pad=18,
        )
        figure.savefig(
            temporary,
            dpi=180,
            bbox_inches="tight",
            facecolor="white",
            format="png",
        )
        os.replace(temporary, path)
    finally:
        plt.close(figure)
        if temporary.exists():
            temporary.unlink()
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-minima-csv", required=True)
    parser.add_argument("--output-png", default=None)
    args = parser.parse_args()

    input_path = Path(args.input_json).expanduser().resolve()
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("LiEC summary JSON root must be an object")
    conformers = payload.get("conformer_results")
    minima = payload.get("sampled_state_minima")
    if not isinstance(conformers, list) or not all(
        isinstance(row, dict) for row in conformers
    ):
        raise ValueError("LiEC summary conformer_results must be a list of objects")
    if not isinstance(minima, list) or not all(
        isinstance(row, dict) for row in minima
    ):
        raise ValueError("LiEC summary sampled_state_minima must be a list of objects")

    conformers = sorted(
        conformers,
        key=lambda row: (
            int(row.get("n", 0)),
            str(row.get("conformer", "")),
            str(row.get("tag", "")),
        ),
    )
    minima = sorted(minima, key=lambda row: int(row.get("n", 0)))
    write_csv(Path(args.output_csv), conformers, CONFORMER_COLUMNS)
    write_csv(
        Path(args.output_minima_csv),
        minima_csv_rows(minima),
        MINIMA_COLUMNS,
    )
    print(f"Wrote {Path(args.output_csv).expanduser().resolve()}")
    print(f"Wrote {Path(args.output_minima_csv).expanduser().resolve()}")
    if args.output_png:
        output_png = Path(args.output_png)
        try:
            rendered = write_png(output_png, conformers)
        except Exception as exc:
            rendered = None
            print(
                f"PNG table skipped after {type(exc).__name__}: {exc}; "
                "CSV tables were written.",
                file=sys.stderr,
            )
        if rendered is not True:
            stale_png = output_png.expanduser().resolve()
            if stale_png.is_file():
                stale_png.unlink()
        if rendered:
            print(f"Wrote {output_png.expanduser().resolve()}")
        elif rendered is False:
            print(
                "PNG table skipped because matplotlib is not installed; "
                "CSV tables were written.",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
