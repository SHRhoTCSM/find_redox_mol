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


SUMMARY_SCHEMA_VERSION = 2


CONFORMER_COLUMNS = (
    "n",
    "conformer",
    "tag",
    "case_id",
    "direction",
    "collection_comparability_status",
    "collection_comparability_message",
    "cross_n_comparison_status",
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
    "radical_analysis_error",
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
    "collection_comparability_status",
    "collection_comparability_message",
    "cross_n_comparison_status",
    "collection_contract_warnings",
    "collection_contract_error",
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


def _summary_schema_mode(payload: Mapping[str, Any]) -> str:
    """Validate the summary envelope while retaining unversioned legacy input."""

    if "schema_version" not in payload:
        return "legacy_unversioned"

    version = payload.get("schema_version")
    if type(version) is not int or version != SUMMARY_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported LiEC summary schema_version "
            f"{version!r}; expected integer {SUMMARY_SCHEMA_VERSION}, or omit the "
            "field only for an unversioned legacy summary"
        )
    if "collection_comparability" not in payload:
        raise ValueError(
            "LiEC summary schema_version=2 requires collection_comparability"
        )
    return "v2"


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


def _remove_requested_output_entry(path: Path) -> bool:
    """Remove only the requested file entry, never a resolved symlink target."""

    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = Path.cwd() / expanded
    requested = expanded.parent.resolve(strict=False) / expanded.name
    if requested.is_symlink() or requested.is_file():
        requested.unlink()
        return True
    # Directories and other non-regular filesystem objects are never removed.
    return False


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
                    or row.get("radical_analysis_error")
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
    *,
    collection_report: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Flatten selected-state tags kept inside each thermal model."""

    flattened: list[dict[str, Any]] = []
    report = dict(collection_report or {})
    for source in minima:
        row = dict(source)
        row.setdefault("collection_comparability_status", report.get("status"))
        row.setdefault("collection_comparability_message", report.get("message"))
        row.setdefault(
            "cross_n_comparison_status",
            report.get("cross_n_comparison_status"),
        )
        row.setdefault("collection_contract_warnings", report.get("warnings"))
        row.setdefault("collection_contract_error", report.get("error"))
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


def collection_report(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Read authoritative comparability, with legacy-summary fallback only."""

    if "collection_comparability" in payload:
        raw = payload.get("collection_comparability")
        if not isinstance(raw, Mapping):
            raise ValueError("collection_comparability must be an object")
        required = {
            "status",
            "message",
            "cross_n_comparison_status",
            "warnings",
            "error",
            "aggregation_scope",
            "cross_n_energy_combination_performed",
        }
        missing = sorted(required - set(raw))
        if missing:
            raise ValueError(
                f"collection_comparability is missing required fields: {missing}"
            )
        status = raw.get("status")
        if status not in {"valid", "warning", "error", "not_applicable"}:
            raise ValueError(
                f"collection_comparability has invalid status: {status!r}"
            )
        message = raw.get("message")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("collection_comparability.message must be non-empty")
        cross_n_status = raw.get("cross_n_comparison_status")
        if not isinstance(cross_n_status, str) or not cross_n_status.strip():
            raise ValueError(
                "collection_comparability.cross_n_comparison_status must be non-empty"
            )
        raw_warnings = raw.get("warnings")
        if not isinstance(raw_warnings, list) or not all(
            isinstance(item, str) and item.strip() for item in raw_warnings
        ):
            raise ValueError(
                "collection_comparability.warnings must be a list of non-empty strings"
            )
        error = raw.get("error")
        if error is not None and (not isinstance(error, str) or not error.strip()):
            raise ValueError(
                "collection_comparability.error must be null or a non-empty string"
            )
        aggregation_scope = raw.get("aggregation_scope")
        if aggregation_scope is not None and not isinstance(aggregation_scope, str):
            raise ValueError(
                "collection_comparability.aggregation_scope must be null or a string"
            )
        combined = raw.get("cross_n_energy_combination_performed")
        if not isinstance(combined, bool):
            raise ValueError(
                "collection_comparability.cross_n_energy_combination_performed "
                "must be boolean"
            )
        if status == "warning" and (not raw_warnings or error is not None):
            raise ValueError(
                "warning collection_comparability requires warnings and no error"
            )
        if status == "error" and error is None:
            raise ValueError("error collection_comparability requires error detail")
        if status in {"valid", "not_applicable"} and (
            raw_warnings or error is not None
        ):
            raise ValueError(
                f"{status} collection_comparability cannot carry warnings or error"
            )
        return {
            "status": status,
            "message": message.strip(),
            "warnings": list(raw_warnings),
            "error": error,
            "cross_n_comparison_status": cross_n_status.strip(),
            "aggregation_scope": aggregation_scope,
            "cross_n_energy_combination_performed": combined,
        }

    raw_error = payload.get("collection_contract_error")
    error = str(raw_error).strip() if raw_error not in (None, "") else ""
    contract = payload.get("collection_contract")
    warnings: list[str] = []
    cross_n_status = ""
    if isinstance(contract, Mapping):
        raw_warnings = contract.get("warnings")
        if isinstance(raw_warnings, Sequence) and not isinstance(
            raw_warnings, (str, bytes)
        ):
            warnings = [str(item).strip() for item in raw_warnings if str(item).strip()]
        raw_cross_n_status = contract.get("cross_n_comparison_status")
        if raw_cross_n_status not in (None, ""):
            cross_n_status = str(raw_cross_n_status).strip()
    if error:
        status = "error"
        message = error
    elif not isinstance(contract, Mapping):
        status = "not_applicable"
        message = "No successful Stage-5 results are available for aggregation."
        cross_n_status = "not_applicable_no_successful_results"
    elif warnings or (cross_n_status and cross_n_status != "same_method_signatures"):
        status = "warning"
        if not warnings and cross_n_status:
            warnings.append(f"cross_n_comparison_status={cross_n_status}")
        message = "; ".join(warnings)
    else:
        status = "valid"
        message = "All successful per-n aggregation contracts are valid."
    return {
        "status": status,
        "message": message,
        "warnings": warnings,
        "error": error or None,
        "cross_n_comparison_status": cross_n_status,
        "aggregation_scope": (
            contract.get("aggregation_scope") if isinstance(contract, Mapping) else None
        ),
        "cross_n_energy_combination_performed": bool(
            contract.get("cross_n_energy_combination_performed", False)
            if isinstance(contract, Mapping)
            else False
        ),
    }


def _collection_annotated_rows(
    rows: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    *,
    require_annotations: bool,
) -> list[dict[str, Any]]:
    """Bind repeated row annotations to the authoritative top-level report."""

    expected = {
        "collection_comparability_status": report.get("status"),
        "collection_comparability_message": report.get("message"),
        "cross_n_comparison_status": report.get("cross_n_comparison_status"),
    }
    annotated: list[dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        for key, value in expected.items():
            if require_annotations and key not in row:
                raise ValueError(
                    f"collector row is missing authoritative comparability field {key}"
                )
            if key in row and row.get(key) != value:
                raise ValueError(
                    f"collector row {key} differs from collection_comparability"
                )
            row[key] = value
        annotated.append(row)
    return annotated


def _collection_report_banner(report: Mapping[str, Any] | None) -> str:
    if not report:
        return ""
    status = str(report.get("status") or "valid")
    detail = str(report.get("message") or "unspecified comparability status")
    return f"collection comparability: {status.upper()} - {_short_value(detail, width=150)}"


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


def write_png(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    collection_report: Mapping[str, Any] | None = None,
) -> bool:
    """Write a colored status table, returning False only if matplotlib is absent."""

    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        # Only the optional top-level package may be absent.  A broken
        # matplotlib installation with a missing transitive dependency is a
        # genuine renderer error and must reach the wrapper as nonzero.
        if exc.name != "matplotlib":
            raise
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
        title = (
            "Li+(EC)n direct-solution workflow: "
            f"{direction_label} stage status and potentials"
        )
        report_banner = _collection_report_banner(collection_report)
        if report_banner:
            title += "\n" + report_banner
        axis.set_title(
            title,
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
    _summary_schema_mode(payload)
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

    report = collection_report(payload)
    authoritative_comparability = "collection_comparability" in payload
    conformers = sorted(
        _collection_annotated_rows(
            conformers,
            report,
            require_annotations=authoritative_comparability,
        ),
        key=lambda row: (
            int(row.get("n", 0)),
            str(row.get("conformer", "")),
            str(row.get("tag", "")),
        ),
    )
    minima = sorted(
        _collection_annotated_rows(
            minima,
            report,
            require_annotations=authoritative_comparability,
        ),
        key=lambda row: int(row.get("n", 0)),
    )
    write_csv(Path(args.output_csv), conformers, CONFORMER_COLUMNS)
    write_csv(
        Path(args.output_minima_csv),
        minima_csv_rows(minima, collection_report=report),
        MINIMA_COLUMNS,
    )
    print(f"Wrote {Path(args.output_csv).expanduser().resolve()}")
    print(f"Wrote {Path(args.output_minima_csv).expanduser().resolve()}")
    if args.output_png:
        output_png = Path(args.output_png)
        try:
            rendered = write_png(
                output_png,
                conformers,
                collection_report=report,
            )
        except Exception:
            # CSV output is already durable, but an unexpected renderer failure
            # is still a real command failure.  Remove any prior PNG so callers
            # cannot mistake stale artwork for output from this invocation, then
            # let the CLI return nonzero via the original exception.
            _remove_requested_output_entry(output_png)
            raise
        if rendered is not True and rendered is not False:
            _remove_requested_output_entry(output_png)
            raise RuntimeError(
                "PNG renderer returned neither success nor optional-backend absence"
            )
        if rendered is False:
            _remove_requested_output_entry(output_png)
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
