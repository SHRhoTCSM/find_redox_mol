#!/usr/bin/env python3
"""
Stage 5 adiabatic relaxation JSON의 값을 원본 대표구조 CSV에 합치고,
composition별 분포를 PNG로 그린다.

collect_frontier_and_plot.py / collect_vertical_and_plot.py와 같은 디렉터리
구조를 가정한다.

RESULTS_ROOT/
  mix_all_near_equal/
    3.00A_Li/
      over_threshold_10percent_xyz_representative_carbonyl_li_distance.csv
      results_stage5/reduction/json/CIP_000000_0000.adiabatic_reduction.json  (EA)
      results_stage5/oxidation/json/CIP_000000_0000.adiabatic_oxidation.json  (IP)

--mode 옵션으로 EA/IP/둘 다 중에서 무엇을 합치고 그릴지 선택한다.
  ea   : stage5/reduction(adiabatic_ea_eV)만 사용
  ip   : stage5/oxidation(adiabatic_ip_eV)만 사용
  both : 둘 다 사용, 2개 패널로 그림

출력:
  1. 각 입력 CSV 옆: <입력 CSV stem>_with_adiabatic_<mode>.csv
  2. RESULTS_ROOT 아래: all_compositions_adiabatic_<mode>.csv
  3. RESULTS_ROOT 아래: all_compositions_adiabatic_<mode>.png

실행 예:
  python collect_adiabatic_and_plot.py \
    --results-root /home/rhosh/find_redox_mol/PySCF/results_cluster_fragments \
    --mode both
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Iterable

# GUI가 없는 계산 서버에서도 PNG를 저장할 수 있도록 비대화형 backend를 사용한다.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_ROOT = Path("/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments")
DEFAULT_CSV_NAME = (
    "over_threshold_10percent_xyz_representative_carbonyl_li_distance.csv"
)

# mode별 stage 하위 디렉터리/JSON 접미사/값 컬럼/그림 라벨/색상을 한곳에 정의한다.
MODE_CONFIG: dict[str, dict[str, str]] = {
    "ea": {
        "stage_subdir": "results_stage5/reduction",
        "json_suffix": "adiabatic_reduction.json",
        "value_key": "adiabatic_ea_eV",
        "label": "Adiabatic EA (eV)",
        "color": "#3568B8",
    },
    "ip": {
        "stage_subdir": "results_stage5/oxidation",
        "json_suffix": "adiabatic_oxidation.json",
        "value_key": "adiabatic_ip_eV",
        "label": "Adiabatic IP (eV)",
        "color": "#D66A3A",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "대표구조 CSV와 results_stage5/{reduction,oxidation}/json/*.adiabatic_*.json을 "
            "결합하고 composition별 adiabatic EA/IP 분포 그림을 만든다."
        )
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"DFT 결과 최상위 경로 (기본값: {DEFAULT_ROOT})",
    )
    parser.add_argument(
        "--csv-name",
        default=DEFAULT_CSV_NAME,
        help="각 조성 디렉터리에서 찾을 대표구조 CSV 파일명",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help=(
            "처리할 1단계 하위 디렉터리 이름. 예: pure_EMC mix_EC_EMC_1to1. "
            "생략하면 results-root 아래에서 csv-name을 재귀적으로 모두 찾는다."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["ea", "ip", "both"],
        default="both",
        help=(
            "adiabatic EA(stage5 reduction, ea) / adiabatic IP(stage5 oxidation, ip) / "
            "둘 다(both) 중 선택. 기본값: both"
        ),
    )
    parser.add_argument(
        "--combined-csv",
        type=Path,
        default=None,
        help=(
            "통합 CSV 출력 경로 "
            "(기본값: results-root/all_compositions_adiabatic_<mode>.csv)"
        ),
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help=(
            "PNG 출력 경로 "
            "(기본값: results-root/all_compositions_adiabatic_<mode>.png)"
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG 해상도 (기본값: 300)",
    )
    return parser.parse_args()


def modes_to_process(mode: str) -> list[str]:
    return ["ea", "ip"] if mode == "both" else [mode]


def discover_input_csvs(
    results_root: Path, csv_name: str, datasets: list[str] | None
) -> list[Path]:
    """처리할 대표구조 CSV들을 찾는다."""
    if datasets:
        found: list[Path] = []
        for dataset in datasets:
            # RADIUS/CENTER 값이 달라도 사용할 수 있도록 dataset 아래를 재귀 탐색한다.
            found.extend((results_root / dataset).rglob(csv_name))
        return sorted(set(found))
    return sorted(results_root.rglob(csv_name))


def read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """UTF-8 BOM이 있는 CSV도 처리한다."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV header가 없습니다: {csv_path}")
        return list(reader.fieldnames), [dict(row) for row in reader]


def tag_from_row(row: dict[str, str]) -> str:
    """
    JSON 파일명과 대응하는 구조 태그를 얻는다.

    우선 metadata_file의 basename을 사용하고, 값이 없으면 cluster_file을 사용한다.
    """
    for key in ("metadata_file", "cluster_file"):
        value = (row.get(key) or "").strip()
        if value:
            return Path(value).stem
    return ""


def dataset_name(results_root: Path, input_csv: Path) -> str:
    """CSV의 results-root 기준 첫 디렉터리를 source_dataset으로 기록한다."""
    try:
        relative = input_csv.relative_to(results_root)
        return relative.parts[0] if len(relative.parts) > 1 else input_csv.parent.name
    except ValueError:
        return input_csv.parent.name


def empty_adiabatic_result(mode: str, status: str, json_path: Path | None = None) -> dict[str, Any]:
    """계산 누락/실패 행도 버리지 않고 CSV에 남기기 위한 빈 결과를 만든다."""
    config = MODE_CONFIG[mode]
    return {
        f"adiabatic_{mode}_json": str(json_path) if json_path else "",
        f"adiabatic_{mode}_status": status,
        config["value_key"]: "",
    }


def load_adiabatic_json(mode: str, json_path: Path) -> dict[str, Any]:
    """Stage 5 JSON에서 adiabatic EA/IP 값을 추출한다."""
    config = MODE_CONFIG[mode]
    if not json_path.exists():
        return empty_adiabatic_result(mode, "missing_json", json_path)

    try:
        with json_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return empty_adiabatic_result(mode, f"invalid_json: {exc}", json_path)

    json_status = str(data.get("status", "unknown"))
    if json_status != "success":
        return empty_adiabatic_result(mode, json_status, json_path)

    value = data.get(config["value_key"], "")
    return {
        f"adiabatic_{mode}_json": str(json_path),
        f"adiabatic_{mode}_status": "success",
        config["value_key"]: value,
    }


def enrich_rows(
    results_root: Path,
    input_csv: Path,
    rows: list[dict[str, str]],
    modes: list[str],
) -> list[dict[str, Any]]:
    """한 대표구조 CSV의 각 행에 대응하는 Stage 5 값을 추가한다."""
    dataset = dataset_name(results_root, input_csv)
    stage_json_dirs = {
        mode: input_csv.parent / MODE_CONFIG[mode]["stage_subdir"] / "json" for mode in modes
    }
    enriched: list[dict[str, Any]] = []

    for original in rows:
        tag = tag_from_row(original)
        row: dict[str, Any] = dict(original)
        row["source_dataset"] = dataset
        row["tag"] = tag

        for mode in modes:
            if not tag:
                row.update(empty_adiabatic_result(mode, "missing_tag"))
                continue
            json_path = stage_json_dirs[mode] / f"{tag}.{MODE_CONFIG[mode]['json_suffix']}"
            row.update(load_adiabatic_json(mode, json_path))
        enriched.append(row)
    return enriched


def merged_fieldnames(original_fieldnames: Iterable[str], modes: list[str]) -> list[str]:
    """원본 열 순서를 유지하면서 새 열을 중복 없이 뒤에 붙인다."""
    result = list(original_fieldnames)
    for name in ("source_dataset", "tag"):
        if name not in result:
            result.append(name)
    for mode in modes:
        config = MODE_CONFIG[mode]
        for name in (f"adiabatic_{mode}_json", f"adiabatic_{mode}_status", config["value_key"]):
            if name not in result:
                result.append(name)
    return result


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Excel에서도 한글/문자열이 잘 열리도록 UTF-8 BOM을 포함해 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def as_finite_float(value: Any) -> float | None:
    """빈 값, 문자열, NaN/inf를 plot에서 제외한다."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def stable_jitter(text: str, width: float = 0.18) -> float:
    """
    carbonyl_pattern/tag에 기반한 재현 가능한 x축 jitter를 만든다.

    무작위 jitter와 달리 스크립트를 재실행해도 같은 점이 같은 위치에 그려진다.
    """
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    unit = int.from_bytes(digest[:8], "big") / (2**64 - 1)  # 0~1
    return (unit - 0.5) * 2.0 * width


COMPOSITION_SPECIES_ORDER = ["Li", "PF6", "EC", "EMC", "DMC", "DEC"]


def composition_sort_key(composition: str) -> tuple:
    counts = {species: 0 for species in COMPOSITION_SPECIES_ORDER}

    for token in composition.split("_"):
        for species in COMPOSITION_SPECIES_ORDER:
            match = re.fullmatch(rf"(\d*){re.escape(species)}", token.strip())
            if match:
                counts[species] += int(match.group(1)) if match.group(1) else 1
                break

    return (
        -counts["Li"],
        -counts["PF6"],
        -counts["EC"],
        -counts["EMC"],
        -counts["DMC"],
        -counts["DEC"],
        composition,
    )


def plot_adiabatic_distribution(
    rows: list[dict[str, Any]], modes: list[str], output_path: Path, dpi: int
) -> int:
    """
    composition별 boxplot + 개별 점을 그린다. EA/IP는 각각 독립적으로 성공/실패가
    갈릴 수 있으므로 패널마다 자신의 status 컬럼만으로 유효 행을 판정한다.
    """
    metrics = [
        (MODE_CONFIG[mode]["value_key"], MODE_CONFIG[mode]["label"], MODE_CONFIG[mode]["color"], mode)
        for mode in modes
    ]

    plotted_total = 0
    compositions: set[str] = set()
    per_metric_rows: dict[str, list[dict[str, Any]]] = {}
    for value_key, _label, _color, mode in metrics:
        status_key = f"adiabatic_{mode}_status"
        valid_rows = [
            row
            for row in rows
            if str(row.get(status_key, "")) == "success"
            and as_finite_float(row.get(value_key)) is not None
            and (row.get("composition") or "").strip()
        ]
        per_metric_rows[value_key] = valid_rows
        compositions.update(str(row["composition"]).strip() for row in valid_rows)

    if not compositions:
        raise ValueError("plot할 성공 adiabatic EA/IP 데이터가 없습니다.")

    # 알파벳 정렬로 실행마다 x축 순서가 바뀌지 않게 한다.
    sorted_compositions = sorted(compositions, key=composition_sort_key)
    positions = list(range(1, len(sorted_compositions) + 1))

    figure_width = max(11.0, 0.72 * len(sorted_compositions) + 3.0)
    figure_height = 4.2 * len(metrics)
    fig, axes = plt.subplots(
        nrows=len(metrics),
        ncols=1,
        figsize=(figure_width, figure_height),
        sharex=True,
        constrained_layout=True,
    )
    if len(metrics) == 1:
        axes = [axes]

    for axis, (value_key, ylabel, color, _mode) in zip(axes, metrics):
        valid_rows = per_metric_rows[value_key]
        grouped: dict[str, list[float]] = defaultdict(list)
        for row in valid_rows:
            value = as_finite_float(row.get(value_key))
            if value is not None:
                grouped[str(row["composition"]).strip()].append(value)

        data = [grouped.get(composition, []) for composition in sorted_compositions]
        plotted_total += sum(len(values) for values in data)


        for x_index, composition in enumerate(sorted_compositions, start=1):
            group_rows = [
                row for row in valid_rows if str(row["composition"]).strip() == composition
            ]
            values: list[float] = []
            for row in group_rows:
                value = as_finite_float(row.get(value_key))
                if value is None:
                    continue
                values.append(value)
                identity = f"{row.get('carbonyl_pattern', '')}|{row.get('tag', '')}"
                axis.scatter(
                    x_index + stable_jitter(identity),
                    value,
                    s=32,
                    color=color,
                    edgecolor="white",
                    linewidth=0.5,
                    alpha=0.82,
                    zorder=3,
                )
            if values:
                mean_value = fmean(values)

                if len(values) >= 3:
                    std_value = stdev(values)
                    axis.errorbar(
                        x_index,
                        mean_value,
                        yerr=std_value,
                        fmt="D",              # mean = diamond
                        markersize=7,
                        color="black",
                        ecolor="black",
                        elinewidth=1.5,
                        capsize=4,
                        capthick=1.5,
                        markeredgecolor="white",
                        markeredgewidth=0.6,
                        zorder=4,
                    )
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#D1D5DB", linewidth=0.7, alpha=0.7)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    axes[0].set_title(
        "Adiabatic redox energies by composition\n"
        "points = individual structures/carbonyl patterns; diamond = mean"
    )
    axes[-1].set_xticks(positions)
    axes[-1].set_xticklabels(sorted_compositions, rotation=45, ha="right")
    axes[-1].set_xlabel("Composition")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return plotted_total


def main() -> int:
    args = parse_args()
    results_root = args.results_root.expanduser().resolve()
    modes = modes_to_process(args.mode)

    combined_csv = (
        args.combined_csv.expanduser().resolve()
        if args.combined_csv
        else results_root / f"all_compositions_adiabatic_{args.mode}.csv"
    )
    plot_path = (
        args.plot.expanduser().resolve()
        if args.plot
        else results_root / f"all_compositions_adiabatic_{args.mode}.png"
    )

    input_csvs = discover_input_csvs(results_root, args.csv_name, args.datasets)
    if not input_csvs:
        print(
            f"ERROR: {results_root} 아래에서 {args.csv_name!r}을 찾지 못했습니다.",
            file=sys.stderr,
        )
        return 2

    all_rows: list[dict[str, Any]] = []
    combined_fields: list[str] = []

    for input_csv in input_csvs:
        original_fields, original_rows = read_csv_rows(input_csv)
        fields = merged_fieldnames(original_fields, modes)
        enriched = enrich_rows(results_root, input_csv, original_rows, modes)

        # 원본 CSV를 덮어쓰지 않고 별도 enriched CSV를 저장한다.
        per_input_output = input_csv.with_name(
            f"{input_csv.stem}_with_adiabatic_{args.mode}.csv"
        )
        write_csv(per_input_output, fields, enriched)
        print(f"WROTE: {per_input_output} ({len(enriched)} rows)")

        for field in fields:
            if field not in combined_fields:
                combined_fields.append(field)
        all_rows.extend(enriched)

    write_csv(combined_csv, combined_fields, all_rows)
    print(f"WROTE: {combined_csv} ({len(all_rows)} rows)")

    for mode in modes:
        status_key = f"adiabatic_{mode}_status"
        success_count = sum(str(row.get(status_key, "")) == "success" for row in all_rows)
        missing_count = len(all_rows) - success_count
        print(f"SUMMARY[{mode}]: success={success_count}, missing_or_failed={missing_count}")

    try:
        plotted_count = plot_adiabatic_distribution(all_rows, modes, plot_path, args.dpi)
    except ValueError as exc:
        # CSV는 유효하게 생성됐지만 성공 DFT가 전혀 없으면 PNG만 만들 수 없다.
        print(f"WARNING: {exc}", file=sys.stderr)
        return 3

    print(f"WROTE: {plot_path} ({plotted_count} plotted rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
