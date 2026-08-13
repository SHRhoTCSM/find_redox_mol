#!/usr/bin/env python3
"""
Stage 2 frontier JSON의 HOMO/LUMO 값을 원본 대표구조 CSV에 합치고,
composition별 분포를 PNG로 그린다.

기본 디렉터리 구조(03.run_dft_pyscf.sh와 같은 구조)를 가정한다.

RESULTS_ROOT/
  mix_all_near_equal/
    3.00A_Li/
      over_threshold_10percent_xyz_representative_carbonyl_li_distance.csv
      results_stage2/json/CIP_000000_0000.frontier_q.json

출력:
  1. 각 입력 CSV 옆: <입력 CSV stem>_with_frontier.csv
  2. RESULTS_ROOT 아래: all_compositions_frontier.csv
  3. RESULTS_ROOT 아래: all_compositions_frontier.png

필수 패키지:
  - Python 3.9+
  - matplotlib

실행 예:
  python collect_frontier_and_plot.py \
    --results-root /home/rhosh/find_redox_mol/PySCF/results_cluster_fragments_eps20

gap 패널까지 포함하려면:
  python collect_frontier_and_plot.py \
    --results-root /home/rhosh/find_redox_mol/PySCF/results_cluster_fragments_eps20 \
    --include-gap
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import re

from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Iterable

# GUI가 없는 계산 서버에서도 PNG를 저장할 수 있도록 비대화형 backend를 사용한다.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_ROOT = Path(
    "/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments_eps20"
)
DEFAULT_CSV_NAME = (
    "over_threshold_10percent_xyz_representative_carbonyl_li_distance.csv"
)

# 원본 열은 그대로 보존하고, 아래 열을 뒤에 추가한다.
# Hartree와 eV를 모두 기록하면 단위 혼동을 방지할 수 있다.
FRONTIER_COLUMNS = [
    "source_dataset",
    "tag",
    "frontier_json",
    "frontier_status",
    "frontier_channel",
    "homo_mo_index",
    "lumo_mo_index",
    "homo_energy_hartree",
    "lumo_energy_hartree",
    "homo_energy_eV",
    "lumo_energy_eV",
    "gap_eV",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "대표구조 CSV와 results_stage2/json/*.frontier_q.json을 결합하고 "
            "composition별 HOMO/LUMO 분포 그림을 만든다."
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
        "--combined-csv",
        type=Path,
        default=None,
        help="통합 CSV 출력 경로 (기본값: results-root/all_compositions_frontier.csv)",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="PNG 출력 경로 (기본값: results-root/all_compositions_frontier.png)",
    )
    parser.add_argument(
        "--include-gap",
        action="store_true",
        help="HOMO/LUMO 외에 HOMO-LUMO gap 패널도 PNG에 추가한다.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG 해상도 (기본값: 300)",
    )
    return parser.parse_args()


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
    """
    UTF-8 BOM이 있는 CSV도 처리한다.

    첨부 CSV처럼 carbonyl_li_distance_detail 안에 쉼표가 있어도 csv.DictReader가
    따옴표 규칙을 올바르게 처리하므로 문자열 split(',')를 사용하면 안 된다.
    """
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV header가 없습니다: {csv_path}")
        return list(reader.fieldnames), [dict(row) for row in reader]


def tag_from_row(row: dict[str, str]) -> str:
    """
    JSON 파일명과 대응하는 구조 태그를 얻는다.

    우선 metadata_file의 basename을 사용하고, 값이 없으면 cluster_file을 사용한다.
    예: .../CIP_000000_0000.json -> CIP_000000_0000
        .../CIP_000000_0000.xyz  -> CIP_000000_0000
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


def empty_frontier_result(status: str, json_path: Path | None = None) -> dict[str, Any]:
    """계산 누락/실패 행도 버리지 않고 CSV에 남기기 위한 빈 결과를 만든다."""
    return {
        "frontier_json": str(json_path) if json_path else "",
        "frontier_status": status,
        "frontier_channel": "",
        "homo_mo_index": "",
        "lumo_mo_index": "",
        "homo_energy_hartree": "",
        "lumo_energy_hartree": "",
        "homo_energy_eV": "",
        "lumo_energy_eV": "",
        "gap_eV": "",
    }


def load_frontier_json(json_path: Path) -> dict[str, Any]:
    """
    Stage 2 JSON에서 global HOMO/LUMO를 추출한다.

    기준 경로는 frontier.global이다. global 블록이 없는 구버전 파일에 대해서는
    frontier.channels[0]의 요약값을 제한적으로 fallback으로 사용한다.
    JSON의 status가 success가 아니면 수치를 사용하지 않고 상태만 기록한다.
    """
    if not json_path.exists():
        return empty_frontier_result("missing_json", json_path)

    try:
        with json_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        result = empty_frontier_result(f"invalid_json: {exc}", json_path)
        return result

    json_status = str(data.get("status", "unknown"))
    if json_status != "success":
        return empty_frontier_result(json_status, json_path)

    frontier = data.get("frontier") or {}
    global_frontier = frontier.get("global") or {}
    homo = global_frontier.get("homo") or {}
    lumo = global_frontier.get("lumo") or {}

    # 첨부 파일에서는 이 global 경로가 사용된다.
    if homo and lumo:
        return {
            "frontier_json": str(json_path),
            "frontier_status": "success",
            "frontier_channel": homo.get("channel", lumo.get("channel", "")),
            "homo_mo_index": homo.get("mo_index", ""),
            "lumo_mo_index": lumo.get("mo_index", ""),
            "homo_energy_hartree": homo.get("energy_hartree", ""),
            "lumo_energy_hartree": lumo.get("energy_hartree", ""),
            "homo_energy_eV": homo.get("energy_eV", ""),
            "lumo_energy_eV": lumo.get("energy_eV", ""),
            "gap_eV": global_frontier.get("gap_eV", ""),
        }

    # 구버전/변형 JSON용 fallback. Hartree와 MO index는 channels 요약에 없을 수 있다.
    channels = frontier.get("channels") or []
    if channels:
        channel = channels[0]
        return {
            "frontier_json": str(json_path),
            "frontier_status": "success_channels_fallback",
            "frontier_channel": channel.get("label", ""),
            "homo_mo_index": channel.get("homo_index", ""),
            "lumo_mo_index": channel.get("lumo_index", ""),
            "homo_energy_hartree": "",
            "lumo_energy_hartree": "",
            "homo_energy_eV": channel.get("homo_energy_eV", ""),
            "lumo_energy_eV": channel.get("lumo_energy_eV", ""),
            "gap_eV": channel.get("gap_eV", ""),
        }

    return empty_frontier_result("success_but_frontier_missing", json_path)


def enrich_rows(
    results_root: Path, input_csv: Path, rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    """한 대표구조 CSV의 각 행에 대응하는 Stage 2 값을 추가한다."""
    stage2_json_dir = input_csv.parent / "results_stage2" / "json"
    dataset = dataset_name(results_root, input_csv)
    enriched: list[dict[str, Any]] = []

    for original in rows:
        tag = tag_from_row(original)
        row: dict[str, Any] = dict(original)
        row["source_dataset"] = dataset
        row["tag"] = tag

        if not tag:
            row.update(empty_frontier_result("missing_tag"))
        else:
            json_path = stage2_json_dir / f"{tag}.frontier_q.json"
            row.update(load_frontier_json(json_path))
        enriched.append(row)
    return enriched


def merged_fieldnames(original_fieldnames: Iterable[str]) -> list[str]:
    """원본 열 순서를 유지하면서 새 열을 중복 없이 뒤에 붙인다."""
    result = list(original_fieldnames)
    for name in FRONTIER_COLUMNS:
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

# ② 함수 추가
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



def plot_frontier_distribution(
    rows: list[dict[str, Any]], output_path: Path, include_gap: bool, dpi: int
) -> int:
    """
    composition별 boxplot + 개별 점을 그린다.

    - boxplot: 같은 composition에 속한 여러 carbonyl_pattern/구조의 분포 요약
    - 원형 점: 실제 개별 계산값
    - 검은 마름모: composition 평균

    HOMO와 LUMO는 물리적 해석과 값 범위가 다르므로 별도 패널을 사용한다.
    """
    metrics = [
        ("lumo_energy_eV", "LUMO energy (eV)", "#D66A3A"),
        ("homo_energy_eV", "HOMO energy (eV)", "#3568B8"),
    ]
    if include_gap:
        metrics.append(("gap_eV", "HOMO-LUMO gap (eV)", "#2E8B68"))

    # HOMO와 LUMO가 모두 있는 success 행만 기본 plot 관측값으로 사용한다.
    plot_rows = [
        row
        for row in rows
        if str(row.get("frontier_status", "")).startswith("success")
        and as_finite_float(row.get("homo_energy_eV")) is not None
        and as_finite_float(row.get("lumo_energy_eV")) is not None
        and (row.get("composition") or "").strip()
    ]
    if not plot_rows:
        raise ValueError("plot할 성공 HOMO/LUMO 데이터가 없습니다.")

    # 알파벳 정렬로 실행마다 x축 순서가 바뀌지 않게 한다.
    compositions = sorted({str(row["composition"]).strip() for row in plot_rows}, key=composition_sort_key)
    positions = list(range(1, len(compositions) + 1))

    # composition 수에 따라 폭을 늘려 긴 x축 라벨 겹침을 줄인다.
    figure_width = max(11.0, 0.72 * len(compositions) + 3.0)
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

    for axis, (metric, ylabel, color) in zip(axes, metrics):
        grouped: dict[str, list[float]] = defaultdict(list)
        for row in plot_rows:
            value = as_finite_float(row.get(metric))
            if value is not None:
                grouped[str(row["composition"]).strip()].append(value)

        data = [grouped.get(composition, []) for composition in compositions]


        # 같은 composition의 carbonyl_pattern/구조를 개별 점으로 표시한다.
        for x_index, composition in enumerate(compositions, start=1):
            group_rows = [
                row
                for row in plot_rows
                if str(row["composition"]).strip() == composition
            ]
            values: list[float] = []
            for row in group_rows:
                value = as_finite_float(row.get(metric))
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

                # point가 2개 이상이면 sample standard deviation 계산
                # 1개뿐이면 std = 0으로 처리
                std_value = stdev(values) if len(values) >= 3 else 0.0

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
        "Frontier orbital energies by composition\n"
        "points = individual structures/carbonyl patterns; diamond = mean"
    )
    axes[-1].set_xticks(positions)
    axes[-1].set_xticklabels(compositions, rotation=45, ha="right")
    axes[-1].set_xlabel("Composition")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return len(plot_rows)


def main() -> int:
    args = parse_args()
    results_root = args.results_root.expanduser().resolve()
    combined_csv = (
        args.combined_csv.expanduser().resolve()
        if args.combined_csv
        else results_root / "all_compositions_frontier.csv"
    )
    plot_path = (
        args.plot.expanduser().resolve()
        if args.plot
        else results_root / "all_compositions_frontier.png"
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
        fields = merged_fieldnames(original_fields)
        enriched = enrich_rows(results_root, input_csv, original_rows)

        # 원본 CSV를 덮어쓰지 않고 별도 enriched CSV를 저장한다.
        per_input_output = input_csv.with_name(f"{input_csv.stem}_with_frontier.csv")
        write_csv(per_input_output, fields, enriched)
        print(f"WROTE: {per_input_output} ({len(enriched)} rows)")

        for field in fields:
            if field not in combined_fields:
                combined_fields.append(field)
        all_rows.extend(enriched)

    write_csv(combined_csv, combined_fields, all_rows)
    print(f"WROTE: {combined_csv} ({len(all_rows)} rows)")

    success_count = sum(
        str(row.get("frontier_status", "")).startswith("success") for row in all_rows
    )
    missing_count = len(all_rows) - success_count
    print(f"SUMMARY: success={success_count}, missing_or_failed={missing_count}")

    try:
        plotted_count = plot_frontier_distribution(
            all_rows, plot_path, args.include_gap, args.dpi
        )
    except ValueError as exc:
        # CSV는 유효하게 생성됐지만 성공 DFT가 전혀 없으면 PNG만 만들 수 없다.
        print(f"WARNING: {exc}", file=sys.stderr)
        return 3

    print(f"WROTE: {plot_path} ({plotted_count} plotted rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
