#!/usr/bin/env python3
"""
간단 러너 스크립트

목적:
 - `cluster_radius_preprocessed_results` 디렉토리의 모든 분류 메타데이터 파일을 읽어
   디렉토리 전체에 대한 `cluster_composition_per_file.csv` 하나만 생성합니다.
 - 개별 파일별 CSV나 각 프레임별 PNG는 생성하지 않으며,
   사용자가 지정한 프레임 목록을 합쳐 하나의 요약 PNG만 생성합니다.

사용 예:
    python3 run_index_cluster_fragments.py \
        --input-dir ./cluster_radius_preprocessed_results \
        --output-dir ./results_cluster_fragments \
        --plot-frames 9000,9125,9250,9375,9500,9625 \
        --plot-metric total

한글 주석: 모든 함수와 처리 흐름에 대해 상세한 설명을 코드에 남깁니다.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 서버 환경에서 그래프를 파일로 저장하기 위한 설정

import index_cluster_fragments as icf


def parse_args() -> argparse.Namespace:
    """명령행 인자 파싱

    --input-dir: 메타데이터(JSON/JSONL) 파일들이 들어있는 디렉토리
    --output-dir: 요약 CSV/PNG를 저장할 디렉토리
    --pattern: 입력 파일 glob 패턴 (기본: *.json)
    --plot-frames: 쉼표로 구분된 프레임 번호 목록(예: 9000,9125,9250)
    --plot-metric: 'total', 'average' 또는 'percent' (기본: total)
    --dpi: 출력 PNG 해상도
    --over-threshold-percent: percent 조성 중 이 값보다 큰 cluster를 별도 CSV로 저장
    """
    parser = argparse.ArgumentParser(description="Run index cluster fragments (summary-only)")
    parser.add_argument("--input-dir", type=Path, default=Path("./cluster_radius_preprocessed_results"), help="입력 디렉토리")
    parser.add_argument("--output-dir", type=Path, default=Path("./results_cluster_fragments"), help="출력 디렉토리")
    parser.add_argument("--pattern", default="*.json", help='입력 glob 패턴 (예: "*.jsonl")')
    parser.add_argument("--plot-frames", default="", help="합쳐서 플롯할 프레임 목록(쉼표 구분). 예: 9000,9125,9250")
    parser.add_argument("--plot-metric", choices=("total", "average", "percent"), default="total", help="플롯 메트릭: total, average 또는 percent")
    parser.add_argument("--dpi", type=int, default=180, help="PNG 해상도")
    parser.add_argument("--over-threshold-percent", type=float, default=10.0, help="이 비율(%%)보다 큰 cluster 구조를 별도 CSV로 저장")
    return parser.parse_args()


def make_combined_bin_item(total_counts: Counter[str], frames: list[int]) -> dict[str, object]:
    """icf.plot_bin 에 맞는 "bin item" 구조를 생성합니다.

    - total_counts: 구성(composition)별 총 카운트
    - frames: 합친 프레임 번호 목록
    반환값은 icf.plot_bin에서 기대하는 키들을 포함합니다.
    """
    n_frames = len(frames) if frames else 1
    average_counts = {name: (count / n_frames) for name, count in total_counts.items()}
    return {
        "frame_start": min(frames) if frames else 0,
        "frame_end": max(frames) if frames else 0,
        "n_frames": n_frames,
        "total_counts": total_counts,
        "average_counts": average_counts,
    }


def make_combined_percentages(total_counts: Counter[str]) -> dict[str, float]:
    """전체 레코드 수를 기준으로 각 조성의 비율(%)을 계산합니다."""
    total = sum(total_counts.values())
    if total <= 0:
        return {name: 0.0 for name in total_counts}
    return {name: (count / total) * 100.0 for name, count in total_counts.items()}


def format_percent_label(value: float) -> str:
    """파일명에 쓰기 좋은 퍼센트 문자열로 정규화합니다."""
    text = f"{value:g}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def write_over_threshold_csv(
    records: list[icf.ClusterRecord],
    selected_frames: set[int],
    threshold_percent: float,
    output_path: Path,
) -> None:
    """선택 프레임 내에서 조성 비율이 threshold_percent를 초과하는 레코드를 저장합니다."""
    selected_counts: Counter[str] = Counter()
    for record in records:
        if record.frame in selected_frames:
            selected_counts[record.composition] += 1

    total_selected = sum(selected_counts.values())
    selected_compositions = set()
    if total_selected > 0:
        for composition, count in selected_counts.items():
            percent = (count / total_selected) * 100.0
            if percent > threshold_percent:
                selected_compositions.add(composition)

    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metadata_file", "cluster_file"])
        writer.writeheader()
        for record in records:
            if record.frame not in selected_frames:
                continue
            if record.composition not in selected_compositions:
                continue
            writer.writerow(
                {
                    "metadata_file": record.metadata_file,
                    "cluster_file": record.cluster_file,
                }
            )


def main() -> int:
    """메인 실행 흐름

    1. 입력 파일을 찾는다
    2. `icf.collect_records`로 모든 레코드를 수집한다
    3. 디렉토리 전체에 대한 단일 CSV(`cluster_composition_per_file.csv`)를 생성한다
    4. 사용자가 지정한 프레임 목록을 기준으로 합산(또는 평균)한 하나의 PNG를 생성한다
    """
    args = parse_args()

    # 입력 디렉토리 존재 여부 확인
    if not args.input_dir.exists() or not args.input_dir.is_dir():
        print(f"ERROR: 입력 디렉토리가 없습니다: {args.input_dir}", file=sys.stderr)
        return 2

    # 입력 파일 수집: 여러 패턴을 허용하려면 콤마 구분 등으로 확장 가능
    input_files = icf.find_input_files(args.input_dir, args.pattern, recursive=False)
    input_files = sorted(input_files)

    if not input_files:
        print(f"ERROR: {args.input_dir}에서 패턴 {args.pattern!r}에 맞는 파일을 찾지 못했습니다.", file=sys.stderr)
        return 2

    # 출력 디렉토리 준비
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # 레코드 수집 (실제 파싱과 유효성 검사는 icf.collect_records가 담당)
    records, fragment_order, warnings = icf.collect_records(input_files, icf.DEFAULT_FRAGMENT_ORDER)

    # 경고 메시지가 있으면 출력
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)

    if not records:
        print("ERROR: 유효한 cluster 레코드가 없습니다.", file=sys.stderr)
        return 3

    # 3-1) 디렉토리 전체에 대한 단일 per-file CSV를 생성
    per_file_csv = output_dir / "cluster_composition_per_file.csv"
    icf.write_per_file_csv(records, fragment_order, per_file_csv)

    # 3-2) 사용자가 지정한 프레임 목록을 합쳐서 하나의 plot 생성
    frames_arg = args.plot_frames.strip()
    if frames_arg:
        # 쉼표로 구분된 프레임 리스트를 정수 목록으로 변환
        try:
            frames = [int(x) for x in frames_arg.split(",") if x.strip()]
        except ValueError:
            print("ERROR: --plot-frames 에 유효한 정수 목록을 제공하세요 (예: 9000,9125,9250)", file=sys.stderr)
            return 4

        frames_set = set(frames)

        # records에서 사용자가 지정한 프레임에 해당하는 composition을 집계
        total_counts: Counter[str] = Counter()
        for rec in records:
            if rec.frame in frames_set:
                total_counts[rec.composition] += 1

        threshold_csv_name = f"over_threshold_{format_percent_label(args.over_threshold_percent)}percent_xyz.csv"
        threshold_csv_path = output_dir / threshold_csv_name
        write_over_threshold_csv(records, frames_set, args.over_threshold_percent, threshold_csv_path)

        if not total_counts:
            print("WARNING: 지정한 프레임에서 수집된 레코드가 없습니다. PNG는 생성되지 않습니다.", file=sys.stderr)
        else:
            bin_item = make_combined_bin_item(total_counts, frames)
            percent_counts = make_combined_percentages(total_counts)
            # 프레임 목록이 등차수열이면 start_step_end 형식으로 축약
            def frames_to_compact_str(frames_list: list[int]) -> str:
                """프레임 리스트를 압축 문자열로 변환합니다.

                예: [9000,9125,9250] -> "9000_125_9250"
                단일 프레임은 "9000"으로, 비등차수열은 첫-마지막-개수 형식으로 만듭니다.
                """
                if not frames_list:
                    return ""
                fs = sorted(frames_list)
                if len(fs) == 1:
                    return str(fs[0])
                # 등차 확인
                diffs = [b - a for a, b in zip(fs, fs[1:])]
                if all(d == diffs[0] for d in diffs):
                    return f"{fs[0]}_{diffs[0]}_{fs[-1]}"
                # 비등차면 압축: start_end_count
                return f"{fs[0]}_{fs[-1]}_{len(fs)}"

            frames_compact = frames_to_compact_str(frames)
            out_png = output_dir / f"combined_frames_{frames_compact}.png"
            if args.plot_metric == "percent":
                bin_item = {
                    **bin_item,
                    "average_counts": percent_counts,
                }
            icf.plot_bin(bin_item, out_png, metric=args.plot_metric, top_n=0, dpi=args.dpi)
            print(f"생성된 PNG: {out_png}")
    else:
        print("플롯할 프레임이 지정되지 않았습니다. --plot-frames 인자를 사용하여 하나의 요약 PNG를 생성할 수 있습니다.")

    # 요약 출력
    print(f"읽은 메타데이터 파일 수 : {len(input_files)}")
    print(f"유효한 cluster 레코드 수: {len(records)}")
    print(f"프래그먼트 순서         : {', '.join(fragment_order)}")
    print(f"출력 디렉토리           : {output_dir.resolve()}")
    print(f"작성된 per-file CSV      : {per_file_csv.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
