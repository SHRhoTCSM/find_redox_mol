#!/usr/bin/env python3
"""
Index fragment compositions from cluster-classification JSON files and create
per-file CSVs plus frame-binned bar plots.

Example composition label:
    {"Li": 1, "PF6": 2, "EC": 3} -> Li_2PF6_3EC

The script supports:
- one JSON object per file
- a JSON array per file
- JSONL/NDJSON (one JSON object per line)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import matplotlib.pyplot as plt


DEFAULT_FRAGMENT_ORDER = [
    "Li",
    "PF6",
    "FSI",
    "TFSI",
    "EC",
    "PC",
    "FEC",
    "VC",
    "DMC",
    "EMC",
    "DEC",
    "DME",
    "DEE",
]


@dataclass(frozen=True)
class ClusterRecord:
    metadata_file: str
    cluster_file: str
    frame: int
    cluster_index: int | None
    composition: str
    cluster_charge: int | float | str | None
    fragment_counts: Counter[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate fragment compositions by frame and export CSV/bar plots."
        )
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing JSON/JSONL classification files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("fragment_histogram_output"),
        help="Output directory (default: fragment_histogram_output).",
    )
    parser.add_argument(
        "--pattern",
        default="*.json",
        help='Input glob pattern, e.g. "*.json" or "*.jsonl" (default: *.json).',
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search subdirectories recursively.",
    )
    parser.add_argument(
        "--fragment-order",
        nargs="+",
        default=DEFAULT_FRAGMENT_ORDER,
        help=(
            "Canonical fragment order used in labels and CSV columns. "
            "Unknown names are appended alphabetically."
        ),
    )
    parser.add_argument(
        "--frames-per-bin",
        type=int,
        default=1,
        help=(
            "Number of consecutive unique frame IDs averaged in each plot "
            "(default: 1)."
        ),
    )
    parser.add_argument(
        "--plot-metric",
        choices=("average", "total"),
        default="average",
        help=(
            "Bar height: average clusters per frame or total clusters in the bin "
            "(default: average)."
        ),
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=0,
        help="Plot only the N most frequent compositions; 0 plots all.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="PNG resolution (default: 180).",
    )
    return parser.parse_args()


def load_json_records(path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from JSON, JSON array, or JSONL files."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: JSONL/NDJSON.
        for line_number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc
            if not isinstance(item, dict):
                raise ValueError(
                    f"Expected a JSON object in {path} line {line_number}, "
                    f"got {type(item).__name__}."
                )
            yield item
        return

    if isinstance(data, dict):
        yield data
    elif isinstance(data, list):
        for index, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(
                    f"Expected object at {path}[{index}], got {type(item).__name__}."
                )
            yield item
    else:
        raise ValueError(
            f"Top-level JSON in {path} must be an object or array, "
            f"got {type(data).__name__}."
        )


def extract_frame_and_index(*names: str) -> tuple[int, int | None]:
    """Extract frame and cluster index from names like SSIP_009999_0000.xyz."""
    patterns = [
        re.compile(r"_(\d{6,})_(\d{4,})(?:\.[^.]+)?$"),
        re.compile(r"frame[_-]?(\d+)(?:[_-](\d+))?", re.IGNORECASE),
        re.compile(r"_(\d{6,})(?:\.[^.]+)?$"),
    ]

    for raw_name in names:
        if not raw_name:
            continue
        name = Path(str(raw_name)).name
        for pattern in patterns:
            match = pattern.search(name)
            if match:
                frame = int(match.group(1))
                cluster_index = (
                    int(match.group(2))
                    if match.lastindex and match.lastindex >= 2 and match.group(2)
                    else None
                )
                return frame, cluster_index

    raise ValueError(
        "Could not extract a frame number. Expected a name similar to "
        "SSIP_009999_0000.xyz or frame009999."
    )


def count_fragments(record: dict[str, Any]) -> Counter[str]:
    fragments = record.get("fragments")
    if not isinstance(fragments, list):
        raise ValueError("Missing or invalid 'fragments' list.")

    counts: Counter[str] = Counter()
    for fragment in fragments:
        if not isinstance(fragment, dict):
            raise ValueError("Every item in 'fragments' must be an object.")
        name = fragment.get("name")
        if name is None or str(name).strip() == "":
            raise ValueError("Every fragment must have a non-empty 'name'.")
        counts[str(name).strip()] += 1
    return counts


def complete_fragment_order(
    requested_order: Sequence[str], all_names: Iterable[str]
) -> list[str]:
    """Preserve requested order, then append unknown fragment names alphabetically."""
    result: list[str] = []
    seen: set[str] = set()

    for name in requested_order:
        if name not in seen:
            result.append(name)
            seen.add(name)

    for name in sorted(set(all_names) - seen):
        result.append(name)
        seen.add(name)

    return result


def composition_label(counts: Counter[str], fragment_order: Sequence[str]) -> str:
    """Create labels such as Li_2PF6_3EC using a canonical fragment order."""
    parts: list[str] = []
    for name in fragment_order:
        count = counts.get(name, 0)
        if count <= 0:
            continue
        parts.append(name if count == 1 else f"{count}{name}")
    return "_".join(parts) if parts else "EMPTY"


def collect_records(
    input_files: Sequence[Path], requested_order: Sequence[str]
) -> tuple[list[ClusterRecord], list[str], list[str]]:
    """Read all files and return records, final fragment order, and warning messages."""
    raw_rows: list[tuple[Path, dict[str, Any], Counter[str], int, int | None]] = []
    all_fragment_names: set[str] = set()
    warnings: list[str] = []

    for metadata_path in input_files:
        try:
            for record in load_json_records(metadata_path):
                cluster_file = str(record.get("file", ""))
                frame, cluster_index = extract_frame_and_index(
                    cluster_file, metadata_path.name
                )
                counts = count_fragments(record)
                all_fragment_names.update(counts)
                raw_rows.append(
                    (metadata_path, record, counts, frame, cluster_index)
                )
        except Exception as exc:
            warnings.append(f"SKIP {metadata_path}: {exc}")

    final_order = complete_fragment_order(requested_order, all_fragment_names)

    records: list[ClusterRecord] = []
    for metadata_path, record, counts, frame, cluster_index in raw_rows:
        records.append(
            ClusterRecord(
                metadata_file=str(metadata_path),
                cluster_file=str(record.get("file", "")),
                frame=frame,
                cluster_index=cluster_index,
                composition=composition_label(counts, final_order),
                cluster_charge=record.get("cluster_charge"),
                fragment_counts=counts,
            )
        )

    records.sort(
        key=lambda row: (
            row.frame,
            row.cluster_index if row.cluster_index is not None else -1,
            row.cluster_file,
        )
    )
    return records, final_order, warnings


def write_per_file_csv(
    records: Sequence[ClusterRecord], fragment_order: Sequence[str], output_path: Path
) -> None:
    fieldnames = [
        "metadata_file",
        "cluster_file",
        "frame",
        "cluster_index",
        "cluster_charge",
        "composition",
        *[f"count_{name}" for name in fragment_order],
    ]

    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            output_row: dict[str, Any] = {
                "metadata_file": row.metadata_file,
                "cluster_file": row.cluster_file,
                "frame": f"{row.frame:06d}",
                "cluster_index": (
                    "" if row.cluster_index is None else f"{row.cluster_index:04d}"
                ),
                "cluster_charge": row.cluster_charge,
                "composition": row.composition,
            }
            for name in fragment_order:
                output_row[f"count_{name}"] = row.fragment_counts.get(name, 0)
            writer.writerow(output_row)


def chunked(values: Sequence[int], size: int) -> Iterator[list[int]]:
    for start in range(0, len(values), size):
        yield list(values[start : start + size])


def aggregate_bins(
    records: Sequence[ClusterRecord], frames_per_bin: int
) -> list[dict[str, Any]]:
    if frames_per_bin <= 0:
        raise ValueError("--frames-per-bin must be at least 1.")

    by_frame: dict[int, Counter[str]] = defaultdict(Counter)
    for row in records:
        by_frame[row.frame][row.composition] += 1

    frame_ids = sorted(by_frame)
    bins: list[dict[str, Any]] = []

    for frame_chunk in chunked(frame_ids, frames_per_bin):
        total_counts: Counter[str] = Counter()
        for frame in frame_chunk:
            total_counts.update(by_frame[frame])

        n_frames = len(frame_chunk)
        bins.append(
            {
                "frame_start": frame_chunk[0],
                "frame_end": frame_chunk[-1],
                "n_frames": n_frames,
                "total_counts": total_counts,
                "average_counts": {
                    composition: count / n_frames
                    for composition, count in total_counts.items()
                },
            }
        )

    return bins


def sorted_compositions(
    total_counts: Counter[str], average_counts: dict[str, float]
) -> list[str]:
    return sorted(
        total_counts,
        key=lambda name: (-average_counts[name], -total_counts[name], name),
    )


def write_summary_csv(bins: Sequence[dict[str, Any]], output_path: Path) -> None:
    fieldnames = [
        "frame_start",
        "frame_end",
        "n_frames",
        "composition",
        "total_count",
        "average_count_per_frame",
    ]

    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in bins:
            total_counts: Counter[str] = item["total_counts"]
            average_counts: dict[str, float] = item["average_counts"]
            for composition in sorted_compositions(total_counts, average_counts):
                writer.writerow(
                    {
                        "frame_start": f"{item['frame_start']:06d}",
                        "frame_end": f"{item['frame_end']:06d}",
                        "n_frames": item["n_frames"],
                        "composition": composition,
                        "total_count": total_counts[composition],
                        "average_count_per_frame": f"{average_counts[composition]:.8g}",
                    }
                )


def write_one_bin_csv(item: dict[str, Any], output_path: Path) -> None:
    total_counts: Counter[str] = item["total_counts"]
    average_counts: dict[str, float] = item["average_counts"]

    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "composition",
                "total_count",
                "average_count_per_frame",
            ],
        )
        writer.writeheader()
        for composition in sorted_compositions(total_counts, average_counts):
            writer.writerow(
                {
                    "composition": composition,
                    "total_count": total_counts[composition],
                    "average_count_per_frame": f"{average_counts[composition]:.8g}",
                }
            )


def plot_bin(
    item: dict[str, Any],
    output_path: Path,
    metric: str,
    top_n: int,
    dpi: int,
) -> None:
    total_counts: Counter[str] = item["total_counts"]
    average_counts: dict[str, float] = item["average_counts"]
    compositions = sorted_compositions(total_counts, average_counts)

    if top_n > 0:
        compositions = compositions[:top_n]

    if metric == "average":
        values = [average_counts[name] for name in compositions]
        ylabel = "Average cluster count per frame"
    elif metric == "percent":
        values = [average_counts[name] for name in compositions]
        ylabel = "Share of all selected cluster records (%)"
    else:
        values = [total_counts[name] for name in compositions]
        ylabel = "Total cluster count"

    width = max(8.0, min(28.0, 0.55 * max(1, len(compositions))))
    fig, ax = plt.subplots(figsize=(width, 6.5))
    bars = ax.bar(compositions, values)

    frame_start = item["frame_start"]
    frame_end = item["frame_end"]
    ax.set_title(
        f"Fragment composition distribution: "
        f"frame {frame_start:06d}~{frame_end:06d} "
        f"(n_frames={item['n_frames']})"
    )
    ax.set_xlabel("Fragment composition")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelrotation=60)

    for bar, value in zip(bars, values):
        label = f"{value:.3g}%" if metric == "percent" else (f"{value:.3g}" if isinstance(value, float) else str(value))
        ax.annotate(
            label,
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def find_input_files(
    input_dir: Path, pattern: str, recursive: bool
) -> list[Path]:
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")
    iterator = input_dir.rglob(pattern) if recursive else input_dir.glob(pattern)
    return sorted(path for path in iterator if path.is_file())


def main() -> int:
    args = parse_args()

    try:
        input_files = find_input_files(args.input_dir, args.pattern, args.recursive)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if not input_files:
        print(
            f"ERROR: No files matching {args.pattern!r} found in {args.input_dir}",
            file=sys.stderr,
        )
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)

    records, fragment_order, warnings = collect_records(
        input_files, args.fragment_order
    )

    for message in warnings:
        print(f"WARNING: {message}", file=sys.stderr)

    if not records:
        print("ERROR: No valid cluster records were found.", file=sys.stderr)
        return 3

    per_file_csv = args.output_dir / "cluster_composition_per_file.csv"
    summary_csv = args.output_dir / "composition_histogram_all_bins.csv"

    write_per_file_csv(records, fragment_order, per_file_csv)
    bins = aggregate_bins(records, args.frames_per_bin)
    write_summary_csv(bins, summary_csv)

    '''#bin에 대해 개별 CSV와 PNG를 생성
    for item in bins:
        stem = (
            f"composition_histogram_frame_"
            f"{item['frame_start']:06d}_{item['frame_end']:06d}"
        )
        write_one_bin_csv(item, args.output_dir / f"{stem}.csv")
        plot_bin(
            item,
            args.output_dir / f"{stem}.png",
            metric=args.plot_metric,
            top_n=args.top_n,
            dpi=args.dpi,
        )
    '''
    print(f"Read metadata files : {len(input_files)}")
    print(f"Valid cluster records: {len(records)}")
    print(f"Unique frames        : {len({row.frame for row in records})}")
    print(f"Fragment order       : {', '.join(fragment_order)}")
    print(f"Output directory     : {args.output_dir.resolve()}")
    print(f"Per-file CSV         : {per_file_csv.name}")
    print(f"All-bin summary CSV  : {summary_csv.name}")
    print(f"Skipped records/files: {len(warnings)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
