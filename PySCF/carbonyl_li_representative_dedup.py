#!/usr/bin/env python3
"""
carbonyl_li_representative_dedup.py
====================================

목적
----
`run_index_cluster_fragments.py`가 만드는
`over_threshold_{percent}percent_xyz.csv` (metadata_file,cluster_file 두 컬럼만 있는
목록)를 입력으로 받아 아래 3단계를 순서대로 수행한다.

1) Composition 그룹핑 (요구사항 1)
   - 각 row의 metadata_file(JSON)을 읽어 fragment 구성을 세고,
     `index_cluster_fragments.py`와 "완전히 동일한" 규칙으로 composition 문자열을
     만든다 (DEFAULT_FRAGMENT_ORDER를 그대로 재사용).
   - composition이 같은 row끼리 묶어서, 항상 동일한 순서(canonical fragment order)로
     정렬한 뒤 그룹별 목록을 화면에 출력한다.
   - composition 문자열 안에서 fragment가 나열되는 순서는 DEFAULT_FRAGMENT_ORDER
     (Li, PF6, FSI, TFSI, EC, PC, FEC, VC, DMC, EMC, DEC, DME, DEE 순)를 그대로
     따르기 때문에, 예를 들어 EC와 DEC가 같이 있는 composition은 항상
     "..._EC..._DEC..." 순서로 나온다 (EC의 index=4 < DEC의 index=10 이기 때문).
     DEFAULT_FRAGMENT_ORDER에 없는 새로운 이름은 알파벳순으로 뒤에 덧붙는다
     (`complete_fragment_order`). 이 규칙은 입력 파일이 바뀌어도 항상 동일하게
     적용되므로 순서가 흔들리지 않는다.

2) Carbonyl oxygen 판별 및 Li+ 근접도 분류 (요구사항 2)
   - EC/DMC/EMC/DEC 처럼 탄산에스터(carbonate ester) 계열 분자는 카르보닐(C=O)
     산소 1개와 에스터(C-O 단일결합) 산소들을 가지고 있다.
   - carbonyl 산소는 "분자 내에서 자신이 속한 fragment의 탄소들 중 가장 가까운
     탄소까지의 거리가, 같은 fragment의 다른 산소들이 갖는 최근접 탄소 거리보다
     짧은 산소"로 정의한다 (사용자 정의 그대로). 실제로 C=O 결합 길이는 약
     1.20-1.23 A, C-O 단일결합은 약 1.34-1.46 A이므로 명확히 구분된다.
   - 다만 DME/DEE 같은 에테르 계열은 산소가 모두 단일결합이라 "제일 짧은" 산소를
     골라도 그것이 진짜 carbonyl은 아니다. 이를 막기 위해 CARBONYL_BOND_CUTOFF_A
     (기본 1.28 A) 이내인 경우에만 진짜 carbonyl로 인정한다. 즉,
       - fragment 안에 탄소가 없거나 산소가 2개 미만이면 비교 대상이 없으므로 스킵
       - 가장 가까운 O-C 거리가 cutoff 이상이면 carbonyl이 없는 분자로 간주하고 스킵
   - carbonyl로 인정된 분자에 대해서만 다음을 계산한다.
       dist(carbonyl_O, Li+)  vs  min(dist(other_O, Li+) for other_O in 나머지 산소)
     carbonyl 산소가 더 가까우면 "neighbor", 아니면 "away"로 라벨링한다.

3) 대표 구조만 남기고 중복 제거 (요구사항 3)
   - 그룹 키 = (composition, carbonyl_pattern)
   - carbonyl_pattern은 fragment 이름별로 "그 이름을 가진 모든 인스턴스의
     neighbor/away 라벨을 정렬한 리스트"를 DEFAULT_FRAGMENT_ORDER 순서로 이어붙인
     문자열이다. 예) 같은 composition에 EC가 2개 있고 하나는 neighbor, 하나는
     away이면 "EC:away,neighbor"가 된다.
   - 중요: 정렬한 리스트를 쓰기 때문에 "어떤 EC 인스턴스가 neighbor인지"는
     구분하지 않는다 (동일 이름의 fragment들 사이에는 고유성을 부여하지 않음).
     따라서 EC 2개인 경우 가능한 카테고리는 정확히 3가지
       - EC:neighbor,neighbor (NN)
       - EC:away,neighbor      (NA, AN과 동일하게 취급)
       - EC:away,away          (AA)
     로만 나뉘고, 이 3가지는 서로 다른 그룹으로 유지된다 (사용자 요구사항 그대로).
   - carbonyl로 인정되는 분자가 하나도 없는 composition(예: carbonyl이 전혀 없는
     조합)은 carbonyl_pattern이 빈 값("NO_CARBONYL")이 되고, 이 경우 같은
     composition을 가진 row는 전부 하나의 그룹으로 합쳐져 대표 1개만 남는다.
     이는 "carbonyl 배치까지 같으면(=애초에 비교할 carbonyl이 없어서 항상 같다고
     볼 수 있으면) 대표 1개만 남긴다"는 사용자 규칙을 그대로 따른 것이다.
   - 각 그룹에서는 (frame, cluster_index) 기준으로 가장 먼저 나오는 row
     (over_threshold_xyz.csv에 기록된 원래 순서 = frame 오름차순)를 대표 구조로
     남긴다.

출력
----
결과 CSV는 다음 컬럼을 갖는다.
    metadata_file, cluster_file, composition, carbonyl_pattern,
    n_duplicates_removed, carbonyl_li_distance_detail,
    merged_metadata_files, merged_cluster_files

`merged_metadata_files`/`merged_cluster_files`는 이 대표 구조로 통합되어 사라진
나머지 row들의 metadata_file/cluster_file 경로를 세미콜론(`;`)으로 구분해 기록한다
(대표 구조 자신은 포함하지 않음). 그룹에 대표 구조 하나만 있으면(=중복이 없으면)
빈 문자열이다. 이 기록으로 나중에 "어떤 파일이 어느 대표 구조로 대리되었는지"를
역추적할 수 있다.

`metadata_file`/`cluster_file` 컬럼 이름은 기존 `over_threshold_..._xyz.csv`와
동일하게 유지했다. `gpu4pyscf_redox_project/scripts/run_redox_pipeline.py`의
`discover_jobs_from_csv()`는 csv.DictReader로 이 두 컬럼만 이름으로 찾아 읽고
나머지 컬럼(composition, carbonyl_pattern 등)은 무시하므로, 이 출력 CSV를 그대로
파이프라인 입력으로 사용할 수 있다.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import index_cluster_fragments as icf

# C=O(carbonyl) 결합은 약 1.20-1.23 A, C-O(ester/ether 단일결합)은 약 1.34-1.46 A.
# 두 경우를 확실히 구분하기 위한 컷오프. 이 값보다 짧은 O-C 거리만 carbonyl로 인정한다.
DEFAULT_CARBONYL_BOND_CUTOFF_A = 1.28


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Composition별로 그룹핑하고, carbonyl oxygen과 Li+의 근접도"
            "(neighbor/away)까지 동일한 대표 구조만 남긴 CSV를 생성한다."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="run_index_cluster_fragments.py가 만든 over_threshold_..._xyz.csv 경로",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="결과를 저장할 CSV 경로",
    )
    parser.add_argument(
        "--center-name",
        default="Li",
        help=(
            '거리 기준이 되는 중심 fragment 이름 (기본: "Li"). 단원자 양이온(Li)뿐 '
            "아니라 PF6/TFSI 같은 다원자 음이온을 중심으로 지정해도 되며, 이 경우 "
            "해당 fragment의 center of geometry를 기준점으로 사용한다."
        ),
    )
    parser.add_argument(
        "--carbonyl-bond-cutoff",
        type=float,
        default=DEFAULT_CARBONYL_BOND_CUTOFF_A,
        help=(
            "이 값(A)보다 짧은 O-C 최근접 거리만 carbonyl(C=O)로 인정한다. "
            f"(기본: {DEFAULT_CARBONYL_BOND_CUTOFF_A} A)"
        ),
    )
    return parser.parse_args()


def read_xyz(path: Path) -> tuple[list[str], list[tuple[float, float, float]]]:
    """표준 XYZ 파일(원자수, 코멘트, 그 뒤 '원소 x y z' 줄들)을 읽는다.

    반환되는 리스트의 인덱스는 metadata JSON의 `atom_indices`와 동일하게
    0번부터 시작하는 원자 순서를 그대로 따른다.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Empty XYZ file: {path}")
    n_atoms = int(lines[0].strip())
    atom_lines = lines[2 : 2 + n_atoms]
    if len(atom_lines) != n_atoms:
        raise ValueError(f"{path}: expected {n_atoms} atom lines, found {len(atom_lines)}")

    symbols: list[str] = []
    coords: list[tuple[float, float, float]] = []
    for line in atom_lines:
        parts = line.split()
        symbols.append(parts[0])
        coords.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return symbols, coords


def distance(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> float:
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def find_carbonyl_oxygen(
    atom_indices: Sequence[int],
    symbols: Sequence[str],
    coords: Sequence[tuple[float, float, float]],
    cutoff: float,
) -> tuple[int, list[int]] | None:
    """fragment 내부에서 carbonyl 산소(있다면)를 찾는다.

    - 산소가 2개 미만이거나 탄소가 없으면 애초에 "다른 산소보다 짧다"는
      비교 자체가 성립하지 않으므로 None을 반환한다.
    - 각 산소마다 fragment 내 가장 가까운 탄소까지의 거리를 계산하고,
      그 값이 최소인 산소를 carbonyl 후보로 고른다.
    - 후보의 최근접 탄소 거리가 cutoff 이상이면(=C=O라고 보기엔 너무 길면)
      진짜 carbonyl이 아닌 것으로 보고 None을 반환한다 (예: DME/DEE 같은 에테르).

    반환값: (carbonyl 산소의 원자 인덱스, 나머지(비-carbonyl) 산소 인덱스 리스트)
    """
    carbons = [i for i in atom_indices if symbols[i] == "C"]
    oxygens = [i for i in atom_indices if symbols[i] == "O"]
    if not carbons or len(oxygens) < 2:
        return None

    nearest_c_dist: dict[int, float] = {}
    for o in oxygens:
        nearest_c_dist[o] = min(distance(coords[o], coords[c]) for c in carbons)

    carbonyl_o = min(nearest_c_dist, key=nearest_c_dist.get)
    if nearest_c_dist[carbonyl_o] >= cutoff:
        return None

    other_oxygens = [o for o in oxygens if o != carbonyl_o]
    return carbonyl_o, other_oxygens


def classify_fragment_carbonyl_li(
    fragment: dict[str, Any],
    symbols: Sequence[str],
    coords: Sequence[tuple[float, float, float]],
    li_pos: tuple[float, float, float],
    cutoff: float,
) -> tuple[str, str] | None:
    """fragment 하나에 대해 (label, detail_string)을 계산한다.

    label은 "neighbor"(carbonyl 산소가 Li+에 더 가까움) 또는
    "away"(비-carbonyl 산소가 Li+에 더 가까움) 중 하나이다.
    carbonyl이 없는 fragment(예: PF6, Li, 혹은 에테르)는 None을 반환한다.
    """
    atom_indices = fragment.get("atom_indices") or []
    found = find_carbonyl_oxygen(atom_indices, symbols, coords, cutoff)
    if found is None:
        return None
    carbonyl_o, other_oxygens = found

    dist_carbonyl_li = distance(coords[carbonyl_o], li_pos)
    dist_other_li = min(distance(coords[o], li_pos) for o in other_oxygens)
    label = "neighbor" if dist_carbonyl_li < dist_other_li else "away"

    name = fragment.get("name", "?")
    fragment_id = fragment.get("fragment_id", "?")
    detail = (
        f"{name}#{fragment_id}:carbonylO_Li={dist_carbonyl_li:.3f}A,"
        f"otherO_Li_min={dist_other_li:.3f}A,label={label}"
    )
    return label, detail


def find_center_position(
    fragments: Sequence[dict[str, Any]],
    symbols: Sequence[str],
    coords: Sequence[tuple[float, float, float]],
    center_name: str,
) -> tuple[float, float, float] | None:
    """중심 fragment(center_name)의 대표 좌표를 찾는다.

    center_name이 Li 같은 단원자 양이온이면 그 원자 좌표 자체를, PF6/TFSI 같은
    다원자 음이온이면 fragment에 속한 모든 원자의 center of geometry(COG)를
    반환한다. 이전에는 정확히 1개 원자로 구성된 fragment만 인정했기 때문에
    (원래 mix_all_near_equal 데이터셋의 Li fragment가 항상 단원자였던 데 맞춘
    가정), extract_clusters_radius.py의 --center-molecule로 PF6 등 다원자
    음이온을 중심으로 잡은 데이터에서는 이 함수가 항상 None을 반환해 모든 row가
    carbonyl 분류 없이 "NO_CARBONYL"로 뭉개지는 문제가 있었다.
    """
    for fragment in fragments:
        if fragment.get("name") == center_name:
            atom_indices = fragment.get("atom_indices") or []
            if not atom_indices:
                continue
            xs = [coords[i][0] for i in atom_indices]
            ys = [coords[i][1] for i in atom_indices]
            zs = [coords[i][2] for i in atom_indices]
            n = len(atom_indices)
            return (sum(xs) / n, sum(ys) / n, sum(zs) / n)
    return None


def build_composition_sort_key(
    counts: Counter[str], final_order: list[str]
) -> tuple[int, ...]:
    """composition 그룹을 항상 같은 순서로 나열하기 위한 정렬 키.

    final_order(=DEFAULT_FRAGMENT_ORDER + 알파벳순 미지정 이름)를 따라 각
    fragment의 개수를 내림차순으로 비교한다. 즉 Li 개수, PF6 개수, EC 개수, ...
    순서로 비교하므로 같은 입력에 대해서는 항상 동일한 순서가 재현된다.
    """
    return tuple(-counts.get(name, 0) for name in final_order)


def main() -> int:
    args = parse_args()

    if not args.input_csv.exists():
        print(f"ERROR: 입력 CSV가 없습니다: {args.input_csv}", file=sys.stderr)
        return 2

    # --- 입력 CSV(metadata_file, cluster_file) 읽기 ---
    rows: list[dict[str, str]] = []
    with args.input_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or (
            "metadata_file" not in reader.fieldnames
            or "cluster_file" not in reader.fieldnames
        ):
            print(
                f"ERROR: {args.input_csv} 헤더에 'metadata_file'과 'cluster_file' 컬럼이 필요합니다.",
                file=sys.stderr,
            )
            return 2
        for row in reader:
            metadata_value = (row.get("metadata_file") or "").strip()
            cluster_value = (row.get("cluster_file") or "").strip()
            if not metadata_value:
                continue
            rows.append({"metadata_file": metadata_value, "cluster_file": cluster_value})

    if not rows:
        print(f"ERROR: {args.input_csv}에 유효한 row가 없습니다.", file=sys.stderr)
        return 3

    # --- 1차 패스: 모든 metadata JSON을 읽어 fragment 이름 전체 집합을 모은다 ---
    # (요구사항 1) composition 문자열에서 fragment 순서가 항상 동일하게 나오도록,
    # index_cluster_fragments.py와 동일한 DEFAULT_FRAGMENT_ORDER +
    # complete_fragment_order() 규칙을 그대로 재사용한다.
    parsed_records: list[dict[str, Any]] = []
    all_fragment_names: set[str] = set()
    warnings: list[str] = []

    for row in rows:
        metadata_path = Path(row["metadata_file"])
        try:
            records = list(icf.load_json_records(metadata_path))
            if not records:
                raise ValueError("empty metadata file")
            record = records[0]
            counts = icf.count_fragments(record)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"SKIP {metadata_path}: {exc}")
            continue
        all_fragment_names.update(counts)
        frame, cluster_index = icf.extract_frame_and_index(
            str(record.get("file", "")), metadata_path.name
        )
        parsed_records.append(
            {
                "metadata_file": row["metadata_file"],
                "cluster_file": row["cluster_file"],
                "record": record,
                "counts": counts,
                "frame": frame,
                "cluster_index": cluster_index,
            }
        )

    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)

    if not parsed_records:
        print("ERROR: 유효한 cluster 레코드가 없습니다.", file=sys.stderr)
        return 3

    # DEFAULT_FRAGMENT_ORDER 그대로 사용 + 새로운 이름은 알파벳순으로 추가.
    # 이 순서가 바로 "EC는 항상 DEC보다 앞에 온다"를 보장하는 근거이다
    # (EC index=4 < DEC index=10, run_index_cluster_fragments.py가 만든
    # cluster_composition_per_file.csv / over_threshold_..._xyz.csv를 만들 때도
    # 동일한 DEFAULT_FRAGMENT_ORDER가 사용되었으므로 완전히 일관성이 유지된다).
    final_order = icf.complete_fragment_order(icf.DEFAULT_FRAGMENT_ORDER, all_fragment_names)

    # 대표 선택 시 "가장 먼저 등장하는(=frame이 가장 작은) row"를 남기기 위해
    # frame, cluster_index 순으로 미리 정렬해 둔다.
    parsed_records.sort(
        key=lambda r: (
            r["frame"],
            r["cluster_index"] if r["cluster_index"] is not None else -1,
            r["cluster_file"],
        )
    )

    # --- 2차 패스: composition 문자열 + carbonyl neighbor/away 계산 ---
    enriched: list[dict[str, Any]] = []
    for r in parsed_records:
        record = r["record"]
        counts: Counter[str] = r["counts"]
        composition = icf.composition_label(counts, final_order)

        cluster_file = r["cluster_file"] or str(record.get("file", ""))
        carbonyl_pattern = "NO_CARBONYL"
        detail_parts: list[str] = []
        try:
            symbols, coords = read_xyz(Path(cluster_file))
            li_pos = find_center_position(
                record.get("fragments") or [], symbols, coords, args.center_name
            )
            if li_pos is None:
                warnings.append(
                    f"WARN {r['metadata_file']}: center fragment '{args.center_name}' "
                    "not found (no fragment with that name, or it has no atom_indices); "
                    "carbonyl 분류를 건너뜁니다."
                )
            else:
                # fragment 이름별로 neighbor/away 라벨을 모은다. 같은 이름의
                # fragment 인스턴스끼리는 순서를 구분하지 않고 정렬해서 비교하므로,
                # (예: EC 2개) neighbor/neighbor, neighbor/away, away/away 세 가지
                # 조합이 서로 다른 그룹으로 유지된다.
                labels_by_name: dict[str, list[str]] = defaultdict(list)
                for fragment in record.get("fragments") or []:
                    result = classify_fragment_carbonyl_li(
                        fragment, symbols, coords, li_pos, args.carbonyl_bond_cutoff
                    )
                    if result is None:
                        continue
                    label, detail = result
                    labels_by_name[fragment.get("name", "?")].append(label)
                    detail_parts.append(detail)

                if labels_by_name:
                    pattern_parts = []
                    for name in final_order:
                        if name in labels_by_name:
                            sorted_labels = sorted(labels_by_name[name])
                            pattern_parts.append(f"{name}:{','.join(sorted_labels)}")
                    carbonyl_pattern = ";".join(pattern_parts)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"WARN {cluster_file}: carbonyl 분석 실패 ({exc})")

        enriched.append(
            {
                "metadata_file": r["metadata_file"],
                "cluster_file": r["cluster_file"],
                "composition": composition,
                "counts": counts,
                "carbonyl_pattern": carbonyl_pattern,
                "carbonyl_detail": " | ".join(detail_parts),
                "frame": r["frame"],
                "cluster_index": r["cluster_index"],
            }
        )

    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)

    # --- 요구사항 1: composition별 그룹핑 + 항상 동일한 순서로 출력 ---
    by_composition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in enriched:
        by_composition[item["composition"]].append(item)

    print(f"Canonical fragment order (앞선 이름일수록 composition에서 항상 먼저 등장): "
          f"{', '.join(final_order)}")
    print(f"발견된 composition 그룹 수: {len(by_composition)}\n")

    sorted_compositions = sorted(
        by_composition,
        key=lambda comp: build_composition_sort_key(by_composition[comp][0]["counts"], final_order),
    )
    for composition in sorted_compositions:
        items = by_composition[composition]
        print(f"[composition] {composition}  (cluster 수: {len(items)})")
        for item in sorted(items, key=lambda it: (it["frame"], it["cluster_index"] or -1)):
            print(f"    frame={item['frame']:06d} cluster_index={item['cluster_index']} "
                  f"carbonyl_pattern={item['carbonyl_pattern']}")
    print()

    # --- 요구사항 2/3: (composition, carbonyl_pattern) 별로 대표 1개만 남기기 ---
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in enriched:
        key = (item["composition"], item["carbonyl_pattern"])
        groups[key].append(item)

    representative_rows: list[dict[str, Any]] = []
    for (composition, carbonyl_pattern), items in groups.items():
        # parsed_records를 frame 오름차순으로 미리 정렬했으므로 items[0]이
        # 가장 먼저 등장한(=frame이 가장 작은) row, 즉 대표 구조가 된다.
        representative = items[0]
        # items[1:]는 대표 구조로 통합되어 사라진 나머지 row들이다. 어떤 파일이
        # 어느 대표 구조로 대리되었는지 나중에 추적할 수 있도록 그 경로들을
        # 세미콜론으로 구분해 그대로 남긴다.
        duplicates = items[1:]
        representative_rows.append(
            {
                "metadata_file": representative["metadata_file"],
                "cluster_file": representative["cluster_file"],
                "composition": composition,
                "carbonyl_pattern": carbonyl_pattern,
                "n_duplicates_removed": len(items) - 1,
                "carbonyl_li_distance_detail": representative["carbonyl_detail"],
                "merged_metadata_files": ";".join(d["metadata_file"] for d in duplicates),
                "merged_cluster_files": ";".join(d["cluster_file"] for d in duplicates),
                "counts": representative["counts"],
            }
        )

    representative_rows.sort(
        key=lambda row: (
            build_composition_sort_key(row["counts"], final_order),
            row["carbonyl_pattern"],
        )
    )

    print(f"중복 제거 전 cluster 수: {len(enriched)}")
    print(f"중복 제거 후 대표 구조 수: {len(representative_rows)}\n")

    # --- 결과 CSV 저장 ---
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "metadata_file",
        "cluster_file",
        "composition",
        "carbonyl_pattern",
        "n_duplicates_removed",
        "carbonyl_li_distance_detail",
        "merged_metadata_files",
        "merged_cluster_files",
    ]
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in representative_rows:
            writer.writerow({name: row[name] for name in fieldnames})

    print(f"작성된 결과 CSV: {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
