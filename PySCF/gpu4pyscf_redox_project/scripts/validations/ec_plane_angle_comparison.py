#!/usr/bin/env python3
"""Compare one EC carbonyl plane angle between two XYZ geometries.

For every ethylene carbonate (EC, C3H4O3) molecule detected in the reference
XYZ, this script calculates only the acute angle between these two planes:

    Plane 1: O(ring1)-O(carbonyl)-O(ring2)
    Plane 2: O(ring1)-C(carbonyl)-O(ring2)

The reported plane angle is in the range 0-90 degrees.  A value near 0 degrees
means that the carbonyl O and carbonyl C lie approximately in the same plane
with the two ring O atoms.  The EC atom indices identified in the reference
geometry are reused for the target geometry, so the same atoms are compared
when atom ordering is preserved.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


# Conservative covalent cutoffs in Angstrom. They are used only for detecting
# disconnected EC molecules and their bonding topology in the reference XYZ.
PAIR_CUTOFF_A: Dict[Tuple[str, str], float] = {
    ("C", "H"): 1.25,
    ("C", "C"): 1.75,
    ("C", "O"): 1.70,
    ("H", "O"): 1.20,
}


def read_xyz(path: str | Path) -> Tuple[List[str], np.ndarray]:
    """Read element symbols and Cartesian coordinates from an XYZ file."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        first = handle.readline().strip()
        if not first:
            raise ValueError(f"Empty XYZ file: {path}")

        natm = int(first)
        handle.readline()  # comment line

        elements: List[str] = []
        coordinates: List[List[float]] = []
        for line_number in range(3, natm + 3):
            tokens = handle.readline().split()
            if len(tokens) < 4:
                raise ValueError(f"Malformed XYZ line {line_number} in {path}")
            elements.append(tokens[0])
            coordinates.append(
                [float(tokens[1]), float(tokens[2]), float(tokens[3])]
            )

    return elements, np.asarray(coordinates, dtype=float)


def pair_cutoff(element_a: str, element_b: str) -> float | None:
    """Return the covalent-distance cutoff for an element pair."""
    key = tuple(sorted((element_a, element_b)))
    return PAIR_CUTOFF_A.get(key)


def infer_cho_graph(
    elements: Sequence[str], xyz: np.ndarray
) -> List[set[int]]:
    """Build a distance-based covalent graph for C/H/O atoms only."""
    natm = len(elements)
    graph: List[set[int]] = [set() for _ in range(natm)]

    for i in range(natm):
        if elements[i] not in {"C", "H", "O"}:
            continue
        for j in range(i + 1, natm):
            if elements[j] not in {"C", "H", "O"}:
                continue

            cutoff = pair_cutoff(elements[i], elements[j])
            if cutoff is None:
                continue

            distance = float(np.linalg.norm(xyz[i] - xyz[j]))
            if 0.40 < distance <= cutoff:
                graph[i].add(j)
                graph[j].add(i)

    return graph


def connected_components(
    elements: Sequence[str], graph: Sequence[set[int]]
) -> List[List[int]]:
    """Return connected components containing only C/H/O atoms."""
    allowed = {
        index
        for index, element in enumerate(elements)
        if element in {"C", "H", "O"}
    }
    seen: set[int] = set()
    components: List[List[int]] = []

    for start in sorted(allowed):
        if start in seen:
            continue

        queue: deque[int] = deque([start])
        seen.add(start)
        component: List[int] = []

        while queue:
            atom = queue.popleft()
            component.append(atom)
            for neighbour in graph[atom]:
                if neighbour in allowed and neighbour not in seen:
                    seen.add(neighbour)
                    queue.append(neighbour)

        components.append(sorted(component))

    return components


def detect_ec_molecules(
    elements: Sequence[str], xyz: np.ndarray
) -> List[Dict[str, object]]:
    """Detect intact EC molecules and identify their carbonyl/ring atoms.

    Detection requires a disconnected C3H4O3 component with exactly one carbon
    bonded to all three oxygen atoms.  Among those three oxygen atoms, the
    shortest C-O bond in the reference geometry is assigned as O(carbonyl),
    and the other two are assigned as O(ring1) and O(ring2).
    """
    graph = infer_cho_graph(elements, xyz)
    records: List[Dict[str, object]] = []

    for component in connected_components(elements, graph):
        formula = Counter(elements[index] for index in component)
        if formula != Counter({"C": 3, "H": 4, "O": 3}):
            continue

        carbonyl_candidates: List[Tuple[int, List[int]]] = []
        for atom_index in component:
            if elements[atom_index] != "C":
                continue

            oxygen_neighbours = sorted(
                neighbour
                for neighbour in graph[atom_index]
                if elements[neighbour] == "O"
            )
            if len(oxygen_neighbours) == 3:
                carbonyl_candidates.append((atom_index, oxygen_neighbours))

        if len(carbonyl_candidates) != 1:
            raise RuntimeError(
                "EC-like C3H4O3 component does not have exactly one carbon "
                "bonded to three O atoms: "
                f"atoms {[index + 1 for index in component]}"
            )

        carbonyl_c_index, oxygen_indices = carbonyl_candidates[0]
        carbonyl_o_index = min(
            oxygen_indices,
            key=lambda oxygen_index: float(
                np.linalg.norm(
                    xyz[carbonyl_c_index] - xyz[oxygen_index]
                )
            ),
        )
        ring_o_indices = sorted(
            oxygen_index
            for oxygen_index in oxygen_indices
            if oxygen_index != carbonyl_o_index
        )

        if len(ring_o_indices) != 2:
            raise RuntimeError(
                "Failed to identify exactly two ring O atoms for EC component: "
                f"atoms {[index + 1 for index in component]}"
            )

        records.append(
            {
                "component_indices": component,
                "carbonyl_c_index": carbonyl_c_index,
                "carbonyl_o_index": carbonyl_o_index,
                "ring_o_indices": ring_o_indices,
            }
        )

    records.sort(
        key=lambda record: min(record["component_indices"])  # type: ignore[arg-type]
    )
    for ec_number, record in enumerate(records, start=1):
        record["ec_number"] = ec_number

    return records


def plane_normal(
    point_a: np.ndarray,
    point_b: np.ndarray,
    point_c: np.ndarray,
) -> np.ndarray:
    """Return a unit normal vector for the plane defined by three points."""
    normal = np.cross(point_b - point_a, point_c - point_a)
    norm = float(np.linalg.norm(normal))
    if norm < 1.0e-12:
        raise ValueError(
            "Cannot define a plane because its three atoms are nearly collinear"
        )
    return normal / norm


def angle_between_planes_deg(
    plane1_a: np.ndarray,
    plane1_b: np.ndarray,
    plane1_c: np.ndarray,
    plane2_a: np.ndarray,
    plane2_b: np.ndarray,
    plane2_c: np.ndarray,
) -> float:
    """Return the acute angle between two planes in degrees (0-90 degrees)."""
    normal_1 = plane_normal(plane1_a, plane1_b, plane1_c)
    normal_2 = plane_normal(plane2_a, plane2_b, plane2_c)

    # Plane normals n and -n describe the same plane.  abs(dot) therefore
    # returns the smaller, orientation-independent angle between the planes.
    cosine = abs(float(np.dot(normal_1, normal_2)))
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def ec_plane_angle_deg(
    xyz: np.ndarray, record: Dict[str, object]
) -> float:
    """Calculate the requested EC plane angle for one geometry."""
    carbonyl_c_index = int(record["carbonyl_c_index"])
    carbonyl_o_index = int(record["carbonyl_o_index"])
    ring_o_indices = [
        int(index) for index in record["ring_o_indices"]  # type: ignore[arg-type]
    ]
    ring_o1_index, ring_o2_index = ring_o_indices

    ring_o1 = xyz[ring_o1_index]
    ring_o2 = xyz[ring_o2_index]
    carbonyl_o = xyz[carbonyl_o_index]
    carbonyl_c = xyz[carbonyl_c_index]

    return angle_between_planes_deg(
        ring_o1,
        carbonyl_o,
        ring_o2,
        ring_o1,
        carbonyl_c,
        ring_o2,
    )


def compare_geometries(
    reference_xyz: str | Path, target_xyz: str | Path
) -> Dict[str, object]:
    """Compare the requested EC plane angle between two XYZ geometries."""
    reference_elements, reference_coords = read_xyz(reference_xyz)
    target_elements, target_coords = read_xyz(target_xyz)

    if reference_elements != target_elements:
        raise ValueError(
            "Element sequence differs between XYZ files. This script expects "
            "the same atom order in both files."
        )
    if reference_coords.shape != target_coords.shape:
        raise ValueError("XYZ files contain different numbers of atoms")

    ec_records = detect_ec_molecules(reference_elements, reference_coords)
    if not ec_records:
        raise RuntimeError(
            "No intact EC (C3H4O3) molecules were detected in the reference XYZ"
        )

    rows: List[Dict[str, object]] = []
    for record in ec_records:
        reference_angle = ec_plane_angle_deg(reference_coords, record)
        target_angle = ec_plane_angle_deg(target_coords, record)

        ring_o_indices = [
            int(index)
            for index in record["ring_o_indices"]  # type: ignore[arg-type]
        ]
        rows.append(
            {
                "ec_number": int(record["ec_number"]),
                "component_atom_indices_1based": [
                    int(index) + 1
                    for index in record["component_indices"]  # type: ignore[arg-type]
                ],
                "ring_o1_index_1based": ring_o_indices[0] + 1,
                "ring_o2_index_1based": ring_o_indices[1] + 1,
                "carbonyl_o_index_1based": int(record["carbonyl_o_index"]) + 1,
                "carbonyl_c_index_1based": int(record["carbonyl_c_index"]) + 1,
                "reference_plane_angle_deg": reference_angle,
                "target_plane_angle_deg": target_angle,
                "delta_plane_angle_deg": target_angle - reference_angle,
            }
        )

    return {
        "reference_xyz": str(Path(reference_xyz).resolve()),
        "target_xyz": str(Path(target_xyz).resolve()),
        "atom_count": len(reference_elements),
        "ec_count": len(rows),
        "angle_definition": (
            "acute angle between plane O(ring1)-O(carbonyl)-O(ring2) "
            "and plane O(ring1)-C(carbonyl)-O(ring2)"
        ),
        "ec_results": rows,
    }


def write_outputs(
    result: Dict[str, object], output_prefix: str | Path
) -> Tuple[Path, Path]:
    """Write comparison results to JSON and CSV files."""
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    csv_path = prefix.with_suffix(".csv")

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    fieldnames = [
        "ec_number",
        "ring_o1_index_1based",
        "carbonyl_o_index_1based",
        "ring_o2_index_1based",
        "carbonyl_c_index_1based",
        "reference_plane_angle_deg",
        "target_plane_angle_deg",
        "delta_plane_angle_deg",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in result["ec_results"]:  # type: ignore[index]
            writer.writerow({field: row[field] for field in fieldnames})

    return json_path, csv_path


def print_table(result: Dict[str, object]) -> None:
    """Print a concise EC-by-EC comparison table."""
    print(
        "EC  O_ring1  O_carbonyl  O_ring2  C_carbonyl  "
        "angle_ref(deg)  angle_target(deg)  delta(deg)"
    )

    for row in result["ec_results"]:  # type: ignore[index]
        print(
            f"{int(row['ec_number']):2d}  "
            f"{int(row['ring_o1_index_1based']):7d}  "
            f"{int(row['carbonyl_o_index_1based']):10d}  "
            f"{int(row['ring_o2_index_1based']):7d}  "
            f"{int(row['carbonyl_c_index_1based']):10d}  "
            f"{float(row['reference_plane_angle_deg']):14.6f}  "
            f"{float(row['target_plane_angle_deg']):17.6f}  "
            f"{float(row['delta_plane_angle_deg']):10.6f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reference_xyz",
        help="Reference-charge optimized XYZ geometry",
    )
    parser.add_argument(
        "target_xyz",
        help="Relaxed reduced/oxidized XYZ geometry",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help=(
            "Path prefix for JSON/CSV outputs. Default: "
            "<target_stem>.ec_plane_angle_comparison"
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = compare_geometries(args.reference_xyz, args.target_xyz)
    print_table(result)

    output_prefix = args.output_prefix
    if output_prefix is None:
        target = Path(args.target_xyz)
        output_prefix = target.with_name(
            target.stem + ".ec_plane_angle_comparison"
        )

    json_path, csv_path = write_outputs(result, output_prefix)
    print(f"JSON: {json_path}")
    print(f"CSV : {csv_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
