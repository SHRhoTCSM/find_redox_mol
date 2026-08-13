#!/usr/bin/env python3
"""Compare EC carbonyl bending between two XYZ geometries.

The intended use is to compare the reference-charge optimized structure R_Q
with a relaxed reduced structure R_(Q-1) produced by the same pipeline.  The
script assumes the two XYZ files preserve atom order, which is true for the
current geomeTRIC/PySCF workflow.

For every ethylene carbonate (EC, C3H4O3) molecule detected in the reference
XYZ, the script reports:

* maximum carbonyl improper torsion (degrees)
* carbonyl-carbon distance from the plane through its three O neighbours (A)
* sum of the three O-C-O angles (degrees)
* C=O bond length (A)
* Kabsch-aligned local EC RMSD (A)

The improper metric follows the convention used in the associated EC analysis:
for the carbonyl carbon C and its three bonded oxygen atoms O1/O2/O3, evaluate
all six C-Oi-Oj-Ok dihedrals and retain the largest deviation from planarity
(0 or 180 degrees).  A planar carbonyl gives approximately 0 degrees.

This is a geometry descriptor only.  It does not, by itself, prove where the
unpaired electron resides or classify an electronic state as OCR/ACR.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


# Conservative covalent cutoffs in Angstrom.  They are only used on the
# reference geometry to identify disconnected EC molecules and their topology.
PAIR_CUTOFF_A: Dict[Tuple[str, str], float] = {
    ("C", "H"): 1.25,
    ("C", "C"): 1.75,
    ("C", "O"): 1.70,
    ("H", "O"): 1.20,
}


def read_xyz(path: str | Path) -> Tuple[List[str], np.ndarray]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        first = handle.readline().strip()
        if not first:
            raise ValueError(f"Empty XYZ file: {path}")
        natm = int(first)
        handle.readline()  # comment
        elements: List[str] = []
        coordinates: List[List[float]] = []
        for line_number in range(3, natm + 3):
            tokens = handle.readline().split()
            if len(tokens) < 4:
                raise ValueError(f"Malformed XYZ line {line_number} in {path}")
            elements.append(tokens[0])
            coordinates.append([float(tokens[1]), float(tokens[2]), float(tokens[3])])
    return elements, np.asarray(coordinates, dtype=float)


def pair_cutoff(element_a: str, element_b: str) -> float | None:
    key = tuple(sorted((element_a, element_b)))
    return PAIR_CUTOFF_A.get(key)


def infer_cho_graph(elements: Sequence[str], xyz: np.ndarray) -> List[set[int]]:
    """Build a covalent graph for C/H/O atoms only."""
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


def connected_components(elements: Sequence[str], graph: Sequence[set[int]]) -> List[List[int]]:
    allowed = {index for index, element in enumerate(elements) if element in {"C", "H", "O"}}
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


def detect_ec_molecules(elements: Sequence[str], xyz: np.ndarray) -> List[Dict[str, object]]:
    """Detect intact EC molecules in the reference geometry.

    Detection requires a disconnected C3H4O3 component and one carbon atom
    covalently bonded to all three O atoms.  The same atom indices are then
    reused in the second geometry, so reduction-induced ring opening does not
    prevent comparison.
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
                "EC-like C3H4O3 component does not have exactly one carbonyl "
                f"carbon with three O neighbours: atoms {[i + 1 for i in component]}"
            )

        carbonyl_c, oxygen_indices = carbonyl_candidates[0]
        carbonyl_o = min(
            oxygen_indices,
            key=lambda oxygen: float(np.linalg.norm(xyz[carbonyl_c] - xyz[oxygen])),
        )
        records.append(
            {
                "component_indices": component,
                "carbonyl_c_index": carbonyl_c,
                "oxygen_indices": oxygen_indices,
                "carbonyl_o_index": carbonyl_o,
            }
        )

    records.sort(key=lambda record: min(record["component_indices"]))  # type: ignore[arg-type]
    for ec_number, record in enumerate(records, start=1):
        record["ec_number"] = ec_number
    return records


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Signed four-point dihedral in degrees, in the interval [-180, 180]."""
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    norm_b1 = float(np.linalg.norm(b1))
    if norm_b1 < 1e-12:
        raise ValueError("Degenerate dihedral: middle bond has zero length")
    b1 = b1 / norm_b1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    if np.linalg.norm(v) < 1e-12 or np.linalg.norm(w) < 1e-12:
        raise ValueError("Degenerate dihedral: collinear points")
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return math.degrees(math.atan2(y, x))


def planarity_deviation_deg(dihedral: float) -> float:
    absolute = abs(float(dihedral))
    return min(absolute, abs(180.0 - absolute))


def max_carbonyl_improper_deg(carbon: np.ndarray, oxygens: np.ndarray) -> float:
    values: List[float] = []
    for i, j, k in itertools.permutations(range(3), 3):
        torsion = dihedral_deg(carbon, oxygens[i], oxygens[j], oxygens[k])
        values.append(planarity_deviation_deg(torsion))
    return max(values)


def point_to_plane_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    normal = np.cross(b - a, c - a)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        raise ValueError("Cannot define O3 plane from nearly collinear oxygen atoms")
    normal = normal / norm
    return abs(float(np.dot(point - a, normal)))


def bond_angle_deg(a: np.ndarray, center: np.ndarray, b: np.ndarray) -> float:
    va = a - center
    vb = b - center
    denominator = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denominator < 1e-15:
        raise ValueError("Cannot calculate angle with a zero-length vector")
    cosine = float(np.dot(va, vb) / denominator)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def kabsch_rmsd(reference: np.ndarray, target: np.ndarray) -> float:
    if reference.shape != target.shape:
        raise ValueError("RMSD arrays have different shapes")
    reference_centered = reference - reference.mean(axis=0)
    target_centered = target - target.mean(axis=0)
    covariance = target_centered.T @ reference_centered
    u, _, vt = np.linalg.svd(covariance)
    if np.linalg.det(u @ vt) < 0.0:
        u[:, -1] *= -1.0
    rotation = u @ vt
    target_aligned = target_centered @ rotation
    return float(np.sqrt(np.mean(np.sum((target_aligned - reference_centered) ** 2, axis=1))))


def geometry_label(max_improper_deg: float) -> str:
    # These are geometry-only labels.  The electronic OCR/ACR assignment still
    # requires spin-density or difference-density information.
    if max_improper_deg <= 4.0:
        return "planar_like"
    if max_improper_deg >= 20.0:
        return "strongly_bent_acr_like_geometry"
    return "intermediate_bending"


def ec_metrics(xyz: np.ndarray, record: Dict[str, object]) -> Dict[str, float | str]:
    carbon_index = int(record["carbonyl_c_index"])
    oxygen_indices = [int(index) for index in record["oxygen_indices"]]  # type: ignore[arg-type]
    carbonyl_o_index = int(record["carbonyl_o_index"])
    component_indices = [int(index) for index in record["component_indices"]]  # type: ignore[arg-type]

    carbon = xyz[carbon_index]
    oxygens = xyz[oxygen_indices]
    oco_angles = [
        bond_angle_deg(oxygens[i], carbon, oxygens[j])
        for i, j in itertools.combinations(range(3), 2)
    ]
    max_improper = max_carbonyl_improper_deg(carbon, oxygens)
    return {
        "max_improper_deg": max_improper,
        "carbonyl_c_o3_plane_distance_A": point_to_plane_distance(carbon, *oxygens),
        "oco_angle_sum_deg": float(sum(oco_angles)),
        "carbonyl_co_bond_A": float(np.linalg.norm(carbon - xyz[carbonyl_o_index])),
        "geometry_label": geometry_label(max_improper),
        "component_atom_count": float(len(component_indices)),
    }


def compare_geometries(reference_xyz: str | Path, target_xyz: str | Path) -> Dict[str, object]:
    ref_elements, ref_coords = read_xyz(reference_xyz)
    target_elements, target_coords = read_xyz(target_xyz)
    if ref_elements != target_elements:
        raise ValueError(
            "Element sequence differs between XYZ files.  This script expects "
            "the same atom order in both pipeline outputs."
        )
    if ref_coords.shape != target_coords.shape:
        raise ValueError("XYZ files contain different numbers of atoms")

    ec_records = detect_ec_molecules(ref_elements, ref_coords)
    if not ec_records:
        raise RuntimeError("No intact EC (C3H4O3) molecules were detected in the reference XYZ")

    rows: List[Dict[str, object]] = []
    for record in ec_records:
        ref_metric = ec_metrics(ref_coords, record)
        target_metric = ec_metrics(target_coords, record)
        component = [int(index) for index in record["component_indices"]]  # type: ignore[arg-type]
        row: Dict[str, object] = {
            "ec_number": int(record["ec_number"]),
            "component_atom_indices_1based": [index + 1 for index in component],
            "carbonyl_c_index_1based": int(record["carbonyl_c_index"]) + 1,
            "oxygen_indices_1based": [
                int(index) + 1 for index in record["oxygen_indices"]  # type: ignore[arg-type]
            ],
            "carbonyl_o_index_1based": int(record["carbonyl_o_index"]) + 1,
            "reference": ref_metric,
            "target": target_metric,
            "delta_max_improper_deg": (
                float(target_metric["max_improper_deg"]) - float(ref_metric["max_improper_deg"])
            ),
            "delta_oop_distance_A": (
                float(target_metric["carbonyl_c_o3_plane_distance_A"])
                - float(ref_metric["carbonyl_c_o3_plane_distance_A"])
            ),
            "delta_oco_angle_sum_deg": (
                float(target_metric["oco_angle_sum_deg"]) - float(ref_metric["oco_angle_sum_deg"])
            ),
            "delta_carbonyl_co_bond_A": (
                float(target_metric["carbonyl_co_bond_A"])
                - float(ref_metric["carbonyl_co_bond_A"])
            ),
            "local_ec_kabsch_rmsd_A": kabsch_rmsd(
                ref_coords[component], target_coords[component]
            ),
        }
        rows.append(row)

    return {
        "reference_xyz": str(Path(reference_xyz).resolve()),
        "target_xyz": str(Path(target_xyz).resolve()),
        "atom_count": len(ref_elements),
        "whole_cluster_kabsch_rmsd_A": kabsch_rmsd(ref_coords, target_coords),
        "ec_count": len(rows),
        "ec_results": rows,
        "interpretation_note": (
            "Bending metrics are structural descriptors only.  Use reduced-state "
            "spin density or same-geometry difference density to locate the added electron."
        ),
    }


def write_outputs(result: Dict[str, object], output_prefix: str | Path) -> Tuple[Path, Path]:
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    csv_path = prefix.with_suffix(".csv")
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    fieldnames = [
        "ec_number",
        "carbonyl_c_index_1based",
        "carbonyl_o_index_1based",
        "reference_max_improper_deg",
        "target_max_improper_deg",
        "delta_max_improper_deg",
        "reference_oop_distance_A",
        "target_oop_distance_A",
        "delta_oop_distance_A",
        "reference_oco_angle_sum_deg",
        "target_oco_angle_sum_deg",
        "reference_carbonyl_co_bond_A",
        "target_carbonyl_co_bond_A",
        "delta_carbonyl_co_bond_A",
        "local_ec_kabsch_rmsd_A",
        "reference_geometry_label",
        "target_geometry_label",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in result["ec_results"]:  # type: ignore[index]
            reference = row["reference"]
            target = row["target"]
            writer.writerow(
                {
                    "ec_number": row["ec_number"],
                    "carbonyl_c_index_1based": row["carbonyl_c_index_1based"],
                    "carbonyl_o_index_1based": row["carbonyl_o_index_1based"],
                    "reference_max_improper_deg": reference["max_improper_deg"],
                    "target_max_improper_deg": target["max_improper_deg"],
                    "delta_max_improper_deg": row["delta_max_improper_deg"],
                    "reference_oop_distance_A": reference["carbonyl_c_o3_plane_distance_A"],
                    "target_oop_distance_A": target["carbonyl_c_o3_plane_distance_A"],
                    "delta_oop_distance_A": row["delta_oop_distance_A"],
                    "reference_oco_angle_sum_deg": reference["oco_angle_sum_deg"],
                    "target_oco_angle_sum_deg": target["oco_angle_sum_deg"],
                    "reference_carbonyl_co_bond_A": reference["carbonyl_co_bond_A"],
                    "target_carbonyl_co_bond_A": target["carbonyl_co_bond_A"],
                    "delta_carbonyl_co_bond_A": row["delta_carbonyl_co_bond_A"],
                    "local_ec_kabsch_rmsd_A": row["local_ec_kabsch_rmsd_A"],
                    "reference_geometry_label": reference["geometry_label"],
                    "target_geometry_label": target["geometry_label"],
                }
            )
    return json_path, csv_path


def print_table(result: Dict[str, object]) -> None:
    print(
        "EC  C(atom)  improper_ref  improper_target  delta   "
        "oop_ref  oop_target  C=O_ref  C=O_target  target_label"
    )
    for row in result["ec_results"]:  # type: ignore[index]
        reference = row["reference"]
        target = row["target"]
        print(
            f"{int(row['ec_number']):2d}  "
            f"{int(row['carbonyl_c_index_1based']):7d}  "
            f"{float(reference['max_improper_deg']):12.3f}  "
            f"{float(target['max_improper_deg']):15.3f}  "
            f"{float(row['delta_max_improper_deg']):6.3f}  "
            f"{float(reference['carbonyl_c_o3_plane_distance_A']):7.4f}  "
            f"{float(target['carbonyl_c_o3_plane_distance_A']):10.4f}  "
            f"{float(reference['carbonyl_co_bond_A']):7.4f}  "
            f"{float(target['carbonyl_co_bond_A']):10.4f}  "
            f"{target['geometry_label']}"
        )
    print(f"Whole-cluster aligned RMSD: {float(result['whole_cluster_kabsch_rmsd_A']):.4f} A")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_xyz", help="Reference-Q optimized XYZ (R_Q)")
    parser.add_argument("target_xyz", help="Relaxed reduced/oxidized XYZ")
    parser.add_argument(
        "--output-prefix",
        default=None,
        help=(
            "Path prefix for JSON/CSV outputs.  Default: "
            "<target_stem>.ec_bending_comparison"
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
        output_prefix = target.with_name(target.stem + ".ec_bending_comparison")
    json_path, csv_path = write_outputs(result, output_prefix)
    print(f"JSON: {json_path}")
    print(f"CSV : {csv_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
