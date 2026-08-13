#!/usr/bin/env python3
"""Generate VASP input sets for 3 Li+ / 3 PF6- electrolyte cells.

The script builds EC, DMC, EMC and DEC molecules with RDKit, packs them
randomly into a periodic box, writes POSCAR/XYZ/molecule mapping, and copies
INCAR/KPOINTS templates.

Default box vectors reproduce the uploaded reference cell. The generated
structures are *initial configurations*, not equilibrated liquids.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

ELEMENT_ORDER = ["C", "F", "H", "Li", "O", "P"]
SMILES = {
    "EC": "O=C1OCCO1",
    "DMC": "COC(=O)OC",
    "EMC": "CCOC(=O)OC",
    "DEC": "CCOC(=O)OCC",
}
FORMULA_ATOMS = {"EC": 10, "DMC": 12, "EMC": 15, "DEC": 18, "PF6": 7, "Li": 1}

# Bondi-like van der Waals radii, used only for intermolecular overlap rejection.
VDW = {"H": 1.20, "C": 1.70, "O": 1.52, "F": 1.47, "P": 1.80, "Li": 1.82}


@dataclass
class Molecule:
    name: str
    elements: List[str]
    coords: np.ndarray  # Cartesian, centered at origin, angstrom


def rdkit_molecule(name: str, seed: int) -> Molecule:
    mol = Chem.AddHs(Chem.MolFromSmiles(SMILES[name]))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useRandomCoords = True
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        raise RuntimeError(f"RDKit embedding failed for {name}")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=1000)
    conf = mol.GetConformer()
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
    coords -= coords.mean(axis=0)
    return Molecule(name, elements, coords)


def pf6_molecule() -> Molecule:
    # Ideal octahedral PF6-, P-F distance near 1.60 angstrom.
    a = 1.60
    elements = ["P"] + ["F"] * 6
    coords = np.array(
        [[0.0, 0.0, 0.0], [a, 0, 0], [-a, 0, 0], [0, a, 0], [0, -a, 0], [0, 0, a], [0, 0, -a]],
        dtype=float,
    )
    return Molecule("PF6", elements, coords)


def li_molecule() -> Molecule:
    return Molecule("Li", ["Li"], np.zeros((1, 3), dtype=float))


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
            [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
            [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
        ]
    )


def has_overlap(
    new_coords: np.ndarray,
    new_elements: Sequence[str],
    old_coords: np.ndarray,
    old_elements: Sequence[str],
    box: np.ndarray,
    scale: float,
) -> bool:
    if len(old_coords) == 0:
        return False
    delta = new_coords[:, None, :] - old_coords[None, :, :]
    delta -= box * np.round(delta / box)
    dist2 = np.sum(delta * delta, axis=2)
    new_r = np.array([VDW[e] for e in new_elements])[:, None]
    old_r = np.array([VDW[e] for e in old_elements])[None, :]
    cutoff = scale * (new_r + old_r)
    return bool(np.any(dist2 < cutoff * cutoff))


def pack(
    counts: Dict[str, int],
    box: np.ndarray,
    seed: int,
    overlap_scale: float = 0.62,
    max_attempts: int = 100000,
) -> Tuple[List[dict], List[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    templates = {name: rdkit_molecule(name, seed + i + 11) for i, name in enumerate(SMILES)}
    templates["PF6"] = pf6_molecule()
    templates["Li"] = li_molecule()

    instances: List[Tuple[str, Molecule]] = []
    # Largest species first improves rejection packing.
    for name in ["DEC", "EMC", "DMC", "EC", "PF6", "Li"]:
        for _ in range(counts.get(name, 0)):
            instances.append((name, templates[name]))

    packed_molecules: List[dict] = []
    all_elements: List[str] = []
    all_coords = np.empty((0, 3), dtype=float)

    for mol_id, (name, template) in enumerate(instances):
        placed = False
        for attempt in range(max_attempts):
            rot = random_rotation(rng) if len(template.elements) > 1 else np.eye(3)
            center = rng.random(3) * box
            trial = template.coords @ rot.T + center
            trial %= box
            if not has_overlap(trial, template.elements, all_coords, all_elements, box, overlap_scale):
                start = len(all_elements)
                all_elements.extend(template.elements)
                all_coords = np.vstack([all_coords, trial])
                packed_molecules.append(
                    {
                        "molecule_id": mol_id,
                        "name": name,
                        "unsorted_atom_indices_1based": list(range(start + 1, start + 1 + len(template.elements))),
                    }
                )
                placed = True
                break
        if not placed:
            raise RuntimeError(
                f"Could not place molecule {mol_id} ({name}) after {max_attempts} attempts. "
                "Increase box size or reduce --overlap-scale."
            )
    return packed_molecules, all_elements, all_coords


def sorted_for_poscar(
    molecules: List[dict], elements: Sequence[str], coords: np.ndarray
) -> Tuple[List[str], np.ndarray, Dict[int, int], Dict[str, int]]:
    order = sorted(range(len(elements)), key=lambda i: (ELEMENT_ORDER.index(elements[i]), i))
    sorted_elements = [elements[i] for i in order]
    sorted_coords = coords[order]
    old_to_new = {old + 1: new + 1 for new, old in enumerate(order)}
    counts = {e: sorted_elements.count(e) for e in ELEMENT_ORDER}
    for m in molecules:
        m["poscar_atom_indices_1based"] = [old_to_new[i] for i in m["unsorted_atom_indices_1based"]]
        del m["unsorted_atom_indices_1based"]
    return sorted_elements, sorted_coords, old_to_new, counts


def write_poscar(path: Path, title: str, box: np.ndarray, elements: Sequence[str], coords: np.ndarray) -> None:
    counts = [elements.count(e) for e in ELEMENT_ORDER]
    with path.open("w") as f:
        f.write(title + "\n1.0\n")
        f.write(f"{box[0]:18.10f} 0.0000000000 0.0000000000\n")
        f.write(f"0.0000000000 {box[1]:18.10f} 0.0000000000\n")
        f.write(f"0.0000000000 0.0000000000 {box[2]:18.10f}\n")
        f.write(" ".join(ELEMENT_ORDER) + "\n")
        f.write(" ".join(str(x) for x in counts) + "\n")
        f.write("Selective dynamics\nCartesian\n")
        for xyz in coords:
            f.write(f"{xyz[0]:16.10f} {xyz[1]:16.10f} {xyz[2]:16.10f}   T T T\n")


def write_xyz(path: Path, title: str, elements: Sequence[str], coords: np.ndarray) -> None:
    with path.open("w") as f:
        f.write(f"{len(elements)}\n{title}\n")
        for e, xyz in zip(elements, coords):
            f.write(f"{e:2s} {xyz[0]:15.8f} {xyz[1]:15.8f} {xyz[2]:15.8f}\n")


def write_set(
    out_dir: Path,
    label: str,
    solvent_counts: Dict[str, int],
    box: np.ndarray,
    seed: int,
    template_dir: Path,
    overlap_scale: float,
) -> dict:
    out = out_dir / label
    out.mkdir(parents=True, exist_ok=True)
    counts = {**solvent_counts, "Li": 3, "PF6": 3}
    mols, elements_unsorted, coords_unsorted = pack(counts, box, seed, overlap_scale=overlap_scale)
    elements, coords, _, element_counts = sorted_for_poscar(mols, elements_unsorted, coords_unsorted)
    title = f"3Li_3PF6_{'_'.join(f'{k}{v}' for k,v in solvent_counts.items() if v)}"
    write_poscar(out / "POSCAR", title, box, elements, coords)
    write_xyz(out / "initial_structure.xyz", title, elements, coords)

    for name in ["INCAR", "INCAR.pre_relax", "KPOINTS", "POTCAR.README"]:
        shutil.copy2(template_dir / name, out / name)

    total_solvent_atoms = sum(FORMULA_ATOMS[k] * v for k, v in solvent_counts.items())
    metadata = {
        "label": label,
        "seed": seed,
        "box_angstrom": box.tolist(),
        "composition": counts,
        "solvent_mole_fractions": {
            k: (v / sum(solvent_counts.values()) if sum(solvent_counts.values()) else 0.0)
            for k, v in solvent_counts.items()
        },
        "element_counts": element_counts,
        "total_atoms": len(elements),
        "solvent_atoms": total_solvent_atoms,
        "all_atoms_mobile": True,
        "molecules": mols,
        "warning": "Random packed initial configuration; equilibrate before production sampling.",
    }
    (out / "molecule_map.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def parse_compositions(path: Path) -> List[Tuple[str, Dict[str, int]]]:
    rows = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        required = {"label", "EC", "DMC", "EMC", "DEC"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV must contain columns {sorted(required)}")
        for row in reader:
            counts = {k: int(row[k]) for k in ["EC", "DMC", "EMC", "DEC"]}
            rows.append((row["label"], counts))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compositions", type=Path, default=Path(__file__).with_name("compositions.csv"))
    ap.add_argument("--output", type=Path, default=Path(__file__).with_name("generated_sets"))
    ap.add_argument("--box", nargs=3, type=float, default=[21.202355, 21.204654, 21.214228])
    ap.add_argument("--seed", type=int, default=20260803)
    ap.add_argument("--overlap-scale", type=float, default=0.62)
    args = ap.parse_args()

    template_dir = Path(__file__).resolve().parent
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (label, counts) in enumerate(parse_compositions(args.compositions)):
        records.append(
            write_set(
                args.output,
                label,
                counts,
                np.array(args.box, dtype=float),
                args.seed + 1009 * i,
                template_dir,
                args.overlap_scale,
            )
        )
        print(f"generated {label}: {records[-1]['total_atoms']} atoms")
    (args.output / "all_compositions.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
