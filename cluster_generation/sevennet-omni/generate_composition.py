#!/usr/bin/env python3
"""Generate a composition_input/<name>.json config for pack_electrolyte.py from
physically meaningful electrolyte parameters instead of hand-picked integer
ratios.

Inputs
------
li_count       integer LiPF6 formula-unit count used as the ratio numerator
               (this is the "3" in e.g. "LiPF6:EC:DMC=3:16:16").
li_mol_kg      target molality: mol LiPF6 dissolved per kg of solvent.
solvent_ratio  solvent mole ratio, e.g. "EC:DMC=1:1" or a single "EC=1".
max_atoms      passed straight through to pack_electrolyte.py.
start_density  initial packing-density guess in g/cm^3.
seed           PACKMOL RNG seed.

Derivation
----------
    molality = li_count / mass_kg_solvent
    mass_kg_solvent = sum_i(n_i * M_i) / 1000        (M_i in g/mol)
    n_i = k * r_i                                    (r_i = solvent mole-ratio share)

Solving for k:

    k = (li_count / li_mol_kg) * 1000 / sum_i(r_i * M_i)
    n_i = round(k * r_i)

Molecular weights are computed from the same molecules/*.xyz templates and
atomic-mass table used by pack_electrolyte.py (imported directly), so the
result is internally consistent with the packer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pack_electrolyte as pe  # reuse Component / read_xyz / molecular_weight

DEFAULT_MOLECULES_DIR = Path(__file__).resolve().parent / "molecules"
DEFAULT_COMPOSITION_DIR = Path(__file__).resolve().parent / "composition_input"

# Species -> component templates relative to the molecules directory.
# (Matches the "species" blocks already used in composition_input/*.json.)
SPECIES_TEMPLATES: dict[str, list[str]] = {
    "LiPF6": ["Li.xyz", "PF6.xyz"],
    "EC": ["EC.xyz"],
    "DMC": ["DMC.xyz"],
    "EMC": ["EMC.xyz"],
    "DEC": ["DEC.xyz"],
}


def parse_solvent_ratio(text: str) -> dict[str, int]:
    """Parse 'EC:DMC=1:1' (or a bare 'EC' for a single solvent) into an
    ordered name -> integer mole-ratio-share mapping."""
    text = text.strip()
    if "=" not in text:
        names = [x.strip() for x in text.split(":")]
        if len(names) != 1:
            raise ValueError("multi-species ratio requires '=counts', e.g. 'EC:DMC=1:1'")
        return {names[0]: 1}
    names_text, values_text = text.split("=", 1)
    names = [x.strip() for x in names_text.split(":")]
    values = [int(x.strip()) for x in values_text.split(":")]
    if len(names) != len(values):
        raise ValueError("solvent ratio names/values length mismatch")
    if any(v <= 0 for v in values):
        raise ValueError("solvent ratio values must be positive")
    unknown = sorted(set(names) - SPECIES_TEMPLATES.keys())
    if unknown:
        raise ValueError(f"unknown solvent species: {', '.join(unknown)}")
    return dict(zip(names, values))


def molecular_weight_of(name: str, molecules_dir: Path) -> float:
    components = [pe.Component(molecules_dir / filename) for filename in SPECIES_TEMPLATES[name]]
    return pe.molecular_weight(components)


def solve_solvent_counts(
    li_count: int, li_mol_kg: float, solvent_ratio: dict[str, int], molecules_dir: Path,
) -> dict[str, int]:
    if li_count <= 0:
        raise ValueError("li_count must be positive")
    if li_mol_kg <= 0:
        raise ValueError("li_mol_kg must be positive")
    weights = {name: molecular_weight_of(name, molecules_dir) for name in solvent_ratio}
    weighted_ratio_sum = sum(solvent_ratio[name] * weights[name] for name in solvent_ratio)
    mass_kg_solvent = li_count / li_mol_kg
    k = mass_kg_solvent * 1000.0 / weighted_ratio_sum
    return {name: max(1, round(k * solvent_ratio[name])) for name in solvent_ratio}


def implied_li_mol_kg(
    li_count: int, solvent_counts: dict[str, int], molecules_dir: Path,
) -> float:
    """Inverse of solve_solvent_counts: the molality that reproduces given
    solvent formula-unit counts exactly (used to reverse-engineer existing
    composition_input/*.json files)."""
    weights = {name: molecular_weight_of(name, molecules_dir) for name in solvent_counts}
    mass_kg_solvent = sum(solvent_counts[name] * weights[name] for name in solvent_counts) / 1000.0
    return li_count / mass_kg_solvent


def build_config(
    name: str, max_atoms: int, li_count: int, li_mol_kg: float, solvent_ratio_text: str,
    start_density: float, seed: int, tolerance: float, molecules_dir: Path,
) -> dict[str, Any]:
    solvent_ratio = parse_solvent_ratio(solvent_ratio_text)
    solvent_counts = solve_solvent_counts(li_count, li_mol_kg, solvent_ratio, molecules_dir)

    ratio_names = ["LiPF6", *solvent_ratio.keys()]
    ratio_values = [li_count, *(solvent_counts[name] for name in solvent_ratio)]
    ratio_text = f"{':'.join(ratio_names)}={':'.join(str(v) for v in ratio_values)}"

    species = {
        species_name: {
            "components": [
                {"file": f"../molecules/{filename}"} for filename in SPECIES_TEMPLATES[species_name]
            ]
        }
        for species_name in ratio_names
    }

    return {
        "max_atoms": max_atoms,
        "ratio": ratio_text,
        "density_g_cm3": start_density,
        "tolerance_angstrom": tolerance,
        "seed": seed,
        "output_dir": f"packmol_output/{name}",
        "output_xyz": f"{name}.xyz",
        "species": species,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a composition_input/<name>.json for pack_electrolyte.py "
        "from LiPF6 count, target molality, solvent mole ratio, and density."
    )
    parser.add_argument("name", help="Base name, e.g. mix_EC_DMC_1to1")
    parser.add_argument("--max-atoms", type=int, required=True)
    parser.add_argument("--li-count", type=int, required=True,
                        help="Integer LiPF6 formula-unit count used as ratio numerator")
    parser.add_argument("--li-mol-kg", type=float, required=True,
                        help="Target molality: mol LiPF6 per kg solvent")
    parser.add_argument("--solvent-ratio", required=True,
                        help="Solvent mole ratio, e.g. 'EC:DMC=1:1' or 'EC=1'")
    parser.add_argument("--start-density_g_cm3", type=float, required=True,
                        help="Initial packing density guess in g/cm^3")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tolerance", type=float, default=2.0)
    parser.add_argument("--molecules-dir", type=Path, default=DEFAULT_MOLECULES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_COMPOSITION_DIR,
                        help="Directory to write <name>.json into")
    parser.add_argument("--print-only", action="store_true",
                        help="Print JSON to stdout instead of writing a file")
    args = parser.parse_args()

    config = build_config(
        name=args.name, max_atoms=args.max_atoms, li_count=args.li_count,
        li_mol_kg=args.li_mol_kg, solvent_ratio_text=args.solvent_ratio,
        start_density=args.start_density_g_cm3, seed=args.seed, tolerance=args.tolerance,
        molecules_dir=args.molecules_dir,
    )
    text = json.dumps(config, indent=2) + "\n"
    if args.print_only:
        print(text, end="")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.output_dir / f"{args.name}.json"
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
