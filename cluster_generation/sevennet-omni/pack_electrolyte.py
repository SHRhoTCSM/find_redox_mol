#!/usr/bin/env python3
"""Generate and optionally run PACKMOL for mixed lithium electrolytes.

Only the Python standard library is required.  A salt formula unit may be
represented by multiple PACKMOL structures (for example Li.xyz + PF6.xyz),
while it still counts as one unit in the requested composition ratio.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from typing import Any


AVOGADRO = 6.02214076e23
ANGSTROM3_PER_CM3 = 1.0e24

# Sufficient for common carbonate electrolytes and Li salts. Extend as needed.
ATOMIC_MASS = {
    "H": 1.008, "Li": 6.94, "B": 10.81, "C": 12.011, "N": 14.007,
    "O": 15.999, "F": 18.998403163, "Na": 22.98976928,
    "P": 30.973761998, "S": 32.06, "Cl": 35.45, "K": 39.0983,
    "Ca": 40.078, "Fe": 55.845, "Co": 58.933194, "Ni": 58.6934,
    "Cu": 63.546, "Zn": 65.38, "Br": 79.904, "I": 126.90447,
}


class InputError(ValueError):
    """Raised for a user-fixable configuration or template error."""


@dataclass(frozen=True)
class Component:
    file: Path
    multiplicity: int = 1


def parse_ratio(text: str) -> dict[str, int]:
    """Parse 'LiPF6:EC:EMC=2:3:7' into an ordered name/count mapping."""
    if text.count("=") != 1:
        raise InputError("ratio must contain exactly one '='")
    names_text, values_text = text.split("=", 1)
    names = [x.strip() for x in names_text.split(":")]
    values_raw = [x.strip() for x in values_text.split(":")]
    if not names or len(names) != len(values_raw):
        raise InputError("ratio names and integer values must have equal lengths")
    if any(not x for x in names) or len(set(names)) != len(names):
        raise InputError("species names must be non-empty and unique")
    try:
        values = [int(x) for x in values_raw]
    except ValueError as exc:
        raise InputError("all ratio values must be integers") from exc
    if any(x <= 0 for x in values):
        raise InputError("all ratio values must be positive")
    divisor = reduce(math.gcd, values)
    return {name: value // divisor for name, value in zip(names, values)}


def atoms_per_formula_unit(components: list[Component]) -> int:
    """Total atom count contributed by one formula unit of a species."""
    total = 0
    for component in components:
        symbols, _ = read_xyz(component.file)
        total += len(symbols) * component.multiplicity
    return total


def exact_counts(
    ratio: dict[str, int], atoms_per_unit: dict[str, int], max_atoms: int
) -> dict[str, int]:
    """Largest exact integer multiple of ratio whose total atom count is <= max_atoms."""
    if max_atoms <= 0:
        raise InputError("max_atoms must be positive")
    ratio_atom_sum = sum(ratio[name] * atoms_per_unit[name] for name in ratio)
    factor = max_atoms // ratio_atom_sum
    if factor < 1:
        raise InputError(
            f"max_atoms={max_atoms} is smaller than the minimum exact-ratio "
            f"batch ({ratio_atom_sum} atoms)"
        )
    return {name: value * factor for name, value in ratio.items()}


def read_xyz(path: Path) -> tuple[list[str], list[str]]:
    """Return element symbols and coordinate lines after strict XYZ checks."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise InputError(f"cannot read template: {path}") from exc
    if len(lines) < 2:
        raise InputError(f"invalid XYZ (missing header): {path}")
    try:
        natoms = int(lines[0].strip())
    except ValueError as exc:
        raise InputError(f"invalid XYZ atom count: {path}") from exc
    atom_lines = [line for line in lines[2:] if line.strip()]
    if len(atom_lines) != natoms:
        raise InputError(
            f"XYZ atom count mismatch in {path}: header={natoms}, lines={len(atom_lines)}"
        )
    symbols: list[str] = []
    for index, line in enumerate(atom_lines, start=3):
        fields = line.split()
        if len(fields) < 4:
            raise InputError(f"invalid XYZ line {index} in {path}")
        symbol = fields[0][0].upper() + fields[0][1:].lower()
        if not re.fullmatch(r"[A-Z][a-z]?", symbol):
            raise InputError(f"invalid element '{fields[0]}' in {path}:{index}")
        try:
            [float(value) for value in fields[1:4]]
        except ValueError as exc:
            raise InputError(f"invalid coordinates in {path}:{index}") from exc
        symbols.append(symbol)
    return symbols, atom_lines


def molecular_weight(components: list[Component]) -> float:
    total = 0.0
    for component in components:
        symbols, _ = read_xyz(component.file)
        unknown = sorted(set(symbols) - ATOMIC_MASS.keys())
        if unknown:
            raise InputError(
                f"missing atomic mass for {', '.join(unknown)} in {component.file}"
            )
        total += component.multiplicity * sum(ATOMIC_MASS[x] for x in symbols)
    return total


def box_length_angstrom(
    counts: dict[str, int], species: dict[str, list[Component]], density: float
) -> float:
    if density <= 0:
        raise InputError("density_g_cm3 must be positive")
    mass_g_per_mol = sum(
        counts[name] * molecular_weight(species[name]) for name in counts
    )
    volume_cm3 = mass_g_per_mol / (density * AVOGADRO)
    volume_a3 = volume_cm3 * ANGSTROM3_PER_CM3
    return volume_a3 ** (1.0 / 3.0)


def load_config(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"cannot read JSON config {path}: {exc}") from exc
    required = {"max_atoms", "ratio", "density_g_cm3", "species"}
    missing = sorted(required - data.keys())
    if missing:
        raise InputError(f"config is missing: {', '.join(missing)}")
    return data


def resolve_species(
    raw: dict[str, Any], config_dir: Path, names: list[str]
) -> dict[str, list[Component]]:
    resolved: dict[str, list[Component]] = {}
    for name in names:
        if name not in raw:
            raise InputError(f"species '{name}' has no template definition")
        entry = raw[name]
        component_rows = entry.get("components") if isinstance(entry, dict) else None
        if not isinstance(component_rows, list) or not component_rows:
            raise InputError(f"species.{name}.components must be a non-empty list")
        components: list[Component] = []
        for row in component_rows:
            if not isinstance(row, dict) or "file" not in row:
                raise InputError(f"invalid component under species '{name}'")
            multiplicity = int(row.get("multiplicity", 1))
            if multiplicity <= 0:
                raise InputError(f"multiplicity must be positive for species '{name}'")
            file_path = Path(row["file"])
            if not file_path.is_absolute():
                file_path = (config_dir / file_path).resolve()
            read_xyz(file_path)  # fail early
            components.append(Component(file_path, multiplicity))
        resolved[name] = components
    return resolved


def make_packmol_input(
    counts: dict[str, int],
    species: dict[str, list[Component]],
    length: float,
    tolerance: float,
    seed: int,
    output_xyz: Path,
) -> str:
    if tolerance <= 0:
        raise InputError("tolerance must be positive")
    lines = [
        f"tolerance {tolerance:.6f}",
        "filetype xyz",
        f"output {output_xyz}",
        f"seed {seed}",
        "add_box_sides 1.0",
        "",
    ]
    upper = length
    for name, formula_count in counts.items():
        for component in species[name]:
            number = formula_count * component.multiplicity
            lines.extend(
                [
                    f"# {name}: {formula_count} formula units",
                    f"structure {component.file}",
                    f"  number {number}",
                    f"  inside box 0. 0. 0. {upper:.6f} {upper:.6f} {upper:.6f}",
                    "end structure",
                    "",
                ]
            )
    return "\n".join(lines)


def write_extxyz(source: Path, destination: Path, length: float) -> None:
    lines = source.read_text(encoding="utf-8").splitlines()
    natoms = int(lines[0].strip())
    atom_lines = [line for line in lines[2:] if line.strip()]
    if len(atom_lines) != natoms:
        raise InputError(f"PACKMOL output has inconsistent atom count: {source}")
    lattice = f'{length:.10f} 0 0 0 {length:.10f} 0 0 0 {length:.10f}'
    header = (
        f'Lattice="{lattice}" Properties=species:S:1:pos:R:3 '
        'pbc="T T T"'
    )
    destination.write_text(
        f"{natoms}\n{header}\n" + "\n".join(atom_lines) + "\n",
        encoding="utf-8",
    )


def observed_atoms(path: Path) -> Counter[str]:
    symbols, _ = read_xyz(path)
    return Counter(symbols)


def expected_atoms(
    counts: dict[str, int], species: dict[str, list[Component]]
) -> Counter[str]:
    expected: Counter[str] = Counter()
    for name, formula_count in counts.items():
        for component in species[name]:
            symbols, _ = read_xyz(component.file)
            expected.update({k: v * component.multiplicity * formula_count
                             for k, v in Counter(symbols).items()})
    return expected


def build(config_path: Path, dry_run: bool, packmol_command: str | None) -> Path:
    config_path = config_path.resolve()
    config = load_config(config_path)
    ratio = parse_ratio(str(config["ratio"]))
    species = resolve_species(config["species"], config_path.parent, list(ratio))
    atoms_per_unit = {name: atoms_per_formula_unit(species[name]) for name in ratio}
    counts = exact_counts(ratio, atoms_per_unit, int(config["max_atoms"]))
    density = float(config["density_g_cm3"])
    length = float(config.get("box_length_angstrom") or
                   box_length_angstrom(counts, species, density))
    tolerance = float(config.get("tolerance_angstrom", 2.0))
    seed = int(config.get("seed", 12345))

    output_dir = Path(config.get("output_dir", "packmol_output"))
    if not output_dir.is_absolute():
        output_dir = (config_path.parent / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_xyz = output_dir / str(config.get("output_xyz", "electrolyte.xyz"))
    input_path = output_dir / "packmol.inp"
    summary_path = output_dir / "composition.json"

    input_text = make_packmol_input(
        counts, species, length, tolerance, seed, output_xyz
    )
    input_path.write_text(input_text, encoding="utf-8")
    used_atoms = sum(counts[name] * atoms_per_unit[name] for name in counts)
    summary = {
        "requested_max_atoms": int(config["max_atoms"]),
        "requested_ratio": config["ratio"],
        "reduced_ratio": ratio,
        "formula_unit_counts": counts,
        "atoms_per_formula_unit": atoms_per_unit,
        "used_atoms": used_atoms,
        "unused_atom_capacity": int(config["max_atoms"]) - used_atoms,
        "density_g_cm3": density,
        "box_length_angstrom": length,
        "box_volume_angstrom3": length ** 3,
        "tolerance_angstrom": tolerance,
        "seed": seed,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Wrote: {input_path}")
    if dry_run:
        print("Dry run: PACKMOL was not executed.")
        return input_path

    executable = packmol_command or shutil.which("packmol")
    if not executable:
        raise InputError("PACKMOL not found; install it or pass --packmol /path/to/packmol")
    log_path = output_dir / "packmol.log"
    with input_path.open("r", encoding="utf-8") as stdin, log_path.open(
        "w", encoding="utf-8"
    ) as stdout:
        result = subprocess.run([executable], stdin=stdin, stdout=stdout,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0 or not output_xyz.is_file():
        raise RuntimeError(f"PACKMOL failed; inspect {log_path}")

    actual = observed_atoms(output_xyz)
    expected = expected_atoms(counts, species)
    if actual != expected:
        raise RuntimeError(
            f"atom-count verification failed: expected={dict(expected)}, actual={dict(actual)}"
        )
    extxyz = output_xyz.with_suffix(".extxyz")
    write_extxyz(output_xyz, extxyz, length)
    print(f"Verified atom counts: {dict(sorted(actual.items()))}")
    print(f"Wrote periodic structure: {extxyz}")
    print(f"PACKMOL log: {log_path}")
    return extxyz


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a lithium-electrolyte PACKMOL box from an exact ratio."
    )
    parser.add_argument("config", type=Path, help="JSON configuration file")
    parser.add_argument("--dry-run", action="store_true",
                        help="generate inputs but do not execute PACKMOL")
    parser.add_argument("--packmol", dest="packmol_command",
                        help="path to the PACKMOL executable")
    args = parser.parse_args()
    try:
        build(args.config, args.dry_run, args.packmol_command)
    except (InputError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
