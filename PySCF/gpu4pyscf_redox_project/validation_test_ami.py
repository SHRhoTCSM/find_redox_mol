#!/usr/bin/env python3
"""Prepare and evaluate the Li+(EC)1--4 ACS-AMI validation lane.

The cited ACS Applied Materials & Interfaces paper (DOI
10.1021/acsami.5b05552) reports *KS-LUMO energies*, not molecular reduction
potentials, for Li+(EC)n, n=1..4.  This utility therefore keeps two separate
outputs:

* Stage-2 B3LYP/6-311++G(d,p)/PCM LUMO regression against Table 1.
* Stage-5 direct-PCM reduction potentials, calculated only when the caller
  supplies a sourced reference-electrode profile.  No paper redox target is
  invented and no LUMO-to-potential conversion is performed.

The source JSON contract is deliberately narrow and fail-closed.  It must be
the repository's fragment-metadata form (``file``/``xyz_path`` plus explicit
``fragments``), or ``--source-xyz`` must point to the companion XYZ.  Embedded
coordinate schemas are not guessed.

Recommended workflow::

    python validation_test_ami.py prepare SOURCE.json \
      --source-xyz SOURCE.xyz --coordinate-unit angstrom --output-root RUN
    python validation_test_ami.py screen --output-root RUN \
      --pcm-method IEF-PCM --pcm-lebedev-order 29
    python validation_test_ami.py select --output-root RUN \
      --max-optimized-li-o-distance-angstrom PROJECT_CUTOFF_A
    python validation_test_ami.py redox --output-root RUN \
      --pcm-method IEF-PCM --pcm-lebedev-order 29 \
      --reference-profile-json SOURCED_PROFILE.json
    python validation_test_ami.py compare --output-root RUN

``screen`` runs all 30 retained-EC subsets.  ``select`` chooses the lowest
reference-state electronic-energy candidate for each n before the expensive
open-shell/thermal stages.  ``input_nested.csv`` is also generated as a cheap
four-structure smoke test; it is not a conformer benchmark.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


GENERATOR_VERSION = "ami-liec-subsets-v1"
PAPER_DOI = "10.1021/acsami.5b05552"
PAPER_TITLE = (
    "The Role of Cesium Cation in Controlling Interphasial Chemistry on "
    "Graphite Anode in Propylene Carbonate-Rich Electrolytes"
)
PAPER_URL = "https://doi.org/10.1021/acsami.5b05552"
PAPER_OPEN_PDF = (
    "https://www.pnnl.gov/sites/default/files/media/file/at/publications/"
    "456_252018112618.pdf"
)
PAPER_LUMO_EV = {1: -5.12, 2: -3.45, 3: -2.77, 4: -2.11}
EXPECTED_FULL_FORMULA = Counter({"Li": 1, "C": 15, "H": 20, "O": 15})
EXPECTED_EC_FORMULA = Counter({"C": 3, "H": 4, "O": 3})
EXPECTED_LI_FORMULA = Counter({"Li": 1})

# Connectivity is used only to identify the carbonyl O inside an EC fragment
# already supplied by metadata; it is never used to guess fragment membership.
BOND_CUTOFF_ANGSTROM: Dict[Tuple[str, str], float] = {
    ("C", "C"): 1.80,
    ("C", "H"): 1.30,
    ("C", "O"): 1.70,
    ("H", "O"): 1.15,
}


def _canonical_symbol(value: str) -> str:
    text = value.strip()
    if not text:
        raise ValueError("Empty element symbol.")
    return text[0].upper() + text[1:].lower()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _settings_signature(settings: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(settings), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _strict_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle, parse_constant=lambda token: (_ for _ in ()).throw(
            ValueError(f"Non-finite JSON number {token!r} in {path}")
        ))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
        ) as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            temporary = Path(handle.name)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))


def _read_xyz(path: Path) -> Tuple[List[str], List[Tuple[float, float, float]]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        first = handle.readline().strip()
        if not first:
            raise ValueError(f"Empty XYZ file: {path}")
        try:
            natm = int(first)
        except ValueError as exc:
            raise ValueError(f"First XYZ line is not an atom count: {path}") from exc
        handle.readline()
        elements: List[str] = []
        coordinates: List[Tuple[float, float, float]] = []
        for atom_index in range(natm):
            fields = handle.readline().split()
            if len(fields) < 4:
                raise ValueError(f"Malformed XYZ atom line {atom_index + 3}: {path}")
            xyz = tuple(float(item) for item in fields[1:4])
            if not all(math.isfinite(item) for item in xyz):
                raise ValueError(f"Non-finite coordinate at atom {atom_index}: {path}")
            elements.append(_canonical_symbol(fields[0]))
            coordinates.append((xyz[0], xyz[1], xyz[2]))
        if any(line.strip() for line in handle):
            raise ValueError(f"XYZ has non-empty trailing records beyond {natm} atoms: {path}")
    return elements, coordinates


def _write_xyz(
    path: Path,
    elements: Sequence[str],
    coordinates: Sequence[Tuple[float, float, float]],
    comment: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{len(elements)}\n{comment}\n")
        for element, xyz in zip(elements, coordinates):
            handle.write(
                f"{element:<2s} {xyz[0]: .12f} {xyz[1]: .12f} {xyz[2]: .12f}\n"
            )


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _formula(elements: Sequence[str], indices: Sequence[int]) -> Counter[str]:
    return Counter(elements[index] for index in indices)


def _raw_fragment_indices(fragment: Mapping[str, Any]) -> List[int]:
    raw = fragment.get("atom_indices", fragment.get("atom_ids", fragment.get("indices")))
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            f"Fragment {fragment.get('fragment_id', '<unknown>')} lacks a non-empty "
            "atom_indices/atom_ids/indices list."
        )
    values: List[int] = []
    for item in raw:
        if isinstance(item, bool):
            raise ValueError("Boolean atom indices are invalid.")
        if isinstance(item, int):
            values.append(item)
        elif isinstance(item, dict):
            nested = item.get("atom_index", item.get("index", item.get("atom_id")))
            if not isinstance(nested, int) or isinstance(nested, bool):
                raise ValueError(f"Malformed fragment atom-index record: {item}")
            values.append(nested)
        else:
            raise ValueError(f"Non-integer fragment atom index: {item!r}")
    return values


def _normalize_fragments(
    metadata: Mapping[str, Any], elements: Sequence[str]
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], int]:
    raw_fragments = metadata.get("fragments")
    if not isinstance(raw_fragments, list) or not raw_fragments:
        raise ValueError(
            "Source JSON must contain explicit fragments. Fragment connectivity is not "
            "inferred in this validation utility."
        )
    records: List[Tuple[Mapping[str, Any], List[int]]] = []
    all_raw: List[int] = []
    for fragment in raw_fragments:
        if not isinstance(fragment, dict):
            raise ValueError("Every source fragment must be a JSON object.")
        indices = _raw_fragment_indices(fragment)
        records.append((fragment, indices))
        all_raw.extend(indices)

    natm = len(elements)
    raw_set = set(all_raw)
    if raw_set == set(range(natm)):
        index_base = 0
    elif raw_set == set(range(1, natm + 1)):
        index_base = 1
    else:
        raise ValueError(
            "Fragment indices must give exact full atom coverage in an unambiguous "
            f"0- or 1-based scheme; got {len(raw_set)} unique indices for {natm} atoms."
        )
    if len(all_raw) != natm:
        raise ValueError("Fragment atom indices overlap; exact disjoint coverage is required.")

    li_fragments: List[Dict[str, Any]] = []
    ec_fragments: List[Dict[str, Any]] = []
    other_fragments: List[Dict[str, Any]] = []
    for position, (raw, raw_indices) in enumerate(records):
        indices = sorted(index - index_base for index in raw_indices)
        composition = _formula(elements, indices)
        record = {
            "source_fragment_position": position,
            "source_fragment_id": str(raw.get("fragment_id", position)),
            "source_name": str(raw.get("name", raw.get("fragment_name", ""))),
            "source_atom_indices_raw": list(raw_indices),
            "source_atom_indices": indices,
            "source_atom_indices_semantics": "normalized_zero_based",
            "composition": dict(sorted(composition.items())),
        }
        if composition == EXPECTED_LI_FORMULA and len(indices) == 1:
            li_fragments.append(record)
        elif composition == EXPECTED_EC_FORMULA and len(indices) == 10:
            ec_fragments.append(record)
        else:
            other_fragments.append(record)

    if len(li_fragments) != 1 or len(ec_fragments) != 5 or other_fragments:
        raise ValueError(
            "Expected pure Li+(EC)5: exactly one Li fragment, five C3H4O3 fragments, "
            f"and no counterion/other fragment; found Li={len(li_fragments)}, "
            f"EC={len(ec_fragments)}, other={len(other_fragments)}."
        )
    fragment_ids = [
        str(item["source_fragment_id"]) for item in li_fragments + ec_fragments
    ]
    if len(fragment_ids) != len(set(fragment_ids)):
        raise ValueError(
            "Source fragment_id values must be unique; duplicate IDs would corrupt "
            "retained/removed-fragment provenance."
        )
    return li_fragments[0], ec_fragments, index_base


def _carbonyl_oxygen(
    fragment: Mapping[str, Any],
    elements: Sequence[str],
    coordinates: Sequence[Tuple[float, float, float]],
) -> int:
    indices = list(fragment["source_atom_indices"])
    neighbors: Dict[int, List[int]] = {index: [] for index in indices}
    for left_pos, left in enumerate(indices):
        for right in indices[left_pos + 1 :]:
            key = tuple(sorted((elements[left], elements[right])))
            cutoff = BOND_CUTOFF_ANGSTROM.get(key)
            if cutoff is not None and _distance(coordinates[left], coordinates[right]) < cutoff:
                neighbors[left].append(right)
                neighbors[right].append(left)

    candidates: List[int] = []
    for carbon in indices:
        if elements[carbon] != "C":
            continue
        oxygen_neighbors = [index for index in neighbors[carbon] if elements[index] == "O"]
        if len(oxygen_neighbors) != 3:
            continue
        terminal_oxygen = [
            index
            for index in oxygen_neighbors
            if len([neighbor for neighbor in neighbors[index] if elements[neighbor] == "C"]) == 1
            and len(neighbors[index]) == 1
        ]
        candidates.extend(terminal_oxygen)
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        raise ValueError(
            "Could not identify exactly one carbonyl oxygen in EC fragment "
            f"{fragment['source_fragment_id']}; candidates={candidates}. Check coordinates/units."
        )
    return candidates[0]


def _resolve_source_xyz(source_json: Path, metadata: Mapping[str, Any], override: Optional[str]) -> Path:
    if override:
        path = Path(override).expanduser()
    else:
        raw = metadata.get("xyz_path", metadata.get("file", metadata.get("xyz")))
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(
                "Source JSON has no string file/xyz_path/xyz entry; pass --source-xyz. "
                "Embedded coordinate layouts are not guessed."
            )
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = source_json.parent / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Companion XYZ does not exist: {path}. Copy it into the workspace or pass --source-xyz."
        )
    return path


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _candidate_rows(manifest: Mapping[str, Any], selected: Optional[set[str]] = None) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for candidate in manifest["candidates"]:
        if selected is not None and candidate["tag"] not in selected:
            continue
        rows.append(
            {
                "metadata_file": candidate["metadata_path"],
                "cluster_file": candidate["xyz_path"],
            }
        )
    return rows


def _driver_csv_tags(csv_path: Path) -> set[str]:
    tags: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"metadata_file", "cluster_file"}.issubset(
            reader.fieldnames
        ):
            raise ValueError(f"Malformed driver CSV header: {csv_path}")
        for row_number, row in enumerate(reader, start=2):
            metadata_value = (row.get("metadata_file") or "").strip()
            cluster_value = (row.get("cluster_file") or "").strip()
            if not metadata_value or not cluster_value:
                raise ValueError(f"Blank driver CSV path at row {row_number}: {csv_path}")
            metadata_path = Path(metadata_value)
            cluster_path = Path(cluster_value)
            if not metadata_path.is_absolute():
                metadata_path = (csv_path.parent / metadata_path).resolve()
            if not cluster_path.is_absolute():
                cluster_path = (csv_path.parent / cluster_path).resolve()
            metadata = _strict_json(metadata_path)
            tag = metadata.get("tag")
            if not isinstance(tag, str) or not tag:
                raise ValueError(f"Metadata has no tag: {metadata_path}")
            xyz_value = metadata.get("xyz_path", metadata.get("file", metadata.get("xyz")))
            if not isinstance(xyz_value, str):
                raise ValueError(f"Metadata has no XYZ path: {metadata_path}")
            metadata_xyz = Path(xyz_value)
            if not metadata_xyz.is_absolute():
                metadata_xyz = (metadata_path.parent / metadata_xyz).resolve()
            if metadata_xyz != cluster_path:
                raise ValueError(
                    f"Driver CSV cluster path differs from metadata for {tag}: "
                    f"{cluster_path} != {metadata_xyz}"
                )
            if tag in tags:
                raise ValueError(f"Duplicate tag {tag!r} in {csv_path}")
            tags.add(tag)
    if not tags:
        raise ValueError(f"Driver CSV contains no jobs: {csv_path}")
    return tags


def _assert_selection_csv(output_root: Path, selection: Mapping[str, Any]) -> set[str]:
    csv_path = output_root / "input_selected.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing selected input CSV: {csv_path}")
    stored_sha = selection.get("input_selected_csv_sha256")
    if stored_sha != _sha256(csv_path):
        raise ValueError(
            "input_selected.csv differs from selection_manifest.json; rerun select."
        )
    csv_tags = _driver_csv_tags(csv_path)
    manifest_tags = {str(item["tag"]) for item in selection.get("selected", [])}
    if csv_tags != manifest_tags:
        raise ValueError(
            f"Selected CSV/manifest tag mismatch: csv={sorted(csv_tags)}, "
            f"manifest={sorted(manifest_tags)}"
        )
    for item in selection.get("selected", []):
        metadata_path = (output_root / str(item["metadata_path"])).resolve()
        xyz_path = (output_root / str(item["xyz_path"])).resolve()
        if item.get("metadata_sha256") != _sha256(metadata_path):
            raise ValueError(f"Selected metadata changed after screening: {metadata_path}")
        if item.get("xyz_sha256") != _sha256(xyz_path):
            raise ValueError(f"Selected XYZ changed after screening: {xyz_path}")
        if item.get("stage1_json_sha256") != _sha256(Path(str(item["stage1_json"]))):
            raise ValueError(f"Selected stage-1 artifact changed for {item['tag']}.")
        if item.get("stage2_json_sha256") != _sha256(Path(str(item["stage2_json"]))):
            raise ValueError(f"Selected stage-2 artifact changed for {item['tag']}.")
    return csv_tags


def prepare(args: argparse.Namespace) -> int:
    if args.coordinate_unit != "angstrom":
        raise ValueError("Only explicitly asserted angstrom XYZ input is supported.")
    source_json = Path(args.source_json).expanduser().resolve()
    if not source_json.is_file():
        raise FileNotFoundError(f"Source JSON does not exist: {source_json}")
    source_metadata = _strict_json(source_json)
    source_xyz = _resolve_source_xyz(source_json, source_metadata, args.source_xyz)
    elements, coordinates = _read_xyz(source_xyz)
    if Counter(elements) != EXPECTED_FULL_FORMULA or len(elements) != 51:
        raise ValueError(
            "Source is not pure Li+(EC)5. Expected Li1 C15 H20 O15 / 51 atoms; "
            f"got {dict(sorted(Counter(elements).items()))} / {len(elements)} atoms."
        )
    li_fragment, ec_fragments, source_index_base = _normalize_fragments(
        source_metadata, elements
    )
    li_index = int(li_fragment["source_atom_indices"][0])
    for fragment in ec_fragments:
        carbonyl_o = _carbonyl_oxygen(fragment, elements, coordinates)
        fragment["carbonyl_oxygen_source_atom_index"] = carbonyl_o
        fragment["li_to_carbonyl_o_distance_angstrom"] = _distance(
            coordinates[li_index], coordinates[carbonyl_o]
        )
    ranked_ec = sorted(
        ec_fragments,
        key=lambda item: (
            float(item["li_to_carbonyl_o_distance_angstrom"]),
            str(item["source_fragment_id"]),
        ),
    )
    for rank, fragment in enumerate(ranked_ec, start=1):
        fragment["coordination_rank"] = rank
    source_fragment_indices = [
        li_fragment["source_atom_indices"],
        *[fragment["source_atom_indices"] for fragment in ec_fragments],
    ]
    minimum_source_interfragment_distance = math.inf
    for left_pos, left_indices in enumerate(source_fragment_indices):
        for right_indices in source_fragment_indices[left_pos + 1 :]:
            for left in left_indices:
                for right in right_indices:
                    minimum_source_interfragment_distance = min(
                        minimum_source_interfragment_distance,
                        _distance(coordinates[left], coordinates[right]),
                    )
    if minimum_source_interfragment_distance < 0.50:
        raise ValueError(
            "Source structure has an interfragment atom distance below 0.50 A "
            f"({minimum_source_interfragment_distance:.6f} A); check units/coordinates."
        )

    output_root = Path(args.output_root).expanduser().resolve()
    manifest_path = output_root / "generation_manifest.json"
    if manifest_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite existing run: {manifest_path}; use --force.")
    xyz_dir = output_root / "inputs" / "xyz"
    metadata_dir = output_root / "inputs" / "metadata"
    source_dir = output_root / "source"
    for directory in (xyz_dir, metadata_dir, source_dir):
        directory.mkdir(parents=True, exist_ok=True)

    copied_json = source_dir / source_json.name
    copied_xyz = source_dir / source_xyz.name
    if copied_json.resolve() != source_json.resolve():
        shutil.copy2(source_json, copied_json)
    if copied_xyz.resolve() != source_xyz.resolve():
        shutil.copy2(source_xyz, copied_xyz)
    source_json_sha = _sha256(source_json)
    source_xyz_sha = _sha256(source_xyz)

    candidates: List[Dict[str, Any]] = []
    nested_tags: List[str] = []
    rank_id_sets = {
        n: frozenset(str(item["source_fragment_id"]) for item in ranked_ec[:n])
        for n in range(1, 5)
    }
    for n_ec in range(1, 5):
        combinations = list(itertools.combinations(ec_fragments, n_ec))
        combinations.sort(
            key=lambda group: tuple(sorted(str(item["source_fragment_id"]) for item in group))
        )
        for seed_index, retained in enumerate(combinations, start=1):
            retained_ids = frozenset(str(item["source_fragment_id"]) for item in retained)
            canonical_nested = retained_ids == rank_id_sets[n_ec]
            tag = f"b3lyp_pcm_liec{n_ec}_seed{seed_index:02d}"
            kept_source_indices = sorted(
                [li_index]
                + [index for fragment in retained for index in fragment["source_atom_indices"]]
            )
            old_to_new = {old: new for new, old in enumerate(kept_source_indices)}
            out_elements = [elements[index] for index in kept_source_indices]
            out_coordinates = [coordinates[index] for index in kept_source_indices]
            expected = Counter({"Li": 1, "C": 3 * n_ec, "H": 4 * n_ec, "O": 3 * n_ec})
            if Counter(out_elements) != expected or len(out_elements) != 1 + 10 * n_ec:
                raise AssertionError(f"Internal formula/count error while generating {tag}.")

            xyz_path = xyz_dir / f"{tag}.xyz"
            metadata_path = metadata_dir / f"{tag}.json"
            _write_xyz(
                xyz_path,
                out_elements,
                out_coordinates,
                (
                    f"{tag}; locally derived from {source_json.name}; "
                    f"source_json_sha256={source_json_sha}; coordinates inherited in angstrom"
                ),
            )
            output_fragments: List[Dict[str, Any]] = [
                {
                    "fragment_id": "li1",
                    "name": "Li",
                    "formula": "Li",
                    "atom_indices": [old_to_new[li_index]],
                    "source_atom_indices": [li_index],
                }
            ]
            retained_sorted = sorted(
                retained,
                key=lambda item: (
                    int(item["coordination_rank"]),
                    str(item["source_fragment_id"]),
                ),
            )
            for local_index, fragment in enumerate(retained_sorted, start=1):
                output_fragments.append(
                    {
                        "fragment_id": f"ec{local_index}",
                        "name": "EC",
                        "formula": "C3H4O3",
                        "atom_indices": [old_to_new[index] for index in fragment["source_atom_indices"]],
                        "source_fragment_id": fragment["source_fragment_id"],
                        "source_atom_indices": list(fragment["source_atom_indices"]),
                        "carbonyl_oxygen_source_atom_index": fragment[
                            "carbonyl_oxygen_source_atom_index"
                        ],
                        "li_to_carbonyl_o_distance_angstrom": fragment[
                            "li_to_carbonyl_o_distance_angstrom"
                        ],
                        "coordination_rank": fragment["coordination_rank"],
                    }
                )
            removed = [
                fragment for fragment in ec_fragments if fragment["source_fragment_id"] not in retained_ids
            ]
            metadata = {
                "schema_version": "ami-liec-derived-seed-v1",
                "tag": tag,
                "xyz_path": f"../xyz/{xyz_path.name}",
                "reference_charge": 1,
                "reference_spin": 0,
                "reduction": {"charge": 0, "spin": 1},
                "oxidation": {"charge": 2, "spin": 1},
                "fragments": output_fragments,
                "structure_provenance": {
                    "source_kind": "locally_derived_seed_from_liec5",
                    "paper_exact_geometry": False,
                    "generator": GENERATOR_VERSION,
                    "coordinate_unit": "angstrom",
                    "source_fragment_index_base": source_index_base,
                    "stored_source_atom_indices_semantics": "normalized_zero_based",
                    "coordinates_modified": False,
                    "source_json_path": str(source_json),
                    "source_json_sha256": source_json_sha,
                    "source_xyz_path": str(source_xyz),
                    "source_xyz_sha256": source_xyz_sha,
                    "retained_source_fragment_ids": sorted(retained_ids),
                    "removed_source_fragment_ids": sorted(
                        str(item["source_fragment_id"]) for item in removed
                    ),
                    "canonical_nested_seed": canonical_nested,
                    "nested_selection_policy": (
                        "keep_n_smallest_li_to_topology_identified_carbonyl_o_distance"
                    ),
                },
                "validation_reference": {
                    "doi": PAPER_DOI,
                    "observable": "reported_DFT_LUMO_energy",
                    "reference_value_eV": PAPER_LUMO_EV[n_ec],
                    "liecn_molecular_redox_potential_reported": False,
                },
            }
            _atomic_json(metadata_path, metadata)
            xyz_sha = _sha256(xyz_path)
            candidate = {
                "tag": tag,
                "n_ec": n_ec,
                "seed_index": seed_index,
                "canonical_nested_seed": canonical_nested,
                "retained_source_fragment_ids": sorted(retained_ids),
                "removed_source_fragment_ids": sorted(
                    str(item["source_fragment_id"]) for item in removed
                ),
                "metadata_path": _relative(metadata_path, output_root),
                "metadata_sha256": _sha256(metadata_path),
                "xyz_path": _relative(xyz_path, output_root),
                "xyz_sha256": xyz_sha,
                "paper_lumo_eV": PAPER_LUMO_EV[n_ec],
                "paper_redox_potential_V": None,
            }
            candidates.append(candidate)
            if canonical_nested:
                nested_tags.append(tag)

    if len(candidates) != 30 or len(nested_tags) != 4:
        raise AssertionError(
            f"Expected 30 subset candidates and 4 nested seeds; got {len(candidates)}, {len(nested_tags)}."
        )
    manifest = {
        "schema_version": "ami-liec-generation-manifest-v1",
        "generator": GENERATOR_VERSION,
        "source": {
            "json_path": str(source_json),
            "json_sha256": source_json_sha,
            "xyz_path": str(source_xyz),
            "xyz_sha256": source_xyz_sha,
            "coordinate_unit": "angstrom",
            "formula": "LiC15H20O15",
            "atom_count": 51,
        },
        "fragment_contract": {
            "source_index_base": source_index_base,
            "normalized_output_index_base": 0,
            "li_source_atom_index": li_index,
            "ec_fragments_ranked_by_li_carbonyl_o_distance": ranked_ec,
            "minimum_source_interfragment_atom_distance_angstrom": (
                minimum_source_interfragment_distance
            ),
            "coordination_policy_note": (
                "Li-carbonyl-O distance is a deterministic nested-seed heuristic, "
                "not a binding-energy or coordination-strength ordering"
            ),
        },
        "paper_reference": {
            "title": PAPER_TITLE,
            "doi": PAPER_DOI,
            "url": PAPER_URL,
            "open_pdf": PAPER_OPEN_PDF,
            "reported_observable": "LUMO_energy",
            "reported_lumo_eV": {str(key): value for key, value in PAPER_LUMO_EV.items()},
            "liecn_molecular_redox_potential_reported": False,
            "method": (
                "Gaussian 09; B3LYP/6-311++G(d,p); PCM EC epsilon=89.78; "
                "frequency ZPE/thermal corrections and Gibbs free energy at 298.15 K"
            ),
            "geometry_status": (
                "optimized structures referenced in SI Figures S3-S6; no "
                "machine-readable Cartesian coordinates identified"
            ),
        },
        "candidate_count": len(candidates),
        "canonical_nested_tags": sorted(nested_tags),
        "candidates": candidates,
    }
    _atomic_json(manifest_path, manifest)
    csv_fields = ["metadata_file", "cluster_file"]
    _write_csv(output_root / "input_all.csv", csv_fields, _candidate_rows(manifest))
    _write_csv(
        output_root / "input_nested.csv",
        csv_fields,
        _candidate_rows(manifest, set(nested_tags)),
    )
    reference_rows = []
    for n_ec, value in PAPER_LUMO_EV.items():
        reference_rows.append(
            {
                "case_id": f"b3lyp_pcm_liec{n_ec}",
                "n_ec": n_ec,
                "paper_observable": "reported_DFT_LUMO_energy",
                "paper_value": value,
                "unit": "eV",
                "paper_redox_potential_V": "",
                "redox_comparison_allowed": "false",
                "method": "Gaussian 09 B3LYP/6-311++G(d,p) PCM optimization",
                "solvent": "EC epsilon=89.78; PCM variant/cavity not reported",
                "structure_status": (
                    "figure_only_no_machine_readable_cartesian_identified; "
                    "local LiEC5-derived seed"
                ),
                "source_title": PAPER_TITLE,
                "source_doi": PAPER_DOI,
                "source_locator": (
                    "Main Table 1 (numeric LUMO values, printed p. 20691); main text "
                    "refers optimized structures to SI Figures S3-S6"
                ),
                "note": "LUMO is not EA or redox potential",
            }
        )
    _write_csv(
        output_root / "reference_values.csv",
        list(reference_rows[0]),
        reference_rows,
    )
    print(json.dumps({
        "status": "prepared",
        "output_root": str(output_root),
        "candidate_count": 30,
        "nested_smoke_count": 4,
        "manifest": str(manifest_path),
    }, indent=2, ensure_ascii=False))
    return 0


def _pipeline_script(value: Optional[str]) -> Path:
    path = Path(value).expanduser() if value else Path(__file__).resolve().parent / "scripts" / "run_redox_pipeline_v2.py"
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline script does not exist: {path}")
    return path


def _pcm_pipeline_base(args: argparse.Namespace, input_csv: Path, stages: str) -> List[str]:
    if not args.pcm_method or args.pcm_lebedev_order is None:
        raise ValueError(
            "--pcm-method and --pcm-lebedev-order are required project choices because "
            "the paper does not report its PCM variant/cavity/grid."
        )
    command = [
        str(args.python),
        str(_pipeline_script(args.pipeline_script)),
        "--input-csv", str(input_csv.resolve()),
        "--project-root", str(Path(args.output_root).resolve()),
        "--stages", stages,
        "--device", "gpu",
        "--frontier-window", "3",
        "--opt-xc", "b3lyp",
        "--opt-basis", "6-311++G(d,p)",
        "--final-xc", "b3lyp",
        "--final-basis", "6-311++G(d,p)",
        "--solvent-model", "pcm",
        "--solvent-eps", "89.78",
        "--pcm-method", str(args.pcm_method),
        "--pcm-eps", "89.78",
        "--pcm-lebedev-order", str(args.pcm_lebedev_order),
        "--temperature-k", "298.15",
        "--pressure-pa", "101325",
        "--stop-on-error",
    ]
    if args.dry_run:
        command.append("--dry-run")
    if args.force:
        command.append("--force")
    return command


def _execute(command: Sequence[str], print_only: bool) -> int:
    print(json.dumps({"command": list(command)}, indent=2, ensure_ascii=False))
    if print_only:
        return 0
    completed = subprocess.run(list(command), check=False)
    return int(completed.returncode)


def screen(args: argparse.Namespace) -> int:
    output_root = Path(args.output_root).expanduser().resolve()
    input_csv = output_root / ("input_all.csv" if args.seed_set == "all" else "input_nested.csv")
    if not input_csv.is_file():
        raise FileNotFoundError(f"Prepare inputs first; missing {input_csv}")
    _driver_csv_tags(input_csv)
    screen_contract = {
        "schema_version": "ami-liec-screen-contract-v1",
        "input_csv": str(input_csv),
        "input_csv_sha256": _sha256(input_csv),
        "seed_set": args.seed_set,
        "device": "gpu",
        "opt_xc": "b3lyp",
        "opt_basis": "6-311++G(d,p)",
        "final_xc": "b3lyp",
        "final_basis": "6-311++G(d,p)",
        "solvent_model": "pcm",
        "pcm_method": str(args.pcm_method),
        "pcm_eps": 89.78,
        "pcm_lebedev_order": int(args.pcm_lebedev_order),
        "pipeline_script": str(_pipeline_script(args.pipeline_script)),
        "pipeline_script_sha256": _sha256(_pipeline_script(args.pipeline_script)),
    }
    _atomic_json(output_root / "screen_contract.json", screen_contract)
    command = _pcm_pipeline_base(args, input_csv, "1,2")
    command.extend(["--direction-mode", "none"])
    return _execute(command, args.print_only)


def _successful_json(path: Path, expected_stage: str) -> Dict[str, Any]:
    value = _strict_json(path)
    if value.get("status") != "success" or value.get("stage") != expected_stage:
        raise ValueError(f"Not a successful {expected_stage} result: {path}")
    return value


def _method_is_ami_pcm(method: Any, contract: Mapping[str, Any]) -> bool:
    if not isinstance(method, dict):
        return False
    try:
        return (
            str(method.get("xc", "")).lower() == "b3lyp"
            and str(method.get("basis", "")).lower() == "6-311++g(d,p)"
            and str(method.get("solvent_model", "")).lower() == "pcm"
            and abs(float(method.get("pcm_eps")) - 89.78) <= 1.0e-10
            and str(method.get("pcm_method")) == str(contract["pcm_method"])
            and int(method.get("pcm_lebedev_order")) == int(contract["pcm_lebedev_order"])
            and int(method.get("method_schema_version")) == 5
            and str(method.get("phase")) == "implicit_solution"
            and int(method.get("grid_level")) == 3
            and list(method.get("atom_grid")) == [99, 590]
            and list(method.get("nlc_atom_grid")) == [50, 194]
            and abs(float(method.get("conv_tol")) - 1.0e-8) <= 1.0e-18
            and abs(float(method.get("direct_scf_tol")) - 1.0e-8) <= 1.0e-18
            and int(method.get("max_cycle")) == 50
            and method.get("density_fitting") is True
            and str(method.get("auxbasis")) == "def2-universal-jkfit"
            and _nested(method, "bench_thermal_source", "sha256")
            == "6dbce3113ae15843b2dcadf9ab74eaad382576b5c3b12aaddbfb4b648ee497f8"
        )
    except (TypeError, ValueError, KeyError):
        return False


def _optimized_coordination_diagnostics(
    stage1: Mapping[str, Any], expected_n_ec: int, max_li_o_distance_angstrom: float
) -> Dict[str, Any]:
    xyz_path = Path(str(stage1.get("optimized_xyz_path", ""))).resolve()
    if not xyz_path.is_file():
        raise FileNotFoundError(f"Stage-1 optimized XYZ is missing: {xyz_path}")
    elements, coordinates = _read_xyz(xyz_path)
    raw_fragments = stage1.get("fragments")
    if not isinstance(raw_fragments, list):
        raise ValueError("Stage 1 has no fragment list.")
    li_records: List[Dict[str, Any]] = []
    ec_records: List[Dict[str, Any]] = []
    atom_owner: Dict[int, int] = {}
    for position, fragment in enumerate(raw_fragments):
        if not isinstance(fragment, dict):
            raise ValueError("Malformed stage-1 fragment record.")
        indices = _raw_fragment_indices(fragment)
        for index in indices:
            if not 0 <= index < len(elements):
                raise ValueError(f"Out-of-range optimized fragment atom index {index}.")
            if index in atom_owner:
                raise ValueError(f"Optimized atom {index} occurs in multiple fragments.")
            atom_owner[index] = position
        composition = _formula(elements, indices)
        record = {
            "source_fragment_id": str(fragment.get("fragment_id", position)),
            "source_atom_indices": sorted(indices),
        }
        if composition == EXPECTED_LI_FORMULA:
            li_records.append(record)
        elif composition == EXPECTED_EC_FORMULA:
            ec_records.append(record)
        else:
            raise ValueError(f"Unexpected optimized fragment composition {dict(composition)}.")
    if set(atom_owner) != set(range(len(elements))):
        raise ValueError("Optimized fragment mapping does not cover every atom exactly once.")
    if len(li_records) != 1 or len(ec_records) != expected_n_ec:
        raise ValueError(
            f"Optimized structure has Li={len(li_records)}, EC={len(ec_records)}; "
            f"expected Li=1, EC={expected_n_ec}."
        )
    li_index = int(li_records[0]["source_atom_indices"][0])
    li_distances: List[float] = []
    nearest_li_o_distances: List[float] = []
    for fragment in ec_records:
        carbonyl_o = _carbonyl_oxygen(fragment, elements, coordinates)
        li_distances.append(_distance(coordinates[li_index], coordinates[carbonyl_o]))
        oxygen_indices = [
            index
            for index in fragment["source_atom_indices"]
            if elements[index] == "O"
        ]
        nearest_li_o_distances.append(
            min(_distance(coordinates[li_index], coordinates[index]) for index in oxygen_indices)
        )
    if max(nearest_li_o_distances) > float(max_li_o_distance_angstrom):
        raise ValueError(
            "At least one EC no longer meets the caller-selected Li-O cluster-membership "
            f"cutoff {max_li_o_distance_angstrom:.6f} A; per-EC nearest distances are "
            f"{sorted(nearest_li_o_distances)}."
        )

    # This catches unit mistakes/overlaid fragments without imposing a
    # chemistry-dependent Li--O coordination cutoff.
    minimum_interfragment_distance = math.inf
    fragment_index_lists = [
        li_records[0]["source_atom_indices"],
        *[record["source_atom_indices"] for record in ec_records],
    ]
    for left_pos, left_indices in enumerate(fragment_index_lists):
        for right_indices in fragment_index_lists[left_pos + 1 :]:
            for left in left_indices:
                for right in right_indices:
                    minimum_interfragment_distance = min(
                        minimum_interfragment_distance,
                        _distance(coordinates[left], coordinates[right]),
                    )
    if minimum_interfragment_distance < 0.50:
        raise ValueError(
            "Optimized structure has an interfragment atom distance below 0.50 A "
            f"({minimum_interfragment_distance:.6f} A)."
        )
    return {
        "optimized_xyz_path": str(xyz_path),
        "li_to_carbonyl_o_distances_angstrom": sorted(li_distances),
        "li_to_nearest_ec_oxygen_distances_angstrom": sorted(nearest_li_o_distances),
        "max_allowed_li_to_nearest_ec_oxygen_distance_angstrom": float(
            max_li_o_distance_angstrom
        ),
        "minimum_interfragment_atom_distance_angstrom": minimum_interfragment_distance,
        "coordination_interpretation": (
            "caller-selected Li-O membership cutoff applied; distances do not rank binding strength"
        ),
    }


def _validate_stage1_stage2_chain(
    *,
    output_root: Path,
    candidate: Mapping[str, Any],
    stage2_path: Path,
    stage2: Mapping[str, Any],
    screen_contract: Mapping[str, Any],
    max_li_o_distance_angstrom: float,
) -> Dict[str, Any]:
    tag = str(candidate["tag"])
    if stage2.get("tag") != tag:
        raise ValueError(f"Stage-2 tag mismatch for {tag}.")
    stage1_path = Path(str(stage2.get("input_opt_json", ""))).resolve()
    canonical_stage1 = output_root / "results_v2" / "stage1" / "json" / f"{tag}.opt_q.json"
    if stage1_path != canonical_stage1.resolve():
        raise ValueError(f"Stage-2 points to noncanonical stage-1 artifact: {stage1_path}")
    if not stage1_path.is_file():
        raise FileNotFoundError(f"Stage-1 artifact is missing: {stage1_path}")
    if stage2.get("input_opt_json_sha256") != _sha256(stage1_path):
        raise ValueError(f"Stage-2 -> stage-1 SHA mismatch for {tag}.")
    stage1 = _successful_json(stage1_path, "stage1_optimize_reference_q")
    if stage1.get("tag") != tag:
        raise ValueError(f"Stage-1 tag mismatch for {tag}.")

    metadata_path = (output_root / str(candidate["metadata_path"])).resolve()
    xyz_path = (output_root / str(candidate["xyz_path"])).resolve()
    if stage1.get("input_metadata_sha256") != _sha256(metadata_path):
        raise ValueError(f"Current metadata differs from stage-1 input for {tag}.")
    if stage1.get("input_xyz_sha256") != _sha256(xyz_path):
        raise ValueError(f"Current XYZ differs from stage-1 input for {tag}.")
    if stage1.get("geometry_sha256") != stage2.get("geometry_sha256"):
        raise ValueError(f"Stage-1/stage-2 geometry hash mismatch for {tag}.")
    if stage1.get("reference_state") != {"charge": 1, "spin": 0, "spin_source": "metadata"}:
        raise ValueError(f"Stage-1 state is not Li+(EC)n Q=+1, 2S=0 metadata state: {tag}")
    if stage2.get("reference_state") != stage1.get("reference_state"):
        raise ValueError(f"Stage-1/stage-2 reference-state mismatch for {tag}.")
    if not bool(_nested(stage1, "geometry_optimization", "converged")):
        raise ValueError(f"Stage-1 geometry is not converged for {tag}.")
    if not bool(_nested(stage1, "integrity", "intact")):
        raise ValueError(f"Stage-1 covalent integrity failed for {tag}.")
    if stage1.get("fragment_warnings"):
        raise ValueError(f"Stage-1 fragment warnings are not allowed for {tag}.")
    if not bool(_nested(stage2, "scf", "converged")):
        raise ValueError(f"Stage-2 SCF is not converged for {tag}.")
    if stage1.get("device") != "gpu" or stage2.get("device") != "gpu":
        raise ValueError(f"AMI validation requires GPU artifacts for {tag}.")
    if stage1.get("software_versions") != stage2.get("software_versions"):
        raise ValueError(f"Stage-1/stage-2 software provenance mismatch for {tag}.")
    if not _method_is_ami_pcm(stage1.get("method"), screen_contract):
        raise ValueError(f"Stage-1 method differs from screen contract for {tag}.")
    if not _method_is_ami_pcm(stage2.get("reference_energy_method"), screen_contract):
        raise ValueError(f"Stage-2 method differs from screen contract for {tag}.")
    if not isinstance(stage1.get("method_signature"), str) or not isinstance(
        stage2.get("reference_energy_method_signature"), str
    ):
        raise ValueError(f"Missing method signature for {tag}.")
    if stage1["method_signature"] != _settings_signature(stage1["method"]):
        raise ValueError(f"Stage-1 method payload/signature mismatch for {tag}.")
    if stage2["reference_energy_method_signature"] != _settings_signature(
        stage2["reference_energy_method"]
    ):
        raise ValueError(f"Stage-2 method payload/signature mismatch for {tag}.")
    diagnostics = _optimized_coordination_diagnostics(
        stage1,
        int(candidate["n_ec"]),
        max_li_o_distance_angstrom,
    )
    return {
        "stage1_json": str(stage1_path),
        "stage1_json_sha256": _sha256(stage1_path),
        "stage2_json": str(stage2_path),
        "stage2_json_sha256": _sha256(stage2_path),
        "stage1_method_signature": stage1["method_signature"],
        "stage2_method_signature": stage2["reference_energy_method_signature"],
        "software_versions": stage2["software_versions"],
        "coordination_diagnostics": diagnostics,
    }


def select_candidates(args: argparse.Namespace) -> int:
    if not math.isfinite(args.max_optimized_li_o_distance_angstrom) or (
        args.max_optimized_li_o_distance_angstrom <= 0.0
    ):
        raise ValueError("--max-optimized-li-o-distance-angstrom must be finite and positive.")
    output_root = Path(args.output_root).expanduser().resolve()
    manifest = _strict_json(output_root / "generation_manifest.json")
    screen_contract = _strict_json(output_root / "screen_contract.json")
    if screen_contract.get("schema_version") != "ami-liec-screen-contract-v1":
        raise ValueError("Unsupported or missing AMI screen contract.")
    screened_pipeline = Path(str(screen_contract.get("pipeline_script", ""))).resolve()
    if screen_contract.get("pipeline_script_sha256") != _sha256(screened_pipeline):
        raise ValueError(
            "Pipeline driver changed after the screen contract was recorded; rerun screen."
        )
    grouped: Dict[int, List[Dict[str, Any]]] = {n: [] for n in range(1, 5)}
    failures: List[str] = []
    for candidate in manifest["candidates"]:
        tag = str(candidate["tag"])
        path = output_root / "results_v2" / "stage2" / "json" / f"{tag}.frontier_q.json"
        try:
            result = _successful_json(path, "stage2_frontier_screen_q")
            if not _method_is_ami_pcm(result.get("reference_energy_method"), screen_contract):
                raise ValueError("method is not B3LYP/6-311++G(d,p)/PCM epsilon=89.78")
            chain = _validate_stage1_stage2_chain(
                output_root=output_root,
                candidate=candidate,
                stage2_path=path,
                stage2=result,
                screen_contract=screen_contract,
                max_li_o_distance_angstrom=args.max_optimized_li_o_distance_angstrom,
            )
            energy = float(result["reference_energy_hartree"])
            lumo = float(result["frontier"]["global"]["lumo"]["energy_eV"])
            if not math.isfinite(energy) or not math.isfinite(lumo):
                raise ValueError("non-finite energy/LUMO")
            grouped[int(candidate["n_ec"])].append(
                {
                    **candidate,
                    **chain,
                    "reference_energy_hartree": energy,
                    "calculated_lumo_eV": lumo,
                }
            )
        except Exception as exc:
            failures.append(f"{tag}: {type(exc).__name__}: {exc}")
    if failures and not args.allow_incomplete_screen:
        raise RuntimeError(
            f"All 30 stage-2 candidates are required by default; {len(failures)} failed/missing.\n"
            + "\n".join(failures[:20])
        )
    selected: List[Dict[str, Any]] = []
    all_valid = [item for values in grouped.values() for item in values]
    stage1_signatures = {item["stage1_method_signature"] for item in all_valid}
    stage2_signatures = {item["stage2_method_signature"] for item in all_valid}
    software_payloads = {
        json.dumps(item["software_versions"], sort_keys=True, separators=(",", ":"))
        for item in all_valid
    }
    if len(stage1_signatures) != 1 or len(stage2_signatures) != 1 or len(software_payloads) != 1:
        raise RuntimeError(
            "Valid candidates do not share one stage-1 signature, one stage-2 signature, "
            "and one software provenance payload. Mixed calculations cannot be ranked."
        )
    for n_ec in range(1, 5):
        if not grouped[n_ec]:
            raise RuntimeError(f"No successful stage-2 candidate for Li(EC){n_ec}.")
        selected.append(min(grouped[n_ec], key=lambda item: (item["reference_energy_hartree"], item["tag"])))
    selected_tags = {item["tag"] for item in selected}
    selected_csv = output_root / "input_selected.csv"
    _write_csv(
        selected_csv,
        ["metadata_file", "cluster_file"],
        _candidate_rows(manifest, selected_tags),
    )
    selection = {
        "schema_version": "ami-liec-selection-v1",
        "selection_rule": "minimum_stage2_reference_electronic_energy_per_n",
        "max_optimized_li_to_nearest_ec_oxygen_distance_angstrom": float(
            args.max_optimized_li_o_distance_angstrom
        ),
        "warning": (
            "This is a single-conformer selection, not a 298.15 K conformer ensemble. "
            "It must not be described as the paper Cartesian/minimum."
        ),
        "screen_complete": not failures,
        "screen_contract_json": str(output_root / "screen_contract.json"),
        "screen_contract_json_sha256": _sha256(output_root / "screen_contract.json"),
        "stage1_method_signature": next(iter(stage1_signatures)),
        "stage2_method_signature": next(iter(stage2_signatures)),
        "software_versions": all_valid[0]["software_versions"],
        "input_selected_csv": str(selected_csv),
        "input_selected_csv_sha256": _sha256(selected_csv),
        "failed_or_missing_candidates": failures,
        "selected": selected,
    }
    _atomic_json(output_root / "selection_manifest.json", selection)
    print(json.dumps(selection, indent=2, ensure_ascii=False))
    return 0


def redox(args: argparse.Namespace) -> int:
    output_root = Path(args.output_root).expanduser().resolve()
    input_csv = output_root / "input_selected.csv"
    selection = _strict_json(output_root / "selection_manifest.json")
    _assert_selection_csv(output_root, selection)
    screen_contract_path = Path(str(selection.get("screen_contract_json", ""))).resolve()
    if selection.get("screen_contract_json_sha256") != _sha256(screen_contract_path):
        raise ValueError("Screen contract changed after candidate selection.")
    screen_contract = _strict_json(screen_contract_path)
    if str(args.pcm_method) != str(screen_contract.get("pcm_method")) or int(
        args.pcm_lebedev_order
    ) != int(screen_contract.get("pcm_lebedev_order")):
        raise ValueError(
            "Redox PCM method/Lebedev settings must exactly match the stage-1/2 screen contract."
        )
    profile = Path(args.reference_profile_json).expanduser().resolve()
    if not profile.is_file():
        raise FileNotFoundError(f"Sourced reference profile does not exist: {profile}")
    command = _pcm_pipeline_base(args, input_csv, "3,4,5")
    command.extend(
        [
            "--direction-mode", "reduction",
            "--stage3-direction-mode", "reduction",
            "--stage4-direction-mode", "reduction",
            "--stage5-direction-mode", "reduction",
            "--adiabatic-opt-level", "low",
            "--thermal-phase", "pcm",
            "--thermal-model", "rrho",
            "--reference-profile-json", str(profile),
            "--max-center-gradient-au", "3.0e-4",
            "--max-hessian-antisymmetry", "1.0e-5",
        ]
    )
    return _execute(command, args.print_only)


def _optional_result(path: Path, expected_stage: str) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return _successful_json(path, expected_stage)
    except Exception:
        return None


def _validator_script(value: Optional[str]) -> Path:
    path = (
        Path(value).expanduser()
        if value
        else Path(__file__).resolve().parent
        / "scripts"
        / "validations"
        / "validate_redox_outputs_v2.py"
    )
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Schema-v2 validator does not exist: {path}")
    return path


def _run_validator(
    *, output_root: Path, tag: str, python: str, validator_script: Optional[str]
) -> Dict[str, Any]:
    command = [
        str(python),
        str(_validator_script(validator_script)),
        "--results-root",
        str(output_root / "results_v2"),
        "--tag",
        tag,
        "--direction",
        "reduction",
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    validation_dir = output_root / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    report_path = validation_dir / f"{tag}.validator.json"
    if completed.stdout.strip():
        report_path.write_text(completed.stdout, encoding="utf-8")
    else:
        _atomic_json(
            report_path,
            {
                "status": "validator_process_failed",
                "returncode": completed.returncode,
                "stderr": completed.stderr,
            },
        )
    try:
        report = json.loads(completed.stdout)
    except Exception as exc:
        raise RuntimeError(
            f"Validator did not return JSON for {tag} (exit={completed.returncode}): "
            f"{completed.stderr[-2000:]}"
        ) from exc
    if not isinstance(report, dict) or completed.returncode != 0 or report.get("status") != "valid":
        raise RuntimeError(
            f"Schema-v2 validation failed for {tag}; see {report_path}."
        )
    return report


def _nested(mapping: Any, *keys: str) -> Any:
    value = mapping
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _blank_if_none(value: Any) -> Any:
    return "" if value is None else value


def _spearman_four(reference: Sequence[float], calculated: Sequence[float]) -> Optional[float]:
    if len(reference) != 4 or len(calculated) != 4 or len(set(calculated)) != 4:
        return None
    def ranks(values: Sequence[float]) -> List[int]:
        order = {index: rank + 1 for rank, index in enumerate(sorted(range(4), key=lambda i: values[i]))}
        return [order[index] for index in range(4)]
    left, right = ranks(reference), ranks(calculated)
    return 1.0 - 6.0 * sum((a - b) ** 2 for a, b in zip(left, right)) / (4.0 * 15.0)


def compare(args: argparse.Namespace) -> int:
    output_root = Path(args.output_root).expanduser().resolve()
    selection = _strict_json(output_root / "selection_manifest.json")
    _assert_selection_csv(output_root, selection)
    generation = _strict_json(output_root / "generation_manifest.json")
    rows: List[Dict[str, Any]] = []
    reference_order: List[float] = []
    calculated_order: List[float] = []
    for selected in sorted(selection["selected"], key=lambda item: int(item["n_ec"])):
        tag = str(selected["tag"])
        n_ec = int(selected["n_ec"])
        base = output_root / "results_v2"
        paths_and_stages = [
            (base / "stage1" / "json" / f"{tag}.opt_q.json", "stage1_optimize_reference_q"),
            (base / "stage2" / "json" / f"{tag}.frontier_q.json", "stage2_frontier_screen_q"),
            (base / "stage3" / "reduction" / "json" / f"{tag}.fixed_geometry_reduction.json", "stage3_fixed_geometry_redox"),
            (base / "stage4" / "reduction" / "json" / f"{tag}.adiabatic_reduction.json", "stage4_adiabatic_relaxation"),
            (base / "stage5" / "reduction" / "json" / f"{tag}.direct_solution_reduction.json", "stage5_direct_solution_thermochemistry"),
        ]
        loaded: List[Optional[Dict[str, Any]]] = []
        for path, expected_stage in paths_and_stages:
            if args.allow_incomplete:
                loaded.append(_optional_result(path, expected_stage))
            else:
                loaded.append(_successful_json(path, expected_stage))
        stage1, stage2, stage3, stage4, stage5 = loaded
        validator_status = "not_run_incomplete"
        if all(item is not None for item in (stage1, stage2, stage3, stage4, stage5)):
            try:
                _run_validator(
                    output_root=output_root,
                    tag=tag,
                    python=args.python,
                    validator_script=args.validator_script,
                )
                validator_status = "valid"
            except Exception:
                if not args.allow_incomplete:
                    raise
                validator_status = "invalid"
        paper_lumo = PAPER_LUMO_EV[n_ec]
        calculated_lumo = _nested(stage2, "frontier", "global", "lumo", "energy_eV")
        if calculated_lumo is not None:
            calculated_lumo = float(calculated_lumo)
            reference_order.append(paper_lumo)
            calculated_order.append(calculated_lumo)
        potential = _nested(stage5, "electrode_potential_V_by_model", "rrho")
        reference_electrode = _nested(stage5, "reference_profile", "reference_electrode", "label")
        rows.append(
            {
                "tag": tag,
                "n_ec": n_ec,
                "source_json_sha256": _nested(generation, "source", "json_sha256"),
                "initial_xyz_path": selected["xyz_path"],
                "initial_xyz_sha256": selected["xyz_sha256"],
                "reference_optimized_xyz_path": _nested(stage1, "optimized_xyz_path") or "",
                "reduced_optimized_xyz_path": _nested(stage4, "relaxed_xyz_path") or "",
                "paper_observable": "reported_DFT_LUMO_energy",
                "paper_lumo_eV": paper_lumo,
                "calculated_lumo_eV": "" if calculated_lumo is None else calculated_lumo,
                "lumo_error_eV": "" if calculated_lumo is None else calculated_lumo - paper_lumo,
                "fixed_geometry_ea_eV": _blank_if_none(
                    _nested(stage3, "fixed_geometry_ea_eV")
                ),
                "adiabatic_ea_eV": _blank_if_none(
                    _nested(stage4, "adiabatic_ea_eV")
                ),
                "reaction_delta_g_rrho_eV": _blank_if_none(
                    _nested(stage5, "reaction_delta_g_eV_by_model", "rrho")
                ),
                "calculated_redox_rrho_V": "" if potential is None else potential,
                "reference_electrode_label": reference_electrode or "",
                "paper_redox_potential_V": "",
                "redox_comparison_allowed": "false",
                "redox_comparison_reason": (
                    "DOI 10.1021/acsami.5b05552 reports Li+(EC)n LUMO energies, "
                    "not Li+(EC)n molecular redox potentials"
                ),
                "stage1_status": "success" if stage1 else "missing_or_invalid",
                "stage2_status": "success" if stage2 else "missing_or_invalid",
                "stage3_status": "success" if stage3 else "missing_or_invalid",
                "stage4_status": "success" if stage4 else "missing_or_invalid",
                "stage5_status": "success" if stage5 else "missing_or_invalid",
                "validator_status": validator_status,
                "stage2_method_signature": _nested(stage2, "reference_energy_method_signature") or "",
                "stage5_reference_profile_signature": _nested(stage5, "reference_profile_signature") or "",
            }
        )
    output_csv = output_root / "comparison.csv"
    _write_csv(output_csv, list(rows[0]), rows)
    summary = {
        "schema_version": "ami-liec-comparison-v1",
        "comparison_csv": str(output_csv),
        "paper_observable_scored": "reported_DFT_LUMO_energy",
        "liecn_molecular_redox_potential_reported": False,
        "redox_values_scored_against_paper": False,
        "lumo_rank_spearman": _spearman_four(reference_order, calculated_order),
        "strict_lumo_absolute_pass_fail_allowed": False,
        "reason": (
            "Paper PCM variant/cavity and Cartesian coordinates are unavailable; "
            "use LUMO ordering/motif as partial cross-code regression."
        ),
        "single_conformer_redox_warning": (
            "Calculated potentials are selected-seed direct-PCM values without a conformer ensemble."
        ),
        "allow_incomplete_used": bool(args.allow_incomplete),
        "all_selected_artifacts_validator_valid": all(
            row["validator_status"] == "valid" for row in rows
        ),
    }
    _atomic_json(output_root / "comparison_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _add_run_arguments(parser: argparse.ArgumentParser, *, reference: bool) -> None:
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--pipeline-script", default=None)
    parser.add_argument("--pcm-method", required=True)
    parser.add_argument("--pcm-lebedev-order", type=int, required=True)
    if reference:
        parser.add_argument("--reference-profile-json", required=True)
    parser.add_argument("--print-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Li+(EC)1-4 seeds from explicit Li+(EC)5 fragment metadata and "
            "run separate KS-LUMO/direct-PCM redox validation lanes."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="Generate 30 subsets and four nested smoke seeds.")
    prepare_parser.add_argument("source_json")
    prepare_parser.add_argument("--source-xyz", default=None)
    prepare_parser.add_argument("--coordinate-unit", choices=["angstrom"], required=True)
    prepare_parser.add_argument("--output-root", required=True)
    prepare_parser.add_argument("--force", action="store_true")
    prepare_parser.set_defaults(function=prepare)

    screen_parser = subparsers.add_parser("screen", help="Run stages 1-2 for all or nested seeds.")
    _add_run_arguments(screen_parser, reference=False)
    screen_parser.add_argument("--seed-set", choices=["all", "nested"], default="all")
    screen_parser.set_defaults(function=screen)

    select_parser = subparsers.add_parser("select", help="Select the lowest stage-2 energy seed per n.")
    select_parser.add_argument("--output-root", required=True)
    select_parser.add_argument(
        "--max-optimized-li-o-distance-angstrom",
        type=float,
        required=True,
        help=(
            "Project-defined cluster-membership cutoff. Every retained EC must have "
            "at least one O within this distance of Li after stage-1 optimization."
        ),
    )
    select_parser.add_argument("--allow-incomplete-screen", action="store_true")
    select_parser.set_defaults(function=select_candidates)

    redox_parser = subparsers.add_parser("redox", help="Run stages 3-5 on selected seeds.")
    _add_run_arguments(redox_parser, reference=True)
    redox_parser.set_defaults(function=redox)

    compare_parser = subparsers.add_parser("compare", help="Write comparison.csv without mixing LUMO and potential.")
    compare_parser.add_argument("--output-root", required=True)
    compare_parser.add_argument("--python", default=sys.executable)
    compare_parser.add_argument("--validator-script", default=None)
    compare_parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Write a diagnostic partial table instead of failing on missing/invalid stages.",
    )
    compare_parser.set_defaults(function=compare)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        code = int(args.function(args))
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    raise SystemExit(code)


if __name__ == "__main__":
    main()
