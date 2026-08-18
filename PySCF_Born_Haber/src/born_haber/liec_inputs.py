#!/usr/bin/env python3
"""Generate three nested Li+(EC)n conformer families from stage-1 artifacts.

Each source is an existing ``stage1_optimize_reference_q`` JSON.  The source
coordinates are deliberately read from ``input_xyz_path`` (not from the
optimized output): each input therefore remains an independent starting
conformer for the new direct-solution calculation.  For n=1..4, the n EC
fragments with the shortest Li--carbonyl-O distances are retained and atom and
fragment indices are remapped to a self-contained stage-1 input pair.

This helper is intentionally restricted to pure Li+(EC)m sources with m >= 4.
It fails closed on missing/overlapping fragments, ambiguous index bases, or an
unrecognizable EC carbonyl oxygen instead of silently guessing connectivity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


EXPECTED_EC_FORMULA = Counter({"C": 3, "H": 4, "O": 3})
EXPECTED_LI_FORMULA = Counter({"Li": 1})
BOND_CUTOFF_ANGSTROM: Dict[Tuple[str, str], float] = {
    ("C", "C"): 1.80,
    ("C", "H"): 1.30,
    ("C", "O"): 1.70,
    ("H", "O"): 1.15,
}


def _strict_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(
            handle,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"Non-finite JSON number {token!r} in {path}")
            ),
        )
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_symbol(value: str) -> str:
    text = value.strip()
    if not text:
        raise ValueError("Empty element symbol")
    return text[0].upper() + text[1:].lower()


def _read_xyz(path: Path) -> Tuple[List[str], List[Tuple[float, float, float]]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        try:
            natm = int(handle.readline().strip())
        except ValueError as exc:
            raise ValueError(f"First XYZ line is not an atom count: {path}") from exc
        handle.readline()
        elements: List[str] = []
        coordinates: List[Tuple[float, float, float]] = []
        for atom_index in range(natm):
            fields = handle.readline().split()
            if len(fields) < 4:
                raise ValueError(f"Malformed XYZ atom line {atom_index + 3}: {path}")
            xyz = tuple(float(value) for value in fields[1:4])
            if not all(math.isfinite(value) for value in xyz):
                raise ValueError(f"Non-finite coordinate at atom {atom_index}: {path}")
            elements.append(_canonical_symbol(fields[0]))
            coordinates.append((xyz[0], xyz[1], xyz[2]))
        if any(line.strip() for line in handle):
            raise ValueError(f"XYZ contains non-empty records after {natm} atoms: {path}")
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
            handle.write(f"{element:<2s} {xyz[0]: .12f} {xyz[1]: .12f} {xyz[2]: .12f}\n")


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(left, right)))


def _raw_fragment_indices(fragment: Mapping[str, Any]) -> List[int]:
    raw = fragment.get("atom_indices", fragment.get("atom_ids", fragment.get("indices")))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Fragment {fragment.get('fragment_id')} has no atom indices")
    values: List[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"Non-integer fragment atom index: {item!r}")
        values.append(item)
    return values


def _normalize_fragments(
    source: Mapping[str, Any], elements: Sequence[str]
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], int]:
    raw_fragments = source.get("fragments")
    if not isinstance(raw_fragments, list) or not raw_fragments:
        raise ValueError("Source stage-1 JSON has no explicit fragments")
    records = [(fragment, _raw_fragment_indices(fragment)) for fragment in raw_fragments]
    all_indices = [index for _, indices in records for index in indices]
    natm = len(elements)
    if set(all_indices) == set(range(natm)):
        index_base = 0
    elif set(all_indices) == set(range(1, natm + 1)):
        index_base = 1
    else:
        raise ValueError("Fragments do not provide exact full coverage in a 0- or 1-based scheme")
    if len(all_indices) != natm:
        raise ValueError("Fragment atom indices overlap")

    li_records: List[Dict[str, Any]] = []
    ec_records: List[Dict[str, Any]] = []
    other: List[Dict[str, Any]] = []
    for position, (raw, raw_indices) in enumerate(records):
        indices = sorted(index - index_base for index in raw_indices)
        formula = Counter(elements[index] for index in indices)
        record = {
            "source_fragment_id": str(raw.get("fragment_id", position)),
            "source_name": str(raw.get("name", "")),
            "source_atom_indices": indices,
            "formula": dict(sorted(formula.items())),
        }
        if formula == EXPECTED_LI_FORMULA and len(indices) == 1:
            li_records.append(record)
        elif formula == EXPECTED_EC_FORMULA and len(indices) == 10:
            ec_records.append(record)
        else:
            other.append(record)
    if len(li_records) != 1 or len(ec_records) < 4 or other:
        raise ValueError(
            "Expected pure Li+(EC)m with one Li, at least four EC, and no other "
            f"fragments; found Li={len(li_records)}, EC={len(ec_records)}, other={len(other)}"
        )
    ids = [record["source_fragment_id"] for record in li_records + ec_records]
    if len(ids) != len(set(ids)):
        raise ValueError("Source fragment_id values are not unique")
    return li_records[0], ec_records, index_base


def _carbonyl_oxygen(
    fragment: Mapping[str, Any],
    elements: Sequence[str],
    coordinates: Sequence[Tuple[float, float, float]],
) -> int:
    indices = list(fragment["source_atom_indices"])
    neighbors: Dict[int, List[int]] = {index: [] for index in indices}
    for left_position, left in enumerate(indices):
        for right in indices[left_position + 1 :]:
            cutoff = BOND_CUTOFF_ANGSTROM.get(tuple(sorted((elements[left], elements[right]))))
            if cutoff is not None and _distance(coordinates[left], coordinates[right]) < cutoff:
                neighbors[left].append(right)
                neighbors[right].append(left)
    candidates: List[int] = []
    for carbon in indices:
        if elements[carbon] != "C":
            continue
        oxygen_neighbors = [atom for atom in neighbors[carbon] if elements[atom] == "O"]
        if len(oxygen_neighbors) != 3:
            continue
        candidates.extend(
            oxygen
            for oxygen in oxygen_neighbors
            if len(neighbors[oxygen]) == 1
        )
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        raise ValueError(
            f"Could not identify one carbonyl oxygen in EC fragment "
            f"{fragment['source_fragment_id']}; candidates={candidates}"
        )
    return candidates[0]


def _resolve_input_xyz(source_json: Path, source: Mapping[str, Any]) -> Path:
    raw = source.get("input_xyz_path")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Source stage-1 JSON has no input_xyz_path: {source_json}")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = source_json.parent / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"input_xyz_path does not exist: {path}")
    return path


def _safe_tag(value: str) -> str:
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    if not tag:
        raise ValueError(f"Cannot derive a safe tag from {value!r}")
    return tag


def _state_contract(source: Mapping[str, Any]) -> Tuple[int, int, Dict[str, int], Dict[str, int]]:
    states = source.get("states")
    if not isinstance(states, Mapping):
        raise ValueError("Source stage-1 JSON has no explicit states object")
    reference = source.get("reference_state") or states.get("reference_q")
    reduction = states.get("reduction_q_minus_1")
    oxidation = states.get("oxidation_q_plus_1")
    if not all(isinstance(state, Mapping) for state in (reference, reduction, oxidation)):
        raise ValueError("Source stage-1 JSON lacks an explicit reference/reduction/oxidation state")
    reference_charge = int(reference["charge"])
    reference_spin = int(reference["spin"])
    reduction_state = {
        "charge": int(reduction["charge"]),
        "spin": int(reduction["spin"]),
    }
    oxidation_state = {
        "charge": int(oxidation["charge"]),
        "spin": int(oxidation["spin"]),
    }
    if (reference_charge, reference_spin, reduction_state, oxidation_state) != (
        1,
        0,
        {"charge": 0, "spin": 1},
        {"charge": 2, "spin": 1},
    ):
        raise ValueError("Li+(EC)n source has an unexpected charge/spin state contract")
    return reference_charge, reference_spin, reduction_state, oxidation_state


def _prepare_source(source_json: Path, output_root: Path, conformer_index: int) -> List[Dict[str, Any]]:
    source = _strict_json(source_json)
    if source.get("status") != "success":
        raise ValueError(f"Source stage-1 calculation did not succeed: {source_json}")
    if source.get("stage") not in (None, "stage1_optimize_reference_q"):
        raise ValueError(f"Source JSON is not a stage-1 optimization artifact: {source_json}")
    if source.get("fragment_warnings"):
        raise ValueError(f"Source stage-1 artifact has fragment warnings: {source_json}")
    source_xyz = _resolve_input_xyz(source_json, source)
    source_xyz_sha = _sha256(source_xyz)
    recorded_xyz_sha = source.get("input_xyz_sha256")
    if recorded_xyz_sha and str(recorded_xyz_sha) != source_xyz_sha:
        raise ValueError(
            f"input_xyz_path content no longer matches the source stage-1 artifact: {source_xyz}"
        )
    elements, coordinates = _read_xyz(source_xyz)
    if isinstance(source.get("elements"), list) and list(source["elements"]) != elements:
        raise ValueError(f"Source stage-1 elements do not match input_xyz_path: {source_json}")
    li_fragment, ec_fragments, index_base = _normalize_fragments(source, elements)
    reference_charge, reference_spin, reduction, oxidation = _state_contract(source)
    li_index = int(li_fragment["source_atom_indices"][0])
    for fragment in ec_fragments:
        carbonyl_oxygen = _carbonyl_oxygen(fragment, elements, coordinates)
        fragment["carbonyl_oxygen_source_atom_index"] = carbonyl_oxygen
        fragment["li_to_carbonyl_o_distance_angstrom"] = _distance(
            coordinates[li_index], coordinates[carbonyl_oxygen]
        )
    ranked_ec = sorted(
        ec_fragments,
        key=lambda fragment: (
            float(fragment["li_to_carbonyl_o_distance_angstrom"]),
            str(fragment["source_fragment_id"]),
        ),
    )
    for rank, fragment in enumerate(ranked_ec, start=1):
        fragment["coordination_rank"] = rank

    source_tag = _safe_tag(str(source.get("tag") or source_json.stem.replace(".opt_q", "")))
    source_json_sha = _sha256(source_json)
    jobs: List[Dict[str, Any]] = []
    for n_ec in range(1, 5):
        retained = ranked_ec[:n_ec]
        retained_ids = {fragment["source_fragment_id"] for fragment in retained}
        kept_indices = sorted(
            [li_index]
            + [index for fragment in retained for index in fragment["source_atom_indices"]]
        )
        old_to_new = {old: new for new, old in enumerate(kept_indices)}
        output_elements = [elements[index] for index in kept_indices]
        output_coordinates = [coordinates[index] for index in kept_indices]
        expected_formula = Counter({"Li": 1, "C": 3 * n_ec, "H": 4 * n_ec, "O": 3 * n_ec})
        if Counter(output_elements) != expected_formula:
            raise AssertionError(f"Internal formula error for conformer {conformer_index}, n={n_ec}")

        tag = f"LiEC{n_ec}_conf{conformer_index:02d}_{source_tag}"
        directory = output_root / f"conformer_{conformer_index:02d}" / f"n{n_ec}"
        xyz_path = directory / f"{tag}.xyz"
        metadata_path = directory / f"{tag}.json"
        _write_xyz(
            xyz_path,
            output_elements,
            output_coordinates,
            (
                f"{tag}; nested n-nearest-EC seed from stage1 input_xyz_path; "
                f"source_xyz_sha256={source_xyz_sha}; coordinates in angstrom"
            ),
        )
        output_fragments: List[Dict[str, Any]] = [
            {
                "fragment_id": "li1",
                "name": "Li",
                "atom_indices": [old_to_new[li_index]],
                "source_fragment_id": li_fragment["source_fragment_id"],
                "source_atom_indices": [li_index],
            }
        ]
        for local_index, fragment in enumerate(retained, start=1):
            output_fragments.append(
                {
                    "fragment_id": f"ec{local_index}",
                    "name": "EC",
                    "atom_indices": [old_to_new[index] for index in fragment["source_atom_indices"]],
                    "source_fragment_id": fragment["source_fragment_id"],
                    "source_atom_indices": fragment["source_atom_indices"],
                    "carbonyl_oxygen_source_atom_index": fragment[
                        "carbonyl_oxygen_source_atom_index"
                    ],
                    "li_to_carbonyl_o_distance_angstrom": fragment[
                        "li_to_carbonyl_o_distance_angstrom"
                    ],
                    "coordination_rank": fragment["coordination_rank"],
                }
            )
        metadata = {
            "schema_version": "liec-multiconformer-seed-v1",
            "tag": tag,
            "xyz_path": f"./{xyz_path.name}",
            "reference_charge": reference_charge,
            "reference_spin": reference_spin,
            "reduction": reduction,
            "oxidation": oxidation,
            "fragments": output_fragments,
            "structure_provenance": {
                "source_kind": "nested_seed_from_stage1_input_geometry",
                "coordinate_unit": "angstrom",
                "coordinates_modified": False,
                "conformer_index": conformer_index,
                "source_tag": source_tag,
                "source_stage1_json_path": str(source_json),
                "source_stage1_json_sha256": source_json_sha,
                "source_input_xyz_path": str(source_xyz),
                "source_input_xyz_sha256": source_xyz_sha,
                "source_fragment_index_base": index_base,
                "selection_policy": "keep_n_shortest_Li_to_topology_identified_EC_carbonyl_O",
                "retained_source_fragment_ids": sorted(retained_ids),
                "removed_source_fragment_ids": sorted(
                    fragment["source_fragment_id"]
                    for fragment in ec_fragments
                    if fragment["source_fragment_id"] not in retained_ids
                ),
            },
        }
        _atomic_json(metadata_path, metadata)
        jobs.append(
            {
                "n": n_ec,
                "conformer_index": conformer_index,
                "source_tag": source_tag,
                "tag": tag,
                "metadata_json": str(metadata_path.resolve()),
                "metadata_sha256": _sha256(metadata_path),
                "xyz_path": str(xyz_path.resolve()),
                "xyz_sha256": _sha256(xyz_path),
            }
        )
    return jobs


def _manifest_is_valid(manifest_path: Path, source_paths: Sequence[Path], expected_source_count: int) -> bool:
    if not manifest_path.is_file(): return False
    try: manifest = _strict_json(manifest_path)
    except Exception: return False
    if manifest.get("source_stage1_jsons") != [str(path) for path in source_paths]: return False
    if manifest.get("source_stage1_json_sha256") != [_sha256(path) for path in source_paths]: return False
    jobs = manifest.get("jobs")
    if not isinstance(jobs, list) or len(jobs) != 4 * expected_source_count: return False
    return all(Path(str(job.get(path_field, ""))).is_file() and _sha256(Path(job[path_field])) == job.get(hash_field) for job in jobs for path_field, hash_field in (("metadata_json", "metadata_sha256"), ("xyz_path", "xyz_sha256")))


def prepare_liec_conformers(source_stage1_jsons: Sequence[str | Path], output_root: str | Path, *, expected_source_count: int = 3, force: bool = False, reuse_valid: bool = True) -> Path:
    source_paths = [Path(value).expanduser().resolve() for value in source_stage1_jsons]
    if len(source_paths) != expected_source_count:
        raise ValueError(
            f"Expected {expected_source_count} source stage-1 JSONs, got {len(source_paths)}"
        )
    if len(source_paths) != len(set(source_paths)):
        raise ValueError("Duplicate source stage-1 JSON paths are not allowed")
    missing = [str(path) for path in source_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Source stage-1 JSONs do not exist: {missing}")

    resolved_output_root = Path(output_root).expanduser().resolve()
    manifest_path = resolved_output_root / "manifest.json"
    if not force and reuse_valid and _manifest_is_valid(manifest_path, source_paths, expected_source_count): return manifest_path
    if manifest_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite {manifest_path}; pass --force")

    jobs: List[Dict[str, Any]] = []
    for conformer_index, source_json in enumerate(source_paths, start=1):
        jobs.extend(_prepare_source(source_json, resolved_output_root, conformer_index))
    if len(jobs) != 4 * expected_source_count:
        raise AssertionError(f"Expected {4 * expected_source_count} jobs, generated {len(jobs)}")
    tags = [job["tag"] for job in jobs]
    if len(tags) != len(set(tags)):
        raise ValueError("Generated job tags are not unique")

    manifest = {
        "schema_version": "liec-multiconformer-manifest-v1",
        "source_count": len(source_paths),
        "job_count": len(jobs),
        "n_values": [1, 2, 3, 4],
        "source_stage1_jsons": [str(path) for path in source_paths],
        "source_stage1_json_sha256": [_sha256(path) for path in source_paths],
        "jobs": jobs,
    }
    _atomic_json(manifest_path, manifest)
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-stage1-json", action="append", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--expected-source-count", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reuse-valid", action="store_true")
    args = parser.parse_args()
    manifest_path = prepare_liec_conformers(args.source_stage1_json, args.output_root, expected_source_count=args.expected_source_count, force=args.force, reuse_valid=args.reuse_valid)
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

