#!/usr/bin/env python3
"""Composition-independent metadata contract for direct-solution workflows.

The quantum-chemistry stages intentionally consume one small JSON document per
conformer.  This module adds a workflow manifest above those documents without
encoding molecule names (LiEC, VEC, DMC, salts, ...).  It is stdlib-only so a
manifest can be validated on a login node before importing PySCF.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


MANIFEST_SCHEMA = "direct-solution-manifest-v1"
METADATA_SCHEMA = "direct-solution-cluster-v1"
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
VALID_DIRECTIONS = {"reduction", "oxidation"}
VALID_ELECTRONIC_GUESSES = {
    "minao",
    "atom",
    "huckel",
    "hcore",
    "1e",
    "sap",
    "vsap",
}
VALID_ELECTRONIC_STATE_POLICY_KEYS = {
    "allowed_classifications",
    "allowed_dominant_fragment_ids",
    "forbidden_dominant_fragment_ids",
    "electronic_guesses",
}
ELEMENT_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe "
    "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg "
    "Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg "
    "Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
ATOMIC_NUMBER = {symbol: index for index, symbol in enumerate(ELEMENT_SYMBOLS, start=1)}


class MetadataContractError(ValueError):
    """Raised before any expensive calculation when metadata is ambiguous."""


@dataclass(frozen=True)
class WorkflowJob:
    case_id: str
    conformer_id: str
    tag: str
    metadata_json: Path
    xyz_path: Path
    directions: Tuple[str, ...]
    composition: Mapping[str, Any]
    electronic_state_policy: Mapping[str, Any]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "conformer_id": self.conformer_id,
            "tag": self.tag,
            "metadata_json": str(self.metadata_json),
            "xyz_path": str(self.xyz_path),
            "directions": list(self.directions),
            "composition": dict(self.composition),
            "electronic_state_policy": dict(self.electronic_state_policy),
        }


@dataclass(frozen=True)
class WorkflowManifest:
    path: Path
    workflow_id: str
    jobs: Tuple[WorkflowJob, ...]
    protocol: Mapping[str, Any]
    retry_policy: Mapping[str, Any]
    execution: Mapping[str, Any]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": MANIFEST_SCHEMA,
            "workflow_id": self.workflow_id,
            "manifest_path": str(self.path),
            "protocol": dict(self.protocol),
            "retry_policy": dict(self.retry_policy),
            "execution": dict(self.execution),
            "jobs": [job.as_dict() for job in self.jobs],
        }


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise MetadataContractError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise MetadataContractError(f"JSON root must be an object: {path}")
    return value


def _safe_identifier(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise MetadataContractError(
            f"{field} must be a string matching {SAFE_ID.pattern}; got {value!r}"
        )
    text = value
    if not SAFE_ID.fullmatch(text):
        raise MetadataContractError(
            f"{field} must match {SAFE_ID.pattern}; got {text!r}"
        )
    return text


def _resolve_path(value: Any, owner: Path, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise MetadataContractError(f"{field} must be a non-empty path string")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = owner.parent / path
    return path.resolve()


def _read_xyz_elements(path: Path) -> List[str]:
    if not path.is_file():
        raise MetadataContractError(f"XYZ file does not exist: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        natm = int(lines[0].strip())
    except (OSError, ValueError, IndexError) as exc:
        raise MetadataContractError(f"Malformed XYZ header in {path}: {exc}") from exc
    if natm <= 0 or len(lines) < natm + 2:
        raise MetadataContractError(
            f"XYZ atom count/content mismatch in {path}: natm={natm}"
        )
    elements: List[str] = []
    for index, line in enumerate(lines[2 : 2 + natm]):
        fields = line.split()
        if len(fields) < 4:
            raise MetadataContractError(f"Malformed XYZ atom row {index} in {path}")
        try:
            tuple(float(value) for value in fields[1:4])
        except ValueError as exc:
            raise MetadataContractError(
                f"Non-numeric XYZ coordinate at atom {index} in {path}"
            ) from exc
        elements.append(fields[0])
        if fields[0] not in ATOMIC_NUMBER:
            raise MetadataContractError(
                f"Unsupported element symbol {fields[0]!r} at atom {index} in {path}"
            )
    return elements


def _state_mapping(metadata: Mapping[str, Any], direction: str) -> Mapping[str, Any]:
    states = metadata.get("states")
    if isinstance(states, Mapping):
        aliases = {
            "reference": ("reference", "reference_q"),
            "reduction": ("reduction", "reduction_q_minus_1"),
            "oxidation": ("oxidation", "oxidation_q_plus_1"),
        }
        for key in aliases[direction]:
            value = states.get(key)
            if isinstance(value, Mapping):
                return value
    if direction == "reference":
        if "reference_charge" in metadata or "reference_spin" in metadata:
            return {
                "charge": metadata.get("reference_charge"),
                "spin": metadata.get("reference_spin"),
            }
        if "cluster_charge" in metadata or "spin" in metadata:
            return {
                "charge": metadata.get("cluster_charge"),
                "spin": metadata.get("spin"),
            }
    value = metadata.get(direction)
    return value if isinstance(value, Mapping) else {}


def _validate_state(
    metadata: Mapping[str, Any], label: str, *, expected_charge_delta: int
) -> Tuple[int, int]:
    state = _state_mapping(metadata, label)
    if state.get("charge") is None or state.get("spin") is None:
        raise MetadataContractError(
            f"Explicit integer charge and spin are required for state {label!r}; "
            "automatic multiplicity inference is not allowed by the generic runner"
        )
    charge = state.get("charge")
    spin = state.get("spin")
    if isinstance(charge, bool) or not isinstance(charge, int):
        raise MetadataContractError(f"{label}.charge must be an integer")
    if isinstance(spin, bool) or not isinstance(spin, int) or spin < 0:
        raise MetadataContractError(f"{label}.spin=2S must be a non-negative integer")
    if label != "reference":
        reference_charge = int(_state_mapping(metadata, "reference")["charge"])
        if int(charge) - reference_charge != expected_charge_delta:
            raise MetadataContractError(
                f"{label} must be a one-electron state: expected charge "
                f"{reference_charge + expected_charge_delta}, got {charge}"
            )
    return int(charge), int(spin)


def _validate_electron_parity(
    elements: Sequence[str], charge: int, spin: int, label: str
) -> None:
    electron_count = sum(ATOMIC_NUMBER[symbol] for symbol in elements) - int(charge)
    if electron_count < 0:
        raise MetadataContractError(
            f"{label} has a negative electron count for charge={charge}"
        )
    if spin > electron_count or (electron_count - spin) % 2:
        raise MetadataContractError(
            f"{label} charge/spin parity is impossible: electrons={electron_count}, "
            f"spin=2S={spin}"
        )


def _fragment_records(metadata: Mapping[str, Any]) -> Sequence[Any]:
    geometry = metadata.get("geometry")
    if isinstance(geometry, Mapping) and isinstance(geometry.get("fragments"), list):
        return geometry["fragments"]
    fragments = metadata.get("fragments")
    return fragments if isinstance(fragments, list) else []


def _xyz_value(metadata: Mapping[str, Any]) -> Any:
    geometry = metadata.get("geometry")
    if isinstance(geometry, Mapping):
        for key in ("xyz_path", "file", "xyz"):
            if geometry.get(key) is not None:
                return geometry[key]
    for key in ("xyz_path", "file", "xyz"):
        if metadata.get(key) is not None:
            return metadata[key]
    return None


def _normalize_electronic_state_policy(
    value: Any,
    *,
    fragment_ids: Iterable[str],
    field: str = "electronic_state_policy",
) -> Dict[str, Any]:
    """Validate bounded, composition-independent Stage-4 state criteria."""

    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise MetadataContractError(f"{field} must be an object")
    known_fragments = set(fragment_ids)
    normalized: Dict[str, Any] = {}
    for raw_direction, raw_policy in value.items():
        direction = str(raw_direction)
        if direction not in VALID_DIRECTIONS:
            raise MetadataContractError(
                f"{field} has unsupported direction {direction!r}"
            )
        if not isinstance(raw_policy, Mapping):
            raise MetadataContractError(f"{field}.{direction} must be an object")
        policy = dict(raw_policy)
        unknown_keys = sorted(set(policy) - VALID_ELECTRONIC_STATE_POLICY_KEYS)
        if unknown_keys:
            raise MetadataContractError(
                f"{field}.{direction} contains unsupported keys {unknown_keys}; "
                f"supported={sorted(VALID_ELECTRONIC_STATE_POLICY_KEYS)}"
            )
        for key in VALID_ELECTRONIC_STATE_POLICY_KEYS:
            raw_items = policy.get(key)
            if raw_items is None:
                continue
            if not isinstance(raw_items, list) or any(
                not isinstance(item, str) or not item.strip() for item in raw_items
            ):
                raise MetadataContractError(
                    f"{field}.{direction}.{key} must be a list of non-empty strings"
                )
            if len(set(raw_items)) != len(raw_items):
                raise MetadataContractError(
                    f"{field}.{direction}.{key} contains duplicate values"
                )
        allowed_fragments = set(policy.get("allowed_dominant_fragment_ids", []))
        forbidden_fragments = set(policy.get("forbidden_dominant_fragment_ids", []))
        unknown_fragments = sorted(
            (allowed_fragments | forbidden_fragments) - known_fragments
        )
        if unknown_fragments:
            raise MetadataContractError(
                f"{field}.{direction} references unknown fragment IDs "
                f"{unknown_fragments}"
            )
        overlap = sorted(allowed_fragments & forbidden_fragments)
        if overlap:
            raise MetadataContractError(
                f"{field}.{direction} both allows and forbids fragments {overlap}"
            )
        guesses = policy.get("electronic_guesses", [])
        unsupported_guesses = sorted(set(guesses) - VALID_ELECTRONIC_GUESSES)
        if unsupported_guesses:
            raise MetadataContractError(
                f"{field}.{direction}.electronic_guesses contains unsupported "
                f"values {unsupported_guesses}; supported={sorted(VALID_ELECTRONIC_GUESSES)}"
            )
        normalized[direction] = policy
    return normalized


def validate_cluster_metadata(
    metadata_path: Path,
    *,
    expected_tag: Optional[str] = None,
    directions: Iterable[str] = ("reduction",),
) -> Dict[str, Any]:
    """Validate a composition-independent per-conformer metadata document.

    Fragment ownership must be complete and non-overlapping because electronic
    state handlers and Loewdin/SOMO aggregation cannot safely guess ownership.
    """

    metadata_path = Path(metadata_path).resolve()
    metadata = _load_json(metadata_path)
    schema_version = metadata.get("schema_version")
    supported_schemas = {METADATA_SCHEMA, "liec-multiconformer-seed-v1"}
    if schema_version not in supported_schemas:
        raise MetadataContractError(
            f"Unsupported cluster metadata schema_version {schema_version!r}; "
            f"supported={sorted(supported_schemas)}"
        )
    raw_tag = metadata.get("tag")
    tag = _safe_identifier(
        metadata_path.stem if raw_tag is None else raw_tag,
        "metadata.tag",
    )
    if expected_tag is not None and tag != expected_tag:
        raise MetadataContractError(
            f"Manifest tag {expected_tag!r} != metadata tag {tag!r}: {metadata_path}"
        )
    xyz_path = _resolve_path(_xyz_value(metadata), metadata_path, "geometry.xyz_path")
    elements = _read_xyz_elements(xyz_path)
    reference_charge, reference_spin = _validate_state(
        metadata, "reference", expected_charge_delta=0
    )
    _validate_electron_parity(elements, reference_charge, reference_spin, "reference")
    normalized_directions = tuple(dict.fromkeys(str(value) for value in directions))
    if not normalized_directions or any(value not in VALID_DIRECTIONS for value in normalized_directions):
        raise MetadataContractError(
            f"directions must contain reduction and/or oxidation; got {normalized_directions}"
        )
    for direction in normalized_directions:
        charge, spin = _validate_state(
            metadata,
            direction,
            expected_charge_delta=-1 if direction == "reduction" else 1,
        )
        _validate_electron_parity(elements, charge, spin, direction)

    fragments = _fragment_records(metadata)
    if not fragments:
        raise MetadataContractError(
            "A complete fragments list is required for generic radical/state analysis"
        )
    owners: Dict[int, str] = {}
    fragment_ids: set[str] = set()
    normalized_fragments: List[Dict[str, Any]] = []
    for position, fragment in enumerate(fragments):
        if not isinstance(fragment, Mapping):
            raise MetadataContractError(f"fragments[{position}] must be an object")
        raw_fragment_id = fragment.get("fragment_id")
        if raw_fragment_id is None:
            raise MetadataContractError(
                f"fragments[{position}].fragment_id is required"
            )
        fragment_id = _safe_identifier(
            raw_fragment_id,
            f"fragments[{position}].fragment_id",
        )
        if fragment_id in fragment_ids:
            raise MetadataContractError(f"Duplicate fragment_id {fragment_id!r}")
        fragment_ids.add(fragment_id)
        indices = fragment.get("atom_indices")
        if not isinstance(indices, list) or not indices:
            raise MetadataContractError(
                f"fragments[{position}].atom_indices must be a non-empty zero-based list"
            )
        clean: List[int] = []
        for raw_index in indices:
            if isinstance(raw_index, bool) or not isinstance(raw_index, int):
                raise MetadataContractError(
                    f"Fragment {fragment_id!r} contains a non-integer atom index"
                )
            if not 0 <= raw_index < len(elements):
                raise MetadataContractError(
                    f"Fragment {fragment_id!r} atom index {raw_index} is outside 0..{len(elements)-1}"
                )
            if raw_index in owners:
                raise MetadataContractError(
                    f"Atom {raw_index} belongs to both {owners[raw_index]!r} and {fragment_id!r}"
                )
            owners[raw_index] = fragment_id
            clean.append(raw_index)
        normalized_fragments.append(
            {
                "fragment_id": fragment_id,
                "name": str(fragment.get("name") or fragment_id),
                "atom_indices": sorted(clean),
            }
        )
    missing = sorted(set(range(len(elements))) - set(owners))
    if missing:
        raise MetadataContractError(
            f"Fragment ownership is incomplete; unassigned atom indices={missing}"
        )

    normalized_state_policy = _normalize_electronic_state_policy(
        metadata.get("electronic_state_policy", {}),
        fragment_ids=fragment_ids,
    )
    for direction in normalized_directions:
        if direction not in normalized_state_policy:
            continue
        state = _state_mapping(metadata, direction)
        if int(state["spin"]) == 0:
            raise MetadataContractError(
                f"electronic_state_policy.{direction} requires an open-shell target "
                "because Stage 4 spin/SOMO radical analysis is not applicable to spin=0"
            )

    return {
        "schema_version": METADATA_SCHEMA,
        "tag": tag,
        "metadata_json": str(metadata_path),
        "xyz_path": str(xyz_path),
        "elements": elements,
        "states": {
            "reference": dict(_state_mapping(metadata, "reference")),
            "reduction": dict(_state_mapping(metadata, "reduction")),
            "oxidation": dict(_state_mapping(metadata, "oxidation")),
        },
        "fragments": normalized_fragments,
        "composition": dict(metadata.get("composition", {}))
        if isinstance(metadata.get("composition"), Mapping)
        else {},
        "electronic_state_policy": normalized_state_policy,
    }


def _legacy_job_fields(raw: Mapping[str, Any]) -> Tuple[str, str]:
    if raw.get("case_id") is not None and raw.get("conformer_id") is not None:
        case_id = raw["case_id"]
        conformer_id = raw["conformer_id"]
        if not isinstance(case_id, str) or not isinstance(conformer_id, str):
            raise MetadataContractError(
                "case_id and conformer_id must be strings"
            )
        return case_id, conformer_id
    if raw.get("n") is not None and raw.get("conformer_index") is not None:
        n_value = raw["n"]
        conformer_index = raw["conformer_index"]
        if (
            isinstance(n_value, bool)
            or not isinstance(n_value, int)
            or n_value < 1
            or isinstance(conformer_index, bool)
            or not isinstance(conformer_index, int)
            or conformer_index < 1
        ):
            raise MetadataContractError(
                "legacy n and conformer_index must be positive integers"
            )
        return f"LiEC{n_value}", f"conf{conformer_index:02d}"
    raise MetadataContractError(
        "Every job requires case_id and conformer_id (legacy LiEC n/conformer_index is accepted)"
    )


def load_workflow_manifest(path: Path) -> WorkflowManifest:
    path = Path(path).resolve()
    payload = _load_json(path)
    schema = payload.get("schema_version")
    if schema not in {MANIFEST_SCHEMA, "liec-multiconformer-manifest-v1"}:
        raise MetadataContractError(
            f"Unsupported manifest schema {schema!r}; expected {MANIFEST_SCHEMA!r}"
        )
    raw_jobs = payload.get("jobs")
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise MetadataContractError("Manifest jobs must be a non-empty list")
    default_directions = payload.get("directions", ["reduction"])
    if not isinstance(default_directions, list):
        raise MetadataContractError("Manifest directions must be a list")
    jobs: List[WorkflowJob] = []
    seen_tags: set[str] = set()
    seen_conformers: set[Tuple[str, str]] = set()
    for index, raw in enumerate(raw_jobs):
        if not isinstance(raw, Mapping):
            raise MetadataContractError(f"jobs[{index}] must be an object")
        case_value, conformer_value = _legacy_job_fields(raw)
        case_id = _safe_identifier(case_value, f"jobs[{index}].case_id")
        conformer_id = _safe_identifier(conformer_value, f"jobs[{index}].conformer_id")
        tag = _safe_identifier(raw.get("tag"), f"jobs[{index}].tag")
        if tag in seen_tags:
            raise MetadataContractError(f"Duplicate job tag {tag!r}")
        seen_tags.add(tag)
        pair = (case_id, conformer_id)
        if pair in seen_conformers:
            raise MetadataContractError(f"Duplicate case/conformer pair {pair!r}")
        seen_conformers.add(pair)
        metadata_path = _resolve_path(
            raw.get("metadata_json"), path, f"jobs[{index}].metadata_json"
        )
        raw_directions = raw.get("directions", default_directions)
        if not isinstance(raw_directions, list):
            raise MetadataContractError(f"jobs[{index}].directions must be a list")
        directions = tuple(dict.fromkeys(str(value) for value in raw_directions))
        validated = validate_cluster_metadata(
            metadata_path, expected_tag=tag, directions=directions
        )
        composition = raw.get("composition", validated["composition"])
        if not isinstance(composition, Mapping):
            raise MetadataContractError(f"jobs[{index}].composition must be an object")
        state_policy = raw.get(
            "electronic_state_policy", validated["electronic_state_policy"]
        )
        normalized_state_policy = _normalize_electronic_state_policy(
            state_policy,
            fragment_ids=(
                fragment["fragment_id"] for fragment in validated["fragments"]
            ),
            field=f"jobs[{index}].electronic_state_policy",
        )
        for policy_direction in normalized_state_policy:
            state = validated["states"].get(policy_direction)
            if not isinstance(state, Mapping) or state.get("spin") is None:
                raise MetadataContractError(
                    f"jobs[{index}].electronic_state_policy.{policy_direction} "
                    "has no explicit target state"
                )
            if int(state["spin"]) == 0:
                raise MetadataContractError(
                    f"jobs[{index}].electronic_state_policy.{policy_direction} "
                    "requires an open-shell target because Stage 4 spin/SOMO "
                    "radical analysis is not applicable to spin=0"
                )
        jobs.append(
            WorkflowJob(
                case_id=case_id,
                conformer_id=conformer_id,
                tag=tag,
                metadata_json=metadata_path,
                xyz_path=Path(str(validated["xyz_path"])).resolve(),
                directions=directions,
                composition=dict(composition),
                electronic_state_policy=normalized_state_policy,
            )
        )
    workflow_id = _safe_identifier(
        payload.get("workflow_id") or path.parent.name or "direct_solution",
        "workflow_id",
    )
    settings: Dict[str, Dict[str, Any]] = {}
    for field in ("protocol", "retry_policy", "execution"):
        value = payload.get(field, {})
        if not isinstance(value, Mapping):
            raise MetadataContractError(f"Manifest {field} must be an object")
        settings[field] = dict(value)
    return WorkflowManifest(
        path=path,
        workflow_id=workflow_id,
        jobs=tuple(jobs),
        protocol=settings["protocol"],
        retry_policy=settings["retry_policy"],
        execution=settings["execution"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate and normalize a composition-independent direct-solution manifest."
    )
    parser.add_argument("manifest")
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path for the normalized absolute-path manifest.",
    )
    args = parser.parse_args()
    normalized = load_workflow_manifest(Path(args.manifest)).as_dict()
    text = json.dumps(normalized, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output_json:
        output = Path(args.output_json).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.name}.tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(output)
        print(output)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
