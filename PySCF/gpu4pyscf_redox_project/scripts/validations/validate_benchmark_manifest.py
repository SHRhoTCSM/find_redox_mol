#!/usr/bin/env python3
"""Validate the literature benchmark manifest without importing PySCF."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MANIFEST = PROJECT_ROOT / "validation_data" / "benchmark_manifest.json"


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _effective_minimum(payload: Mapping[str, Any], requested: int) -> int:
    scope = payload.get("scope")
    if not isinstance(scope, Mapping):
        return int(requested)
    try:
        declared = int(scope.get("minimum_primary_cases", requested))
    except (TypeError, ValueError):
        return int(requested)
    return max(int(requested), declared)


def validate_manifest(
    payload: Mapping[str, Any], *, minimum_cases: int = 10
) -> Tuple[List[str], Dict[str, int]]:
    errors: List[str] = []
    sets = payload.get("sets")
    if not isinstance(sets, list):
        return ["'sets' must be a list."], {
            "sets": 0,
            "cases": 0,
            "pair_or_cluster": 0,
            "primary_cases": 0,
            "monomers": 0,
        }

    scope = payload.get("scope")
    if not isinstance(scope, Mapping):
        errors.append("'scope' must be an object.")
        scope = {}
    allowed_xc = {str(value).lower() for value in scope.get("allowed_xc", [])}
    allowed_basis = {str(value).lower() for value in scope.get("allowed_basis", [])}
    allowed_kinds = set(scope.get("allowed_system_kind", []))
    try:
        declared_minimum = int(scope.get("minimum_primary_cases", minimum_cases))
        if declared_minimum < 1:
            raise ValueError
    except (TypeError, ValueError):
        errors.append("scope.minimum_primary_cases must be a positive integer.")
        declared_minimum = int(minimum_cases)
    effective_minimum = max(int(minimum_cases), declared_minimum)

    method_profiles = payload.get("method_profiles")
    if not isinstance(method_profiles, Mapping):
        errors.append("'method_profiles' must be an object.")
        method_profiles = {}
    for profile_id, profile in method_profiles.items():
        if not isinstance(profile, Mapping):
            errors.append(f"method profile {profile_id} must be an object.")
            continue
        if str(profile.get("xc", "")).lower() not in allowed_xc:
            errors.append(f"{profile_id}: xc is outside the allowed scope.")
        for key in ("geometry_basis", "energy_basis"):
            if str(profile.get(key, "")).lower() not in allowed_basis:
                errors.append(f"{profile_id}: {key} is outside the allowed scope.")

    solvent_profiles = payload.get("solvent_profiles")
    if not isinstance(solvent_profiles, Mapping):
        errors.append("'solvent_profiles' must be an object.")
        solvent_profiles = {}
    solvent_profile_models: Dict[str, str] = {}
    for profile_id, profile in solvent_profiles.items():
        if not isinstance(profile, Mapping):
            errors.append(f"solvent profile {profile_id} must be an object.")
            continue
        model = str(profile.get("model", "")).lower()
        if model not in {"smd", "pcm"}:
            errors.append(f"{profile_id}: solvent model must be smd or pcm.")
            continue
        solvent_profile_models[str(profile_id)] = model
        eps = profile.get("eps")
        if not _is_finite_number(eps) or float(eps) <= 0.0:
            errors.append(f"{profile_id}: eps must be a positive finite number.")
        if model == "smd":
            descriptors = profile.get("descriptors")
            if (
                not isinstance(descriptors, list)
                or len(descriptors) != 8
                or not all(_is_finite_number(value) for value in descriptors)
            ):
                errors.append(f"{profile_id}: SMD descriptors must contain 8 finite numbers.")
            elif _is_finite_number(eps) and not math.isclose(
                float(descriptors[5]), float(eps), rel_tol=0.0, abs_tol=1e-12
            ):
                errors.append(f"{profile_id}: SMD descriptor epsilon does not match eps.")
        elif "pcm_method" not in profile:
            errors.append(
                f"{profile_id}: pcm_method must be explicit (null is allowed when the paper omits it)."
            )

    seen_sets: set[str] = set()
    seen_cases: set[str] = set()
    case_count = 0
    pair_or_cluster_count = 0
    primary_case_count = 0
    monomer_count = 0
    set_profile_refs: Dict[str, List[str]] = {}
    set_method_profiles: Dict[str, str] = {}
    for set_index, benchmark_set in enumerate(sets):
        if not isinstance(benchmark_set, Mapping):
            errors.append(f"sets[{set_index}] must be an object.")
            continue
        set_id = str(benchmark_set.get("set_id", ""))
        if not set_id:
            errors.append(f"sets[{set_index}] has no set_id.")
        elif set_id in seen_sets:
            errors.append(f"Duplicate set_id: {set_id}")
        seen_sets.add(set_id)
        if not benchmark_set.get("observable"):
            errors.append(f"{set_id or set_index}: observable is required.")
        if not benchmark_set.get("structure_source"):
            errors.append(f"{set_id or set_index}: structure_source is required.")
        profile_id = benchmark_set.get("method_profile")
        if profile_id not in method_profiles:
            errors.append(f"{set_id or set_index}: unknown method_profile {profile_id!r}.")
        elif set_id:
            set_method_profiles[set_id] = str(profile_id)

        single_solvent = benchmark_set.get("solvent_profile")
        multiple_solvents = benchmark_set.get("solvent_profiles")
        if single_solvent is not None and multiple_solvents is not None:
            errors.append(
                f"{set_id or set_index}: use solvent_profile or solvent_profiles, not both."
            )
            profile_refs: List[str] = []
        elif single_solvent is not None:
            profile_refs = [str(single_solvent)]
        elif isinstance(multiple_solvents, list) and multiple_solvents:
            profile_refs = [str(value) for value in multiple_solvents]
        else:
            errors.append(f"{set_id or set_index}: a solvent profile reference is required.")
            profile_refs = []
        for solvent_profile_id in profile_refs:
            if solvent_profile_id not in solvent_profiles:
                errors.append(
                    f"{set_id or set_index}: unknown solvent_profile {solvent_profile_id!r}."
                )
        if set_id:
            set_profile_refs[set_id] = profile_refs

        observable_text = str(benchmark_set.get("observable", "")).lower()
        redox_observable = any(
            token in observable_text for token in ("reduction", "oxidation", "redox")
        )

        cases = benchmark_set.get("cases")
        if not isinstance(cases, list) or not cases:
            errors.append(f"{set_id or set_index}: cases must be a non-empty list.")
            continue
        for case_index, case in enumerate(cases):
            case_count += 1
            if not isinstance(case, Mapping):
                errors.append(f"{set_id}[{case_index}] must be an object.")
                continue
            case_id = str(case.get("case_id", ""))
            if not case_id:
                errors.append(f"{set_id}[{case_index}] has no case_id.")
            elif case_id in seen_cases:
                errors.append(f"Duplicate case_id: {case_id}")
            seen_cases.add(case_id)
            kind = case.get("system_kind")
            if kind not in {"molecule", "pair", "cluster"}:
                errors.append(f"{case_id}: invalid system_kind {kind!r}.")
            if kind in {"pair", "cluster"}:
                pair_or_cluster_count += 1
            if kind == "molecule":
                monomer_count += 1
            if allowed_kinds and kind not in allowed_kinds:
                errors.append(f"{case_id}: system_kind {kind!r} is outside the scoped set.")
            if bool(benchmark_set.get("primary")):
                primary_case_count += 1

            paper_fields = [key for key in case if str(key).startswith("paper_")]
            if not paper_fields:
                errors.append(f"{case_id}: at least one paper reference value is required.")
            for key in paper_fields:
                if not _is_finite_number(case[key]):
                    errors.append(f"{case_id}: {key} must be a finite numeric value.")
            experiment = case.get("experiment_V")
            if isinstance(experiment, Mapping):
                try:
                    low = float(experiment["min"])
                    high = float(experiment["max"])
                    central = float(experiment["central"])
                    if not low <= central <= high:
                        errors.append(
                            f"{case_id}: experiment central must lie inside min/max."
                        )
                except (KeyError, TypeError, ValueError):
                    errors.append(f"{case_id}: malformed experiment_V range.")

            direction = case.get("direction")
            if redox_observable and direction not in {"reduction", "oxidation"}:
                errors.append(f"{case_id}: redox observable requires a valid direction.")
            elif direction is not None and direction not in {"reduction", "oxidation"}:
                errors.append(f"{case_id}: invalid direction {direction!r}.")
            if direction in {"reduction", "oxidation"}:
                try:
                    reference_charge = int(case["reference_charge"])
                    target_charge = int(case["target_charge"])
                    expected_delta = -1 if direction == "reduction" else 1
                    if target_charge != reference_charge + expected_delta:
                        errors.append(f"{case_id}: target charge is not Q±1.")
                    if int(case["reference_spin_2S"]) < 0 or int(case["target_spin_2S"]) < 0:
                        errors.append(f"{case_id}: spin_2S must be non-negative.")
                except (KeyError, TypeError, ValueError):
                    errors.append(f"{case_id}: charge/spin state metadata is incomplete.")

    if case_count < effective_minimum:
        errors.append(f"Only {case_count} cases; at least {effective_minimum} are required.")
    if pair_or_cluster_count < effective_minimum:
        errors.append(
            f"Only {pair_or_cluster_count} pair/cluster cases; at least {effective_minimum} are required."
        )
    if primary_case_count < effective_minimum:
        errors.append(
            f"Only {primary_case_count} primary cases; at least {effective_minimum} are required."
        )
    if monomer_count:
        errors.append(f"Scoped manifest contains {monomer_count} monomer cases.")

    matrix = payload.get("compatibility_matrix")
    if not isinstance(matrix, list):
        errors.append("'compatibility_matrix' must be a list.")
    else:
        set_sizes = {
            str(item.get("set_id")): len(item.get("cases", []))
            for item in sets
            if isinstance(item, Mapping)
        }
        seen_lanes: set[Tuple[str, str]] = set()
        for index, entry in enumerate(matrix):
            if not isinstance(entry, Mapping):
                errors.append(f"compatibility_matrix[{index}] must be an object.")
                continue
            matrix_profile = str(entry.get("method_profile", ""))
            if matrix_profile not in method_profiles:
                errors.append(
                    f"compatibility_matrix[{index}]: unknown method_profile {matrix_profile!r}."
                )
            solvent_model = str(entry.get("solvent_model", "")).lower()
            if solvent_model not in {"smd", "pcm"}:
                errors.append(
                    f"compatibility_matrix[{index}]: solvent_model must be smd or pcm."
                )
            lane = (matrix_profile, solvent_model)
            if lane in seen_lanes:
                errors.append(f"compatibility_matrix[{index}]: duplicate lane {lane!r}.")
            seen_lanes.add(lane)
            validation_level = str(entry.get("validation_level", ""))
            if not validation_level:
                errors.append(f"compatibility_matrix[{index}]: validation_level is required.")
            set_id = entry.get("set_id")
            try:
                count = int(entry.get("case_count", 0))
            except (TypeError, ValueError):
                errors.append(f"compatibility_matrix[{index}]: case_count must be an integer.")
                count = -1
            if set_id is None:
                if count != 0:
                    errors.append(f"compatibility_matrix[{index}]: null set must have zero cases.")
                if validation_level and validation_level != "no_match":
                    errors.append(
                        f"compatibility_matrix[{index}]: null set must use validation_level=no_match."
                    )
            elif set_id not in set_sizes:
                errors.append(f"compatibility_matrix[{index}]: unknown set_id {set_id!r}.")
            else:
                if count != set_sizes[set_id]:
                    errors.append(
                        f"compatibility_matrix[{index}]: case_count {count} does not match "
                        f"{set_id} size {set_sizes[set_id]}."
                    )
                referenced_models = {
                    solvent_profile_models.get(profile_ref)
                    for profile_ref in set_profile_refs.get(str(set_id), [])
                }
                if solvent_model not in referenced_models:
                    errors.append(
                        f"compatibility_matrix[{index}]: {set_id} does not reference a "
                        f"{solvent_model} solvent profile."
                    )
                set_method = set_method_profiles.get(str(set_id))
                if matrix_profile != set_method and validation_level != "transfer":
                    errors.append(
                        f"compatibility_matrix[{index}]: method differs from {set_id}; "
                        "validation_level must be transfer."
                    )
    return errors, {
        "sets": len(seen_sets),
        "cases": case_count,
        "pair_or_cluster": pair_or_cluster_count,
        "primary_cases": primary_case_count,
        "monomers": monomer_count,
    }


def select_compatibility(
    payload: Mapping[str, Any], method_profile: str, solvent_model: str
) -> Optional[Mapping[str, Any]]:
    """Return the declared literature match for one method/solvent lane."""
    for entry in payload.get("compatibility_matrix", []):
        if not isinstance(entry, Mapping):
            continue
        if (
            entry.get("method_profile") == method_profile
            and str(entry.get("solvent_model", "")).lower() == solvent_model.lower()
        ):
            return entry
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--minimum-cases", type=int, default=10)
    parser.add_argument("--method-profile", default=None)
    parser.add_argument("--solvent-model", choices=["smd", "pcm"], default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest_path = Path(args.manifest).expanduser().resolve()
    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    errors, counts = validate_manifest(payload, minimum_cases=args.minimum_cases)
    required_cases = _effective_minimum(payload, args.minimum_cases)
    selection = None
    if (args.method_profile is None) != (args.solvent_model is None):
        errors.append("--method-profile and --solvent-model must be supplied together.")
    elif args.method_profile is not None and args.solvent_model is not None:
        selection = select_compatibility(payload, args.method_profile, args.solvent_model)
        if selection is None:
            errors.append("No compatibility declaration for the selected method/solvent lane.")
        elif int(selection.get("case_count", 0)) < required_cases:
            errors.append(
                f"Selected lane has only {selection.get('case_count', 0)} cases; "
                f"at least {required_cases} are required."
            )
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "counts": counts,
                "selection": selection,
                "errors": errors,
            },
            indent=2,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
