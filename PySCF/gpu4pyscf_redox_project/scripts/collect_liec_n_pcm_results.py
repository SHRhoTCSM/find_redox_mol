#!/usr/bin/env python3
"""Collect every run_liec_n_pcm.sh conformer result and compare with the benchmark.

See ../plan_Li_EC_n.md for the full background. Only the CPCM rows of the
MULTI_LI_EC_PCM_SMD_6 set (pcm_smd_liec1..4_cpcm) are single-Li Li+(EC)n cases
(n=1..4); Li2EC4/Li2EC5 are two-Li clusters and are out of scope here. n=5 is
out of scope for run_liec_n_pcm.sh (see plan_Li_EC_n.md section 11).

Both the legacy ``nN/results_stage5`` layout and the multiconformer
``nN/conformer_NN/results_stage5`` layout are supported.  No conformer is
silently discarded by selecting the first glob match.  The sampled-state
summary independently selects the lowest reference and target state across
the successful conformers; it does not assume that both minima came from the
same starting geometry.  Table-4 deltas use the electronic model only because
that benchmark omits ZPE and entropy.  Each conformer row also joins its
stage-4 radical-analysis artifact, including the fragment assignment,
standard-Loewdin/SOMO populations, the optional meta-Loewdin cross-check and
agreement diagnostic, ambiguity reason, and visualization/cube paths.  Missing,
skipped, and legacy-unavailable analyses remain explicit.

Usage:
    python collect_liec_n_pcm_results.py --project-root runs/liec_n_pcm \
        --benchmark-csv ../validation_data/benchmark_cases.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


BENCHMARK_CASE_ID_BY_N = {
    1: "pcm_smd_liec1_cpcm",
    2: "pcm_smd_liec2_cpcm",
    3: "pcm_smd_liec3_cpcm",
    4: "pcm_smd_liec4_cpcm",
}
HARTREE_TO_EV = 27.211386245988


def _load_benchmark_rows(benchmark_csv: Path) -> Dict[str, Dict[str, str]]:
    rows: Dict[str, Dict[str, str]] = {}
    # benchmark_cases.csv may be written by Excel/PowerShell with an UTF-8
    # byte-order mark.  ``utf-8`` exposes that mark as part of the first field
    # name (``\ufeffrow_id``), whereas ``utf-8-sig`` accepts both BOM and
    # BOM-less UTF-8 files and normalizes the header to ``row_id``.
    with benchmark_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if "row_id" not in fieldnames:
            raise ValueError(
                f"Benchmark CSV must contain a row_id column; found {fieldnames}: "
                f"{benchmark_csv}"
            )
        for line_number, row in enumerate(reader, start=2):
            # BENCHMARK_CASE_ID_BY_N names a concrete observable row (CPCM),
            # not the broader case_id shared by CPCM and SMD rows.
            row_id = str(row.get("row_id") or "").strip()
            if not row_id:
                raise ValueError(
                    f"Benchmark CSV has an empty row_id at line {line_number}: "
                    f"{benchmark_csv}"
                )
            if row_id in rows:
                raise ValueError(
                    f"Benchmark CSV has duplicate row_id {row_id!r} at line "
                    f"{line_number}: {benchmark_csv}"
                )
            rows[row_id] = row
    return rows


def _find_stage5_jsons(project_root: Path, n: int, direction: str) -> list[Path]:
    """Find both legacy nN/results_stage5 and new conformer_NN layouts."""
    root = project_root / f"n{n}"
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.glob(
            f"**/results_stage5/{direction}/json/*.direct_solution_*.json"
        )
        if path.is_file()
    )


def _conformer_label(path: Path) -> str:
    for parent in path.parents:
        match = re.fullmatch(r"conformer_(\d+)", parent.name)
        if match:
            return f"conf{int(match.group(1)):02d}"
    return "legacy"


def _conformer_label_from_tag(tag: str) -> str:
    match = re.search(r"_conf(\d+)(?:_|$)", tag)
    return f"conf{int(match.group(1)):02d}" if match else ""


def _tag_from_stage5_path(path: Path) -> str:
    return path.name.split(".direct_solution_", 1)[0]


def _join_expected_results(
    stage5_jsons: list[Path], expected_tags: set[str]
) -> list[tuple[str, Optional[Path]]]:
    """Left-join results onto the manifest so failed/missing jobs stay visible."""
    found_by_tag: Dict[str, Path] = {}
    for path in stage5_jsons:
        candidate_tag = _tag_from_stage5_path(path)
        if candidate_tag not in expected_tags:
            continue
        if candidate_tag in found_by_tag:
            raise RuntimeError(
                f"Duplicate stage-5 result for current tag {candidate_tag}: "
                f"{found_by_tag[candidate_tag]} and {path}"
            )
        found_by_tag[candidate_tag] = path
    return [(tag, found_by_tag.get(tag)) for tag in sorted(expected_tags)]


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_hashed_input(
    owner: Mapping[str, Any],
    owner_path: Path,
    *,
    label: str,
    path_key: str,
    sha_key: str,
) -> Tuple[Optional[Path], Optional[str]]:
    raw_path = owner.get(path_key)
    stored_sha = owner.get(sha_key)
    if not isinstance(raw_path, str) or not raw_path:
        return None, f"{label} owner lacks {path_key}"
    if not isinstance(stored_sha, str) or not stored_sha:
        return None, f"{label} owner lacks {sha_key}"
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = owner_path.parent / path
    path = path.resolve()
    if not path.is_file():
        return None, f"{label} does not exist: {path}"
    try:
        actual_sha = _file_sha256(path)
    except OSError as exc:
        return None, f"Cannot hash {label} {path}: {exc}"
    if actual_sha != stored_sha:
        return None, (
            f"{label} SHA256 mismatch: stored={stored_sha}, actual={actual_sha}"
        )
    return path, None


def _load_hashed_json_input(
    owner: Mapping[str, Any],
    owner_path: Path,
    *,
    label: str,
    path_key: str,
    sha_key: str,
) -> Tuple[Optional[Path], Optional[Dict[str, Any]], Optional[str]]:
    path, reason = _resolve_hashed_input(
        owner,
        owner_path,
        label=label,
        path_key=path_key,
        sha_key=sha_key,
    )
    if path is None:
        return None, None, reason
    try:
        data = _load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, None, f"Cannot load {label} JSON {path}: {exc}"
    if not isinstance(data, dict):
        return None, None, f"{label} JSON root is not an object: {path}"
    return path, data, None


def _artifact_contract_reason(
    data: Mapping[str, Any],
    *,
    label: str,
    expected_stage: str,
    tag: str,
    direction: Optional[str] = None,
) -> Optional[str]:
    if data.get("status") != "success":
        return f"{label} status={data.get('status')!r}, expected success"
    if data.get("stage") != expected_stage:
        return f"{label} stage={data.get('stage')!r}, expected {expected_stage!r}"
    if data.get("tag") != tag:
        return f"{label} tag={data.get('tag')!r}, expected {tag!r}"
    if direction is not None and data.get("direction") != direction:
        return f"{label} direction={data.get('direction')!r}, expected {direction!r}"
    return None


def _validate_stage5_upstreams(
    stage5_data: Mapping[str, Any],
    stage5_path: Path,
    *,
    tag: str,
    direction: str,
) -> Tuple[bool, Optional[str]]:
    if stage5_data.get("schema_version") != 2:
        return False, f"stage5 schema_version={stage5_data.get('schema_version')!r}, expected 2"
    if stage5_data.get("stage") != "stage5_direct_solution_thermochemistry":
        return False, f"unexpected stage5 stage={stage5_data.get('stage')!r}"
    if stage5_data.get("tag") != tag:
        return False, f"stage5 tag={stage5_data.get('tag')!r}, expected {tag!r}"
    if stage5_data.get("direction") != direction:
        return False, (
            f"stage5 direction={stage5_data.get('direction')!r}, expected {direction!r}"
        )

    frontier_path, frontier, reason = _load_hashed_json_input(
        stage5_data,
        stage5_path,
        label="frontier upstream",
        path_key="input_frontier_json",
        sha_key="input_frontier_json_sha256",
    )
    if reason:
        return False, reason
    assert frontier_path is not None and frontier is not None
    reason = _artifact_contract_reason(
        frontier,
        label="frontier upstream",
        expected_stage="stage2_frontier_screen_q",
        tag=tag,
    )
    if reason:
        return False, reason

    adiabatic_path, adiabatic, reason = _load_hashed_json_input(
        stage5_data,
        stage5_path,
        label="adiabatic upstream",
        path_key="input_adiabatic_json",
        sha_key="input_adiabatic_json_sha256",
    )
    if reason:
        return False, reason
    assert adiabatic_path is not None and adiabatic is not None
    reason = _artifact_contract_reason(
        adiabatic,
        label="adiabatic upstream",
        expected_stage="stage4_adiabatic_relaxation",
        tag=tag,
        direction=direction,
    )
    if reason:
        return False, reason

    stage4_frontier_path, stage4_frontier, reason = _load_hashed_json_input(
        adiabatic,
        adiabatic_path,
        label="stage4 frontier input",
        path_key="input_frontier_json",
        sha_key="input_frontier_json_sha256",
    )
    if reason:
        return False, reason
    assert stage4_frontier_path is not None and stage4_frontier is not None
    if stage4_frontier_path != frontier_path:
        return False, (
            f"Stage4 references a different frontier JSON: {stage4_frontier_path} "
            f"!= {frontier_path}"
        )
    reason = _artifact_contract_reason(
        stage4_frontier,
        label="stage4 frontier input",
        expected_stage="stage2_frontier_screen_q",
        tag=tag,
    )
    if reason:
        return False, reason

    opt_path, opt_result, reason = _load_hashed_json_input(
        frontier,
        frontier_path,
        label="stage2 stage1 input",
        path_key="input_opt_json",
        sha_key="input_opt_json_sha256",
    )
    if reason:
        return False, reason
    assert opt_path is not None and opt_result is not None
    reason = _artifact_contract_reason(
        opt_result,
        label="stage2 stage1 input",
        expected_stage="stage1_optimize_reference_q",
        tag=tag,
    )
    if reason:
        return False, reason

    _, reason = _resolve_hashed_input(
        opt_result,
        opt_path,
        label="stage1 input XYZ",
        path_key="input_xyz_path",
        sha_key="input_xyz_sha256",
    )
    if reason:
        return False, reason
    return True, None


def _expected_tags_by_n(project_root: Path) -> Dict[int, set[str]]:
    """Return the current prepared manifest selection, if this is a new run."""
    manifest_path = project_root / "prepared_inputs" / "manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = _load_json(manifest_path)
    expected: Dict[int, set[str]] = {}
    for job in manifest.get("jobs", []):
        expected.setdefault(int(job["n"]), set()).add(str(job["tag"]))
    return expected


def _expected_jobs_by_n(project_root: Path) -> Dict[int, Dict[str, Dict[str, Any]]]:
    manifest_path = project_root / "prepared_inputs" / "manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = _load_json(manifest_path)
    expected: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for raw_job in manifest.get("jobs", []):
        job = dict(raw_job)
        n = int(job["n"])
        tag = str(job["tag"])
        if tag in expected.setdefault(n, {}):
            raise ValueError(f"Duplicate manifest tag for n={n}: {tag}")
        expected[n][tag] = job
    return expected


def _unique_existing_path(paths: Sequence[Path], label: str) -> Optional[Path]:
    unique = sorted({path.resolve() for path in paths if path.is_file()})
    if len(unique) > 1:
        raise RuntimeError(f"Multiple {label} artifacts found: {unique}")
    return unique[0] if unique else None


def _stage4_json_path(job_root: Path, tag: str, direction: str) -> Optional[Path]:
    exact = (
        job_root
        / "results_stage4"
        / direction
        / "json"
        / f"{tag}.adiabatic_{direction}.json"
    )
    candidates = [exact]
    if not exact.is_file():
        candidates.extend(
            job_root.glob(f"results_stage4/**/json/{tag}.adiabatic_{direction}.json")
        )
    return _unique_existing_path(candidates, f"stage-4 {tag}")


def _radical_json_path(
    job_root: Path,
    tag: str,
    direction: str,
    stage4_data: Optional[Mapping[str, Any]],
) -> Optional[Path]:
    exact = (
        job_root
        / "results_stage4"
        / direction
        / "radical_analysis"
        / "json"
        / f"{tag}.radical_analysis.json"
    )
    candidates = [exact]
    if stage4_data is not None:
        summary = stage4_data.get("radical_analysis")
        if isinstance(summary, dict) and summary.get("analysis_json_path"):
            candidates.append(Path(str(summary["analysis_json_path"])).expanduser())
    if not exact.is_file():
        candidates.extend(
            job_root.glob(
                f"results_stage4/**/radical_analysis/json/{tag}.radical_analysis.json"
            )
        )
    return _unique_existing_path(candidates, f"radical-analysis {tag}")


def _job_root_for_result(
    project_root: Path,
    n: int,
    expected_job: Optional[Mapping[str, Any]],
    stage5_json: Optional[Path],
) -> Optional[Path]:
    if stage5_json is not None:
        for parent in stage5_json.parents:
            if parent.name == "results_stage5":
                return parent.parent.resolve()
    if expected_job is not None and expected_job.get("conformer_index") is not None:
        conformer_index = int(expected_job["conformer_index"])
        return (project_root / f"n{n}" / f"conformer_{conformer_index:02d}").resolve()
    return (project_root / f"n{n}").resolve() if (project_root / f"n{n}").is_dir() else None


def _radical_analysis_fields(
    job_root: Optional[Path], tag: Optional[str], direction: str
) -> Dict[str, Any]:
    fields: Dict[str, Any] = {
        "radical_analysis_status": "not_locatable",
        "radical_classification": None,
        "radical_dominant_fragment_id": None,
        "radical_dominant_fragment_label": None,
        "radical_dominant_lowdin_spin_fraction": None,
        "radical_dominant_somo_population_fraction": None,
        "radical_primary_standard_lowdin_classification": None,
        "radical_meta_lowdin_status": None,
        "radical_meta_lowdin_classification": None,
        "radical_meta_lowdin_dominant_fragment_id": None,
        "radical_meta_lowdin_dominant_fragment_label": None,
        "radical_meta_lowdin_dominant_spin_fraction": None,
        "radical_meta_lowdin_dominant_somo_population_fraction": None,
        "radical_standard_meta_lowdin_agree": None,
        "radical_standard_meta_lowdin_diagnostic": None,
        "radical_standard_meta_lowdin_diagnostic_reason": None,
        "radical_meta_lowdin_conservative_veto_applied": None,
        "radical_assignment_reason": None,
        "radical_ambiguity_reason": None,
        "radical_analysis_json": None,
        "radical_population_svg": None,
        "radical_pymol_script": None,
        "radical_spin_density_cube": None,
        "radical_somo_cubes": [],
        "radical_cube_paths": [],
    }
    if job_root is None or not tag:
        return fields

    stage4_path = _stage4_json_path(job_root, tag, direction)
    stage4_data = _load_json(stage4_path) if stage4_path else None
    if stage4_data is not None:
        if stage4_data.get("status") != "success":
            fields["radical_analysis_status"] = "stage4_failed"
            error = stage4_data.get("error")
            if isinstance(error, dict):
                fields["radical_assignment_reason"] = error.get("message")
            return fields
        requested = stage4_data.get("radical_analysis_requested")
        summary = stage4_data.get("radical_analysis")
        if requested is False:
            fields["radical_analysis_status"] = "not_requested"
            return fields
        if isinstance(summary, dict) and summary.get("status") == "skipped":
            fields["radical_analysis_status"] = "skipped"
            fields["radical_assignment_reason"] = summary.get("reason")
            return fields

    # Only a successful/current stage 4 that requested analysis, or a legacy
    # stage 4 without request metadata, may consume a discovered artifact.
    # This ordering prevents stale JSON from overriding failed/not-requested/
    # skipped state in the authoritative stage-4 result.
    radical_path = _radical_json_path(job_root, tag, direction, stage4_data)
    if radical_path is None:
        if stage4_data is None:
            fields["radical_analysis_status"] = "stage4_missing"
            return fields
        requested = stage4_data.get("radical_analysis_requested")
        if requested is True:
            fields["radical_analysis_status"] = "missing_artifact"
            fields["radical_assignment_reason"] = (
                "Stage 4 requested radical analysis but no analysis JSON was found."
            )
        else:
            fields["radical_analysis_status"] = "not_available_legacy"
        return fields

    analysis = _load_json(radical_path)
    if analysis.get("schema_version") != 2:
        raise ValueError(
            f"Radical-analysis schema_version must be 2, got "
            f"{analysis.get('schema_version')}: {radical_path}"
        )
    if analysis.get("stage") != "radical_fragment_analysis":
        raise ValueError(
            f"Unexpected radical-analysis stage {analysis.get('stage')}: {radical_path}"
        )
    if analysis.get("tag") not in (None, tag):
        raise ValueError(
            f"Radical-analysis tag {analysis.get('tag')} does not match {tag}: {radical_path}"
        )
    if analysis.get("direction") not in (None, direction):
        raise ValueError(
            f"Radical-analysis direction {analysis.get('direction')} does not match "
            f"{direction}: {radical_path}"
        )
    fields["radical_analysis_status"] = analysis.get("status", "unknown")
    fields["radical_analysis_json"] = str(radical_path)
    if analysis.get("status") != "success":
        error = analysis.get("error")
        if isinstance(error, dict):
            fields["radical_assignment_reason"] = error.get("message")
        return fields

    assignment = analysis.get("radical_fragment_assignment") or {}
    dominant = assignment.get("dominant_radical_fragment") or analysis.get(
        "dominant_radical_fragment"
    ) or {}
    classification = assignment.get("classification")
    reason = assignment.get("reason")
    name = dominant.get("name")
    formula = dominant.get("formula")
    if name and formula and str(name) != str(formula):
        label = f"{name} [{formula}]"
    else:
        label = name or formula
    lowdin_fraction = dominant.get("lowdin_aligned_spin_fraction")
    if lowdin_fraction is None:
        lowdin_fraction = dominant.get("aligned_positive_fraction")
    fields.update(
        {
            "radical_classification": classification,
            "radical_dominant_fragment_id": dominant.get("fragment_id"),
            "radical_dominant_fragment_label": label,
            "radical_dominant_lowdin_spin_fraction": lowdin_fraction,
            "radical_dominant_somo_population_fraction": dominant.get(
                "somo_population_fraction"
            ),
            "radical_assignment_reason": reason,
            "radical_ambiguity_reason": (
                reason if classification not in (None, "localized") else None
            ),
        }
    )
    primary_assignment = analysis.get("standard_lowdin_primary_assignment")
    if not isinstance(primary_assignment, dict):
        # Schema-v2 artifacts created before the meta-Loewdin extension used
        # the final assignment as the standard-Loewdin primary assignment.
        primary_assignment = assignment
    fields["radical_primary_standard_lowdin_classification"] = (
        primary_assignment.get("classification")
    )
    fields["radical_meta_lowdin_conservative_veto_applied"] = assignment.get(
        "meta_lowdin_conservative_veto_applied"
    )

    crosschecks = analysis.get("population_crosschecks")
    meta_crosscheck = (
        crosschecks.get("meta_lowdin") if isinstance(crosschecks, dict) else None
    )
    if isinstance(meta_crosscheck, dict):
        fields["radical_meta_lowdin_status"] = meta_crosscheck.get("status")
        meta_assignment = meta_crosscheck.get("radical_fragment_assignment")
        if isinstance(meta_assignment, dict):
            fields["radical_meta_lowdin_classification"] = meta_assignment.get(
                "classification"
            )
            meta_dominant = meta_assignment.get("dominant_radical_fragment") or {}
            fields["radical_meta_lowdin_dominant_fragment_id"] = meta_dominant.get(
                "fragment_id"
            )
            meta_name = meta_dominant.get("name")
            meta_formula = meta_dominant.get("formula")
            fields["radical_meta_lowdin_dominant_fragment_label"] = (
                f"{meta_name} [{meta_formula}]"
                if meta_name and meta_formula and str(meta_name) != str(meta_formula)
                else meta_name or meta_formula
            )
            fields["radical_meta_lowdin_dominant_spin_fraction"] = meta_dominant.get(
                "lowdin_aligned_spin_fraction"
            )
            fields["radical_meta_lowdin_dominant_somo_population_fraction"] = (
                meta_dominant.get("somo_population_fraction")
            )
        agreement = meta_crosscheck.get("agreement_with_standard_primary")
        if not isinstance(agreement, dict):
            agreement = analysis.get("lowdin_method_agreement")
        if isinstance(agreement, dict):
            fields["radical_standard_meta_lowdin_agree"] = agreement.get(
                "all_available_winner_assignments_agree"
            )
            fields["radical_standard_meta_lowdin_diagnostic"] = agreement.get(
                "diagnostic"
            )
            fields["radical_standard_meta_lowdin_diagnostic_reason"] = agreement.get(
                "reason"
            )
    visualization = analysis.get("visualization") or {}
    fields["radical_population_svg"] = visualization.get("fragment_population_svg")
    fields["radical_pymol_script"] = visualization.get("pymol_script")
    spin_cube = analysis.get("spin_density_cube")
    if isinstance(spin_cube, dict) and spin_cube.get("path"):
        fields["radical_spin_density_cube"] = spin_cube.get("path")
    somo_cubes = [
        cube.get("path")
        for cube in analysis.get("somo_cubes", [])
        if isinstance(cube, dict) and cube.get("path")
    ]
    fields["radical_somo_cubes"] = somo_cubes
    fields["radical_cube_paths"] = [
        path
        for path in [fields["radical_spin_density_cube"], *somo_cubes]
        if path
    ]
    return fields


def _calibration_contract(data: Mapping[str, Any]) -> Dict[str, Any]:
    calibration = data.get("reference_electrode_calibration")
    if not isinstance(calibration, dict):
        raise ValueError(f"Successful stage-5 result {data.get('tag')} lacks calibration")
    return {
        "direction": data.get("direction"),
        "reaction_definition": data.get("reaction_definition"),
        "temperature_K": data.get("temperature_K"),
        "thermal_phase": data.get("thermal_phase"),
        "phase": data.get("phase"),
        "high_level_method_signature": data.get("high_level_method_signature"),
        "thermal_method_signature": data.get("thermal_method_signature"),
        "reference_profile_signature": data.get("reference_profile_signature"),
        "equation_id": calibration.get("equation_id"),
        "direction_multiplier": calibration.get("direction_multiplier"),
        "electron_count": calibration.get("electron_count"),
        "absolute_reference_potential_V": calibration.get(
            "absolute_reference_potential_V"
        ),
    }


def _validated_common_contract(
    n: int, tagged_results: Sequence[Tuple[str, Mapping[str, Any]]]
) -> Dict[str, Any]:
    first_tag, first_data = tagged_results[0]
    contract = _calibration_contract(first_data)
    required = (
        "direction",
        "reaction_definition",
        "temperature_K",
        "thermal_phase",
        "phase",
        "high_level_method_signature",
        "thermal_method_signature",
        "reference_profile_signature",
        "equation_id",
        "direction_multiplier",
        "electron_count",
        "absolute_reference_potential_V",
    )
    missing = [key for key in required if contract.get(key) is None]
    if missing:
        raise ValueError(f"n={n} result {first_tag} has incomplete contract: {missing}")
    for tag, data in tagged_results[1:]:
        candidate = _calibration_contract(data)
        if candidate != contract:
            differing = sorted(key for key in contract if contract[key] != candidate.get(key))
            raise ValueError(
                f"Cannot combine n={n} conformers with different contracts; "
                f"{first_tag} vs {tag}, differing fields={differing}"
            )
    return contract


def _numeric(value: Any, label: str, tag: str) -> float:
    if not isinstance(value, (int, float)):
        raise ValueError(f"Successful result {tag} lacks numeric {label}")
    return float(value)


def _state_minimum_model(
    tagged_results: Sequence[Tuple[str, Mapping[str, Any]]],
    *,
    reference_value: Any,
    target_value: Any,
    contract: Mapping[str, Any],
) -> Dict[str, Any]:
    reference_entries = [
        (tag, _numeric(reference_value(data), "reference energy", tag))
        for tag, data in tagged_results
    ]
    target_entries = [
        (tag, _numeric(target_value(data), "target energy", tag))
        for tag, data in tagged_results
    ]
    reference_tag, reference_hartree = min(reference_entries, key=lambda item: item[1])
    target_tag, target_hartree = min(target_entries, key=lambda item: item[1])
    delta_e_ev = (target_hartree - reference_hartree) * HARTREE_TO_EV
    potential = (
        float(contract["direction_multiplier"])
        * delta_e_ev
        / int(contract["electron_count"])
        - float(contract["absolute_reference_potential_V"])
    )
    return {
        "reference_minimum_hartree": reference_hartree,
        "reference_selected_tag": reference_tag,
        "target_minimum_hartree": target_hartree,
        "target_selected_tag": target_tag,
        "reaction_delta_eV": delta_e_ev,
        "electrode_potential_V": potential,
    }


def _sampled_state_minima(
    n: int,
    tagged_results: Sequence[Tuple[str, Mapping[str, Any]]],
    expected_count: int,
    benchmark_row: Optional[Mapping[str, str]],
) -> Dict[str, Any]:
    if not tagged_results:
        return {
            "n": n,
            "status": "no_successful_stage5_result",
            "successful_conformer_count": 0,
            "expected_conformer_count": expected_count,
        }
    contract = _validated_common_contract(n, tagged_results)
    models: Dict[str, Dict[str, Any]] = {}
    models["electronic"] = _state_minimum_model(
        tagged_results,
        reference_value=lambda data: data.get("high_level_reference_energy_hartree"),
        target_value=lambda data: data.get("high_level_target_energy_hartree"),
        contract=contract,
    )
    for thermal_model in ("rrho", "qrrho"):
        availability = []
        for _, data in tagged_results:
            components = data.get("state_gibbs_components", {}).get(thermal_model, {})
            availability.append(
                isinstance(components.get("reference_gibbs_hartree"), (int, float))
                and isinstance(components.get("target_gibbs_hartree"), (int, float))
            )
        if not any(availability):
            continue
        if not all(availability):
            raise ValueError(
                f"n={n} conformers have inconsistent availability for {thermal_model}"
            )
        models[thermal_model] = _state_minimum_model(
            tagged_results,
            reference_value=lambda data, model=thermal_model: (
                data.get("state_gibbs_components", {}).get(model, {}).get(
                    "reference_gibbs_hartree"
                )
            ),
            target_value=lambda data, model=thermal_model: (
                data.get("state_gibbs_components", {}).get(model, {}).get(
                    "target_gibbs_hartree"
                )
            ),
            contract=contract,
        )
    summary: Dict[str, Any] = {
        "n": n,
        "status": (
            "success" if len(tagged_results) == expected_count else "partial_success"
        ),
        "successful_conformer_count": len(tagged_results),
        "expected_conformer_count": expected_count,
        "combination_policy": "independent_reference_and_target_sampled_state_minima",
        "contract": contract,
        "models": models,
        "computed_V_vs_Li_electronic": models["electronic"]["electrode_potential_V"],
    }
    for thermal_model in ("rrho", "qrrho"):
        if thermal_model in models:
            summary[f"computed_V_vs_Li_{thermal_model}"] = models[thermal_model][
                "electrode_potential_V"
            ]
    if len(tagged_results) != expected_count:
        summary["warning"] = "sampled_minimum_not_guaranteed"
    if benchmark_row is not None:
        paper_v = float(benchmark_row["reference_value"])
        summary["paper_V_vs_Li_electronic_CPCM_Table4"] = paper_v
        summary["delta_V_electronic"] = round(
            summary["computed_V_vs_Li_electronic"] - paper_v, 4
        )
        summary["benchmark_comparison_note"] = (
            "Table-4 CPCM omits ZPE/entropy; compare electronic only. "
            "RRHO/qRRHO values are direct-solution diagnostics."
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default="runs/liec_n_pcm")
    parser.add_argument(
        "--benchmark-csv",
        default=str(Path(__file__).resolve().parents[1] / "validation_data" / "benchmark_cases.csv"),
    )
    parser.add_argument("--direction", default="reduction")
    parser.add_argument("--n-values", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--output-json", default=None, help="Optional path to also dump the table as JSON")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    benchmark_csv = Path(args.benchmark_csv).resolve()
    benchmark_rows = _load_benchmark_rows(benchmark_csv)
    expected_tags_by_n = _expected_tags_by_n(project_root)
    expected_jobs_by_n = _expected_jobs_by_n(project_root)

    table = []
    successful_by_n: Dict[int, list[Tuple[str, Mapping[str, Any]]]] = {}
    expected_count_by_n: Dict[int, int] = {}
    for n in sorted(args.n_values):
        stage5_jsons = _find_stage5_jsons(project_root, n, args.direction)
        if n in expected_tags_by_n:
            expected_tags = expected_tags_by_n[n]
            candidates: list[tuple[Optional[str], Optional[Path]]] = list(
                _join_expected_results(stage5_jsons, expected_tags)
            )
        else:
            candidates = [(None, path) for path in stage5_jsons] or [(None, None)]
        expected_count_by_n[n] = len(candidates)
        for expected_tag, stage5_json in candidates:
            expected_job = expected_jobs_by_n.get(n, {}).get(expected_tag or "")
            row: Dict[str, Any] = {
                "n": n,
                "conformer": (
                    _conformer_label(stage5_json)
                    if stage5_json
                    else _conformer_label_from_tag(expected_tag or "")
                ),
                "tag": expected_tag,
                "case_id": BENCHMARK_CASE_ID_BY_N.get(n),
            }

            if stage5_json is None:
                row["status"] = "no_stage5_result"
            else:
                data = _load_json(stage5_json)
                actual_tag = data.get("tag")
                row["tag"] = expected_tag or actual_tag
                row["status"] = data.get("status", "unknown")
                row["stage5_json"] = str(stage5_json)
                if expected_tag is not None and actual_tag != expected_tag:
                    row["status"] = "stale_upstream"
                    row["stale_upstream_reason"] = (
                        f"Stage-5 JSON tag {actual_tag!r} does not match manifest tag "
                        f"{expected_tag!r}."
                    )
                if row["status"] == "success":
                    upstream_ok, upstream_reason = _validate_stage5_upstreams(
                        data,
                        stage5_json,
                        tag=str(row["tag"]),
                        direction=args.direction,
                    )
                    if not upstream_ok:
                        row["status"] = "stale_upstream"
                        row["stale_upstream_reason"] = upstream_reason
                if row["status"] == "success":
                    potentials = (
                        data.get("reference_electrode_calibration", {}).get(
                            "electrode_potential_V_by_model"
                        )
                        or data.get("electrode_potential_V_by_model")
                        or {}
                    )
                    row["computed_V_vs_Li_rrho"] = potentials.get("rrho")
                    row["computed_V_vs_Li_qrrho"] = potentials.get("qrrho")
                    calibration = _calibration_contract(data)
                    reference_energy = _numeric(
                        data.get("high_level_reference_energy_hartree"),
                        "high_level_reference_energy_hartree",
                        str(row["tag"]),
                    )
                    target_energy = _numeric(
                        data.get("high_level_target_energy_hartree"),
                        "high_level_target_energy_hartree",
                        str(row["tag"]),
                    )
                    electronic_delta_ev = (target_energy - reference_energy) * HARTREE_TO_EV
                    row["computed_V_vs_Li_electronic"] = (
                        float(calibration["direction_multiplier"])
                        * electronic_delta_ev
                        / int(calibration["electron_count"])
                        - float(calibration["absolute_reference_potential_V"])
                    )
                    successful_by_n.setdefault(n, []).append((str(row["tag"]), data))

            job_root = _job_root_for_result(
                project_root, n, expected_job, stage5_json
            )
            row.update(
                _radical_analysis_fields(job_root, row.get("tag"), args.direction)
            )

            if row["case_id"] and row["case_id"] in benchmark_rows:
                bench = benchmark_rows[row["case_id"]]
                paper_v = float(bench["reference_value"])
                row["paper_V_vs_Li"] = paper_v
                row["source_doi"] = bench["source_doi"]
                row["audit_note"] = bench["audit_note"]
                computed_electronic = row.get("computed_V_vs_Li_electronic")
                row["delta_V_electronic"] = (
                    round(computed_electronic - paper_v, 4)
                    if isinstance(computed_electronic, (int, float))
                    else None
                )
            else:
                row["paper_V_vs_Li"] = None
                row["note"] = "No CPCM benchmark row for this n (reference-only)"

            table.append(row)

    header = [
        "n", "conformer", "tag", "case_id", "status", "stale_upstream_reason",
        "computed_V_vs_Li_electronic", "computed_V_vs_Li_rrho", "computed_V_vs_Li_qrrho",
        "paper_V_vs_Li", "delta_V_electronic", "radical_analysis_status",
        "radical_classification", "radical_dominant_fragment_id",
        "radical_dominant_fragment_label",
        "radical_dominant_lowdin_spin_fraction",
        "radical_dominant_somo_population_fraction", "radical_ambiguity_reason",
        "radical_primary_standard_lowdin_classification",
        "radical_meta_lowdin_status", "radical_meta_lowdin_classification",
        "radical_meta_lowdin_dominant_fragment_id",
        "radical_standard_meta_lowdin_diagnostic",
        "radical_standard_meta_lowdin_agree",
        "radical_meta_lowdin_conservative_veto_applied",
    ]
    widths = {key: max(len(key), *(len(str(r.get(key, ""))) for r in table)) for key in header}
    print(" | ".join(key.ljust(widths[key]) for key in header))
    print("-+-".join("-" * widths[key] for key in header))
    for row in table:
        print(" | ".join(str(row.get(key, "")).ljust(widths[key]) for key in header))

    all_successful = [item for n in sorted(successful_by_n) for item in successful_by_n[n]]
    collection_contract = (
        _validated_common_contract(0, all_successful) if all_successful else None
    )

    sampled_state_minima = []
    for n in sorted(args.n_values):
        case_id = BENCHMARK_CASE_ID_BY_N.get(n)
        sampled_state_minima.append(
            _sampled_state_minima(
                n,
                successful_by_n.get(n, []),
                expected_count_by_n.get(n, 0),
                benchmark_rows.get(case_id) if case_id else None,
            )
        )

    summary_header = [
        "n",
        "status",
        "successful_conformer_count",
        "expected_conformer_count",
        "computed_V_vs_Li_electronic",
        "computed_V_vs_Li_rrho",
        "computed_V_vs_Li_qrrho",
        "paper_V_vs_Li_electronic_CPCM_Table4",
        "delta_V_electronic",
    ]
    summary_widths = {
        key: max(len(key), *(len(str(row.get(key, ""))) for row in sampled_state_minima))
        for key in summary_header
    }
    print("\nSampled-state minima (reference and target minima selected independently):")
    print(" | ".join(key.ljust(summary_widths[key]) for key in summary_header))
    print("-+-".join("-" * summary_widths[key] for key in summary_header))
    for row in sampled_state_minima:
        print(
            " | ".join(
                str(row.get(key, "")).ljust(summary_widths[key]) for key in summary_header
            )
        )

    if args.output_json:
        payload = {
            "collection_contract": collection_contract,
            "conformer_results": table,
            "sampled_state_minima": sampled_state_minima,
        }
        Path(args.output_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote {args.output_json}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
