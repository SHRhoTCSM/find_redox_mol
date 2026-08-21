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
import math
import os
import re
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


BENCHMARK_CASE_ID_BY_N = {
    1: "pcm_smd_liec1_cpcm",
    2: "pcm_smd_liec2_cpcm",
    3: "pcm_smd_liec3_cpcm",
    4: "pcm_smd_liec4_cpcm",
}


def _benchmark_case_id(n: int, direction: str) -> Optional[str]:
    """Return the paper row only for its reduction observable."""

    return BENCHMARK_CASE_ID_BY_N.get(n) if direction == "reduction" else None


HARTREE_TO_EV = 27.211386245988
BLOCKING_STAGE_ORDER = ("stage1", "stage2", "stage4", "stage5")
SUMMARY_SCHEMA_VERSION = 2

# These fields describe how a converged calculation was reached, not the
# Hamiltonian whose energy is being compared.  Preserve their original hashes
# as provenance, but do not make a larger retry budget look like a different
# XC/basis/continuum method when selecting conformers of one cluster size.
WORKFLOW_ONLY_METHOD_FIELDS = frozenset(
    {
        "level",
        "max_cycle",
        "max_geometry_steps",
        "maxsteps",
        "protocol_initial_maxsteps",
        "current_attempt_maxsteps",
        "geometry_retry_max",
        "geometry_continue_steps",
        "geometry_trend_window",
        "optimizer_trust",
        "optimizer_tmax",
        "optimizer_coordinate_system",
        "geometry_attempt_id",
        "retry_generation_id",
        "restart_checkpoint_json",
        "frequency_recovery_diagnostic_json",
        "frequency_recovery_seed_xyz",
        "frequency_recovery_parent_json",
        "optimizer_exact_initial_hessian",
    }
)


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
    """Find legacy layouts plus the generic handler's ``jobs/<tag>`` layout."""
    found: Dict[str, Path] = {}
    manifest_path = project_root / "prepared_inputs" / "manifest.json"
    if manifest_path.is_file():
        manifest = _load_json(manifest_path)
        for raw_job in manifest.get("jobs", []):
            if not isinstance(raw_job, Mapping) or int(raw_job.get("n", -1)) != n:
                continue
            tag = str(raw_job.get("tag") or "")
            if not tag:
                continue
            job_root = project_root / "jobs" / tag
            canonical = (
                job_root
                / "results_stage5"
                / direction
                / "json"
                / f"{tag}.direct_solution_{direction}.json"
            )
            if _active_pointer_pending_direction_recompute(job_root, tag, direction):
                continue
            selected = _authenticated_active_stage_paths(
                job_root, tag, direction
            ).get(5)
            if selected is not None or canonical.is_file():
                found[tag] = selected or canonical.resolve()

    root = project_root / f"n{n}"
    legacy_paths = (
        root.glob(
            f"**/results_stage5/{direction}/json/*.direct_solution_*.json"
        )
        if root.is_dir()
        else ()
    )
    for path in legacy_paths:
        if path.is_file():
            found.setdefault(_tag_from_stage5_path(path), path.resolve())
    return sorted(found.values())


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


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Publish a complete summary or leave the previous summary untouched."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(
                payload,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, target)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _authenticated_proof_file(
    raw_path: Any, raw_sha256: Any, trusted_root: Path
) -> Optional[Path]:
    if not isinstance(raw_path, str) or not isinstance(raw_sha256, str):
        return None
    try:
        candidate = Path(raw_path).expanduser().resolve()
        candidate.relative_to(trusted_root)
        if not candidate.is_file() or _file_sha256(candidate) != raw_sha256:
            return None
    except (OSError, ValueError):
        return None
    return candidate


def _linked_source_artifact_is_valid(
    proof: Mapping[str, Any], trusted_root: Path
) -> bool:
    """Authenticate both Stage-5 artifacts behind a linked Hessian proof."""

    if proof.get("mode") != "linked_stage5_exact_hessian":
        return True
    source = proof.get("source_artifact")
    if (
        not isinstance(source, Mapping)
        or source.get("array_name") != "hessian_hartree_per_bohr2"
    ):
        return False
    diagnostic_json = _authenticated_proof_file(
        source.get("diagnostic_json_path"),
        source.get("diagnostic_json_sha256"),
        trusted_root,
    )
    diagnostic_npz = _authenticated_proof_file(
        source.get("diagnostic_npz_path"),
        source.get("diagnostic_npz_sha256"),
        trusted_root,
    )
    if diagnostic_json is None or diagnostic_npz is None:
        return False
    try:
        diagnostic = _load_json(diagnostic_json)
        if not isinstance(diagnostic, Mapping):
            return False
        array_artifact = diagnostic.get("diagnostic_array_artifact")
        if not isinstance(array_artifact, Mapping):
            return False
        recorded_npz = array_artifact.get("path")
        return bool(
            isinstance(recorded_npz, str)
            and Path(recorded_npz).expanduser().resolve() == diagnostic_npz
            and array_artifact.get("sha256")
            == source.get("diagnostic_npz_sha256")
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        return False


def _exact_pointer_artifact_is_valid(
    pointer: Mapping[str, Any], trusted_root: Path
) -> bool:
    trusted = trusted_root.expanduser().resolve()

    def proof_is_valid(proof: Any) -> bool:
        if not isinstance(proof, Mapping):
            return False
        artifact = proof.get("artifact")
        if not isinstance(artifact, Mapping):
            return False
        return bool(
            _authenticated_proof_file(
                artifact.get("path"), artifact.get("sha256"), trusted
            )
            is not None
            and _linked_source_artifact_is_valid(proof, trusted)
        )

    if pointer.get("exact_hessian_status") == "success" and (
        pointer.get("minimum_validated") is not True
        or not proof_is_valid(pointer.get("exact_hessian_proof"))
    ):
        return False

    def lineage_exact_stages(value: Any) -> Tuple[set[int], bool]:
        stages: set[int] = set()
        invalid = False
        if isinstance(value, Mapping):
            if value.get("exact_hessian_status") == "success":
                endpoint = value.get("exact_hessian_endpoint")
                stage = (
                    endpoint.get("affected_stage")
                    if isinstance(endpoint, Mapping)
                    else None
                )
                if stage in {1, 4}:
                    stages.add(int(stage))
                else:
                    invalid = True
            for item in value.values():
                child_stages, child_invalid = lineage_exact_stages(item)
                stages.update(child_stages)
                invalid = invalid or child_invalid
        elif isinstance(value, (list, tuple)):
            for item in value:
                child_stages, child_invalid = lineage_exact_stages(item)
                stages.update(child_stages)
                invalid = invalid or child_invalid
        return stages, invalid

    lineage_stages, invalid_lineage = lineage_exact_stages(
        pointer.get("frequency_recovery_lineage")
    )
    recoveries = pointer.get("exact_hessian_recoveries")
    if recoveries is None:
        if invalid_lineage or lineage_stages:
            return False
        return True
    selected = pointer.get("stage_result_paths")
    if (
        not isinstance(recoveries, Mapping)
        or not recoveries
        or not isinstance(selected, Mapping)
    ):
        return False
    recorded_stages = {
        int(stage) for stage in recoveries if str(stage) in {"1", "4"}
    }
    if invalid_lineage or not lineage_stages.issubset(recorded_stages):
        return False
    for raw_stage, raw_record in recoveries.items():
        if (
            str(raw_stage) not in {"1", "4"}
            or not isinstance(raw_record, Mapping)
            or raw_record.get("status") != "success"
            or raw_record.get("minimum_validated") is not True
            or str(raw_record.get("affected_stage")) != str(raw_stage)
            or not isinstance(selected.get(str(raw_stage)), str)
            or not proof_is_valid(raw_record.get("proof"))
        ):
            return False
    return True


def _authenticated_active_stage_paths(
    job_root: Path, tag: str, direction: str
) -> Dict[int, Path]:
    """Load only hash-bound frequency-recovery pointers inside one job root."""

    pointer_path = job_root / "pipeline" / f"active_paths.{direction}.json"
    if not pointer_path.is_file():
        return {}
    try:
        pointer = _load_json(pointer_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    if not isinstance(pointer, Mapping):
        return {}
    selected = pointer.get("stage_result_paths")
    hashes = pointer.get("stage_result_sha256")
    if (
        pointer.get("status") != "selected_frequency_recovery"
        or pointer.get("tag") != tag
        or pointer.get("direction") != direction
        or not isinstance(selected, Mapping)
        or not isinstance(hashes, Mapping)
    ):
        return {}
    trusted_root = job_root.expanduser().resolve()
    expected_names = {
        1: f"{tag}.opt_q.json",
        2: f"{tag}.frontier_q.json",
        4: f"{tag}.adiabatic_{direction}.json",
        5: f"{tag}.direct_solution_{direction}.json",
    }
    authenticated: Dict[int, Path] = {}
    for stage, expected_name in expected_names.items():
        raw_path = selected.get(str(stage))
        expected_sha = hashes.get(str(stage))
        if not isinstance(raw_path, str) or not isinstance(expected_sha, str):
            continue
        candidate = Path(raw_path).expanduser().resolve()
        try:
            candidate.relative_to(trusted_root)
        except ValueError:
            continue
        try:
            valid = (
                candidate.is_file()
                and candidate.name == expected_name
                and _file_sha256(candidate) == expected_sha
            )
        except OSError:
            valid = False
        if valid:
            authenticated[stage] = candidate
    required = {1, 2, 4, 5}
    if set(authenticated) != required:
        return {}
    try:
        stage5_data = _load_json(authenticated[5])
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    valid_chain, _ = _validate_stage5_upstreams(
        stage5_data,
        authenticated[5],
        tag=tag,
        direction=direction,
    )
    if not valid_chain:
        return {}
    frontier_path, reason = _resolve_hashed_input(
        stage5_data,
        authenticated[5],
        label="active-pointer Stage5 frontier",
        path_key="input_frontier_json",
        sha_key="input_frontier_json_sha256",
    )
    adiabatic_path, adiabatic_reason = _resolve_hashed_input(
        stage5_data,
        authenticated[5],
        label="active-pointer Stage5 adiabatic",
        path_key="input_adiabatic_json",
        sha_key="input_adiabatic_json_sha256",
    )
    if (
        reason is not None
        or adiabatic_reason is not None
        or frontier_path != authenticated[2]
        or adiabatic_path != authenticated[4]
    ):
        return {}
    try:
        frontier = _load_json(authenticated[2])
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    opt_path, opt_reason = _resolve_hashed_input(
        frontier,
        authenticated[2],
        label="active-pointer Stage2 Stage1 input",
        path_key="input_opt_json",
        sha_key="input_opt_json_sha256",
    )
    if opt_reason is not None or opt_path != authenticated[1]:
        return {}
    if not _exact_pointer_artifact_is_valid(pointer, trusted_root):
        return {}
    return authenticated


def _authenticated_active_pointer_safety(
    job_root: Path, tag: str, direction: str
) -> Dict[str, Any]:
    """Return one-/two-sign safety metadata only from an authenticated pointer."""

    pointer_path = job_root / "pipeline" / f"active_paths.{direction}.json"
    if not pointer_path.is_file():
        return {}
    try:
        before_sha = _file_sha256(pointer_path)
        pointer = _load_json(pointer_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    if not isinstance(pointer, Mapping):
        return {}
    # Reuse the full 1->2->4->5 hash/path/transitive-chain authentication.  The
    # second pointer checksum closes the small race between the metadata read
    # and chain validation without trusting a mixed pointer snapshot.
    if not _authenticated_active_stage_paths(job_root, tag, direction):
        return {}
    try:
        if _file_sha256(pointer_path) != before_sha:
            return {}
    except OSError:
        return {}
    exact_status = pointer.get("exact_hessian_status")
    if not _exact_pointer_artifact_is_valid(pointer, job_root):
        return {}
    sign_outcomes = pointer.get("sign_outcomes")
    return {
        "status": pointer.get("status"),
        "selection_policy": pointer.get("selection_policy"),
        "state_label": pointer.get("state_label"),
        "both_signs_succeeded": (
            pointer.get("both_signs_succeeded")
            if isinstance(pointer.get("both_signs_succeeded"), bool)
            else None
        ),
        "partial_sign_success": pointer.get("partial_sign_success") is True,
        "minimum_not_guaranteed": pointer.get("minimum_not_guaranteed") is True,
        "minimum_validated": pointer.get("minimum_validated") is True,
        "exact_hessian_status": exact_status,
        "exact_hessian_correction_budget": pointer.get(
            "exact_hessian_correction_budget"
        ),
        "exact_hessian_corrections_used": pointer.get(
            "exact_hessian_corrections_used"
        ),
        "linked_hessian_cycle_limit": pointer.get("linked_hessian_cycle_limit"),
        "linked_hessian_cycles_used": pointer.get("linked_hessian_cycles_used"),
        "exact_hessian_endpoint_id": pointer.get("exact_hessian_endpoint_id"),
        "sign_outcomes": dict(sign_outcomes)
        if isinstance(sign_outcomes, Mapping)
        else None,
        "pointer_path": str(pointer_path.resolve()),
        "pointer_sha256": before_sha,
    }


def _authenticated_pending_reference_paths(
    job_root: Path, tag: str, direction: str
) -> Dict[int, Path]:
    pointer_path = job_root / "pipeline" / f"active_paths.{direction}.json"
    if not pointer_path.is_file():
        return {}
    try:
        pointer = _load_json(pointer_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    if not (
        isinstance(pointer, Mapping)
        and pointer.get("status") == "selected_frequency_recovery"
        and pointer.get("tag") == tag
        and pointer.get("direction") == direction
        and pointer.get("selection_policy")
        == "new_common_reference_pending_direction_recompute"
    ):
        return {}
    selected = pointer.get("stage_result_paths")
    hashes = pointer.get("stage_result_sha256")
    if not isinstance(selected, Mapping) or not isinstance(hashes, Mapping):
        return {}
    trusted_root = job_root.expanduser().resolve()
    reference_paths: Dict[int, Path] = {}
    for stage, expected_name in {
        1: f"{tag}.opt_q.json",
        2: f"{tag}.frontier_q.json",
    }.items():
        raw_path = selected.get(str(stage))
        expected_sha = hashes.get(str(stage))
        if not isinstance(raw_path, str) or not isinstance(expected_sha, str):
            return {}
        candidate = Path(raw_path).expanduser().resolve()
        try:
            candidate.relative_to(trusted_root)
        except ValueError:
            return {}
        try:
            valid = (
                candidate.is_file()
                and candidate.name == expected_name
                and _file_sha256(candidate) == expected_sha
            )
        except OSError:
            valid = False
        if not valid:
            return {}
        reference_paths[stage] = candidate
    try:
        stage1 = _load_json(reference_paths[1])
        stage2 = _load_json(reference_paths[2])
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    if (
        _artifact_contract_reason(
            stage1,
            label="pending Stage1",
            expected_stage="stage1_optimize_reference_q",
            tag=tag,
        )
        or _artifact_contract_reason(
            stage2,
            label="pending Stage2",
            expected_stage="stage2_frontier_screen_q",
            tag=tag,
        )
    ):
        return {}
    opt_path, reason = _resolve_hashed_input(
        stage2,
        reference_paths[2],
        label="pending Stage2 Stage1 input",
        path_key="input_opt_json",
        sha_key="input_opt_json_sha256",
    )
    if reason is not None or opt_path != reference_paths[1]:
        return {}
    if not _exact_pointer_artifact_is_valid(pointer, trusted_root):
        return {}
    return reference_paths


def _active_pointer_pending_direction_recompute(
    job_root: Path, tag: str, direction: str
) -> bool:
    return bool(_authenticated_pending_reference_paths(job_root, tag, direction))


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
    expected_job: Optional[Mapping[str, Any]] = None,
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

    stage1_xyz_path, reason = _resolve_hashed_input(
        opt_result,
        opt_path,
        label="stage1 input XYZ",
        path_key="input_xyz_path",
        sha_key="input_xyz_sha256",
    )
    if reason:
        return False, reason
    if expected_job is not None:
        for label, job_path_key, job_sha_key, stage1_path_key, stage1_sha_key in (
            (
                "metadata",
                "metadata_json",
                "metadata_sha256",
                "input_metadata_json",
                "input_metadata_sha256",
            ),
            (
                "XYZ",
                "xyz_path",
                "xyz_sha256",
                "input_xyz_path",
                "input_xyz_sha256",
            ),
        ):
            raw_expected_path = expected_job.get(job_path_key)
            expected_sha = expected_job.get(job_sha_key)
            if not isinstance(raw_expected_path, str) or not isinstance(expected_sha, str):
                return False, f"prepared manifest lacks current {label} path/SHA256"
            current_path = Path(raw_expected_path).expanduser().resolve()
            if not current_path.is_file():
                return False, f"prepared manifest {label} path is missing: {current_path}"
            try:
                current_sha = _file_sha256(current_path)
            except OSError as exc:
                return False, f"cannot hash prepared manifest {label}: {exc}"
            if current_sha != expected_sha:
                return False, f"prepared manifest {label} SHA256 no longer matches its file"
            recorded_path, recorded_reason = _resolve_hashed_input(
                opt_result,
                opt_path,
                label=f"stage1 input {label}",
                path_key=stage1_path_key,
                sha_key=stage1_sha_key,
            )
            if recorded_reason:
                return False, recorded_reason
            if recorded_path != current_path:
                return False, (
                    f"stage1 input {label} path does not match current prepared manifest: "
                    f"{recorded_path} != {current_path}"
                )
            if opt_result.get(stage1_sha_key) != current_sha:
                return False, f"stage1 input {label} SHA256 is stale"
        if stage1_xyz_path != Path(str(expected_job["xyz_path"])).expanduser().resolve():
            return False, "stage1 input XYZ differs from current prepared manifest"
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
        for path_key in ("metadata_json", "xyz_path"):
            raw_path = job.get(path_key)
            if isinstance(raw_path, str):
                path = Path(raw_path).expanduser()
                if not path.is_absolute():
                    path = manifest_path.parent / path
                job[path_key] = str(path.resolve())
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
    selected = _authenticated_active_stage_paths(job_root, tag, direction).get(4)
    if selected is not None:
        return selected
    if not exact.is_file():
        candidates.extend(
            job_root.glob(f"results_stage4/**/json/{tag}.adiabatic_{direction}.json")
        )
    return _unique_existing_path(candidates, f"stage-4 {tag}")


def _radical_json_path(
    job_root: Path,
    tag: str,
    direction: str,
    stage4_path: Optional[Path],
    stage4_data: Optional[Mapping[str, Any]],
) -> Optional[Path]:
    # Radical analysis is an output of one concrete Stage-4 execution.  Derive
    # its location from the Stage-4 result selected above instead of searching
    # the whole job tree: a frequency-recovery run legitimately leaves both a
    # canonical artifact and one or more nested branch artifacts behind.
    if stage4_path is not None:
        selected_stage4 = stage4_path.resolve()
        direction_root = selected_stage4.parent.parent
        stage4_root = direction_root.parent
        summary = (
            stage4_data.get("radical_analysis")
            if isinstance(stage4_data, Mapping)
            else None
        )
        raw_summary_path = (
            summary.get("analysis_json_path")
            if isinstance(summary, Mapping)
            else None
        )
        if isinstance(raw_summary_path, str) and raw_summary_path.strip():
            summary_path = Path(raw_summary_path).expanduser()
            if not summary_path.is_absolute():
                summary_path = selected_stage4.parent / summary_path
            summary_path = summary_path.resolve()
            try:
                summary_path.relative_to(stage4_root)
            except ValueError:
                pass
            else:
                if (
                    summary_path.name == f"{tag}.radical_analysis.json"
                    and summary_path.is_file()
                ):
                    return summary_path
    else:
        # Legacy jobs without a Stage-4 result may still expose the canonical
        # radical artifact.  Keep that compatibility without searching stale
        # frequency-recovery branches.
        direction_root = (job_root / "results_stage4" / direction).resolve()
    selected = (
        direction_root
        / "radical_analysis"
        / "json"
        / f"{tag}.radical_analysis.json"
    )
    return selected if selected.is_file() else None


def _job_root_for_result(
    project_root: Path,
    n: int,
    expected_job: Optional[Mapping[str, Any]],
    stage5_json: Optional[Path],
) -> Optional[Path]:
    if expected_job is not None and expected_job.get("tag"):
        generic = project_root / "jobs" / str(expected_job["tag"])
        if generic.is_dir():
            return generic.resolve()
    if stage5_json is not None:
        for parent in stage5_json.parents:
            if parent.name == "results_stage5":
                return parent.parent.resolve()
    if expected_job is not None and expected_job.get("conformer_index") is not None:
        conformer_index = int(expected_job["conformer_index"])
        return (project_root / f"n{n}" / f"conformer_{conformer_index:02d}").resolve()
    return (project_root / f"n{n}").resolve() if (project_root / f"n{n}").is_dir() else None


def _blocking_stage_paths(
    job_root: Path, tag: str, direction: str
) -> Dict[str, Tuple[Path, str]]:
    """Return deterministic blocking-stage artifact paths and schema stages."""
    paths = {
        "stage1": (
            job_root / "results_stage1" / "json" / f"{tag}.opt_q.json",
            "stage1_optimize_reference_q",
        ),
        "stage2": (
            job_root / "results_stage2" / "json" / f"{tag}.frontier_q.json",
            "stage2_frontier_screen_q",
        ),
        "stage4": (
            job_root
            / "results_stage4"
            / direction
            / "json"
            / f"{tag}.adiabatic_{direction}.json",
            "stage4_adiabatic_relaxation",
        ),
        "stage5": (
            job_root
            / "results_stage5"
            / direction
            / "json"
            / f"{tag}.direct_solution_{direction}.json",
            "stage5_direct_solution_thermochemistry",
        ),
    }
    selected = _authenticated_active_stage_paths(job_root, tag, direction)
    for key, stage_number in (
        ("stage1", 1),
        ("stage2", 2),
        ("stage4", 4),
        ("stage5", 5),
    ):
        candidate = selected.get(stage_number)
        if candidate is not None:
            paths[key] = (candidate, paths[key][1])
    return paths


def _optional_stage3_diagnostic(
    job_root: Path, tag: str, direction: str
) -> Dict[str, Any]:
    """Report canonical Stage 3 only when it is bound to selected Stage 2.

    Frequency recovery intentionally runs Stage 1/2/4/5 or Stage 4/5, never
    Stage 3.  A target-only recovery can therefore keep the canonical Stage 3,
    while a recovered reference makes that same artifact stale.  The stored
    Stage-2 path and checksum distinguish those cases without making this
    optional diagnostic block the workflow.
    """

    pending_reference = _authenticated_pending_reference_paths(
        job_root, tag, direction
    )
    selected_stage2 = (
        pending_reference[2]
        if pending_reference
        else _blocking_stage_paths(job_root, tag, direction)["stage2"][0]
    )
    path = (
        job_root.resolve()
        / "results_stage3"
        / direction
        / "json"
        / f"{tag}.fixed_geometry_{direction}.json"
    )
    if not path.is_file():
        return {
            "stage_label": "stage3",
            "path": str(path.resolve()),
            "exists": False,
            "artifact_status": "optional_not_requested_or_missing",
        }
    diagnostic = _stage_artifact_diagnostic(
        "stage3",
        path,
        "stage3_fixed_geometry_redox",
        tag,
        direction,
    )
    if diagnostic.get("contract_errors"):
        diagnostic["artifact_status"] = "invalid_contract"
        return diagnostic
    if diagnostic["artifact_status"] in {"unreadable_json", "invalid_json_root"}:
        return diagnostic
    try:
        payload = _load_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return diagnostic
    raw_input = payload.get("input_frontier_json")
    if not isinstance(raw_input, str) or not raw_input.strip():
        # Failed Stage-3 payloads predate the success-only hashed input fields.
        raw_input = payload.get("input_path")
    if not isinstance(raw_input, str) or not raw_input.strip():
        diagnostic["artifact_status"] = "stale_upstream"
        diagnostic["upstream_error"] = "Stage 3 does not identify its Stage-2 input"
        return diagnostic
    recorded_stage2 = Path(raw_input).expanduser()
    if not recorded_stage2.is_absolute():
        recorded_stage2 = path.parent / recorded_stage2
    recorded_stage2 = recorded_stage2.resolve()
    selected_stage2 = selected_stage2.resolve()
    if recorded_stage2 != selected_stage2:
        diagnostic["artifact_status"] = "stale_upstream"
        diagnostic["upstream_error"] = (
            f"Stage 3 used {recorded_stage2}, selected Stage 2 is {selected_stage2}"
        )
        return diagnostic
    if payload.get("status") == "success":
        recorded_sha = payload.get("input_frontier_json_sha256")
        try:
            current_sha = _file_sha256(selected_stage2)
        except OSError as exc:
            diagnostic["artifact_status"] = "stale_upstream"
            diagnostic["upstream_error"] = f"Cannot hash selected Stage 2: {exc}"
            return diagnostic
        if not isinstance(recorded_sha, str) or recorded_sha != current_sha:
            diagnostic["artifact_status"] = "stale_upstream"
            diagnostic["upstream_error"] = (
                "Stage-3 input_frontier_json_sha256 does not match selected Stage 2"
            )
    return diagnostic


def _text_tail(value: Any, max_lines: int) -> list[str]:
    if not isinstance(value, str) or not value:
        return []
    return value.splitlines()[-max(1, int(max_lines)) :]


def _finite_numeric_list(value: Any) -> list[float]:
    """Convert a JSON list to finite floats without breaking fail-soft collection."""
    if not isinstance(value, list):
        return []
    converted = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            continue
        try:
            number = float(item)
        except (OverflowError, TypeError, ValueError):
            continue
        if math.isfinite(number):
            converted.append(number)
    return converted


def _stage_artifact_diagnostic(
    stage_label: str,
    path: Path,
    expected_stage: str,
    tag: str,
    direction: str,
    *,
    traceback_tail_lines: int = 20,
) -> Dict[str, Any]:
    """Load one result fail-soft so diagnostics never crash the collector."""
    result: Dict[str, Any] = {
        "stage_label": stage_label,
        "path": str(path.resolve()),
        "exists": path.is_file(),
        "artifact_status": "missing",
    }
    if not path.is_file():
        return result
    try:
        payload = _load_json(path)
    except Exception as exc:
        result.update(
            {
                "artifact_status": "unreadable_json",
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
        )
        return result
    if not isinstance(payload, dict):
        result.update(
            {
                "artifact_status": "invalid_json_root",
                "error": {
                    "type": "InvalidArtifact",
                    "message": "Result JSON root is not an object.",
                },
            }
        )
        return result

    artifact_status = str(payload.get("status", "unknown"))
    result.update(
        {
            "artifact_status": artifact_status,
            "recorded_stage": payload.get("stage"),
            "recorded_tag": payload.get("tag"),
            "schema_version": payload.get("schema_version"),
            "wall_time_sec": payload.get("wall_time_sec"),
        }
    )
    contract_errors = []
    if payload.get("stage") != expected_stage:
        contract_errors.append(
            f"stage={payload.get('stage')!r}, expected {expected_stage!r}"
        )
    if payload.get("tag") != tag:
        contract_errors.append(f"tag={payload.get('tag')!r}, expected {tag!r}")
    if stage_label in ("stage3", "stage4", "stage5") and payload.get("direction") not in (
        None,
        direction,
    ):
        contract_errors.append(
            f"direction={payload.get('direction')!r}, expected {direction!r}"
        )
    if contract_errors:
        result["contract_errors"] = contract_errors

    error = payload.get("error")
    if isinstance(error, dict):
        attempts = error.get("scf_attempts")
        attempts = attempts if isinstance(attempts, list) else []
        result["error"] = {
            "type": error.get("type"),
            "message": error.get("message"),
            "traceback_tail": _text_tail(
                error.get("traceback"), traceback_tail_lines
            ),
            "scf_context": (
                dict(error["scf_context"])
                if isinstance(error.get("scf_context"), dict)
                else None
            ),
            "scf_attempt_count": len(attempts),
            "scf_attempts": attempts,
            "scf_last_attempt": attempts[-1] if attempts else None,
            "imaginary_frequency": (
                dict(error["imaginary_frequency"])
                if isinstance(error.get("imaginary_frequency"), dict)
                else None
            ),
        }
    return result


def _run_log_diagnostic(job_root: Path, max_tail_lines: int) -> Dict[str, Any]:
    """Scan a per-job log with bounded memory and retain its last stage/tail."""
    path = job_root / "run.log"
    result: Dict[str, Any] = {
        "path": str(path.resolve()),
        "exists": path.is_file(),
        "completed": False,
        "last_blocking_stage": None,
        "last_stage_marker": None,
        "tail": [],
    }
    if not path.is_file():
        return result
    tail: deque[str] = deque(maxlen=max(1, int(max_tail_lines)))
    marker_pattern = re.compile(r"\]\s+(stage[1245])(?:\s|$)")
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            # Bound pathological single log records as well as line count.
            tail.append(line[-4096:])
            marker = marker_pattern.search(line)
            if marker:
                result["last_blocking_stage"] = marker.group(1)
                result["last_stage_marker"] = line[-4096:]
            if re.search(r"\]\s+done\s*$", line):
                result["completed"] = True
    result["tail"] = list(tail)
    result["last_nonempty_line"] = next(
        (line for line in reversed(tail) if line.strip()), None
    )
    return result


def _failure_category(error_type: Any, message: Any, log_tail: Sequence[str]) -> str:
    # Prefer the structured exception over incidental text in the log tail.
    # A geomeTRIC max-step failure, for example, naturally has many preceding
    # ``SCF converged`` records; searching the concatenated log first used to
    # mislabel that geometry failure as ``scf_convergence``.
    primary = " ".join([str(error_type or ""), str(message or "")]).lower()
    text = " ".join([primary, *[str(line) for line in log_tail]]).lower()
    if any(
        token in text
        for token in (
            "out of memory",
            "outofmemory",
            "cuda_error_out_of_memory",
            "cublas_status_alloc_failed",
            "oom-kill",
            "sigkill",
            "killed",
        )
    ):
        return "resource_oom_or_kill"
    if "geometry optimization" in primary or "maxsteps" in primary:
        return "geometry_optimization"
    if "not stationary enough" in primary or (
        "gradient" in primary and ">" in primary
    ):
        return "nonstationary_geometry"
    if any(
        token in primary
        for token in (
            "imaginary-frequency",
            "imaginaryfrequencyerror",
            "negative mode",
            "non-positive-frequency hard gate",
            "strictly positive projected vibrational frequencies",
        )
    ):
        return "imaginary_frequency_gate"
    if "scfconvergenceerror" in primary or (
        "scf" in primary and ("converg" in primary or "max_cycle" in primary)
    ):
        return "scf_convergence"
    if "hessian" in primary or "frequency" in primary:
        return "hessian_or_frequency"
    if "fragment" in primary or "integrity" in primary:
        return "fragment_integrity"
    if "sha256" in primary or "stale" in primary or "mismatch" in primary:
        return "provenance_or_contract"
    # The log is only a fallback for an absent/opaque structured error.
    if "scf" in text and ("converg" in text or "max_cycle" in text):
        return "scf_convergence"
    if "hessian" in text or "frequency" in text:
        return "hessian_or_frequency"
    return "other_or_unclassified"


def _pipeline_failure_diagnostics(
    job_root: Optional[Path],
    tag: Optional[str],
    direction: str,
    collector_status: str,
    *,
    log_tail_lines: int = 24,
) -> Dict[str, Any]:
    """Expose the first blocking stage and evidence for failed/incomplete jobs."""
    empty: Dict[str, Any] = {
        "stage1_status": "not_locatable",
        "stage2_status": "not_locatable",
        "stage3_status": "not_locatable",
        "stage4_status": "not_locatable",
        "stage5_status": "not_locatable",
        "failure_stage": None,
        "failure_kind": None,
        "failure_category": None,
        "failure_error_type": None,
        "failure_error_message": None,
        "failure_result_json": None,
        "failure_scf_geometry_evaluation": None,
        "failure_scf_attempt_count": 0,
        "failure_scf_attempts": [],
        "failure_scf_last_attempt": None,
        "failure_state_label": None,
        "failure_min_frequency_cm1": None,
        "failure_imaginary_frequency_classification": None,
        "failure_frequency_gate_reason": None,
        "failure_frequency_diagnostic_json": None,
        "failure_frequency_diagnostic_npz": None,
        "failure_displaced_seed_xyz": [],
        "failure_source": None,
        "stage_diagnostics": {},
        "run_log_path": None,
        "run_log_completed": False,
        "run_log_tail": [],
    }
    if job_root is None or not tag:
        return empty

    stage_diagnostics = {
        stage: _stage_artifact_diagnostic(
            stage,
            path,
            expected_stage,
            tag,
            direction,
        )
        for stage, (path, expected_stage) in _blocking_stage_paths(
            job_root, tag, direction
        ).items()
    }
    stage3_diagnostic = _optional_stage3_diagnostic(job_root, tag, direction)
    stage_diagnostics["stage3"] = stage3_diagnostic
    log = _run_log_diagnostic(job_root, log_tail_lines)
    result = dict(empty)
    result.update(
        {
            f"{stage}_status": stage_diagnostics[stage]["artifact_status"]
            for stage in BLOCKING_STAGE_ORDER
        }
    )
    result["stage3_status"] = stage3_diagnostic["artifact_status"]
    result.update(
        {
            "stage_diagnostics": stage_diagnostics,
            "run_log_path": log["path"],
            "run_log_completed": log["completed"],
            "run_log_last_blocking_stage": log["last_blocking_stage"],
            "run_log_last_stage_marker": log["last_stage_marker"],
            "run_log_tail": log["tail"],
        }
    )

    selected_stage: Optional[str] = None
    last_log_stage = log.get("last_blocking_stage")
    if isinstance(last_log_stage, str):
        last_status = stage_diagnostics[last_log_stage]["artifact_status"]
        if last_status in ("failed", "unreadable_json", "invalid_json_root"):
            selected_stage = last_log_stage
        elif last_status == "missing" and not log.get("completed"):
            selected_stage = last_log_stage

    if selected_stage is None and collector_status != "success":
        for stage in BLOCKING_STAGE_ORDER:
            status = stage_diagnostics[stage]["artifact_status"]
            if status in ("failed", "unreadable_json", "invalid_json_root"):
                selected_stage = stage
                break
            if status == "missing":
                selected_stage = stage
                break

    if selected_stage is None:
        return result

    selected = stage_diagnostics[selected_stage]
    selected_status = selected["artifact_status"]
    error = selected.get("error") if isinstance(selected.get("error"), dict) else {}
    if selected_status == "failed":
        kind = "reported_failure"
        source = "stage_result_json"
        error_type = error.get("type")
        message = error.get("message")
    elif selected_status in ("unreadable_json", "invalid_json_root"):
        kind = "unreadable_result_json"
        source = "stage_result_json"
        error_type = error.get("type")
        message = error.get("message")
    else:
        kind = "missing_result_after_stage_started_or_upstream_block"
        source = "run_log" if log.get("exists") else "artifact_scan"
        error_type = "MissingStageArtifact"
        message = log.get("last_nonempty_line") or (
            f"Expected {selected_stage} result JSON is missing. Inspect run.log for "
            "an uncaught exception, SIGKILL/OOM, or an upstream-stage stop."
        )

    scf_context = error.get("scf_context")
    frequency = (
        error.get("imaginary_frequency")
        if isinstance(error.get("imaginary_frequency"), dict)
        else {}
    )
    nonpositive_frequencies = frequency.get("nonpositive_frequencies_cm1")
    if not isinstance(nonpositive_frequencies, list):
        nonpositive_frequencies = frequency.get("negative_frequencies_cm1")
    if not isinstance(nonpositive_frequencies, list):
        nonpositive_frequencies = []
    numeric_nonpositive_frequencies = _finite_numeric_list(
        nonpositive_frequencies
    )
    displaced_seed_xyz = frequency.get("displaced_seed_xyz")
    if not isinstance(displaced_seed_xyz, list):
        displaced_seed_xyz = []
    result.update(
        {
            "failure_stage": selected_stage,
            "failure_kind": kind,
            "failure_category": _failure_category(
                error_type, message, log.get("tail", [])
            ),
            "failure_error_type": error_type,
            "failure_error_message": message,
            "failure_result_json": (
                selected["path"] if selected.get("exists") else None
            ),
            "failure_scf_geometry_evaluation": (
                scf_context.get("geometry_evaluation")
                if isinstance(scf_context, dict)
                else None
            ),
            "failure_scf_attempt_count": int(error.get("scf_attempt_count") or 0),
            "failure_scf_attempts": list(error.get("scf_attempts") or []),
            "failure_scf_last_attempt": error.get("scf_last_attempt"),
            "failure_state_label": frequency.get("state_label"),
            "failure_min_frequency_cm1": (
                min(numeric_nonpositive_frequencies)
                if numeric_nonpositive_frequencies
                else None
            ),
            "failure_imaginary_frequency_classification": frequency.get(
                "classification"
            ),
            "failure_frequency_gate_reason": frequency.get("gate_reason"),
            "failure_frequency_diagnostic_json": frequency.get(
                "diagnostic_json_path"
            ),
            "failure_frequency_diagnostic_npz": frequency.get(
                "diagnostic_npz_path"
            ),
            "failure_displaced_seed_xyz": list(displaced_seed_xyz),
            "failure_source": source,
        }
    )
    blocker_seen = False
    for stage in BLOCKING_STAGE_ORDER:
        if stage == selected_stage:
            blocker_seen = True
            continue
        if blocker_seen and stage_diagnostics[stage]["artifact_status"] == "missing":
            stage_diagnostics[stage]["blocked_by"] = selected_stage
    return result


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
        "radical_analysis_error": None,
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
    try:
        stage4_data = _load_json(stage4_path) if stage4_path else None
    except Exception as exc:
        fields["radical_analysis_status"] = "stage4_unreadable"
        fields["radical_assignment_reason"] = (
            f"Cannot read stage-4 JSON: {type(exc).__name__}: {exc}"
        )
        return fields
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
    # stage 4 without request metadata, may consume its branch-bound artifact.
    # This ordering prevents stale JSON from overriding failed/not-requested/
    # skipped state in the authoritative stage-4 result.
    radical_path = _radical_json_path(
        job_root, tag, direction, stage4_path, stage4_data
    )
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

    try:
        analysis = _load_json(radical_path)
    except Exception as exc:
        fields["radical_analysis_status"] = "unreadable_artifact"
        fields["radical_assignment_reason"] = (
            f"Cannot read radical-analysis JSON: {type(exc).__name__}: {exc}"
        )
        fields["radical_analysis_json"] = str(radical_path)
        return fields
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


def _safe_radical_analysis_fields(
    job_root: Optional[Path], tag: Optional[str], direction: str
) -> Dict[str, Any]:
    """Isolate a malformed optional radical artifact to its conformer row."""

    try:
        return _radical_analysis_fields(job_root, tag, direction)
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        fields = _radical_analysis_fields(None, None, direction)
        message = f"{type(exc).__name__}: {exc}"
        fields.update(
            {
                "radical_analysis_status": "invalid_artifact",
                "radical_analysis_error": message,
                "radical_assignment_reason": (
                    "Radical-analysis artifact failed its contract: " + message
                ),
            }
        )
        return fields


def _method_payload_signature(method: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(method), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _physical_method_payload(method: Mapping[str, Any]) -> Dict[str, Any]:
    """Return Hamiltonian/numerical-accuracy settings without retry controls."""

    return {
        str(key): value
        for key, value in method.items()
        if str(key) not in WORKFLOW_ONLY_METHOD_FIELDS
    }


def _method_identity_contract(
    data: Mapping[str, Any],
    *,
    tag: str,
    method_key: str,
    signature_key: str,
    label: str,
) -> Dict[str, Any]:
    method = data.get(method_key)
    raw_signature = data.get(signature_key)
    if not isinstance(method, Mapping):
        raise ValueError(f"Successful result {tag} lacks {label} method payload")
    if not isinstance(raw_signature, str) or not raw_signature:
        raise ValueError(f"Successful result {tag} lacks {label} raw method signature")
    try:
        calculated_raw_signature = _method_payload_signature(method)
        physical_method = _physical_method_payload(method)
        physical_signature = _method_payload_signature(physical_method)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Successful result {tag} has non-canonical {label} method payload"
        ) from exc
    if raw_signature != calculated_raw_signature:
        raise ValueError(
            f"Successful result {tag} {label} raw method signature does not match "
            f"its method payload"
        )
    return {
        "raw_signature": raw_signature,
        "physical_signature": physical_signature,
        "physical_method": physical_method,
    }


def _thermal_protocol_identity_contract(
    data: Mapping[str, Any], *, tag: str
) -> Dict[str, Any]:
    """Canonicalize the Stage-5 thermochemistry/Hessian protocol.

    This is deliberately a reviewed allow-list of scientific protocol fields.
    Geometry/SCF retry controls are not part of this identity, while pressure,
    qRRHO, frequency scaling, and Hessian acceptance/capability policy are.
    """

    thermal_model = data.get("thermal_model")
    if thermal_model not in {"rrho", "qrrho", "both"}:
        raise ValueError(
            f"Successful result {tag} has invalid thermal_model={thermal_model!r}"
        )
    thermal_phase = data.get("thermal_phase")
    hessian_mode = data.get("hessian_mode")
    hessian_policy_id = data.get("hessian_policy_id")
    reference_profile_signature = data.get("reference_profile_signature")
    for label, value in (
        ("thermal_phase", thermal_phase),
        ("hessian_mode", hessian_mode),
        ("hessian_policy_id", hessian_policy_id),
        ("reference_profile_signature", reference_profile_signature),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Successful result {tag} lacks non-empty {label}")

    qrrho = data.get("thermal_qrrho")
    if not isinstance(qrrho, Mapping) or not qrrho:
        raise ValueError(f"Successful result {tag} lacks thermal_qrrho policy")
    profile = data.get("reference_profile")
    if not isinstance(profile, Mapping):
        raise ValueError(f"Successful result {tag} lacks embedded reference_profile")
    try:
        calculated_profile_signature = _method_payload_signature(profile)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Successful result {tag} has non-canonical reference_profile"
        ) from exc
    if calculated_profile_signature != reference_profile_signature:
        raise ValueError(
            f"Successful result {tag} reference_profile_signature does not match "
            "its embedded profile"
        )
    if profile.get("thermal_qrrho") != qrrho:
        raise ValueError(
            f"Successful result {tag} thermal_qrrho differs from reference_profile"
        )
    applicability = profile.get("applicability")
    if not isinstance(applicability, Mapping):
        raise ValueError(
            f"Successful result {tag} reference_profile lacks applicability"
        )
    calibration_applicability = dict(applicability)
    calibration_applicability.pop("temperature_K", None)
    calibration_applicability.pop("pressure_Pa", None)
    calibration_profile = {
        key: profile.get(key)
        for key in (
            "schema_version",
            "calibration_mode",
            "electron_count",
            "reference_electrode",
        )
    }
    calibration_profile["applicability"] = calibration_applicability
    if any(value is None for value in calibration_profile.values()):
        raise ValueError(
            f"Successful result {tag} reference_profile lacks calibration identity"
        )
    try:
        calibration_profile_signature = _method_payload_signature(
            calibration_profile
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Successful result {tag} has non-canonical calibration profile"
        ) from exc

    numeric_fields = {
        key: _numeric(data.get(key), key, tag)
        for key in (
            "temperature_K",
            "pressure_Pa",
            "frequency_scale_factor",
            "max_center_gradient_au",
            "max_hessian_antisymmetry",
        )
    }
    for key in (
        "temperature_K",
        "pressure_Pa",
        "frequency_scale_factor",
        "max_center_gradient_au",
        "max_hessian_antisymmetry",
    ):
        if numeric_fields[key] <= 0.0:
            raise ValueError(f"Successful result {tag} requires positive {key}")
    qrrho_scale = _numeric(
        qrrho.get("frequency_scale_factor"),
        "thermal_qrrho.frequency_scale_factor",
        tag,
    )
    if qrrho_scale != numeric_fields["frequency_scale_factor"]:
        raise ValueError(
            f"Successful result {tag} frequency_scale_factor differs from "
            "thermal_qrrho policy"
        )
    for key in ("temperature_K", "pressure_Pa"):
        profile_value = _numeric(
            applicability.get(key), f"reference_profile.applicability.{key}", tag
        )
        if profile_value != numeric_fields[key]:
            raise ValueError(
                f"Successful result {tag} {key} differs from reference_profile"
            )

    policy_flags: Dict[str, bool] = {}
    for key, required in (
        ("project_numerical_hessian_allowed", False),
        ("backend_internal_component_finite_difference_allowed", True),
    ):
        value = data.get(key)
        if not isinstance(value, bool):
            raise ValueError(f"Successful result {tag} lacks boolean {key}")
        if value is not required:
            raise ValueError(
                f"Successful result {tag} has unsupported {key}={value!r}"
            )
        policy_flags[key] = value
    fragmented_override = data.get("fragmented_target_override_used")
    if not isinstance(fragmented_override, bool):
        raise ValueError(
            f"Successful result {tag} lacks boolean fragmented_target_override_used"
        )
    policy_flags["fragmented_target_override_used"] = fragmented_override

    payload = {
        "thermal_protocol_identity_schema_version": 1,
        "thermal_phase": thermal_phase,
        "thermal_model": thermal_model,
        **numeric_fields,
        "thermal_qrrho": dict(qrrho),
        "reference_profile_signature": reference_profile_signature,
        "hessian_mode": hessian_mode,
        "hessian_policy_id": hessian_policy_id,
        **policy_flags,
    }
    try:
        signature = _method_payload_signature(payload)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Successful result {tag} has non-canonical thermal protocol"
        ) from exc
    return {
        "payload": payload,
        "signature": signature,
        "calibration_profile_identity": calibration_profile,
        "calibration_profile_signature": calibration_profile_signature,
    }


def _calibration_contract(data: Mapping[str, Any]) -> Dict[str, Any]:
    calibration = data.get("reference_electrode_calibration")
    if not isinstance(calibration, Mapping):
        raise ValueError(f"Successful stage-5 result {data.get('tag')} lacks calibration")
    tag = str(data.get("tag"))
    high_level = _method_identity_contract(
        data,
        tag=tag,
        method_key="high_level_method",
        signature_key="high_level_method_signature",
        label="high-level",
    )
    thermal = _method_identity_contract(
        data,
        tag=tag,
        method_key="thermal_method",
        signature_key="thermal_method_signature",
        label="thermal",
    )
    thermal_protocol = _thermal_protocol_identity_contract(data, tag=tag)

    # Stage 5 deliberately repeats the calibration identity beside the signed
    # embedded reference profile.  Treat those repeated fields as cross-checks,
    # not as independent inputs: otherwise a uniformly tampered multiplier,
    # electron count, or reference potential could pass collection and silently
    # change every reported voltage.
    profile = data.get("reference_profile")
    if not isinstance(profile, Mapping):  # established by the protocol validator
        raise ValueError(f"Successful result {tag} lacks embedded reference_profile")
    profile_reference = profile.get("reference_electrode")
    if not isinstance(profile_reference, Mapping):
        raise ValueError(
            f"Successful result {tag} reference_profile lacks reference_electrode"
        )

    direction = data.get("direction")
    expected_multiplier_by_direction = {"reduction": -1.0, "oxidation": 1.0}
    if direction not in expected_multiplier_by_direction:
        raise ValueError(f"Successful result {tag} has invalid direction={direction!r}")
    reaction_definition = data.get("reaction_definition")
    if reaction_definition != "target_minus_reference":
        raise ValueError(
            f"Successful result {tag} has invalid reaction_definition="
            f"{reaction_definition!r}"
        )
    for key, expected in (
        ("direction", direction),
        ("reaction_definition", reaction_definition),
    ):
        if calibration.get(key) != expected:
            raise ValueError(
                f"Successful result {tag} calibration {key} does not match "
                f"top-level {key}"
            )

    direction_multiplier = _numeric(
        calibration.get("direction_multiplier"), "direction_multiplier", tag
    )
    expected_multiplier = expected_multiplier_by_direction[str(direction)]
    if direction_multiplier != expected_multiplier:
        raise ValueError(
            f"Successful result {tag} direction_multiplier must be "
            f"{expected_multiplier:+.1f} for {direction}"
        )

    profile_electron_count = profile.get("electron_count")
    calibration_electron_count = calibration.get("electron_count")
    for label, value in (
        ("reference_profile.electron_count", profile_electron_count),
        ("reference_electrode_calibration.electron_count", calibration_electron_count),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value != 1:
            raise ValueError(
                f"Successful result {tag} {label} must be the producer-supported "
                "one-electron integer 1"
            )
    if calibration_electron_count != profile_electron_count:
        raise ValueError(
            f"Successful result {tag} calibration electron_count does not match "
            "reference_profile"
        )

    profile_absolute_potential = _numeric(
        profile_reference.get("absolute_potential_V"),
        "reference_profile.reference_electrode.absolute_potential_V",
        tag,
    )
    calibration_absolute_potential = _numeric(
        calibration.get("absolute_reference_potential_V"),
        "absolute_reference_potential_V",
        tag,
    )
    if calibration_absolute_potential != profile_absolute_potential:
        raise ValueError(
            f"Successful result {tag} calibration absolute_reference_potential_V "
            "does not match reference_profile"
        )

    calibration_identity_fields = (
        ("reference_profile_id", profile.get("profile_id")),
        ("reference_electrode_label", profile_reference.get("label")),
        ("potential_zero", profile_reference.get("potential_zero")),
    )
    for key, expected in calibration_identity_fields:
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError(
                f"Successful result {tag} reference_profile lacks non-empty {key} identity"
            )
        if calibration.get(key) != expected:
            raise ValueError(
                f"Successful result {tag} calibration {key} does not match "
                "reference_profile"
            )
    if profile_reference.get("potential_zero") != "electron_at_rest_in_vacuum":
        raise ValueError(
            f"Successful result {tag} calibration potential_zero must be "
            "'electron_at_rest_in_vacuum'"
        )
    equation_id = calibration.get("equation_id")
    if equation_id != "target_minus_reference_delta_g_to_vs_reference_v1":
        raise ValueError(
            f"Successful result {tag} calibration equation_id does not match the "
            "production redox-reference equation"
        )

    contract = {
        "direction": direction,
        "reaction_definition": reaction_definition,
        "temperature_K": data.get("temperature_K"),
        "pressure_Pa": thermal_protocol["payload"]["pressure_Pa"],
        "thermal_phase": data.get("thermal_phase"),
        "phase": data.get("phase"),
        "physical_high_level_method_signature": high_level["physical_signature"],
        "physical_thermal_method_signature": thermal["physical_signature"],
        "raw_high_level_method_signature": high_level["raw_signature"],
        "raw_thermal_method_signature": thermal["raw_signature"],
        "thermal_protocol_signature": thermal_protocol["signature"],
        "thermal_protocol_identity": thermal_protocol["payload"],
        "calibration_profile_signature": thermal_protocol[
            "calibration_profile_signature"
        ],
        "calibration_profile_identity": thermal_protocol[
            "calibration_profile_identity"
        ],
        "reference_profile_signature": data.get("reference_profile_signature"),
        "equation_id": equation_id,
        "direction_multiplier": direction_multiplier,
        "electron_count": calibration_electron_count,
        "absolute_reference_potential_V": calibration_absolute_potential,
    }
    required = (
        "direction",
        "reaction_definition",
        "temperature_K",
        "pressure_Pa",
        "thermal_phase",
        "phase",
        "physical_high_level_method_signature",
        "physical_thermal_method_signature",
        "raw_high_level_method_signature",
        "raw_thermal_method_signature",
        "thermal_protocol_signature",
        "thermal_protocol_identity",
        "calibration_profile_signature",
        "calibration_profile_identity",
        "reference_profile_signature",
        "equation_id",
        "direction_multiplier",
        "electron_count",
        "absolute_reference_potential_V",
    )
    missing = [key for key in required if contract.get(key) is None]
    if missing:
        raise ValueError(
            f"Successful stage-5 result {data.get('tag')} has incomplete "
            f"calibration contract: {missing}"
        )
    contract["temperature_K"] = _numeric(
        contract["temperature_K"], "temperature_K", tag
    )
    contract["pressure_Pa"] = _numeric(
        contract["pressure_Pa"], "pressure_Pa", tag
    )
    contract["direction_multiplier"] = _numeric(
        contract["direction_multiplier"], "direction_multiplier", tag
    )
    contract["absolute_reference_potential_V"] = _numeric(
        contract["absolute_reference_potential_V"],
        "absolute_reference_potential_V",
        tag,
    )
    electron_count = contract["electron_count"]
    if (
        isinstance(electron_count, bool)
        or not isinstance(electron_count, int)
        or electron_count <= 0
    ):
        raise ValueError(
            f"Successful result {tag} has invalid positive-integer electron_count"
        )
    return contract


def _validated_common_contract(
    n: int, tagged_results: Sequence[Tuple[str, Mapping[str, Any]]]
) -> Dict[str, Any]:
    first_tag, first_data = tagged_results[0]
    contract = _calibration_contract(first_data)
    comparison_fields = (
        "direction",
        "reaction_definition",
        "temperature_K",
        "pressure_Pa",
        "thermal_phase",
        "phase",
        "physical_high_level_method_signature",
        "physical_thermal_method_signature",
        "thermal_protocol_signature",
        "reference_profile_signature",
        "calibration_profile_signature",
        "equation_id",
        "direction_multiplier",
        "electron_count",
        "absolute_reference_potential_V",
    )
    missing = [key for key in comparison_fields if contract.get(key) is None]
    if missing:
        raise ValueError(f"n={n} result {first_tag} has incomplete contract: {missing}")
    raw_by_tag = {
        first_tag: {
            "high_level_method_signature": contract[
                "raw_high_level_method_signature"
            ],
            "thermal_method_signature": contract["raw_thermal_method_signature"],
        }
    }
    for tag, data in tagged_results[1:]:
        candidate = _calibration_contract(data)
        differing = sorted(
            key
            for key in comparison_fields
            if contract[key] != candidate.get(key)
        )
        if differing:
            raise ValueError(
                f"Cannot combine n={n} conformers with different contracts; "
                f"{first_tag} vs {tag}, differing fields={differing}"
            )
        raw_by_tag[tag] = {
            "high_level_method_signature": candidate[
                "raw_high_level_method_signature"
            ],
            "thermal_method_signature": candidate[
                "raw_thermal_method_signature"
            ],
        }

    raw_high = sorted(
        {value["high_level_method_signature"] for value in raw_by_tag.values()}
    )
    raw_thermal = sorted(
        {value["thermal_method_signature"] for value in raw_by_tag.values()}
    )
    common = {key: contract[key] for key in comparison_fields}
    common.update(
        {
            # Existing unqualified aliases retain their Stage-5/raw meaning.
            # A retry-only difference makes the alias non-uniform (null) while
            # the explicit physical_* identities can still be equal.
            "high_level_method_signature": (
                raw_high[0] if len(raw_high) == 1 else None
            ),
            "thermal_method_signature": (
                raw_thermal[0] if len(raw_thermal) == 1 else None
            ),
            "thermal_protocol_identity": contract["thermal_protocol_identity"],
            "calibration_profile_identity": contract[
                "calibration_profile_identity"
            ],
            "method_signature_semantics": "physical_method_retry_controls_excluded",
            "workflow_only_method_fields_excluded": sorted(
                WORKFLOW_ONLY_METHOD_FIELDS
            ),
            "raw_high_level_method_signatures": raw_high,
            "raw_thermal_method_signatures": raw_thermal,
            "raw_method_signatures_by_tag": raw_by_tag,
            "raw_method_signatures_uniform_within_n": {
                "high_level": len(raw_high) == 1,
                "thermal": len(raw_thermal) == 1,
            },
        }
    )
    return common


def _validated_collection_contract(
    successful_by_n: Mapping[int, Sequence[Tuple[str, Mapping[str, Any]]]],
) -> Dict[str, Any]:
    """Validate only the contract fields that are genuinely common across ``n``.

    State energies are combined across conformers *within* one cluster size, so
    each ``n`` must retain one complete method/calibration contract.  Energies
    from different cluster sizes are never subtracted or pooled, however.  A
    method-signature change between ``n`` values is therefore reported as a
    cross-size comparability warning rather than making result collection fail
    before the CSV/PNG renderer can run.
    """

    per_n = {
        int(n): _validated_common_contract(int(n), tagged_results)
        for n, tagged_results in sorted(successful_by_n.items())
        if tagged_results
    }
    if not per_n:
        raise ValueError("Cannot build a collection contract without successful results")

    shared_fields = (
        "direction",
        "reaction_definition",
        "temperature_K",
        "pressure_Pa",
        "thermal_phase",
        "phase",
        "calibration_profile_signature",
        "equation_id",
        "direction_multiplier",
        "electron_count",
        "absolute_reference_potential_V",
    )
    first_n = min(per_n)
    shared = {key: per_n[first_n][key] for key in shared_fields}
    for n, contract in per_n.items():
        differing = [key for key in shared_fields if contract.get(key) != shared[key]]
        if differing:
            raise ValueError(
                "Cannot compare per-n summaries with different calibration/thermal "
                f"contracts; n={first_n} vs n={n}, differing fields={sorted(differing)}"
            )

    physical_high_by_n = {
        str(n): contract["physical_high_level_method_signature"]
        for n, contract in per_n.items()
    }
    physical_thermal_by_n = {
        str(n): contract["physical_thermal_method_signature"]
        for n, contract in per_n.items()
    }
    thermal_protocol_by_n = {
        str(n): contract["thermal_protocol_signature"]
        for n, contract in per_n.items()
    }
    thermal_protocol_identity_by_n = {
        str(n): contract["thermal_protocol_identity"]
        for n, contract in per_n.items()
    }
    reference_profile_by_n = {
        str(n): contract["reference_profile_signature"]
        for n, contract in per_n.items()
    }
    raw_high_by_n = {
        str(n): list(contract["raw_high_level_method_signatures"])
        for n, contract in per_n.items()
    }
    raw_thermal_by_n = {
        str(n): list(contract["raw_thermal_method_signatures"])
        for n, contract in per_n.items()
    }
    raw_high_values = {
        signature for signatures in raw_high_by_n.values() for signature in signatures
    }
    raw_thermal_values = {
        signature
        for signatures in raw_thermal_by_n.values()
        for signature in signatures
    }
    raw_high_uniform = len(raw_high_values) == 1
    raw_thermal_uniform = len(raw_thermal_values) == 1
    physical_high_uniform = len(set(physical_high_by_n.values())) == 1
    physical_thermal_uniform = len(set(physical_thermal_by_n.values())) == 1
    physical_methods_uniform = physical_high_uniform and physical_thermal_uniform
    thermal_protocol_uniform = len(set(thermal_protocol_by_n.values())) == 1
    reference_profile_uniform = len(set(reference_profile_by_n.values())) == 1
    warnings: list[str] = []
    if not physical_methods_uniform:
        warnings.append(
            "physical method signatures differ across cluster sizes; per-n minima "
            "remain valid, but the n-series is not a same-method cluster-size comparison"
        )
    if not thermal_protocol_uniform:
        warnings.append(
            "thermal protocol signatures differ across cluster sizes; per-n minima "
            "remain valid, but the n-series is not a same-thermochemistry-protocol "
            "cluster-size comparison"
        )

    if physical_methods_uniform and thermal_protocol_uniform:
        cross_n_status = "same_physical_methods_and_thermal_protocol"
    elif not physical_methods_uniform and not thermal_protocol_uniform:
        cross_n_status = (
            "physical_method_and_thermal_protocol_mismatch_reported_"
            "no_cross_n_energy_combination"
        )
    elif not physical_methods_uniform:
        cross_n_status = (
            "physical_method_mismatch_reported_no_cross_n_energy_combination"
        )
    else:
        cross_n_status = (
            "thermal_protocol_mismatch_reported_no_cross_n_energy_combination"
        )

    return {
        **shared,
        "aggregation_scope": "independent_state_minima_within_each_n_only",
        "cross_n_energy_combination_performed": False,
        "method_signature_semantics": "physical_method_retry_controls_excluded",
        "per_n_contracts": {str(n): contract for n, contract in per_n.items()},
        "high_level_method_signature": (
            next(iter(raw_high_values)) if raw_high_uniform else None
        ),
        "thermal_method_signature": (
            next(iter(raw_thermal_values)) if raw_thermal_uniform else None
        ),
        "high_level_method_signatures_by_n": {
            str(n): contract["high_level_method_signature"]
            for n, contract in per_n.items()
        },
        "thermal_method_signatures_by_n": {
            str(n): contract["thermal_method_signature"]
            for n, contract in per_n.items()
        },
        "physical_high_level_method_signature": (
            next(iter(physical_high_by_n.values()))
            if physical_high_uniform
            else None
        ),
        "physical_thermal_method_signature": (
            next(iter(physical_thermal_by_n.values()))
            if physical_thermal_uniform
            else None
        ),
        "physical_high_level_method_signatures_by_n": physical_high_by_n,
        "physical_thermal_method_signatures_by_n": physical_thermal_by_n,
        "raw_high_level_method_signatures_by_n": raw_high_by_n,
        "raw_thermal_method_signatures_by_n": raw_thermal_by_n,
        "method_signature_uniformity_across_n": {
            "high_level": raw_high_uniform,
            "thermal": raw_thermal_uniform,
        },
        "physical_method_signature_uniformity_across_n": {
            "high_level": physical_high_uniform,
            "thermal": physical_thermal_uniform,
        },
        "thermal_protocol_signature": (
            next(iter(thermal_protocol_by_n.values()))
            if thermal_protocol_uniform
            else None
        ),
        "thermal_protocol_signatures_by_n": thermal_protocol_by_n,
        "thermal_protocol_identities_by_n": thermal_protocol_identity_by_n,
        "thermal_protocol_uniformity_across_n": thermal_protocol_uniform,
        "reference_profile_signature": (
            next(iter(reference_profile_by_n.values()))
            if reference_profile_uniform
            else None
        ),
        "reference_profile_signatures_by_n": reference_profile_by_n,
        "reference_profile_uniformity_across_n": reference_profile_uniform,
        "cross_n_comparison_status": cross_n_status,
        "warnings": warnings,
    }


def _collection_comparability_diagnostic(
    collection_contract: Optional[Mapping[str, Any]],
    collection_contract_error: Optional[str],
    *,
    has_successful_results: bool,
) -> Dict[str, Any]:
    """Build stable flat/structured fields for console and summary renderers."""

    if collection_contract_error:
        return {
            "status": "error",
            "message": collection_contract_error,
            "cross_n_comparison_status": "invalid_collection_contract",
            "warnings": [],
            "error": collection_contract_error,
            "aggregation_scope": None,
            "cross_n_energy_combination_performed": False,
        }
    if not has_successful_results or collection_contract is None:
        return {
            "status": "not_applicable",
            "message": "No successful Stage-5 results are available for aggregation.",
            "cross_n_comparison_status": "not_applicable_no_successful_results",
            "warnings": [],
            "error": None,
            "aggregation_scope": None,
            "cross_n_energy_combination_performed": False,
        }
    raw_warnings = collection_contract.get("warnings")
    warnings = [str(value) for value in raw_warnings] if isinstance(
        raw_warnings, list
    ) else []
    status = "warning" if warnings else "valid"
    message = "; ".join(warnings) if warnings else (
        "All successful per-n aggregation contracts are valid."
    )
    return {
        "status": status,
        "message": message,
        "cross_n_comparison_status": collection_contract.get(
            "cross_n_comparison_status"
        ),
        "warnings": warnings,
        "error": None,
        "aggregation_scope": collection_contract.get("aggregation_scope"),
        "cross_n_energy_combination_performed": bool(
            collection_contract.get("cross_n_energy_combination_performed", False)
        ),
    }


def _annotate_collection_comparability(
    rows: Sequence[Dict[str, Any]], diagnostic: Mapping[str, Any]
) -> None:
    """Expose global comparability without overwriting each calculation status."""

    for row in rows:
        row["collection_comparability_status"] = diagnostic.get("status")
        row["collection_comparability_message"] = diagnostic.get("message")
        row["cross_n_comparison_status"] = diagnostic.get(
            "cross_n_comparison_status"
        )


def _summary_payload(
    *,
    collection_contract: Optional[Mapping[str, Any]],
    collection_contract_error: Optional[str],
    collection_comparability: Mapping[str, Any],
    conformer_results: Sequence[Mapping[str, Any]],
    sampled_state_minima: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "collection_contract": (
            dict(collection_contract) if collection_contract is not None else None
        ),
        "collection_contract_error": collection_contract_error,
        "collection_comparability": dict(collection_comparability),
        "conformer_results": [dict(row) for row in conformer_results],
        "sampled_state_minima": [dict(row) for row in sampled_state_minima],
    }


def _numeric(value: Any, label: str, tag: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Successful result {tag} lacks numeric {label}")
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Successful result {tag} has invalid numeric {label}"
        ) from exc
    if not math.isfinite(numeric):
        raise ValueError(f"Successful result {tag} has non-finite numeric {label}")
    return numeric


def _stage5_row_observables(data: Mapping[str, Any], tag: str) -> Dict[str, Any]:
    """Validate and extract one successful Stage-5 row without crashing collection."""

    calibration = _calibration_contract(data)
    calibration_block = data.get("reference_electrode_calibration")
    assert isinstance(calibration_block, Mapping)  # established above
    potentials = calibration_block.get("electrode_potential_V_by_model")
    if potentials is None:
        potentials = data.get("electrode_potential_V_by_model")
    if potentials is None:
        potentials = {}
    if not isinstance(potentials, Mapping):
        raise ValueError(
            f"Successful result {tag} has invalid electrode_potential_V_by_model"
        )

    normalized_potentials: Dict[str, Optional[float]] = {}
    for model in ("rrho", "qrrho"):
        value = potentials.get(model)
        normalized_potentials[model] = (
            None if value is None else _numeric(value, f"{model} electrode potential", tag)
        )

    components = data.get("state_gibbs_components")
    if not isinstance(components, Mapping):
        raise ValueError(
            f"Successful result {tag} lacks a state_gibbs_components object"
        )
    requested_model = data.get("thermal_model")
    present_models = tuple(
        model for model in ("rrho", "qrrho") if model in components
    )
    if requested_model == "both":
        requested_models = ("rrho", "qrrho")
    elif requested_model in {"rrho", "qrrho"}:
        requested_models = (str(requested_model),)
    elif requested_model is None:
        # Backward-compatible fixtures/results predate the explicit field.  In
        # that case validate every model claimed by the payload; absence of all
        # models is still invalid for a successful thermochemistry stage.
        requested_models = ()
    else:
        raise ValueError(
            f"Successful result {tag} has invalid thermal_model={requested_model!r}"
        )
    required_models = tuple(
        model
        for model in ("rrho", "qrrho")
        if model in requested_models or model in present_models
    )
    if not required_models:
        raise ValueError(f"Successful result {tag} has no thermal Gibbs model")
    for model in required_models:
        model_components = components.get(model)
        if not isinstance(model_components, Mapping):
            raise ValueError(
                f"Successful result {tag} lacks requested {model} Gibbs components"
            )
        _numeric(
            model_components.get("reference_gibbs_hartree"),
            f"{model} reference_gibbs_hartree",
            tag,
        )
        _numeric(
            model_components.get("target_gibbs_hartree"),
            f"{model} target_gibbs_hartree",
            tag,
        )

    reference_energy = _numeric(
        data.get("high_level_reference_energy_hartree"),
        "high_level_reference_energy_hartree",
        tag,
    )
    target_energy = _numeric(
        data.get("high_level_target_energy_hartree"),
        "high_level_target_energy_hartree",
        tag,
    )
    electronic_delta_ev = (target_energy - reference_energy) * HARTREE_TO_EV
    electronic_potential = (
        calibration["direction_multiplier"]
        * electronic_delta_ev
        / calibration["electron_count"]
        - calibration["absolute_reference_potential_V"]
    )
    if not math.isfinite(electronic_potential):
        raise ValueError(
            f"Successful result {tag} produced a non-finite electronic potential"
        )
    return {
        "computed_V_vs_Li_electronic": electronic_potential,
        "computed_V_vs_Li_rrho": normalized_potentials["rrho"],
        "computed_V_vs_Li_qrrho": normalized_potentials["qrrho"],
        "validated_thermal_models": list(required_models),
    }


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
    incomplete_frequency_tags = sorted(
        tag
        for tag, data in tagged_results
        if isinstance(data.get("_collector_frequency_recovery"), Mapping)
        and data["_collector_frequency_recovery"].get("minimum_not_guaranteed")
        is True
    )
    partial_sign_tags = sorted(
        tag
        for tag, data in tagged_results
        if isinstance(data.get("_collector_frequency_recovery"), Mapping)
        and data["_collector_frequency_recovery"].get("partial_sign_success") is True
    )
    sign_outcomes_by_tag = {
        tag: dict(data["_collector_frequency_recovery"]["sign_outcomes"])
        for tag, data in tagged_results
        if isinstance(data.get("_collector_frequency_recovery"), Mapping)
        and isinstance(
            data["_collector_frequency_recovery"].get("sign_outcomes"), Mapping
        )
    }
    linked_hessian_cycle_limit_by_tag = {
        tag: data["_collector_frequency_recovery"]["linked_hessian_cycle_limit"]
        for tag, data in tagged_results
        if isinstance(data.get("_collector_frequency_recovery"), Mapping)
        and isinstance(
            data["_collector_frequency_recovery"].get(
                "linked_hessian_cycle_limit"
            ),
            int,
        )
        and not isinstance(
            data["_collector_frequency_recovery"].get(
                "linked_hessian_cycle_limit"
            ),
            bool,
        )
    }
    linked_hessian_cycles_used_by_tag = {
        tag: data["_collector_frequency_recovery"]["linked_hessian_cycles_used"]
        for tag, data in tagged_results
        if isinstance(data.get("_collector_frequency_recovery"), Mapping)
        and isinstance(
            data["_collector_frequency_recovery"].get(
                "linked_hessian_cycles_used"
            ),
            int,
        )
        and not isinstance(
            data["_collector_frequency_recovery"].get(
                "linked_hessian_cycles_used"
            ),
            bool,
        )
    }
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
        "sampled_minimum_not_guaranteed": (
            len(tagged_results) != expected_count or bool(incomplete_frequency_tags)
        ),
        "frequency_recovery_minimum_not_guaranteed": bool(
            incomplete_frequency_tags
        ),
        "incomplete_frequency_recovery_tags": incomplete_frequency_tags,
        "partial_sign_frequency_recovery_tags": partial_sign_tags,
        "frequency_recovery_sign_outcomes_by_tag": sign_outcomes_by_tag,
        "frequency_recovery_linked_hessian_cycle_limit_by_tag": (
            linked_hessian_cycle_limit_by_tag
        ),
        "frequency_recovery_linked_hessian_cycles_used_by_tag": (
            linked_hessian_cycles_used_by_tag
        ),
        "contract": contract,
        "models": models,
        "computed_V_vs_Li_electronic": models["electronic"]["electrode_potential_V"],
        "electronic_reference_selected_tag": models["electronic"][
            "reference_selected_tag"
        ],
        "electronic_target_selected_tag": models["electronic"][
            "target_selected_tag"
        ],
    }
    for thermal_model in ("rrho", "qrrho"):
        if thermal_model in models:
            summary[f"computed_V_vs_Li_{thermal_model}"] = models[thermal_model][
                "electrode_potential_V"
            ]
    warnings: list[str] = []
    if len(tagged_results) != expected_count:
        warnings.append("not_all_expected_conformers_succeeded")
    if incomplete_frequency_tags:
        warnings.append("one_or_more_frequency_recoveries_lack_two_sign_minimum_comparison")
    if warnings:
        summary["warning"] = "sampled_minimum_not_guaranteed"
        summary["warnings"] = warnings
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
    parser.add_argument(
        "--direction",
        choices=("reduction", "oxidation"),
        default="reduction",
    )
    parser.add_argument("--n-values", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument(
        "--diagnostic-log-tail-lines",
        type=int,
        default=24,
        help="Bounded per-job run.log tail stored in output JSON (default: 24 lines).",
    )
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
                "direction": args.direction,
                "conformer": (
                    _conformer_label(stage5_json)
                    if stage5_json
                    else _conformer_label_from_tag(expected_tag or "")
                ),
                "tag": expected_tag,
                "case_id": _benchmark_case_id(n, args.direction),
            }
            job_root = _job_root_for_result(
                project_root, n, expected_job, stage5_json
            )
            pointer_tag = str(
                expected_tag
                or (_tag_from_stage5_path(stage5_json) if stage5_json else "")
            )
            pointer_safety = (
                _authenticated_active_pointer_safety(
                    job_root, pointer_tag, args.direction
                )
                if job_root is not None
                else {}
            )
            row["frequency_recovery"] = pointer_safety or None
            row["frequency_recovery_partial_sign_success"] = (
                pointer_safety.get("partial_sign_success") is True
            )
            row["frequency_recovery_minimum_not_guaranteed"] = (
                pointer_safety.get("minimum_not_guaranteed") is True
            )
            row["frequency_recovery_minimum_validated"] = (
                pointer_safety.get("minimum_validated") is True
            )
            row["frequency_recovery_exact_hessian_status"] = (
                pointer_safety.get("exact_hessian_status")
            )
            row["frequency_recovery_exact_hessian_corrections_used"] = (
                pointer_safety.get("exact_hessian_corrections_used")
            )
            row["frequency_recovery_linked_hessian_cycle_limit"] = (
                pointer_safety.get("linked_hessian_cycle_limit")
            )
            row["frequency_recovery_linked_hessian_cycles_used"] = (
                pointer_safety.get("linked_hessian_cycles_used")
            )
            row["frequency_recovery_sign_outcomes"] = pointer_safety.get(
                "sign_outcomes"
            )

            if stage5_json is None:
                if (
                    job_root is not None
                    and _active_pointer_pending_direction_recompute(
                        job_root, str(expected_tag or ""), args.direction
                    )
                ):
                    row["status"] = "stale_upstream"
                    row["stale_upstream_reason"] = (
                        "a recovered common reference invalidated this direction; "
                        "Stage 4/5 must be recomputed from the selected Stage 2"
                    )
                else:
                    row["status"] = "no_stage5_result"
            else:
                try:
                    data = _load_json(stage5_json)
                except Exception as exc:
                    data = {}
                    row["status"] = "invalid_stage5_json"
                    row["stale_upstream_reason"] = (
                        f"Cannot read stage-5 JSON: {type(exc).__name__}: {exc}"
                    )
                actual_tag = data.get("tag")
                row["tag"] = expected_tag or actual_tag
                if row.get("status") != "invalid_stage5_json":
                    row["status"] = data.get("status", "unknown")
                row["stage5_json"] = str(stage5_json)
                if (
                    row.get("status") != "invalid_stage5_json"
                    and expected_tag is not None
                    and actual_tag != expected_tag
                ):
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
                        expected_job=expected_job,
                    )
                    if not upstream_ok:
                        row["status"] = "stale_upstream"
                        row["stale_upstream_reason"] = upstream_reason
                if row["status"] == "success":
                    try:
                        row.update(_stage5_row_observables(data, str(row["tag"])))
                    except (KeyError, TypeError, ValueError, OverflowError) as exc:
                        row["status"] = "invalid_contract"
                        row["stage5_contract_error"] = f"{type(exc).__name__}: {exc}"
                        row["stale_upstream_reason"] = (
                            "Invalid successful Stage-5 contract: " + str(exc)
                        )
                    else:
                        aggregate_data = dict(data)
                        aggregate_data["_collector_frequency_recovery"] = dict(
                            pointer_safety
                        )
                        successful_by_n.setdefault(n, []).append(
                            (str(row["tag"]), aggregate_data)
                        )

            row.update(
                _pipeline_failure_diagnostics(
                    job_root,
                    row.get("tag"),
                    args.direction,
                    str(row.get("status")),
                    log_tail_lines=args.diagnostic_log_tail_lines,
                )
            )
            row.update(
                _safe_radical_analysis_fields(
                    job_root, row.get("tag"), args.direction
                )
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
                row["note"] = (
                    "LiEC Table-4 CPCM benchmark is reduction-only and is not "
                    "applicable to oxidation."
                    if args.direction == "oxidation"
                    else "No CPCM benchmark row for this n (reference-only)"
                )

            table.append(row)

    all_successful = [
        item
        for n in sorted(successful_by_n)
        for item in successful_by_n[n]
    ]
    collection_contract_error = None
    try:
        collection_contract = (
            _validated_collection_contract(successful_by_n)
            if all_successful
            else None
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        collection_contract = None
        collection_contract_error = f"{type(exc).__name__}: {exc}"
    collection_comparability = _collection_comparability_diagnostic(
        collection_contract,
        collection_contract_error,
        has_successful_results=bool(all_successful),
    )
    _annotate_collection_comparability(table, collection_comparability)

    header = [
        "n", "conformer", "tag", "case_id", "status", "stale_upstream_reason",
        "stage5_contract_error",
        "collection_comparability_status", "cross_n_comparison_status",
        "computed_V_vs_Li_electronic", "computed_V_vs_Li_rrho", "computed_V_vs_Li_qrrho",
        "paper_V_vs_Li", "delta_V_electronic", "radical_analysis_status",
        "radical_analysis_error",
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

    failure_rows = [row for row in table if row.get("status") != "success"]
    if failure_rows:
        print("\nFailure diagnostics (blocking stages only; stage3 is non-fatal):")
        for row in failure_rows:
            print(
                f"- n={row.get('n')} {row.get('conformer')} {row.get('tag')}: "
                f"stage={row.get('failure_stage')} category={row.get('failure_category')} "
                f"type={row.get('failure_error_type')} source={row.get('failure_source')}"
            )
            print(
                "  stage_statuses: "
                + " ".join(
                    f"{stage}={row.get(f'{stage}_status')}"
                    for stage in BLOCKING_STAGE_ORDER
                )
            )
            if row.get("failure_error_message"):
                message = " ".join(str(row["failure_error_message"]).split())
                print(f"  message: {message[:1200]}")
            if row.get("failure_result_json"):
                print(f"  result_json: {row['failure_result_json']}")
            if row.get("failure_state_label"):
                print(
                    "  frequency_gate: "
                    f"state={row.get('failure_state_label')} "
                    f"minimum_cm-1={row.get('failure_min_frequency_cm1')} "
                    "classification="
                    f"{row.get('failure_imaginary_frequency_classification')} "
                    f"reason={row.get('failure_frequency_gate_reason')}"
                )
                print(
                    "  frequency_diagnostic_json: "
                    f"{row.get('failure_frequency_diagnostic_json')}"
                )
                print(
                    "  frequency_diagnostic_npz: "
                    f"{row.get('failure_frequency_diagnostic_npz')}"
                )
                seeds = row.get("failure_displaced_seed_xyz") or []
                for seed in seeds:
                    if isinstance(seed, Mapping):
                        print(
                            "  displaced_seed_xyz: "
                            f"mode={seed.get('mode_number_one_based')} "
                            f"plus={seed.get('plus_xyz_path')} "
                            f"minus={seed.get('minus_xyz_path')}"
                        )
            attempts = row.get("failure_scf_attempts")
            if isinstance(attempts, list) and attempts:
                print("  scf_attempts:")
                for attempt in attempts:
                    if not isinstance(attempt, Mapping):
                        continue
                    fields = [
                        f"#{attempt.get('attempt')}",
                        f"purpose={attempt.get('purpose', 'unspecified')}",
                        f"converged={attempt.get('converged')}",
                        f"energy={attempt.get('energy_hartree')}",
                        f"level_shift={attempt.get('level_shift')}",
                        f"damp={attempt.get('damp')}",
                        f"max_cycle={attempt.get('max_cycle')}",
                        f"diis_start_cycle={attempt.get('diis_start_cycle')}",
                    ]
                    if attempt.get("cycles") is not None:
                        fields.append(f"cycles={attempt.get('cycles')}")
                    print("    " + " ".join(fields))
            print(f"  run_log: {row.get('run_log_path')}")
            if row.get("failure_source") == "run_log":
                print("  run_log_tail:")
                for line in row.get("run_log_tail", [])[-12:]:
                    print(f"    {line}")

    sampled_state_minima = []
    for n in sorted(args.n_values):
        case_id = _benchmark_case_id(n, args.direction)
        try:
            minimum = _sampled_state_minima(
                n,
                successful_by_n.get(n, []),
                expected_count_by_n.get(n, 0),
                benchmark_rows.get(case_id) if case_id else None,
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            minimum = {
                "n": n,
                "status": "invalid_successful_result_contract",
                "successful_conformer_count": len(successful_by_n.get(n, [])),
                "expected_conformer_count": expected_count_by_n.get(n, 0),
                "sampled_minimum_not_guaranteed": True,
                "aggregation_error": f"{type(exc).__name__}: {exc}",
            }
        minimum.setdefault("direction", args.direction)
        if args.direction == "oxidation":
            minimum["benchmark_comparison_note"] = (
                "LiEC Table-4 CPCM benchmark is reduction-only; oxidation comparison "
                "is not applicable."
            )
        sampled_state_minima.append(minimum)

    _annotate_collection_comparability(
        sampled_state_minima, collection_comparability
    )

    summary_header = [
        "n",
        "status",
        "collection_comparability_status",
        "cross_n_comparison_status",
        "successful_conformer_count",
        "expected_conformer_count",
        "computed_V_vs_Li_electronic",
        "electronic_reference_selected_tag",
        "electronic_target_selected_tag",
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
        payload = _summary_payload(
            collection_contract=collection_contract,
            collection_contract_error=collection_contract_error,
            collection_comparability=collection_comparability,
            conformer_results=table,
            sampled_state_minima=sampled_state_minima,
        )
        _atomic_write_json(Path(args.output_json), payload)
        print(f"\nWrote {args.output_json}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
