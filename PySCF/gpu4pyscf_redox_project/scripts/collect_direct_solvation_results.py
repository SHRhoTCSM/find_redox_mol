#!/usr/bin/env python3
"""Collect composition-independent direct-solution results and failures.

Unlike the historical LiEC collector, this module has no benchmark table or
``n`` semantics.  Conformers are grouped only by manifest ``case_id`` and each
charge state's minimum is selected independently.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from direct_solvation_metadata import WorkflowJob, load_workflow_manifest
from direct_solvation_retry import file_sha256


HARTREE_TO_EV = 27.211386245988
STAGE_NAMES = {
    1: "stage1_optimize_reference_q",
    2: "stage2_frontier_screen_q",
    4: "stage4_adiabatic_relaxation",
    5: "stage5_direct_solution_thermochemistry",
}
STAGE_STATE_IDS = {
    1: "reference_q",
    2: "reference_q_final_energy",
    4: "{direction}_target",
    5: "{direction}_thermochemistry",
}
ACCEPTED_RUNNER_OUTCOMES = {"success", "skipped_current", "dry_run"}


def _safe_json(path: Path) -> Tuple[Optional[Mapping[str, Any]], Optional[str]]:
    if not path.is_file():
        return None, None
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(value, Mapping):
        return None, "JSON root is not an object"
    return value, None


def _job_root(project_root: Path, job: WorkflowJob) -> Path:
    generic = project_root / "jobs" / job.tag
    if generic.exists():
        return generic
    # Read-only compatibility for the old LiEC layout.  Chemistry-specific
    # mapping stays here at the boundary and never enters aggregation logic.
    if job.case_id.startswith("LiEC") and job.conformer_id.startswith("conf"):
        suffix = job.case_id[4:]
        conf = job.conformer_id[4:]
        if suffix.isdigit() and conf.isdigit():
            legacy = project_root / f"n{int(suffix)}" / f"conformer_{int(conf):02d}"
            if legacy.exists():
                return legacy
    return generic


def _authenticated_proof_file(
    raw_path: Any, raw_sha256: Any, trusted_root: Path
) -> Optional[Path]:
    if not isinstance(raw_path, str) or not isinstance(raw_sha256, str):
        return None
    try:
        candidate = Path(raw_path).expanduser().resolve()
        candidate.relative_to(trusted_root)
        if not candidate.is_file() or file_sha256(candidate) != raw_sha256:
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
        diagnostic, error = _safe_json(diagnostic_json)
    except UnicodeError:
        return False
    if error is not None or not isinstance(diagnostic, Mapping):
        return False
    array_artifact = diagnostic.get("diagnostic_array_artifact")
    recorded_npz = (
        array_artifact.get("path") if isinstance(array_artifact, Mapping) else None
    )
    try:
        return bool(
            isinstance(recorded_npz, str)
            and Path(recorded_npz).expanduser().resolve() == diagnostic_npz
            and array_artifact.get("sha256")
            == source.get("diagnostic_npz_sha256")
        )
    except (OSError, ValueError):
        return False


def _exact_pointer_artifacts_valid(
    payload: Mapping[str, Any], trusted_root: Path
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

    if payload.get("exact_hessian_status") == "success" and (
        payload.get("minimum_validated") is not True
        or not proof_is_valid(payload.get("exact_hessian_proof"))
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
        payload.get("frequency_recovery_lineage")
    )
    recoveries = payload.get("exact_hessian_recoveries")
    if recoveries is None:
        if invalid_lineage or lineage_stages:
            return False
        return True
    selected = payload.get("stage_result_paths")
    if (
        not isinstance(recoveries, Mapping)
        or not recoveries
        or not isinstance(selected, Mapping)
    ):
        return False
    recorded_stages = {
        int(stage) for stage in recoveries if str(stage) in {"1", "4"}
    }
    return bool(
        not invalid_lineage
        and lineage_stages.issubset(recorded_stages)
        and all(
            str(stage) in {"1", "4"}
            and isinstance(record, Mapping)
            and record.get("status") == "success"
            and record.get("minimum_validated") is True
            and str(record.get("affected_stage")) == str(stage)
            and isinstance(selected.get(str(stage)), str)
            and proof_is_valid(record.get("proof"))
            for stage, record in recoveries.items()
        )
    )


def _stage_paths(root: Path, tag: str, direction: str) -> Dict[int, Path]:
    paths = {
        1: root / "results_stage1" / "json" / f"{tag}.opt_q.json",
        2: root / "results_stage2" / "json" / f"{tag}.frontier_q.json",
        4: root
        / "results_stage4"
        / direction
        / "json"
        / f"{tag}.adiabatic_{direction}.json",
        5: root
        / "results_stage5"
        / direction
        / "json"
        / f"{tag}.direct_solution_{direction}.json",
    }
    # A successful frequency-flattening branch deliberately remains in its
    # immutable attempt directory.  The runner records the selected branch in
    # a small pointer instead of copying artifacts and breaking their hashes.
    pointer = root / "pipeline" / f"active_paths.{direction}.json"
    payload, _ = _safe_json(pointer)
    selected = payload.get("stage_result_paths") if isinstance(payload, Mapping) else None
    hashes = payload.get("stage_result_sha256") if isinstance(payload, Mapping) else None
    exact_proof_valid = bool(
        isinstance(payload, Mapping)
        and _exact_pointer_artifacts_valid(payload, root)
    )
    if (
        isinstance(payload, Mapping)
        and payload.get("status") == "selected_frequency_recovery"
        and payload.get("tag") == tag
        and payload.get("direction") == direction
        and isinstance(selected, Mapping)
        and isinstance(hashes, Mapping)
        and exact_proof_valid
    ):
        trusted_root = root.expanduser().resolve()
        for stage in paths:
            value = selected.get(str(stage))
            candidate = Path(value).expanduser().resolve() if isinstance(value, str) else None
            if candidate is None or not candidate.is_file():
                continue
            try:
                candidate.relative_to(trusted_root)
            except ValueError:
                continue
            expected_sha = hashes.get(str(stage))
            try:
                checksum_matches = (
                    isinstance(expected_sha, str)
                    and file_sha256(candidate) == expected_sha
                )
            except OSError:
                checksum_matches = False
            if candidate.name == paths[stage].name and checksum_matches:
                paths[stage] = candidate
    return paths


def _pending_common_reference_recompute(
    root: Path, tag: str, direction: str
) -> bool:
    pointer_path = root / "pipeline" / f"active_paths.{direction}.json"
    payload, _ = _safe_json(pointer_path)
    if (
        not isinstance(payload, Mapping)
        or payload.get("status") != "selected_frequency_recovery"
        or payload.get("tag") != tag
        or payload.get("direction") != direction
        or payload.get("selection_policy")
        != "new_common_reference_pending_direction_recompute"
    ):
        return False
    selected = payload.get("stage_result_paths")
    hashes = payload.get("stage_result_sha256")
    if not isinstance(selected, Mapping) or not isinstance(hashes, Mapping):
        return False
    trusted_root = root.expanduser().resolve()
    authenticated: Dict[int, Path] = {}
    expected_names = {1: f"{tag}.opt_q.json", 2: f"{tag}.frontier_q.json"}
    for stage, expected_name in expected_names.items():
        raw_path = selected.get(str(stage))
        raw_sha = hashes.get(str(stage))
        if not isinstance(raw_path, str) or not isinstance(raw_sha, str):
            return False
        candidate = Path(raw_path).expanduser().resolve()
        try:
            candidate.relative_to(trusted_root)
        except ValueError:
            return False
        try:
            valid = (
                candidate.is_file()
                and candidate.name == expected_name
                and file_sha256(candidate) == raw_sha
            )
        except OSError:
            valid = False
        if not valid:
            return False
        authenticated[stage] = candidate
    stage1, stage1_error = _safe_json(authenticated[1])
    stage2, stage2_error = _safe_json(authenticated[2])
    if (
        stage1_error is not None
        or stage2_error is not None
        or not isinstance(stage1, Mapping)
        or not isinstance(stage2, Mapping)
        or _status_for(stage1, None, 1) != "success"
        or _status_for(stage2, None, 2) != "success"
    ):
        return False
    stage2_stage1 = _resolved_record_path(stage2.get("input_opt_json"), authenticated[2])
    try:
        stage1_sha = file_sha256(authenticated[1])
    except OSError:
        return False
    return bool(
        stage2_stage1 == authenticated[1]
        and stage2.get("input_opt_json_sha256") == stage1_sha
        and _exact_pointer_artifacts_valid(payload, trusted_root)
    )


def _active_frequency_pointer_summary(
    root: Path, tag: str, direction: str
) -> Dict[str, Any]:
    """Return scientific recovery warnings only from a fully authenticated pointer."""

    pointer_path = root / "pipeline" / f"active_paths.{direction}.json"
    payload, _ = _safe_json(pointer_path)
    selected = payload.get("stage_result_paths") if isinstance(payload, Mapping) else None
    hashes = payload.get("stage_result_sha256") if isinstance(payload, Mapping) else None
    if (
        not isinstance(payload, Mapping)
        or payload.get("status") != "selected_frequency_recovery"
        or payload.get("tag") != tag
        or payload.get("direction") != direction
        or not isinstance(selected, Mapping)
        or not isinstance(hashes, Mapping)
    ):
        return {}
    expected_names = {
        1: f"{tag}.opt_q.json",
        2: f"{tag}.frontier_q.json",
        4: f"{tag}.adiabatic_{direction}.json",
        5: f"{tag}.direct_solution_{direction}.json",
    }
    trusted_root = root.expanduser().resolve()
    for stage, expected_name in expected_names.items():
        raw_path = selected.get(str(stage))
        raw_sha = hashes.get(str(stage))
        if not isinstance(raw_path, str) or not isinstance(raw_sha, str):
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
                and file_sha256(candidate) == raw_sha
            )
        except OSError:
            valid = False
        if not valid:
            return {}
    exact_status = payload.get("exact_hessian_status")
    if not _exact_pointer_artifacts_valid(payload, trusted_root):
        return {}
    return {
        "status": payload.get("status"),
        "selection_policy": payload.get("selection_policy"),
        "state_label": payload.get("state_label"),
        "both_signs_succeeded": payload.get("both_signs_succeeded"),
        "partial_sign_success": payload.get("partial_sign_success"),
        "minimum_not_guaranteed": payload.get("minimum_not_guaranteed"),
        "minimum_validated": payload.get("minimum_validated") is True,
        "exact_hessian_status": exact_status,
        "exact_hessian_correction_budget": payload.get(
            "exact_hessian_correction_budget"
        ),
        "exact_hessian_corrections_used": payload.get(
            "exact_hessian_corrections_used"
        ),
        "linked_hessian_cycle_limit": payload.get("linked_hessian_cycle_limit"),
        "linked_hessian_cycles_used": payload.get("linked_hessian_cycles_used"),
        "exact_hessian_endpoint_id": payload.get("exact_hessian_endpoint_id"),
        "sign_outcomes": payload.get("sign_outcomes"),
        "pointer_path": str(pointer_path.resolve()),
    }


def _state_applies_to_direction(state_id: Any, direction: str) -> bool:
    text = str(state_id or "")
    if text.startswith("reduction"):
        return direction == "reduction"
    if text.startswith("oxidation"):
        return direction == "oxidation"
    return True


def _retry_history(root: Path, direction: str) -> Dict[str, Any]:
    """Summarize immutable retry attempts without trusting one cache file."""

    attempts: List[Dict[str, Any]] = []
    corrections: List[Dict[str, Any]] = []
    engine_roots = sorted(
        path for path in root.glob("**/retry_engine") if path.is_dir()
    )
    for engine_root in engine_roots:
        for path in sorted(engine_root.glob("**/attempt.json")):
            payload, error = _safe_json(path)
            if error is not None or not isinstance(payload, Mapping):
                attempts.append({"path": str(path), "load_error": error})
                continue
            metadata = payload.get("metadata")
            attempt_direction = (
                metadata.get("direction") if isinstance(metadata, Mapping) else None
            )
            shared_reference_stage = payload.get("stage") in {
                STAGE_NAMES[1],
                STAGE_NAMES[2],
            }
            if (
                not shared_reference_stage
                and attempt_direction not in {None, direction}
            ) or not _state_applies_to_direction(payload.get("state_id"), direction):
                continue
            record = dict(payload)
            record["path"] = str(path)
            completion_path = path.with_name("completion.json")
            log_path = path.with_name("stage.log")
            completion, completion_error = _safe_json(completion_path)
            record["completion"] = (
                dict(completion) if isinstance(completion, Mapping) else None
            )
            record["completion_load_error"] = completion_error
            record["stage_log_path"] = str(log_path)
            record["stage_log_tail"] = _read_log_tail(log_path)
            attempts.append(record)
        for path in sorted(engine_root.glob("**/correction-*.json")):
            payload, error = _safe_json(path)
            if error is not None or not isinstance(payload, Mapping):
                corrections.append({"path": str(path), "load_error": error})
                continue
            failure = payload.get("failure")
            if isinstance(failure, Mapping) and not _state_applies_to_direction(
                failure.get("state_id"), direction
            ):
                continue
            record = dict(payload)
            record["path"] = str(path)
            corrections.append(record)
    handler_counts: Dict[str, int] = {}
    action_counts: Dict[str, int] = {}
    for correction in corrections:
        action = correction.get("action")
        if not isinstance(action, Mapping):
            continue
        handler = action.get("handler")
        action_type = action.get("action_type")
        if isinstance(handler, str):
            handler_counts[handler] = handler_counts.get(handler, 0) + 1
        if isinstance(action_type, str):
            action_counts[action_type] = action_counts.get(action_type, 0) + 1
    return {
        "attempt_count": len(attempts),
        "correction_count": len(corrections),
        "handler_counts": handler_counts,
        "action_counts": action_counts,
        "attempts": attempts,
        "corrections": corrections,
    }


def _numbered_directories(root: Path, prefix: str) -> List[Tuple[int, Path]]:
    values: List[Tuple[int, Path]] = []
    if not root.is_dir():
        return values
    for path in root.glob(f"{prefix}*"):
        if not path.is_dir():
            continue
        try:
            number = int(path.name[len(prefix) :])
        except ValueError:
            continue
        values.append((number, path))
    return sorted(values)


def _execution_root_for_result(result_path: Path, stage: int) -> Optional[Path]:
    expected = f"results_stage{stage}"
    resolved = result_path.expanduser().resolve()
    for parent in resolved.parents:
        if parent.name == expected:
            return parent.parent
    return None


def _latest_retry_stage_state(
    *,
    result_path: Path,
    stage: int,
    tag: str,
    direction: str,
) -> Optional[Dict[str, Any]]:
    """Authenticate the latest immutable retry attempt for one selected result.

    A retry tree is optional for legacy/direct stage runs.  Once one exists,
    however, its newest generation is executable state: a stale canonical
    ``status=success`` JSON must not hide a later blocked/exhausted attempt.
    """

    execution_root = _execution_root_for_result(result_path, stage)
    if execution_root is None:
        return None
    state_id = STAGE_STATE_IDS[stage].format(direction=direction)
    state_root = execution_root / "retry_engine" / STAGE_NAMES[stage] / state_id
    if not state_root.exists():
        return None

    def invalid(reason: str, **extra: Any) -> Dict[str, Any]:
        return {
            "status": "retry_state_corrupt",
            "reason": reason,
            "source": "immutable_retry_state",
            "state_root": str(state_root.resolve()),
            **extra,
        }

    generations = _numbered_directories(state_root / "generations", "generation-")
    if not generations:
        return invalid("retry state exists but has no generation")
    generation_number, generation_path = generations[-1]
    generation, generation_error = _safe_json(generation_path / "generation.json")
    if generation_error is not None or not isinstance(generation, Mapping):
        return invalid(
            "latest retry generation manifest is unreadable",
            load_error=generation_error,
        )
    metadata = generation.get("metadata")
    if (
        generation.get("stage") != STAGE_NAMES[stage]
        or generation.get("state_id") != state_id
        or not isinstance(metadata, Mapping)
        or metadata.get("tag") != tag
        or (
            stage not in {1, 2}
            and metadata.get("direction") not in {None, direction}
        )
    ):
        return invalid("latest retry generation identity does not match the selected stage")

    attempts = _numbered_directories(generation_path / "attempts", "attempt-")
    if not attempts:
        return invalid("latest retry generation has no attempt", generation=generation_number)
    _, attempt_path = attempts[-1]
    attempt, attempt_error = _safe_json(attempt_path / "attempt.json")
    if attempt_error is not None or not isinstance(attempt, Mapping):
        return invalid(
            "latest retry attempt identity is unreadable",
            generation=generation_number,
            load_error=attempt_error,
        )
    if (
        attempt.get("stage") != STAGE_NAMES[stage]
        or attempt.get("state_id") != state_id
        or attempt.get("attempt_id") is None
    ):
        return invalid(
            "latest retry attempt identity does not match the selected stage",
            generation=generation_number,
        )
    completion, completion_error = _safe_json(attempt_path / "completion.json")
    common = {
        "source": "immutable_retry_state",
        "state_root": str(state_root.resolve()),
        "generation": generation_number,
        "attempt_id": attempt.get("attempt_id"),
        "attempt_path": str(attempt_path.resolve()),
    }
    if completion_error is not None:
        return invalid(
            "latest retry completion is unreadable",
            generation=generation_number,
            attempt_id=attempt.get("attempt_id"),
            load_error=completion_error,
        )
    if not isinstance(completion, Mapping):
        return {
            **common,
            "status": "running",
            "reason": "latest retry attempt has no immutable completion",
        }
    if completion.get("attempt_id") != attempt.get("attempt_id"):
        return invalid(
            "latest retry completion identity mismatch",
            generation=generation_number,
            attempt_id=attempt.get("attempt_id"),
        )

    completion_status = completion.get("status")
    if completion_status == "success":
        artifacts = completion.get("result_artifacts")
        stage_results = [
            item
            for item in artifacts
            if isinstance(item, Mapping) and item.get("role") == "stage_result"
        ] if isinstance(artifacts, list) else []
        if len(stage_results) != 1:
            return invalid(
                "successful retry completion lacks exactly one bound stage-result snapshot",
                generation=generation_number,
                attempt_id=attempt.get("attempt_id"),
            )
        artifact = stage_results[0]
        raw_snapshot = artifact.get("path")
        expected_sha = artifact.get("sha256")
        if not isinstance(raw_snapshot, str) or not isinstance(expected_sha, str):
            return invalid(
                "successful retry result snapshot has no path/checksum",
                generation=generation_number,
                attempt_id=attempt.get("attempt_id"),
            )
        snapshot = Path(raw_snapshot).expanduser().resolve()
        try:
            snapshot.relative_to(attempt_path.resolve())
        except ValueError:
            return invalid(
                "successful retry result snapshot escapes its immutable attempt",
                generation=generation_number,
                attempt_id=attempt.get("attempt_id"),
            )
        try:
            snapshot_sha = file_sha256(snapshot)
            selected_sha = file_sha256(result_path)
        except OSError as exc:
            return invalid(
                f"successful retry result snapshot cannot be authenticated: {exc}",
                generation=generation_number,
                attempt_id=attempt.get("attempt_id"),
            )
        if snapshot_sha != expected_sha or selected_sha != expected_sha:
            return invalid(
                "selected result differs from the latest successful retry snapshot",
                generation=generation_number,
                attempt_id=attempt.get("attempt_id"),
                expected_sha256=expected_sha,
                selected_sha256=selected_sha,
            )
        return {**common, "status": "success", "result_sha256": expected_sha}

    summary = completion.get("summary")
    retry_decision = summary.get("retry_decision") if isinstance(summary, Mapping) else None
    decision_status = (
        retry_decision.get("status") if isinstance(retry_decision, Mapping) else None
    )
    if decision_status in {"blocked", "exhausted", "not_applicable"}:
        terminal_status = str(decision_status)
    elif completion_status == "interrupted":
        terminal_status = "interrupted"
    elif decision_status == "retry":
        terminal_status = "retry_pending"
    elif completion_status in {"failed", "cancelled"}:
        terminal_status = str(completion_status)
    else:
        terminal_status = "retry_state_corrupt"
    return {
        **common,
        "status": terminal_status,
        "completion_status": completion_status,
        "retry_decision": dict(retry_decision)
        if isinstance(retry_decision, Mapping)
        else None,
        "reason": (
            retry_decision.get("reason")
            if isinstance(retry_decision, Mapping)
            else "latest immutable retry attempt did not succeed"
        ),
    }


def _latest_runner_stage_outcome(
    *,
    root: Path,
    job: WorkflowJob,
    direction: str,
    stage: int,
    result_path: Path,
) -> Optional[Dict[str, Any]]:
    payload, error = _safe_json(root / "pipeline" / "latest_job_summary.json")
    if error is not None or not isinstance(payload, Mapping):
        return None
    try:
        recorded_root = Path(str(payload.get("job_root"))).expanduser().resolve()
    except (OSError, ValueError):
        return None
    if (
        payload.get("tag") != job.tag
        or payload.get("case_id") != job.case_id
        or payload.get("conformer_id") != job.conformer_id
        or recorded_root != root.resolve()
    ):
        return None
    directions = payload.get("directions")
    direction_result = directions.get(direction) if isinstance(directions, Mapping) else None
    stages = direction_result.get("stages") if isinstance(direction_result, Mapping) else None
    outcome = stages.get(f"stage{stage}") if isinstance(stages, Mapping) else None
    if not isinstance(outcome, Mapping) or not isinstance(outcome.get("status"), str):
        return None
    raw_result = outcome.get("result_json")
    if not isinstance(raw_result, str):
        return None
    try:
        if Path(raw_result).expanduser().resolve() != result_path.resolve():
            return None
    except (OSError, ValueError):
        return None
    return {
        "status": str(outcome["status"]),
        "decision": dict(outcome["decision"])
        if isinstance(outcome.get("decision"), Mapping)
        else None,
        "source": "latest_job_summary",
        "summary_path": str((root / "pipeline" / "latest_job_summary.json").resolve()),
    }


def _terminal_stage_gate(
    *,
    root: Path,
    job: WorkflowJob,
    direction: str,
    stage: int,
    result_path: Path,
) -> Optional[Dict[str, Any]]:
    retry_state = _latest_retry_stage_state(
        result_path=result_path,
        stage=stage,
        tag=job.tag,
        direction=direction,
    )
    if retry_state is not None:
        return None if retry_state.get("status") == "success" else retry_state
    runner_outcome = _latest_runner_stage_outcome(
        root=root,
        job=job,
        direction=direction,
        stage=stage,
        result_path=result_path,
    )
    if (
        runner_outcome is not None
        and runner_outcome.get("status") not in ACCEPTED_RUNNER_OUTCOMES
    ):
        return runner_outcome
    return None


def _status_for(
    payload: Optional[Mapping[str, Any]], error: Optional[str], stage: int
) -> str:
    if error is not None:
        return "corrupt"
    if payload is None:
        return "missing"
    if payload.get("stage") != STAGE_NAMES[stage]:
        return "wrong_stage"
    status = payload.get("status")
    return str(status) if isinstance(status, str) else "unknown"


def _error_fields(payload: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    error = payload.get("error") if isinstance(payload, Mapping) else None
    if not isinstance(error, Mapping):
        return {}
    attempts = error.get("scf_attempts")
    context = error.get("scf_context")
    imaginary = error.get("imaginary_frequency")
    return {
        "type": error.get("type"),
        "message": error.get("message"),
        "traceback": error.get("traceback"),
        "scf_attempt_count": len(attempts) if isinstance(attempts, list) else None,
        "scf_attempts": attempts if isinstance(attempts, list) else [],
        "scf_context": dict(context) if isinstance(context, Mapping) else None,
        "imaginary_frequency": dict(imaginary)
        if isinstance(imaginary, Mapping)
        else None,
    }


def _read_log_tail(path: Path, *, max_lines: int = 80, max_chars: int = 65536) -> str:
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - max_chars))
            text = handle.read(max_chars).decode("utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-max_lines:])


def _failure_summary(
    stages: Mapping[int, Mapping[str, Any]],
    job_root: Path,
    *,
    required_stages: Sequence[int] = (1, 2, 4, 5),
) -> Optional[Dict[str, Any]]:
    def diagnostic_error(diagnostic: Mapping[str, Any]) -> Mapping[str, Any]:
        structured = diagnostic.get("error")
        if isinstance(structured, Mapping) and structured:
            return structured
        for key, error_type in (
            ("contract_error", "StageContractError"),
            ("thermal_error", "StageThermalPayloadError"),
            ("provenance_error", "StageProvenanceError"),
            ("terminal_error", "TerminalRetryOutcome"),
            ("electronic_state_error", "ElectronicStateMismatch"),
            ("load_error", "StageArtifactReadError"),
        ):
            message = diagnostic.get(key)
            if isinstance(message, str) and message:
                return {"type": error_type, "message": message}
        return {}

    previous_success = True
    for stage in required_stages:
        diagnostic = stages[stage]
        status = diagnostic["status"]
        if status == "success":
            continue
        if status in {
            "failed",
            "running",
            "corrupt",
            "wrong_stage",
            "unknown",
            "stale_upstream",
            "invalid_contract",
            "invalid_thermal_payload",
            "blocked",
            "exhausted",
            "not_applicable",
            "interrupted",
            "cancelled",
            "retry_pending",
            "retry_state_corrupt",
            "electronic_state_rejected",
            "frequency_recovery_required",
        }:
            return {
                "stage": stage,
                "kind": status,
                "source": "stage_result_json",
                "result_json": diagnostic["path"],
                "error": diagnostic_error(diagnostic),
            }
        if status == "missing" and previous_success:
            log_path = job_root / "run.log"
            return {
                "stage": stage,
                "kind": "not_completed_or_abrupt_exit",
                "source": "missing_artifact",
                "result_json": diagnostic["path"],
                "run_log": str(log_path),
                "run_log_tail": _read_log_tail(log_path),
            }
        previous_success = False
    return None


def _radical_fields(stage4: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    summary = stage4.get("radical_analysis") if isinstance(stage4, Mapping) else None
    if not isinstance(summary, Mapping):
        return {
            "radical_status": None,
            "radical_classification": None,
            "radical_dominant_fragment_id": None,
            "radical_analysis_json": None,
        }
    assignment = summary.get("assignment")
    if not isinstance(assignment, Mapping):
        assignment = summary.get("final_assignment")
    if not isinstance(assignment, Mapping):
        assignment = {}
    dominant = summary.get("dominant_radical_fragment")
    if not isinstance(dominant, Mapping):
        dominant = assignment.get("dominant_fragment")
    if not isinstance(dominant, Mapping):
        dominant = {}
    spin_cube = summary.get("spin_density_cube")
    somo_cubes = summary.get("somo_cubes")
    return {
        "radical_status": summary.get("status"),
        "radical_classification": summary.get("classification")
        or assignment.get("classification"),
        "radical_dominant_fragment_id": dominant.get("fragment_id"),
        "radical_dominant_fragment_label": dominant.get("label") or dominant.get("name"),
        "radical_analysis_json": summary.get("analysis_json_path")
        or summary.get("json_path"),
        "radical_spin_density_cube": (
            spin_cube.get("path") if isinstance(spin_cube, Mapping) else None
        ),
        "radical_somo_cubes": [
            cube.get("path")
            for cube in somo_cubes
            if isinstance(cube, Mapping) and cube.get("path")
        ]
        if isinstance(somo_cubes, list)
        else [],
    }


def _validate_electronic_state_policy_artifacts(
    *,
    stage4_path: Path,
    stage4: Optional[Mapping[str, Any]],
    tag: str,
    direction: str,
    policy: Mapping[str, Any],
) -> Dict[str, Any]:
    """Re-evaluate a requested electronic root from geometry-bound artifacts."""

    if not policy:
        return {"status": "not_requested"}

    def rejected(reason: str, **extra: Any) -> Dict[str, Any]:
        return {"status": "failed", "reason": reason, **extra}

    if not isinstance(stage4, Mapping) or stage4.get("status") != "success":
        return rejected("electronic-state policy has no successful Stage-4 result")
    if stage4.get("radical_analysis_requested") is not True:
        return rejected("Stage 4 did not request the radical analysis required by policy")
    summary = stage4.get("radical_analysis")
    if not isinstance(summary, Mapping) or summary.get("status") != "success":
        return rejected("Stage-4 radical analysis is absent or unsuccessful")
    raw_analysis_path = summary.get("analysis_json_path")
    if not isinstance(raw_analysis_path, str) or not raw_analysis_path.strip():
        return rejected("Stage-4 radical summary has no analysis JSON path")
    analysis_path = Path(raw_analysis_path).expanduser().resolve()
    execution_root = _execution_root_for_result(stage4_path, 4)
    if execution_root is None:
        return rejected("Stage-4 result is outside a recognizable results tree")
    radical_root = execution_root / "results_stage4"
    try:
        analysis_path.relative_to(radical_root.resolve())
    except ValueError:
        return rejected("radical analysis JSON is outside the selected Stage-4 tree")
    analysis, analysis_error = _safe_json(analysis_path)
    if analysis_error is not None or not isinstance(analysis, Mapping):
        return rejected(
            "radical analysis JSON cannot be read",
            analysis_json_path=str(analysis_path),
            load_error=analysis_error,
        )
    if (
        analysis.get("stage") != "radical_fragment_analysis"
        or analysis.get("status") != "success"
        or analysis.get("tag") != tag
        or analysis.get("direction") != direction
    ):
        return rejected(
            "radical analysis identity/status does not match the selected Stage 4",
            analysis_json_path=str(analysis_path),
        )
    provenance = analysis.get("provenance")
    if not isinstance(provenance, Mapping) or (
        provenance.get("method_signature")
        != stage4.get("final_energy_method_signature")
        or provenance.get("relaxed_geometry_sha256")
        != stage4.get("relaxed_geometry_sha256")
        or provenance.get("input_frontier_json_sha256")
        != stage4.get("input_frontier_json_sha256")
        or provenance.get("target_state") != stage4.get("target_state")
    ):
        return rejected(
            "radical analysis provenance is stale for the selected Stage-4 state",
            analysis_json_path=str(analysis_path),
        )
    relaxed_xyz = _resolved_record_path(stage4.get("relaxed_xyz_path"), stage4_path)
    analysis_xyz = _resolved_record_path(analysis.get("xyz_path"), analysis_path)
    expected_geometry_sha = stage4.get("relaxed_geometry_sha256")
    try:
        geometry_bound = bool(
            relaxed_xyz is not None
            and analysis_xyz == relaxed_xyz
            and relaxed_xyz.is_file()
            and isinstance(expected_geometry_sha, str)
            and file_sha256(relaxed_xyz) == expected_geometry_sha
        )
    except OSError:
        geometry_bound = False
    if not geometry_bound:
        return rejected(
            "radical analysis geometry is missing or not hash-bound to Stage 4",
            analysis_json_path=str(analysis_path),
        )

    spin_cube = analysis.get("spin_density_cube")
    somo_cubes = analysis.get("somo_cubes")
    cube_records: List[Mapping[str, Any]] = []
    if isinstance(spin_cube, Mapping) and spin_cube.get("status") == "written":
        cube_records.append(spin_cube)
    else:
        return rejected("fresh spin-density cube is unavailable")
    if not isinstance(somo_cubes, list) or not somo_cubes:
        return rejected("fresh SOMO cube is unavailable")
    if any(not isinstance(item, Mapping) for item in somo_cubes):
        return rejected("SOMO cube manifest is malformed")
    cube_records.extend(item for item in somo_cubes if isinstance(item, Mapping))
    for cube in cube_records:
        raw_cube = cube.get("path")
        if not isinstance(raw_cube, str) or not Path(raw_cube).expanduser().is_file():
            return rejected("a required radical cube artifact is missing")

    assignment = analysis.get("radical_fragment_assignment")
    if not isinstance(assignment, Mapping):
        return rejected("radical fragment assignment is unavailable")
    classification = assignment.get("classification")
    dominant = assignment.get("dominant_radical_fragment")
    if not isinstance(dominant, Mapping):
        dominant = analysis.get("dominant_radical_fragment")
    dominant_id = dominant.get("fragment_id") if isinstance(dominant, Mapping) else None
    summary_dominant = summary.get("dominant_radical_fragment")
    summary_dominant_id = (
        summary_dominant.get("fragment_id")
        if isinstance(summary_dominant, Mapping)
        else None
    )
    if (
        summary.get("classification") != classification
        or summary_dominant_id != dominant_id
    ):
        return rejected("Stage-4 radical summary disagrees with its bound analysis JSON")

    reasons: List[str] = []
    allowed_classes = policy.get("allowed_classifications", ["localized"])
    if isinstance(allowed_classes, list) and classification not in allowed_classes:
        reasons.append(f"classification {classification!r} is not allowed")
    allowed_fragments = policy.get("allowed_dominant_fragment_ids")
    if (
        isinstance(allowed_fragments, list)
        and allowed_fragments
        and dominant_id not in allowed_fragments
    ):
        reasons.append(f"dominant fragment {dominant_id!r} is not allowed")
    forbidden_fragments = policy.get("forbidden_dominant_fragment_ids")
    if isinstance(forbidden_fragments, list) and dominant_id in forbidden_fragments:
        reasons.append(f"dominant fragment {dominant_id!r} is forbidden")
    if reasons:
        return rejected(
            "; ".join(reasons),
            classification=classification,
            dominant_fragment_id=dominant_id,
            analysis_json_path=str(analysis_path),
        )
    return {
        "status": "success",
        "classification": classification,
        "dominant_fragment_id": dominant_id,
        "analysis_json_path": str(analysis_path),
        "analysis_json_sha256": file_sha256(analysis_path),
    }


def _resolved_record_path(raw: Any, owner: Path) -> Optional[Path]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = owner.parent / path
    return path.resolve()


def _validated_stage2_stage1_chain(
    *,
    tag: str,
    stage1_path: Path,
    stage2_path: Path,
    stage1: Optional[Mapping[str, Any]],
    stage2: Optional[Mapping[str, Any]],
) -> Optional[str]:
    """Bind the selected Stage 2 record to the exact selected Stage 1 record."""

    if not isinstance(stage1, Mapping) or stage1.get("status") != "success":
        return "stage1_not_successful"
    if not isinstance(stage2, Mapping) or stage2.get("status") != "success":
        return "stage2_not_successful"
    if stage1.get("tag") != tag or stage2.get("tag") != tag:
        return "stage1_stage2_tag_mismatch"
    recorded_path = _resolved_record_path(stage2.get("input_opt_json"), stage2_path)
    if recorded_path != stage1_path.resolve():
        return "stage2_stage1_path_mismatch"
    try:
        observed_sha = file_sha256(stage1_path)
    except OSError:
        return "stage1_disappeared_during_provenance_check"
    recorded_sha = stage2.get("input_opt_json_sha256")
    if not isinstance(recorded_sha, str) or recorded_sha != observed_sha:
        return "stage2_stage1_hash_mismatch"
    return None


def _validated_stage1_job_inputs(
    *,
    job: WorkflowJob,
    stage1_path: Path,
    stage1: Optional[Mapping[str, Any]],
) -> Optional[str]:
    """Bind the collected Stage-1 result to the manifest's current sources."""

    if not isinstance(stage1, Mapping) or stage1.get("status") != "success":
        return "stage1_not_successful"
    expected = (
        (
            "metadata",
            "input_metadata_json",
            "input_metadata_sha256",
            job.metadata_json,
        ),
        ("xyz", "input_xyz_path", "input_xyz_sha256", job.xyz_path),
    )
    for label, path_key, sha_key, current_path in expected:
        recorded = _resolved_record_path(stage1.get(path_key), stage1_path)
        resolved_current = current_path.expanduser().resolve()
        if recorded is None or recorded != resolved_current:
            return f"stage1_input_{label}_path_mismatch"
        if not resolved_current.is_file():
            return f"stage1_input_{label}_missing"
        try:
            current_sha = file_sha256(resolved_current)
        except OSError:
            return f"stage1_input_{label}_unreadable"
        if stage1.get(sha_key) != current_sha:
            return f"stage1_input_{label}_hash_mismatch"
    return None


def _validated_electronic_pair(
    *,
    tag: str,
    direction: str,
    stage1_path: Path,
    stage2_path: Path,
    stage4_path: Path,
    stage1: Optional[Mapping[str, Any]],
    stage2: Optional[Mapping[str, Any]],
    stage4: Optional[Mapping[str, Any]],
) -> Tuple[Optional[float], Optional[float], Optional[Dict[str, Any]], Optional[str]]:
    """Bind an electronic pair to the exact Stage1→Stage2→Stage4 chain."""

    stage2_stage1_error = _validated_stage2_stage1_chain(
        tag=tag,
        stage1_path=stage1_path,
        stage2_path=stage2_path,
        stage1=stage1,
        stage2=stage2,
    )
    if stage2_stage1_error is not None:
        return None, None, None, stage2_stage1_error

    if not isinstance(stage2, Mapping) or stage2.get("status") != "success":
        return None, None, None, "stage2_not_successful"
    if not isinstance(stage4, Mapping) or stage4.get("status") != "success":
        return None, None, None, "stage4_not_successful"
    if stage2.get("tag") != tag or stage4.get("tag") != tag:
        return None, None, None, "stage_tag_mismatch"
    if stage4.get("direction") != direction:
        return None, None, None, "stage4_direction_mismatch"
    upstream = _resolved_record_path(stage4.get("input_frontier_json"), stage4_path)
    if upstream != stage2_path.resolve():
        return None, None, None, "stage4_stage2_path_mismatch"
    recorded_sha = stage4.get("input_frontier_json_sha256")
    try:
        observed_sha = file_sha256(stage2_path)
    except OSError:
        return None, None, None, "stage2_disappeared_during_provenance_check"
    if not isinstance(recorded_sha, str) or observed_sha != recorded_sha:
        return None, None, None, "stage4_stage2_hash_mismatch"
    reference = _finite_number(stage2.get("reference_energy_hartree"))
    target = _finite_number(stage4.get("target_relaxed_energy_hartree"))
    if reference is None or target is None:
        return None, None, None, "missing_finite_electronic_energy"
    if stage4.get("reference_energy_reused_from_stage2") is not True or _finite_number(
        stage4.get("reference_energy_hartree")
    ) != reference:
        return None, None, None, "stage4_reference_energy_not_bound_to_stage2"
    stage2_method = stage2.get("reference_energy_method")
    stage4_method = stage4.get("final_energy_method")
    stage2_signature = stage2.get("reference_energy_method_signature")
    stage4_signature = stage4.get("final_energy_method_signature")
    if (
        not isinstance(stage2_method, Mapping)
        or not isinstance(stage4_method, Mapping)
        or dict(stage2_method) != dict(stage4_method)
        or not isinstance(stage2_signature, str)
        or stage2_signature != stage4_signature
    ):
        return None, None, None, "reference_target_electronic_method_mismatch"
    contract = {
        "direction": direction,
        "method": dict(stage2_method),
        "method_signature": stage2_signature,
        "reference_state": stage2.get("reference_state"),
        "target_state": stage4.get("target_state"),
    }
    return reference, target, contract, None


def _validated_stage5_chain(
    *,
    tag: str,
    direction: str,
    stage1_path: Path,
    stage2_path: Path,
    stage4_path: Path,
    stage5_path: Path,
    stage1: Optional[Mapping[str, Any]],
    stage2: Optional[Mapping[str, Any]],
    stage4: Optional[Mapping[str, Any]],
    stage5: Optional[Mapping[str, Any]],
) -> Optional[str]:
    """Return a fail-closed reason when a successful Stage 5 is stale."""

    if not isinstance(stage5, Mapping) or stage5.get("status") != "success":
        return None
    if stage5.get("tag") != tag or stage5.get("direction") != direction:
        return "stage5_tag_or_direction_mismatch"
    if not isinstance(stage2, Mapping) or stage2.get("status") != "success":
        return "stage5_upstream_stage2_not_successful"
    if not isinstance(stage4, Mapping) or stage4.get("status") != "success":
        return "stage5_upstream_stage4_not_successful"
    stage2_stage1_error = _validated_stage2_stage1_chain(
        tag=tag,
        stage1_path=stage1_path,
        stage2_path=stage2_path,
        stage1=stage1,
        stage2=stage2,
    )
    if stage2_stage1_error is not None:
        return f"stage5_{stage2_stage1_error}"

    dependencies = (
        (
            "input_frontier_json",
            "input_frontier_json_sha256",
            stage2_path,
            "stage5_stage2",
        ),
        (
            "input_adiabatic_json",
            "input_adiabatic_json_sha256",
            stage4_path,
            "stage5_stage4",
        ),
    )
    for path_key, sha_key, expected_path, label in dependencies:
        recorded_path = _resolved_record_path(stage5.get(path_key), stage5_path)
        if recorded_path != expected_path.resolve():
            return f"{label}_path_mismatch"
        expected_sha = stage5.get(sha_key)
        try:
            observed_sha = file_sha256(expected_path)
        except OSError:
            return f"{label}_disappeared_during_provenance_check"
        if not isinstance(expected_sha, str) or observed_sha != expected_sha:
            return f"{label}_hash_mismatch"

    stage4_stage2_path = _resolved_record_path(
        stage4.get("input_frontier_json"), stage4_path
    )
    if stage4_stage2_path != stage2_path.resolve():
        return "stage4_stage2_path_mismatch"
    try:
        stage2_sha = file_sha256(stage2_path)
    except OSError:
        return "stage2_disappeared_during_transitive_check"
    if stage4.get("input_frontier_json_sha256") != stage2_sha:
        return "stage4_stage2_hash_mismatch"
    return None


def collect_job(
    project_root: Path,
    job: WorkflowJob,
    direction: str,
    *,
    expect_stage5: bool = True,
    expected_thermal_models: Sequence[str] = ("rrho", "qrrho"),
) -> Tuple[Dict[str, Any], Dict[int, Optional[Mapping[str, Any]]]]:
    root = _job_root(project_root, job)
    paths = _stage_paths(root, job.tag, direction)
    diagnostics: Dict[int, Dict[str, Any]] = {}
    payloads: Dict[int, Optional[Mapping[str, Any]]] = {}
    for stage, path in paths.items():
        payload, load_error = _safe_json(path)
        payloads[stage] = payload
        diagnostics[stage] = {
            "path": str(path),
            "status": _status_for(payload, load_error, stage),
            "load_error": load_error,
            "error": _error_fields(payload),
        }
    pending_common_reference = _pending_common_reference_recompute(
        root, job.tag, direction
    )
    if pending_common_reference:
        reason = (
            "a recovered common reference invalidated this direction; "
            "Stage 4/5 must be recomputed from the selected Stage 2"
        )
        diagnostics[4]["status"] = "stale_upstream"
        diagnostics[4]["provenance_error"] = reason
        diagnostics[5]["status"] = "stale_upstream"
        diagnostics[5]["provenance_error"] = reason
    terminal_stage_outcomes: Dict[int, Dict[str, Any]] = {}
    for stage, path in paths.items():
        terminal = _terminal_stage_gate(
            root=root,
            job=job,
            direction=direction,
            stage=stage,
            result_path=path,
        )
        if terminal is None:
            continue
        terminal_stage_outcomes[stage] = terminal
        terminal_status = terminal.get("status")
        diagnostics[stage]["status"] = (
            str(terminal_status)
            if isinstance(terminal_status, str)
            else "retry_state_corrupt"
        )
        diagnostics[stage]["terminal_retry_outcome"] = terminal
        diagnostics[stage]["terminal_error"] = str(
            terminal.get("reason")
            or f"latest runner/retry outcome is {diagnostics[stage]['status']}"
        )
    stage1 = payloads[1]
    stage2 = payloads[2]
    stage4 = payloads[4]
    stage5 = payloads[5]
    stage1_input_provenance_error = _validated_stage1_job_inputs(
        job=job,
        stage1_path=paths[1],
        stage1=stage1,
    )
    if (
        stage1_input_provenance_error is not None
        and diagnostics[1]["status"] == "success"
    ):
        diagnostics[1]["status"] = "stale_upstream"
        diagnostics[1]["provenance_error"] = stage1_input_provenance_error
    stage2_provenance_error = _validated_stage2_stage1_chain(
        tag=job.tag,
        stage1_path=paths[1],
        stage2_path=paths[2],
        stage1=stage1,
        stage2=stage2,
    )
    if stage2_provenance_error is not None and diagnostics[2]["status"] == "success":
        diagnostics[2]["status"] = "stale_upstream"
        diagnostics[2]["provenance_error"] = stage2_provenance_error
    state_policy = job.electronic_state_policy.get(direction, {})
    state_policy_validation = _validate_electronic_state_policy_artifacts(
        stage4_path=paths[4],
        stage4=stage4,
        tag=job.tag,
        direction=direction,
        policy=state_policy if isinstance(state_policy, Mapping) else {},
    )
    if (
        state_policy_validation.get("status") == "failed"
        and diagnostics[4]["status"] == "success"
    ):
        diagnostics[4]["status"] = "electronic_state_rejected"
        diagnostics[4]["electronic_state_error"] = str(
            state_policy_validation.get("reason")
            or "electronic-state policy was not satisfied"
        )
    stage5_provenance_error = _validated_stage5_chain(
        tag=job.tag,
        direction=direction,
        stage1_path=paths[1],
        stage2_path=paths[2],
        stage4_path=paths[4],
        stage5_path=paths[5],
        stage1=stage1,
        stage2=stage2,
        stage4=stage4,
        stage5=stage5,
    )
    if stage5_provenance_error is not None:
        if 5 not in terminal_stage_outcomes:
            diagnostics[5]["status"] = "stale_upstream"
            diagnostics[5]["provenance_error"] = stage5_provenance_error
    if pending_common_reference:
        stage5_provenance_error = (
            "new_common_reference_pending_direction_recompute"
        )
    reference, target, electronic_contract, electronic_error = _validated_electronic_pair(
        tag=job.tag,
        direction=direction,
        stage1_path=paths[1],
        stage2_path=paths[2],
        stage4_path=paths[4],
        stage1=stage1,
        stage2=stage2,
        stage4=stage4,
    )
    if electronic_error is not None:
        if diagnostics[4]["status"] == "success":
            diagnostics[4]["status"] = "stale_upstream"
            diagnostics[4]["provenance_error"] = electronic_error
        if expect_stage5 and diagnostics[5]["status"] == "success":
            stage5_provenance_error = f"stage5_electronic_chain_{electronic_error}"
            diagnostics[5]["status"] = "stale_upstream"
            diagnostics[5]["provenance_error"] = stage5_provenance_error
    upstream_terminal_or_policy_failure = next(
        (
            (stage, diagnostics[stage]["status"])
            for stage in (1, 2, 4)
            if diagnostics[stage]["status"] != "success"
        ),
        None,
    )
    if upstream_terminal_or_policy_failure is not None:
        failed_stage, failed_status = upstream_terminal_or_policy_failure
        reference = None
        target = None
        electronic_contract = None
        # A concrete chain-validation error is more actionable than the generic
        # status it causes (for example, stale_upstream after a hash mismatch).
        # Terminal retry and electronic-state policy outcomes still gate an
        # otherwise valid pair because those paths leave this error unset.
        if electronic_error is None:
            electronic_error = (
                f"stage{failed_stage}_terminal_or_policy_status_{failed_status}"
            )
        if expect_stage5 and diagnostics[5]["status"] == "success":
            stage5_provenance_error = f"stage5_{electronic_error}"
            diagnostics[5]["status"] = "stale_upstream"
            diagnostics[5]["provenance_error"] = stage5_provenance_error
    stage5_contract_error: Optional[str] = None
    stage5_thermal_error: Optional[str] = None
    if (
        expect_stage5
        and diagnostics[5]["status"] == "success"
        and isinstance(stage5, Mapping)
    ):
        try:
            _calibration_contract(stage5)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            stage5_contract_error = f"{type(exc).__name__}: {exc}"
            diagnostics[5]["status"] = "invalid_contract"
            diagnostics[5]["contract_error"] = stage5_contract_error
    if (
        expect_stage5
        and diagnostics[5]["status"] == "success"
        and isinstance(stage5, Mapping)
    ):
        components = stage5.get("state_gibbs_components")
        missing_models: List[str] = []
        for model in expected_thermal_models:
            values = components.get(model) if isinstance(components, Mapping) else None
            if (
                not isinstance(values, Mapping)
                or _finite_number(values.get("reference_gibbs_hartree")) is None
                or _finite_number(values.get("target_gibbs_hartree")) is None
            ):
                missing_models.append(str(model))
        if missing_models:
            stage5_thermal_error = (
                "Stage-5 success lacks finite reference/target Gibbs values for "
                f"requested thermal models {missing_models}"
            )
            diagnostics[5]["status"] = "invalid_thermal_payload"
            diagnostics[5]["thermal_error"] = stage5_thermal_error
    if not expect_stage5:
        diagnostics[5]["status"] = "not_requested"
        diagnostics[5]["provenance_error"] = None
        stage5_provenance_error = None
    required_stages = (1, 2, 4, 5) if expect_stage5 else (1, 2, 4)
    failure = _failure_summary(
        diagnostics, root, required_stages=required_stages
    )
    retry_history = _retry_history(root, direction)
    frequency_pointer = _active_frequency_pointer_summary(
        root, job.tag, direction
    )
    row: Dict[str, Any] = {
        "case_id": job.case_id,
        "conformer_id": job.conformer_id,
        "tag": job.tag,
        "direction": direction,
        "composition": dict(job.composition),
        "job_root": str(root),
        "metadata_json": str(job.metadata_json),
        "stage1_status": diagnostics[1]["status"],
        "stage1_input_provenance_error": stage1_input_provenance_error,
        "stage2_status": diagnostics[2]["status"],
        "stage2_provenance_error": stage2_provenance_error,
        "stage4_status": diagnostics[4]["status"],
        "stage5_status": diagnostics[5]["status"],
        "stage5_provenance_error": stage5_provenance_error,
        "stage5_contract_error": stage5_contract_error,
        "stage5_thermal_error": stage5_thermal_error,
        "pending_common_reference_recompute": pending_common_reference,
        "terminal_stage_outcomes": {
            str(stage): value for stage, value in terminal_stage_outcomes.items()
        },
        "electronic_state_policy": dict(state_policy)
        if isinstance(state_policy, Mapping)
        else {},
        "electronic_state_policy_validation": state_policy_validation,
        "frequency_recovery": frequency_pointer or None,
        "frequency_recovery_partial_sign_success": (
            frequency_pointer.get("partial_sign_success") is True
        ),
        "frequency_recovery_minimum_not_guaranteed": (
            frequency_pointer.get("minimum_not_guaranteed") is True
        ),
        "frequency_recovery_minimum_validated": (
            frequency_pointer.get("minimum_validated") is True
        ),
        "frequency_recovery_exact_hessian_status": frequency_pointer.get(
            "exact_hessian_status"
        ),
        "frequency_recovery_exact_hessian_corrections_used": frequency_pointer.get(
            "exact_hessian_corrections_used"
        ),
        "frequency_recovery_linked_hessian_cycle_limit": frequency_pointer.get(
            "linked_hessian_cycle_limit"
        ),
        "frequency_recovery_linked_hessian_cycles_used": frequency_pointer.get(
            "linked_hessian_cycles_used"
        ),
        "status": (
            "success"
            if all(diagnostics[stage]["status"] == "success" for stage in required_stages)
            else "failed"
        ),
        "failure_stage": failure.get("stage") if failure else None,
        "failure_kind": failure.get("kind") if failure else None,
        "failure_type": (
            failure.get("error", {}).get("type")
            if failure and isinstance(failure.get("error"), Mapping)
            else None
        ),
        "failure_message": (
            failure.get("error", {}).get("message")
            if failure and isinstance(failure.get("error"), Mapping)
            else None
        ),
        "pipeline_failure": failure,
        "stage_diagnostics": {str(key): value for key, value in diagnostics.items()},
        "retry_attempt_count": retry_history["attempt_count"],
        "retry_correction_count": retry_history["correction_count"],
        "retry_handler_counts": retry_history["handler_counts"],
        "retry_action_counts": retry_history["action_counts"],
        "retry_history": retry_history,
    }
    row["reference_electronic_hartree"] = reference
    row["target_electronic_hartree"] = target
    row["electronic_contract"] = electronic_contract
    row["electronic_provenance_error"] = electronic_error
    if diagnostics[4]["status"] == "success" and isinstance(stage4, Mapping):
        row.update(_radical_fields(stage4))
    else:
        row.update(_radical_fields(None))
    if (
        expect_stage5
        and diagnostics[5]["status"] == "success"
        and isinstance(stage5, Mapping)
    ):
        row["paired_electrode_potential_V"] = stage5.get("electrode_potential_V")
        row["paired_electrode_potential_V_by_model"] = stage5.get(
            "electrode_potential_V_by_model"
        )
    return row, payloads


def _calibration_contract(data: Mapping[str, Any]) -> Dict[str, Any]:
    calibration = data.get("reference_electrode_calibration")
    if not isinstance(calibration, Mapping):
        raise ValueError(f"Stage-5 result {data.get('tag')} lacks calibration")
    contract = {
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
    nonempty_string_fields = (
        "direction",
        "reaction_definition",
        "thermal_phase",
        "phase",
        "high_level_method_signature",
        "thermal_method_signature",
        "reference_profile_signature",
        "equation_id",
    )
    invalid_strings = [
        key
        for key in nonempty_string_fields
        if not isinstance(contract.get(key), str) or not str(contract[key]).strip()
    ]
    if invalid_strings:
        raise ValueError(
            "Stage-5 calibration contract lacks non-empty fields "
            f"{invalid_strings}"
        )
    temperature = _finite_number(contract.get("temperature_K"))
    multiplier = _finite_number(contract.get("direction_multiplier"))
    reference_potential = _finite_number(
        contract.get("absolute_reference_potential_V")
    )
    electron_count = contract.get("electron_count")
    if temperature is None or temperature <= 0.0:
        raise ValueError("Stage-5 calibration temperature_K must be finite and positive")
    if multiplier is None:
        raise ValueError("Stage-5 calibration direction_multiplier must be finite")
    if reference_potential is None:
        raise ValueError(
            "Stage-5 calibration absolute_reference_potential_V must be finite"
        )
    if (
        isinstance(electron_count, bool)
        or not isinstance(electron_count, int)
        or electron_count <= 0
    ):
        raise ValueError("Stage-5 calibration electron_count must be a positive integer")
    contract["temperature_K"] = temperature
    contract["direction_multiplier"] = multiplier
    contract["absolute_reference_potential_V"] = reference_potential
    contract["electron_count"] = electron_count
    return contract


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None


def _model_minimum(
    entries: Sequence[Tuple[str, float, float]],
    contract: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    reference_tag, reference_value = min(
        ((tag, reference) for tag, reference, _ in entries), key=lambda item: item[1]
    )
    target_tag, target_value = min(
        ((tag, target) for tag, _, target in entries), key=lambda item: item[1]
    )
    delta_ev = (target_value - reference_value) * HARTREE_TO_EV
    result: Dict[str, Any] = {
        "reference_selected_tag": reference_tag,
        "reference_minimum_hartree": reference_value,
        "target_selected_tag": target_tag,
        "target_minimum_hartree": target_value,
        "reaction_delta_eV": delta_ev,
    }
    if contract is not None:
        result["electrode_potential_V"] = (
            float(contract["direction_multiplier"])
            * delta_ev
            / int(contract["electron_count"])
            - float(contract["absolute_reference_potential_V"])
        )
    else:
        result["electrode_potential_V"] = None
        result["warning"] = "no_successful_stage5_calibration_contract"
    return result


def aggregate_case(
    case_id: str,
    direction: str,
    records: Sequence[Tuple[Dict[str, Any], Dict[int, Optional[Mapping[str, Any]]]]],
    *,
    expect_stage5: bool = True,
    expected_thermal_models: Sequence[str] = ("rrho", "qrrho"),
) -> Dict[str, Any]:
    expected = len(records)
    aggregation_errors: List[str] = []
    contracts: List[Mapping[str, Any]] = []
    for row, payloads in records:
        stage5 = payloads[5]
        if (
            expect_stage5
            and row.get("stage5_status") == "success"
            and isinstance(stage5, Mapping)
            and stage5.get("status") == "success"
        ):
            contracts.append(_calibration_contract(stage5))
    contract: Optional[Mapping[str, Any]] = contracts[0] if contracts else None
    if contract is not None and any(candidate != contract for candidate in contracts[1:]):
        aggregation_errors.append(
            "successful conformers have different Stage-5 calibration/thermal contracts"
        )
        contract = None

    models: Dict[str, Any] = {}
    electronic_entries: List[Tuple[str, float, float]] = []
    electronic_contracts: List[Mapping[str, Any]] = []
    for row, _ in records:
        reference = _finite_number(row.get("reference_electronic_hartree"))
        target = _finite_number(row.get("target_electronic_hartree"))
        if reference is not None and target is not None:
            electronic_entries.append((row["tag"], reference, target))
            row_contract = row.get("electronic_contract")
            if not isinstance(row_contract, Mapping):
                aggregation_errors.append(
                    f"electronic contract is missing for conformer {row.get('tag')}"
                )
                continue
            electronic_contracts.append(row_contract)
    if electronic_entries and len(electronic_entries) == len(electronic_contracts):
        canonical_electronic = json.dumps(
            dict(electronic_contracts[0]), sort_keys=True, separators=(",", ":")
        )
        if any(
            json.dumps(dict(candidate), sort_keys=True, separators=(",", ":"))
            != canonical_electronic
            for candidate in electronic_contracts[1:]
        ):
            aggregation_errors.append(
                "successful conformers have different electronic contracts"
            )
        else:
            models["electronic"] = _model_minimum(electronic_entries, contract)
            models["electronic"]["electronic_contract"] = dict(
                electronic_contracts[0]
            )

    for model in (
        tuple(expected_thermal_models)
        if expect_stage5 and not aggregation_errors
        else ()
    ):
        thermal_entries: List[Tuple[str, float, float]] = []
        for row, payloads in records:
            stage5 = payloads[5]
            if (
                row.get("stage5_status") != "success"
                or not isinstance(stage5, Mapping)
                or stage5.get("status") != "success"
            ):
                continue
            components = stage5.get("state_gibbs_components")
            model_data = components.get(model) if isinstance(components, Mapping) else None
            if not isinstance(model_data, Mapping):
                continue
            reference = _finite_number(model_data.get("reference_gibbs_hartree"))
            target = _finite_number(model_data.get("target_gibbs_hartree"))
            if reference is not None and target is not None:
                thermal_entries.append((row["tag"], reference, target))
        if thermal_entries:
            models[model] = _model_minimum(thermal_entries, contract)

    stage5_success = sum(1 for row, _ in records if row["stage5_status"] == "success")
    required_success = sum(1 for row, _ in records if row["status"] == "success")
    incomplete_frequency_tags = sorted(
        str(row["tag"])
        for row, _ in records
        if row.get("frequency_recovery_minimum_not_guaranteed") is True
    )
    linked_hessian_cycle_limit_by_tag = {
        str(row["tag"]): row["frequency_recovery_linked_hessian_cycle_limit"]
        for row, _ in records
        if isinstance(
            row.get("frequency_recovery_linked_hessian_cycle_limit"), int
        )
        and not isinstance(
            row.get("frequency_recovery_linked_hessian_cycle_limit"), bool
        )
    }
    linked_hessian_cycles_used_by_tag = {
        str(row["tag"]): row["frequency_recovery_linked_hessian_cycles_used"]
        for row, _ in records
        if isinstance(
            row.get("frequency_recovery_linked_hessian_cycles_used"), int
        )
        and not isinstance(
            row.get("frequency_recovery_linked_hessian_cycles_used"), bool
        )
    }
    return {
        "case_id": case_id,
        "direction": direction,
        "status": (
            "contract_mismatch"
            if aggregation_errors
            else "success"
            if required_success == expected
            else "partial_success"
            if required_success
            else "no_successful_required_result"
        ),
        "expected_conformer_count": expected,
        "successful_conformer_count": required_success,
        "successful_stage5_conformer_count": stage5_success,
        "stage5_expected": expect_stage5,
        "combination_policy": "independent_reference_and_target_sampled_state_minima",
        "sampled_minimum_not_guaranteed": (
            required_success != expected
            or bool(incomplete_frequency_tags)
            or bool(aggregation_errors)
        ),
        "frequency_recovery_minimum_not_guaranteed": bool(
            incomplete_frequency_tags
        ),
        "incomplete_frequency_recovery_tags": incomplete_frequency_tags,
        "frequency_recovery_linked_hessian_cycle_limit_by_tag": (
            linked_hessian_cycle_limit_by_tag
        ),
        "frequency_recovery_linked_hessian_cycles_used_by_tag": (
            linked_hessian_cycles_used_by_tag
        ),
        "contract": dict(contract) if contract is not None else None,
        "aggregation_errors": aggregation_errors,
        "models": models,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    columns = [
        "case_id",
        "conformer_id",
        "tag",
        "direction",
        "status",
        "stage1_status",
        "stage2_status",
        "stage4_status",
        "stage5_status",
        "stage2_provenance_error",
        "electronic_provenance_error",
        "stage5_provenance_error",
        "stage5_contract_error",
        "stage5_thermal_error",
        "pending_common_reference_recompute",
        "frequency_recovery_partial_sign_success",
        "frequency_recovery_minimum_not_guaranteed",
        "frequency_recovery_minimum_validated",
        "frequency_recovery_exact_hessian_status",
        "frequency_recovery_exact_hessian_corrections_used",
        "frequency_recovery_linked_hessian_cycle_limit",
        "frequency_recovery_linked_hessian_cycles_used",
        "failure_stage",
        "failure_kind",
        "failure_type",
        "failure_message",
        "radical_classification",
        "radical_dominant_fragment_id",
        "retry_attempt_count",
        "retry_correction_count",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def collect(
    manifest_path: Path,
    project_root: Path,
    *,
    expect_stage5: Optional[bool] = None,
    thermal_model: Optional[str] = None,
) -> Dict[str, Any]:
    manifest_path = Path(manifest_path).expanduser().resolve()
    project_root = Path(project_root).expanduser().resolve()
    manifest = load_workflow_manifest(manifest_path)
    run_summary, _ = _safe_json(
        project_root / "pipeline" / "latest_run_summary.json"
    )
    resolved_run_protocol: Mapping[str, Any] = {}
    if (
        isinstance(run_summary, Mapping)
        and run_summary.get("schema_version") == "direct-solution-run-summary-v1"
    ):
        recorded_manifest = run_summary.get("manifest")
        current_manifest_snapshot = manifest.as_dict()
        recorded_path = (
            recorded_manifest.get("manifest_path")
            if isinstance(recorded_manifest, Mapping)
            else None
        )
        if (
            isinstance(recorded_path, str)
            and Path(recorded_path).expanduser().resolve() == manifest_path
            and run_summary.get("manifest_file_sha256") == file_sha256(manifest_path)
            and dict(recorded_manifest) == current_manifest_snapshot
            and isinstance(run_summary.get("protocol"), Mapping)
        ):
            resolved_run_protocol = run_summary["protocol"]
    if expect_stage5 is None:
        configured = resolved_run_protocol.get(
            "run_stage5", manifest.protocol.get("run_stage5", True)
        )
        if not isinstance(configured, bool):
            raise ValueError("manifest.protocol.run_stage5 must be a boolean")
        expect_stage5 = configured
    configured_thermal_model = (
        thermal_model
        if thermal_model is not None
        else resolved_run_protocol.get(
            "thermal_model", manifest.protocol.get("thermal_model", "both")
        )
    )
    if configured_thermal_model not in {"rrho", "qrrho", "both"}:
        raise ValueError(
            "manifest.protocol.thermal_model must be rrho, qrrho, or both"
        )
    expected_thermal_models = (
        ("rrho", "qrrho")
        if configured_thermal_model == "both"
        else (str(configured_thermal_model),)
    )
    rows: List[Dict[str, Any]] = []
    grouped: Dict[Tuple[str, str], List[Any]] = {}
    for job in manifest.jobs:
        for direction in job.directions:
            record = collect_job(
                project_root,
                job,
                direction,
                expect_stage5=expect_stage5,
                expected_thermal_models=expected_thermal_models,
            )
            rows.append(record[0])
            grouped.setdefault((job.case_id, direction), []).append(record)
    cases = [
        aggregate_case(
            case_id,
            direction,
            records,
            expect_stage5=expect_stage5,
            expected_thermal_models=expected_thermal_models,
        )
        for (case_id, direction), records in sorted(grouped.items())
    ]
    return {
        "schema_version": "direct-solution-collection-v1",
        "manifest": manifest.as_dict(),
        "project_root": str(project_root.resolve()),
        "stage5_expected": expect_stage5,
        "expected_thermal_models": list(expected_thermal_models),
        "rows": rows,
        "case_minima": cases,
        "failure_count": sum(1 for row in rows if row["status"] != "success"),
        "case_failure_count": sum(
            1 for case in cases if case["status"] not in {"success", "partial_success"}
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument(
        "--expect-stage5",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override manifest.protocol.run_stage5 when collecting an explicitly "
            "Stage-4-only electronic workflow."
        ),
    )
    parser.add_argument(
        "--thermal-model",
        choices=("rrho", "qrrho", "both"),
        default=None,
        help=(
            "Override the requested Stage-5 thermal models. By default a matching "
            "latest run summary, then manifest.protocol, then 'both' is used."
        ),
    )
    args = parser.parse_args()
    result = collect(
        Path(args.manifest),
        Path(args.project_root),
        expect_stage5=args.expect_stage5,
        thermal_model=args.thermal_model,
    )
    output = Path(args.output_json).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(output)
    if args.output_csv:
        _write_csv(Path(args.output_csv).resolve(), result["rows"])
    print(output)
    return 1 if result["failure_count"] or result["case_failure_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
