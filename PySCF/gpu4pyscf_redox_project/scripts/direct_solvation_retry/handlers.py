"""MISPR/Custodian-style error handlers for direct-solvation stages.

Handlers never execute quantum chemistry or mutate an input file.  Each one
recognizes structured stage evidence and returns an ordered recipe of
declarative corrections.  The engine applies at most one recipe item per new
attempt and records it in correction history.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Iterable, Optional, Sequence, Tuple

from .evidence import StageEvidence
from .models import (
    Attempt,
    CorrectionAction,
    CorrectionHistory,
    FailureEvent,
    thaw_json,
)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _failed_gate(value: Any) -> bool:
    record = _mapping(value)
    status = str(record.get("status", "")).lower()
    return (
        record.get("passed") is False
        or record.get("valid") is False
        or record.get("converged") is False
        or status in {"failed", "failure", "rejected", "invalid", "mismatch"}
    )


def _contains(text: str, tokens: Iterable[str]) -> bool:
    return any(token in text for token in tokens)


def _classification_text(evidence: StageEvidence) -> str:
    """Prefer the structured primary error, falling back to an orphaned log."""
    primary = evidence.primary_text.strip()
    return primary if primary else evidence.all_text


class ErrorHandler(ABC):
    name = "ErrorHandler"
    priority = 0

    def _event(
        self,
        attempt: Attempt,
        *,
        category: str,
        message: str,
        retryable: bool = True,
        details: Optional[Mapping[str, Any]] = None,
    ) -> FailureEvent:
        return FailureEvent(
            handler=self.name,
            category=category,
            stage=attempt.stage,
            state_id=attempt.state_id,
            message=message,
            priority=self.priority,
            retryable=retryable,
            details=details or {},
        )

    def _action(
        self,
        event: FailureEvent,
        action_type: str,
        reason: str,
        *,
        parameters: Optional[Mapping[str, Any]] = None,
        invalidates: Sequence[str] = (),
        prerequisites: Sequence[str] = (),
        max_applications: int = 1,
    ) -> CorrectionAction:
        return CorrectionAction(
            handler=self.name,
            action_type=action_type,
            event_id=event.event_id,
            reason=reason,
            parameters=parameters or {},
            invalidates=tuple(invalidates),
            prerequisites=tuple(prerequisites),
            max_applications=max_applications,
        )

    @abstractmethod
    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        raise NotImplementedError

    @abstractmethod
    def corrections(
        self,
        event: FailureEvent,
        evidence: StageEvidence,
        attempt: Attempt,
        history: CorrectionHistory,
    ) -> Tuple[CorrectionAction, ...]:
        raise NotImplementedError


class InputAndProvenanceHandler(ErrorHandler):
    name = "InputAndProvenanceHandler"
    priority = 1000

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        mismatches = []
        result_stage = evidence.result.get("stage")
        if result_stage and str(result_stage) != attempt.stage:
            mismatches.append(f"stage={result_stage!r} expected {attempt.stage!r}")
        result_case = evidence.result.get("case_id")
        if result_case and str(result_case) != attempt.case_id:
            mismatches.append(f"case_id={result_case!r} expected {attempt.case_id!r}")
        validation = _mapping(evidence.result.get("provenance_validation"))
        if _failed_gate(validation):
            mismatches.append("structured provenance validation failed")
        input_issues = [
            issue.to_dict()
            for issue in evidence.artifact_issues
            if _contains(issue.role.lower(), ("input", "source", "upstream", "profile"))
        ]
        primary = _classification_text(evidence)
        if _contains(
            primary,
            (
                "provenance",
                "stale artifact",
                "stale result",
                "hash mismatch",
                "sha256 mismatch",
                "changed after",
                "belongs to a different",
                "input contract",
                "input is missing",
                "input file is missing",
                "source input is missing",
                "recorded input does not exist",
                "stagecurrenterror",
            ),
        ):
            mismatches.append(evidence.error_message or evidence.error_type)
        if not mismatches and not input_issues:
            return ()
        trusted = evidence.metadata.get("trusted_input_available") is not False
        return (
            self._event(
                attempt,
                category="input_or_provenance_mismatch",
                message="; ".join(mismatches) or "declared input artifact failed integrity validation",
                retryable=trusted,
                details={"mismatches": mismatches, "input_artifact_issues": input_issues},
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        return (
            self._action(
                event,
                "rebuild_input_and_provenance_manifest",
                "Re-resolve every input from its trusted source and bind path, hash, method, state, and generation before retrying.",
                parameters={
                    "source_policy": "trusted_pristine_source_only",
                    "require_hash_revalidation": True,
                    "reuse_stale_result": False,
                },
                invalidates=("current_stage", "dependent_downstream_stages"),
                prerequisites=("trusted_pristine_input",),
            ),
            self._action(
                event,
                "restart_generation_from_pristine_input",
                "A second provenance failure requires a clean generation rather than a checkpoint derived from suspect inputs.",
                parameters={"force_mode": 1, "restart_mode": "pristine"},
                invalidates=("all_attempts_in_current_generation",),
                prerequisites=("trusted_pristine_input",),
            ),
        )


class ArtifactCorruptionHandler(ErrorHandler):
    name = "ArtifactCorruptionHandler"
    priority = 990

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        primary = _classification_text(evidence)
        corrupt_text = _contains(
            primary,
            (
                "jsondecodeerror",
                "cannot parse",
                "corrupt",
                "truncated",
                "badzipfile",
                "eoferror",
                "cannot read frequency npz",
            ),
        )
        if not evidence.artifact_issues and not evidence.parse_errors and not corrupt_text:
            return ()
        details = {
            "artifact_issues": [issue.to_dict() for issue in evidence.artifact_issues],
            "parse_errors": list(evidence.parse_errors),
        }
        return (
            self._event(
                attempt,
                category="artifact_corruption",
                message=evidence.error_message or "an artifact is missing, unreadable, truncated, or has a mismatched checksum",
                retryable=True,
                details=details,
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        return (
            self._action(
                event,
                "quarantine_and_regenerate_artifacts",
                "Never reuse a corrupt artifact; quarantine it and rebuild from the nearest verified parent artifact.",
                parameters={
                    "quarantine": True,
                    "require_parent_sha256": True,
                    "atomic_output_required": True,
                },
                invalidates=("corrupt_artifacts", "dependent_downstream_stages"),
                prerequisites=("verified_parent_artifact",),
            ),
            self._action(
                event,
                "restart_generation_from_pristine_input",
                "Repeated corruption makes the checkpoint lineage untrustworthy.",
                parameters={"force_mode": 1, "restart_mode": "pristine"},
                invalidates=("current_generation",),
                prerequisites=("trusted_pristine_input",),
            ),
        )


class OOMHandler(ErrorHandler):
    name = "OOMHandler"
    priority = 950

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        runtime_reason = str(evidence.runtime.get("termination_reason", "")).lower()
        text = f"{evidence.all_text}\n{runtime_reason}"
        if not _contains(
            text,
            (
                "out of memory",
                "outofmemoryerror",
                "cudaerrormemoryallocation",
                "cuda error: out of memory",
                "cublas_status_alloc_failed",
                "oom-kill",
                "oom_kill",
                "killed process",
                "memoryerror",
            ),
        ):
            return ()
        return (
            self._event(
                attempt,
                category="resource_out_of_memory",
                message=evidence.error_message or "process exhausted host or accelerator memory",
                details={"runtime": evidence.runtime.to_dict()},
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        checkpoint = evidence.metadata.get("safe_checkpoint_path")
        return (
            self._action(
                event,
                "reschedule_exclusive_accelerator",
                "First remove accelerator co-tenancy; an OOM is a resource failure, not a reason to alter the Hamiltonian.",
                parameters={
                    "max_jobs_per_accelerator": 1,
                    "restart_from": checkpoint or "last_verified_checkpoint",
                    "preserve_method": True,
                },
                prerequisites=("scheduler_resource_control", "verified_checkpoint_or_pristine_input"),
                max_applications=2,
            ),
            self._action(
                event,
                "reduce_backend_memory_footprint",
                "Use backend-supported batching and smaller grids-per-batch while preserving numerical thresholds and method identity.",
                parameters={
                    "preserve_hamiltonian": True,
                    "reduce_batch_size": True,
                    "release_gpu_cache_between_stages": True,
                },
                prerequisites=("backend_memory_controls",),
            ),
        )


class WalltimePreemptionHandler(ErrorHandler):
    name = "WalltimePreemptionHandler"
    priority = 940

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        reason = str(evidence.runtime.get("termination_reason", "")).lower()
        scheduler = str(evidence.runtime.get("scheduler_state", "")).lower()
        text = f"{evidence.all_text}\n{reason}\n{scheduler}"
        if not _contains(
            text,
            (
                "time limit",
                "timelimit",
                "walltime",
                "preempted",
                "preemption",
                "job requeued",
                "received sigterm",
                "signal 15",
            ),
        ):
            return ()
        return (
            self._event(
                attempt,
                category="walltime_or_preemption",
                message=evidence.error_message or "scheduler stopped the calculation before a terminal result was written",
                details={"runtime": evidence.runtime.to_dict()},
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        return (
            self._action(
                event,
                "resume_after_preemption",
                "Resume only from the most recent verified atomic checkpoint and request graceful preemption signaling.",
                parameters={
                    "restart_from": evidence.metadata.get("safe_checkpoint_path", "last_verified_checkpoint"),
                    "checkpoint_before_signal_seconds": 300,
                    "preserve_method": True,
                },
                prerequisites=("verified_checkpoint_or_pristine_input",),
                max_applications=2,
            ),
            self._action(
                event,
                "request_longer_walltime",
                "Repeated clean preemption requires a larger scheduler time allocation.",
                parameters={"walltime_multiplier": 1.5, "maximum_multiplier": 3.0},
                prerequisites=("scheduler_walltime_control",),
            ),
        )


class PCMBackendHandler(ErrorHandler):
    name = "PCMBackendHandler"
    priority = 900

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        primary = _classification_text(evidence)
        if _contains(
            primary,
            (
                "unsupported solvent hessian backend",
                "hessian capability",
                "hessian component",
                "hessian provenance",
            ),
        ):
            # The PCM wrapper can appear in a Hessian exception even though
            # the actionable failure is backend capability/provenance.
            return ()
        pcm_type = _contains(evidence.error_type.lower(), ("pcm", "solvent", "cavity"))
        pcm_message = _contains(
            primary,
            (
                "pcm solver",
                "pcm response",
                "pcm gradient",
                "solvent gradient",
                "solvent hessian",
                "cavity construction",
                "surface charge",
                "with_solvent",
                "lebedev",
                "cosmo matrix",
            ),
        )
        validation = _mapping(evidence.result.get("pcm_backend_validation"))
        if not (pcm_type or pcm_message or _failed_gate(validation)):
            return ()
        return (
            self._event(
                attempt,
                category="pcm_backend_failure",
                message=evidence.error_message or "implicit-solvent backend failed its runtime contract",
                details={"pcm_backend_validation": thaw_json(validation)},
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        return (
            self._action(
                event,
                "reinitialize_pcm_backend",
                "Discard geometry-dependent cavity/response caches and rebuild PCM at the same geometry and Hamiltonian.",
                parameters={
                    "clear_geometry_dependent_cache": True,
                    "preserve_pcm_model_epsilon_and_radii": True,
                    "fresh_density_guess": False,
                },
                max_applications=2,
            ),
            self._action(
                event,
                "tighten_pcm_numerics",
                "Retry a numerically unstable PCM solve with tighter response convergence and a supported surface grid.",
                parameters={
                    "preserve_physical_pcm_contract": True,
                    "tighten_response_tolerance": True,
                    "increase_surface_grid_within_profile": True,
                },
                prerequisites=("profile_allows_pcm_numerical_refinement",),
            ),
        )


class HessianCapabilityHandler(ErrorHandler):
    name = "HessianCapabilityHandler"
    priority = 880

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        primary = _classification_text(evidence)
        frequency_gate = _contains(primary, ("imaginaryfrequencyerror", "non-positive-frequency hard gate"))
        validation = _mapping(evidence.result.get("hessian_capability_validation"))
        matched = not frequency_gate and (
            _contains(
                primary,
                (
                    "unsupported solvent hessian backend",
                    "hessian capability",
                    "hessian component",
                    "hessian provenance",
                    "auxbasis_response",
                    "analytic hessian",
                    "hessian().kernel",
                ),
            )
            or _failed_gate(validation)
        )
        if not matched:
            return ()
        alternatives = evidence.capabilities.get("compatible_hessian_backends", ())
        retryable = bool(alternatives) or evidence.capabilities.get("hessian_transient_failure") is True
        return (
            self._event(
                attempt,
                category="hessian_backend_capability",
                message=evidence.error_message or "requested Hessian is unsupported or failed its capability/provenance contract",
                retryable=retryable,
                details={
                    "validation": thaw_json(validation),
                    "compatible_backends": thaw_json(alternatives),
                },
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        alternatives = thaw_json(evidence.capabilities.get("compatible_hessian_backends", ()))
        if alternatives:
            return (
                self._action(
                    event,
                    "select_profile_compatible_hessian_backend",
                    "Select an explicitly validated backend implementation; never silently finite-difference a full Hessian when policy forbids it.",
                    parameters={
                        "compatible_backends": alternatives,
                        "full_numerical_hessian_allowed": False,
                        "require_component_provenance": True,
                    },
                    invalidates=("frequency_and_thermochemistry_artifacts",),
                    prerequisites=("compatible_hessian_backends",),
                ),
            )
        if evidence.capabilities.get("hessian_transient_failure") is True:
            return (
                self._action(
                    event,
                    "restart_hessian_backend",
                    "Recreate the backend after a classified transient failure without changing the Hessian policy.",
                    parameters={"preserve_hessian_policy": True, "clear_backend_cache": True},
                    prerequisites=("hessian_transient_failure",),
                ),
            )
        return ()


class CoordinateSystemHandler(ErrorHandler):
    name = "CoordinateSystemHandler"
    priority = 850

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        primary = _classification_text(evidence)
        validation = _mapping(evidence.result.get("coordinate_system_validation"))
        if not (
            _contains(
                primary,
                (
                    "linear bend",
                    "linear angle",
                    "torsion",
                    "internal coordinate",
                    "delocalized internal coordinate",
                    "coordinate system",
                    "cartesian transform",
                    "borked",
                    "failed to build coordinates",
                ),
            )
            or _failed_gate(validation)
        ):
            return ()
        return (
            self._event(
                attempt,
                category="optimizer_coordinate_system",
                message=evidence.error_message or "optimizer coordinate construction or transformation failed",
                details={"coordinate_system_validation": thaw_json(validation)},
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        return (
            self._action(
                event,
                "rebuild_internal_coordinates",
                "Regenerate internal coordinates from the last verified geometry, including linear-angle handling.",
                parameters={"rebuild": True, "detect_linear_angles": True},
                prerequisites=("verified_geometry_checkpoint",),
            ),
            self._action(
                event,
                "switch_optimizer_to_cartesian_coordinates",
                "A repeated internal-coordinate failure should use Cartesian coordinates for this attempt.",
                parameters={"coordinate_system": "cartesian", "preserve_convergence_thresholds": True},
                prerequisites=("optimizer_cartesian_mode",),
            ),
        )


class SCFConvergenceHandler(ErrorHandler):
    name = "SCFConvergenceHandler"
    priority = 830

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        error = evidence.error
        structured = isinstance(error.get("scf_context"), Mapping) or isinstance(error.get("scf_attempts"), tuple)
        gate = _mapping(evidence.result.get("scf_convergence_gate"))
        primary = _classification_text(evidence)
        primary_geometry = _contains(primary, ("geometry optimization did not converge", "converged=false"))
        matched = (
            evidence.error_type == "SCFConvergenceError"
            or structured
            or _failed_gate(gate)
            or (not primary_geometry and _contains(primary, ("scf did not converge", "scf failed", "unconverged scf")))
        )
        if not matched:
            return ()
        context = _mapping(error.get("scf_context"))
        attempts = error.get("scf_attempts", context.get("attempts", ()))
        return (
            self._event(
                attempt,
                category="scf_convergence",
                message=evidence.error_message or "SCF failed to converge before a required energy, gradient, or Hessian evaluation",
                details={"scf_attempts": thaw_json(attempts), "scf_context": thaw_json(context)},
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        cleanup = {"require_target_hamiltonian_cleanup": True, "require_zero_shift_final_scf": True}
        if attempt.stage != "stage4_adiabatic_relaxation":
            return (
                self._action(
                    event,
                    "increase_scf_iterations",
                    "Use one bounded extended-cycle attempt for non-Stage-4 SCF failures.",
                    parameters={
                        **cleanup,
                        "max_cycle_multiplier": 2.0,
                        "maximum_cycles": 600,
                    },
                    prerequisites=("backend_scf_iteration_control",),
                ),
            )
        raw_context = event.details.get("scf_context", {})
        context = raw_context if isinstance(raw_context, Mapping) else {}
        raw_phase = str(context.get("scf_phase", "")).strip().lower()
        if raw_phase == "final_single_point":
            recovery_phase = "final_sp"
        elif raw_phase == "geometry_evaluation" or "geometry_evaluation" in context:
            recovery_phase = "geometry"
        else:
            # Legacy/unstructured SCF failures do not prove which Stage-4
            # subphase failed.  Applying the selected remedy to both subphases
            # is safer than silently repeating an ineffective retry.
            recovery_phase = "both"
        cleanup = {**cleanup, "apply_to_phase": recovery_phase}
        raw_guesses = evidence.metadata.get("scf_recovery_fresh_guesses", ())
        guesses = (
            tuple(str(value) for value in raw_guesses)
            if isinstance(raw_guesses, Sequence) and not isinstance(raw_guesses, str)
            else ()
        )
        used_fresh = history.count_action(
            self.name, "restart_with_fresh_density_guess"
        )
        candidates = []
        if used_fresh < len(guesses):
            guess = guesses[used_fresh]
            candidates.append(
                self._action(
                    event,
                    "restart_with_fresh_density_guess",
                    "Start a new Stage-4 process from a different bounded PySCF density guess.",
                    parameters={
                        **cleanup,
                        "guess": guess,
                        "guess_index": used_fresh,
                        "configured_guess_count": len(guesses),
                    },
                    prerequisites=("backend_fresh_density_guess",),
                    max_applications=len(guesses),
                )
            )
        seed_basis = evidence.metadata.get("scf_recovery_seed_basis")
        final_seed_basis = evidence.metadata.get("scf_recovery_final_seed_basis")
        has_geometry_seed = isinstance(seed_basis, str) and bool(seed_basis)
        has_final_seed = (
            isinstance(final_seed_basis, str) and bool(final_seed_basis)
        ) or has_geometry_seed
        lower_seed_is_applicable = (
            recovery_phase == "geometry" and has_geometry_seed
        ) or (
            recovery_phase == "final_sp" and has_final_seed
        ) or (
            recovery_phase == "both" and has_geometry_seed
        )
        if lower_seed_is_applicable:
            candidates.append(
                self._action(
                    event,
                    "lower_level_density_guess_then_target_cleanup",
                    "Converge only a cheaper-basis density, project it, and require production-basis cleanup before any gradient.",
                    parameters={
                        **cleanup,
                        "seed_basis": seed_basis,
                        "final_seed_basis": final_seed_basis,
                        "accept_lower_level_energy": False,
                        "projection": "pyscf.scf.addons.project_dm_nr2nr",
                    },
                    prerequisites=("configured_lower_level_guess_method",),
                )
            )
        if bool(evidence.metadata.get("scf_recovery_newton")):
            candidates.append(
                self._action(
                    event,
                    "use_alternate_scf_solver",
                    "Use Newton/CIAH once as a density seed, then require ordinary zero-shift production cleanup.",
                    parameters={
                        **cleanup,
                        "solver": "newton",
                        "target_cleanup": True,
                    },
                    prerequisites=("backend_alternate_scf_solver",),
                )
            )
        return tuple(candidates)


class ElectronicStateHandler(ErrorHandler):
    name = "ElectronicStateHandler"
    priority = 810

    _GATE_KEYS = (
        "electronic_state_validation",
        "electronic_state_gate",
        "state_continuity",
        "root_validation",
    )

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        failures = {
            key: thaw_json(evidence.result.get(key))
            for key in self._GATE_KEYS
            if _failed_gate(evidence.result.get(key))
        }
        primary = _classification_text(evidence)
        matched_text = _contains(
            primary,
            (
                "wrong electronic root",
                "electronic state mismatch",
                "state continuity",
                "root flipping",
                "spin contamination gate",
                "radical localization gate",
                "unexpected spin state",
            ),
        )
        if not failures and not matched_text:
            return ()
        return (
            self._event(
                attempt,
                category="electronic_state_mismatch",
                message=evidence.error_message or "SCF converged to a state that failed the configured state/root contract",
                details={"failed_state_gates": failures},
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        criteria = thaw_json(evidence.metadata.get("electronic_state_criteria", {}))
        raw_guesses = criteria.get("electronic_guesses", ())
        guesses = (
            list(raw_guesses)
            if isinstance(raw_guesses, Sequence)
            and not isinstance(raw_guesses, (str, bytes))
            else []
        )
        guess_index = history.count_action(
            self.name, "alternate_configured_electronic_guess"
        )
        guess_budget = max(1, len(guesses))
        common = {
            "state_criteria": criteria,
            "require_scf_convergence": True,
            "require_post_retry_state_validation": True,
            "do_not_infer_fragment_identity_from_formula": True,
        }
        return (
            self._action(
                event,
                "stability_analysis_and_restart",
                "Follow a lower stable solution only if it also satisfies the explicit electronic-state contract.",
                parameters={**common, "run_stability_analysis": True},
                prerequisites=("backend_stability_analysis",),
            ),
            self._action(
                event,
                "state_following_from_last_valid_checkpoint",
                "Restore the last state-valid density and use orbital/density overlap to reject root flips.",
                parameters={**common, "minimum_state_overlap": evidence.metadata.get("minimum_state_overlap", 0.7)},
                prerequisites=("last_state_valid_density", "state_overlap_metric"),
            ),
            self._action(
                event,
                "alternate_configured_electronic_guess",
                "Try the next bounded, user-configured electronic seed without enumerating composition-specific guesses in the engine.",
                parameters={
                    **common,
                    "guess_registry": "case_metadata.electronic_guesses",
                    "guess_index": guess_index,
                    "bounded": True,
                },
                prerequisites=("configured_electronic_guess_registry",),
                max_applications=guess_budget,
            ),
        )


class GeometryStagnationHandler(ErrorHandler):
    name = "GeometryStagnationHandler"
    priority = 790

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        summary = evidence.trajectory_summary
        classification = str(summary.get("classification", "")).lower()
        primary = _classification_text(evidence)
        matched = classification in {"stalled", "stagnated", "oscillating", "no_progress"} or _contains(
            primary,
            ("optimization stalled", "geometry stagnation", "not making progress", "step rejected repeatedly"),
        )
        if not matched:
            return ()
        return (
            self._event(
                attempt,
                category="geometry_stagnation",
                message=evidence.error_message or f"recent geometry trajectory is {classification or 'stagnated'}",
                details={"trajectory_summary": summary.to_dict()},
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        return (
            self._action(
                event,
                "reduce_optimizer_trust_radius",
                "Restart at the recent lowest-energy SCF-converged frame with a smaller trust radius.",
                parameters={
                    "restart_frame_policy": "recent_lowest_energy_scf_converged",
                    "trust_radius": 0.05,
                    "maximum_step": 0.15,
                },
                prerequisites=("scf_converged_geometry_trajectory",),
            ),
            self._action(
                event,
                "rebuild_initial_hessian",
                "Reset a poor optimizer curvature model at the verified restart geometry.",
                parameters={"hessian_initialization": "calc_fc_or_backend_equivalent", "preserve_thresholds": True},
                prerequisites=("optimizer_initial_hessian_capability",),
            ),
            self._action(
                event,
                "configured_lower_level_preoptimization",
                "Use a configured inexpensive preoptimization only as a geometry seed, then rerun the complete target-level optimization.",
                parameters={"accept_lower_level_result": False, "target_reoptimization_required": True},
                prerequisites=("configured_lower_level_geometry_method",),
            ),
        )


class GeometryMaxStepsHandler(ErrorHandler):
    name = "GeometryMaxStepsHandler"
    priority = 780

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        primary = _classification_text(evidence)
        optimizer = _mapping(evidence.result.get("geometry_optimization"))
        matched = (
            _contains(
                primary,
                (
                    "geometry optimization did not converge",
                    "maximum optimization cycles",
                    "maximum geometry steps",
                    "maxsteps",
                    "geometric converged=false",
                ),
            )
            or (optimizer.get("converged") is False and str(optimizer.get("termination", "")).lower() in {"maxsteps", "maximum_steps"})
        )
        if not matched:
            return ()
        return (
            self._event(
                attempt,
                category="geometry_max_steps",
                message=evidence.error_message or "geometry optimization reached its step budget",
                details={
                    "geometry_optimization": thaw_json(optimizer),
                    "trajectory_summary": evidence.trajectory_summary.to_dict(),
                },
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        progressing = str(evidence.trajectory_summary.get("classification", "")) == "progressing"
        return (
            self._action(
                event,
                "continue_from_safe_geometry_checkpoint",
                "Continue a progressing optimization from the recent lowest-energy SCF-converged geometry, never an unevaluated trial step.",
                parameters={
                    "restart_frame_policy": "recent_lowest_energy_scf_converged",
                    "additional_steps": 50,
                    "retain_normal_trust": progressing,
                },
                prerequisites=("scf_converged_geometry_trajectory",),
                max_applications=2,
            ),
            self._action(
                event,
                "continue_with_reduced_trust",
                "After repeated max-step exits, reduce trust while preserving the target convergence thresholds.",
                parameters={
                    "restart_frame_policy": "recent_lowest_energy_scf_converged",
                    "additional_steps": 75,
                    "trust_radius": 0.05,
                    "maximum_step": 0.15,
                },
                prerequisites=("scf_converged_geometry_trajectory",),
            ),
        )


class FrequencyFlatteningHandler(ErrorHandler):
    name = "FrequencyFlatteningHandler"
    priority = 760

    def detect(self, evidence: StageEvidence, attempt: Attempt) -> Tuple[FailureEvent, ...]:
        diagnostic = _mapping(evidence.error.get("imaginary_frequency"))
        if not diagnostic:
            diagnostic = _mapping(evidence.result.get("imaginary_frequency"))
        primary = _classification_text(evidence)
        matched = bool(diagnostic) or _contains(
            primary,
            (
                "imaginaryfrequencyerror",
                "imaginary frequency",
                "non-positive-frequency hard gate",
                "negative_projected_vibrational_frequency",
                "zero_projected_vibrational_frequency",
            ),
        )
        if not matched:
            return ()
        frequencies = diagnostic.get("nonpositive_frequencies_cm1", diagnostic.get("negative_frequencies_cm1", ()))
        return (
            self._event(
                attempt,
                category="nonminimum_frequency",
                message=evidence.error_message or "harmonic analysis found one or more non-positive projected vibrational modes",
                details={
                    "state_label": diagnostic.get("state_label", attempt.state_id),
                    "classification": diagnostic.get("classification"),
                    "frequencies_cm1": thaw_json(frequencies),
                    "diagnostic_json_path": diagnostic.get("diagnostic_json_path"),
                    "diagnostic_npz_path": diagnostic.get("diagnostic_npz_path"),
                    "displaced_seed_xyz": thaw_json(diagnostic.get("displaced_seed_xyz", ())),
                },
            ),
        )

    def corrections(self, event, evidence, attempt, history):
        details = event.details
        # Phase 1 is always the bounded two-sign displacement tree.  The
        # coordinator owns its shared cumulative ledger and only exposes the
        # exact-Hessian phase after that ledger is explicitly exhausted.
        actions = [
            self._action(
                event,
                "frequency_flatten_from_mode_displacements",
                "Reoptimize both signs of each selected non-positive mode and retain only state-valid minima before repeating the Hessian.",
                parameters={
                    "affected_state": details.get("state_label"),
                    "seed_records": thaw_json(details.get("displaced_seed_xyz", ())),
                    "sign_policy": "optimize_plus_and_minus",
                    "selection": "lowest_energy_converged_state_valid_minimum",
                    "positive_frequency_gate_required": True,
                    "absolute_value_or_mode_drop_forbidden": True,
                },
                invalidates=("affected_state_geometry_and_downstream",),
                prerequisites=("mode_displacement_seeds",),
                max_applications=3,
            )
        ]
        if (
            evidence.metadata.get("frequency_displacement_budget_exhausted") is True
            and evidence.capabilities.get("optimizer_initial_hessian_capability") is True
            and details.get("diagnostic_npz_path")
        ):
            actions.append(
                self._action(
                    event,
                    "frequency_flatten_with_exact_hessian",
                    "After displacement exhaustion, compute a fresh same-method exact Hessian at an authenticated nonzero seed, optimize, then recompute frequencies.",
                    parameters={
                        "terminal_diagnostic_artifact": details.get("diagnostic_npz_path"),
                        "affected_state": details.get("state_label"),
                        "fresh_same_method_hessian_required": True,
                        "optimization_then_frequency": True,
                        "positive_frequency_gate_required": True,
                    },
                    invalidates=("affected_state_geometry_and_downstream",),
                    prerequisites=("optimizer_initial_hessian_capability", "verified_frequency_diagnostic"),
                )
            )
        return tuple(actions)


DEFAULT_HANDLERS = (
    InputAndProvenanceHandler,
    ArtifactCorruptionHandler,
    OOMHandler,
    WalltimePreemptionHandler,
    PCMBackendHandler,
    HessianCapabilityHandler,
    CoordinateSystemHandler,
    SCFConvergenceHandler,
    ElectronicStateHandler,
    GeometryStagnationHandler,
    GeometryMaxStepsHandler,
    FrequencyFlatteningHandler,
)
