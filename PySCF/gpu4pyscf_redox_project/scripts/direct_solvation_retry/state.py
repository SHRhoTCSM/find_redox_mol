"""Append-only attempt storage and FORCE=0/1 generation semantics."""
from __future__ import annotations

import contextlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence, Tuple

from .artifacts import atomic_write_json
from .models import (
    ArtifactRecord,
    Attempt,
    AttemptCompletion,
    CorrectionAction,
    CorrectionHistory,
    CorrectionRecord,
    FrozenDict,
    stable_id,
    utc_now,
)


def _pristine_input_identity(
    records: Sequence[ArtifactRecord], metadata: Mapping[str, Any]
) -> str:
    ordered = sorted(
        (record.to_dict() for record in records),
        key=lambda item: (str(item["role"]), str(item["path"])),
    )
    return stable_id(
        "input-identity",
        {"pristine_inputs": ordered, "identity_metadata": FrozenDict(metadata)},
    )


@dataclass(frozen=True)
class GenerationSelection:
    mode: str
    run_id: str
    case_id: str
    stage: str
    state_id: str
    generation: int
    force_mode: int
    generation_id: str
    next_attempt_index: int
    generation_path: str
    pristine_inputs: Tuple[ArtifactRecord, ...] = ()
    existing_attempt: Optional[Attempt] = None
    parent_attempt: Optional[Attempt] = None
    parent_completion: Optional[AttemptCompletion] = None
    metadata: FrozenDict = field(default_factory=FrozenDict)

    def __post_init__(self) -> None:
        if self.mode not in {"create_pristine", "create_checkpoint", "resume_existing", "complete"}:
            raise ValueError("invalid generation selection mode")
        inputs = tuple(self.pristine_inputs)
        if any(not isinstance(item, ArtifactRecord) for item in inputs):
            raise TypeError("pristine_inputs must contain ArtifactRecord values")
        if self.existing_attempt is not None and not isinstance(self.existing_attempt, Attempt):
            raise TypeError("existing_attempt must be an Attempt")
        if self.parent_attempt is not None and not isinstance(self.parent_attempt, Attempt):
            raise TypeError("parent_attempt must be an Attempt")
        if self.parent_completion is not None and not isinstance(
            self.parent_completion, AttemptCompletion
        ):
            raise TypeError("parent_completion must be an AttemptCompletion")
        object.__setattr__(self, "pristine_inputs", inputs)
        object.__setattr__(self, "metadata", FrozenDict(self.metadata))


class RetryStateStore:
    """Manage one case/stage/state retry lineage using immutable records.

    A caller should use a separate root for each independently schedulable
    state.  Directory names are numeric, so arbitrary composition/case labels
    remain JSON data and can never escape the state root.
    """

    def __init__(self, root: Path, *, lock_timeout_seconds: float = 15.0) -> None:
        self.root = root.expanduser().resolve()
        self.generations_root = self.root / "generations"
        self.lock_path = self.root / ".retry-state.lock"
        self.lock_timeout_seconds = float(lock_timeout_seconds)
        if self.lock_timeout_seconds <= 0:
            raise ValueError("lock_timeout_seconds must be positive")

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.lock_timeout_seconds
        descriptor: Optional[int] = None
        while descriptor is None:
            try:
                candidate = os.open(
                    self.lock_path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
                try:
                    os.write(
                        candidate,
                        f"pid={os.getpid()} created={utc_now()}\n".encode("utf-8"),
                    )
                except BaseException:
                    os.close(candidate)
                    try:
                        self.lock_path.unlink()
                    except FileNotFoundError:
                        pass
                    raise
                descriptor = candidate
            except FileExistsError:
                try:
                    age = time.time() - self.lock_path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age > max(300.0, self.lock_timeout_seconds * 10.0):
                    # The root is explicitly scoped to this retry lineage.  A
                    # very old lock indicates an abruptly killed coordinator.
                    try:
                        self.lock_path.unlink()
                    except FileNotFoundError:
                        pass
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for retry state lock: {self.lock_path}")
                time.sleep(0.05)
        try:
            yield
        finally:
            try:
                if descriptor is not None:
                    os.close(descriptor)
            finally:
                try:
                    self.lock_path.unlink()
                except FileNotFoundError:
                    pass

    def _generation_dirs(self) -> Tuple[Path, ...]:
        if not self.generations_root.is_dir():
            return ()
        values = []
        for path in self.generations_root.glob("generation-*"):
            try:
                number = int(path.name.split("-", 1)[1])
            except (IndexError, ValueError):
                continue
            if path.is_dir() and (path / "generation.json").is_file():
                values.append((number, path))
        return tuple(path for _, path in sorted(values))

    def _next_generation_number(self) -> int:
        if not self.generations_root.is_dir():
            return 0
        numbers = []
        for path in self.generations_root.glob("generation-*"):
            try:
                numbers.append(int(path.name.split("-", 1)[1]))
            except (IndexError, ValueError):
                continue
        return max(numbers, default=-1) + 1

    @staticmethod
    def _next_attempt_index(generation_path: Path) -> int:
        numbers = []
        for path in (generation_path / "attempts").glob("attempt-*"):
            try:
                numbers.append(int(path.name.split("-", 1)[1]))
            except (IndexError, ValueError):
                continue
        return max(numbers, default=-1) + 1

    @staticmethod
    def _load_json(path: Path) -> Mapping[str, Any]:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, Mapping):
            raise RuntimeError(f"retry state record is not a JSON object: {path}")
        return value

    def _attempts(self, generation_path: Path) -> Tuple[Tuple[Attempt, Optional[AttemptCompletion]], ...]:
        attempts_root = generation_path / "attempts"
        values = []
        if not attempts_root.is_dir():
            return ()
        for attempt_dir in attempts_root.glob("attempt-*"):
            record_path = attempt_dir / "attempt.json"
            if not record_path.is_file():
                continue
            attempt = Attempt.from_dict(self._load_json(record_path))
            completion_path = attempt_dir / "completion.json"
            completion = (
                AttemptCompletion.from_dict(self._load_json(completion_path))
                if completion_path.is_file()
                else None
            )
            if completion is not None and completion.attempt_id != attempt.attempt_id:
                raise RuntimeError(f"completion identity mismatch: {completion_path}")
            values.append((attempt.attempt_index, attempt, completion))
        values.sort(key=lambda item: item[0])
        # A killed coordinator can leave a reserved numeric directory without
        # its atomically written attempt record.  Preserve that directory and
        # allow a later index; never overwrite it or make the lineage unusable.
        return tuple((attempt, completion) for _, attempt, completion in values)

    def _create_generation(
        self,
        *,
        generation: int,
        force_mode: int,
        run_id: str,
        case_id: str,
        stage: str,
        state_id: str,
        pristine_inputs: Sequence[ArtifactRecord],
        metadata: Mapping[str, Any],
        previous_generation_id: Optional[str],
        renewal_reason: str,
        budget_lineage_id: Optional[str] = None,
    ) -> Path:
        generation_path = self.generations_root / f"generation-{generation:03d}"
        generation_path.mkdir(parents=True, exist_ok=False)
        generation_id = stable_id(
            "generation",
            {
                "root": str(self.root),
                "case_id": case_id,
                "stage": stage,
                "state_id": state_id,
                "generation": generation,
            },
        )
        atomic_write_json(
            generation_path / "generation.json",
            {
                "schema_version": 1,
                "generation_id": generation_id,
                "generation": generation,
                "originating_run_id": run_id,
                "case_id": case_id,
                "stage": stage,
                "state_id": state_id,
                "force_mode": force_mode,
                "created_at": utc_now(),
                "previous_generation_id": previous_generation_id,
                "renewal_reason": str(renewal_reason),
                # Retry budgets follow correction-driven pristine restarts,
                # but explicit FORCE=1 invocations and changed physical
                # inputs receive a fresh lineage.  The generation ID is the
                # natural root identifier when no parent lineage is supplied.
                "budget_lineage_id": budget_lineage_id or generation_id,
                "pristine_inputs": [item.to_dict() for item in pristine_inputs],
                "metadata": FrozenDict(metadata).to_dict(),
                "pristine_input_identity": _pristine_input_identity(
                    pristine_inputs, metadata
                ),
                "immutable": True,
            },
        )
        return generation_path

    def select(
        self,
        *,
        force_mode: int,
        run_id: str,
        case_id: str,
        stage: str,
        state_id: str,
        pristine_inputs: Sequence[ArtifactRecord],
        metadata: Optional[Mapping[str, Any]] = None,
        current_result_valid: bool = True,
        continue_budget_lineage: bool = False,
    ) -> GenerationSelection:
        """Select a pristine generation, checkpoint retry, resume, or no-op.

        The first ``FORCE=1`` call for a unique ``run_id`` creates a generation
        whose first attempt starts from pristine inputs.  Further calls with
        that same run ID are in-process automatic retries and stay in the same
        generation.  A later explicit invocation must use a new run ID and
        therefore creates another pristine generation.  ``FORCE=0`` resumes an
        uncompleted attempt, creates the next attempt after a
        failed/interrupted one, and returns ``complete`` after success.  A
        changed pristine-input identity creates a linked pristine generation.
        ``current_result_valid=False`` renews a latest successful generation,
        but a compatible failed/interrupted attempt still creates a checkpoint
        retry in-place because a failed canonical result is expected there.
        ``continue_budget_lineage=True`` is reserved for a correction-selected
        pristine restart: its new generation retains the prior correction
        budget only when the pristine input identity is unchanged.
        """
        if isinstance(force_mode, bool) or not isinstance(force_mode, int):
            raise TypeError("force_mode must be the integer 0 or 1")
        if force_mode not in (0, 1):
            raise ValueError("force_mode must be 0 or 1")
        if not isinstance(current_result_valid, bool):
            raise TypeError("current_result_valid must be a bool")
        if not isinstance(continue_budget_lineage, bool):
            raise TypeError("continue_budget_lineage must be a bool")
        for value, label in ((run_id, "run_id"), (case_id, "case_id"), (stage, "stage"), (state_id, "state_id")):
            if not str(value).strip():
                raise ValueError(f"{label} must be non-empty")
        inputs = tuple(pristine_inputs)
        if any(not isinstance(item, ArtifactRecord) for item in inputs):
            raise TypeError("pristine_inputs must contain ArtifactRecord values")
        meta = FrozenDict(metadata)
        with self._locked():
            self.generations_root.mkdir(parents=True, exist_ok=True)
            generations = self._generation_dirs()
            latest_manifest = self._load_json(generations[-1] / "generation.json") if generations else None
            if latest_manifest is not None:
                for key, expected in (
                    ("case_id", case_id),
                    ("stage", stage),
                    ("state_id", state_id),
                ):
                    if str(latest_manifest.get(key)) != str(expected):
                        raise RuntimeError(
                            f"retry state root {key} mismatch: "
                            f"{latest_manifest.get(key)!r} != {expected!r}"
                        )
            # FORCE=1 starts from pristine inputs once per runner invocation.
            # Automatic corrections produced inside that invocation keep the
            # same run_id and therefore remain in the new generation.  A later
            # explicit FORCE=1 invocation has a new run_id and creates another
            # pristine generation.
            same_forced_invocation = bool(
                force_mode == 1
                and latest_manifest
                and int(latest_manifest.get("force_mode", -1)) == 1
                and str(latest_manifest.get("originating_run_id")) == str(run_id)
            )
            if not generations or (force_mode == 1 and not same_forced_invocation):
                generation = self._next_generation_number()
                previous_id = str(latest_manifest["generation_id"]) if latest_manifest else None
                generation_metadata = (
                    FrozenDict(latest_manifest.get("metadata", {}))
                    if latest_manifest is not None and metadata is None
                    else meta
                )
                carry_budget_lineage = False
                prior_budget_lineage_id: Optional[str] = None
                if continue_budget_lineage and latest_manifest is not None:
                    previous_inputs = tuple(
                        ArtifactRecord.from_dict(item)
                        for item in latest_manifest.get("pristine_inputs", [])
                    )
                    previous_metadata = FrozenDict(latest_manifest.get("metadata", {}))
                    previous_identity = str(
                        latest_manifest.get("pristine_input_identity")
                        or _pristine_input_identity(previous_inputs, previous_metadata)
                    )
                    carry_budget_lineage = (
                        _pristine_input_identity(inputs, generation_metadata)
                        == previous_identity
                    )
                    if carry_budget_lineage:
                        prior_budget_lineage_id = str(
                            latest_manifest.get("budget_lineage_id")
                            or latest_manifest["generation_id"]
                        )
                generation_path = self._create_generation(
                    generation=generation,
                    force_mode=force_mode,
                    run_id=run_id,
                    case_id=case_id,
                    stage=stage,
                    state_id=state_id,
                    pristine_inputs=inputs,
                    metadata=generation_metadata,
                    previous_generation_id=previous_id,
                    renewal_reason=(
                        "correction_restart_from_pristine_input"
                        if carry_budget_lineage
                        else "explicit_force_1_new_invocation"
                        if force_mode == 1
                        else "initial_generation"
                    ),
                    budget_lineage_id=prior_budget_lineage_id,
                )
                manifest = self._load_json(generation_path / "generation.json")
                return GenerationSelection(
                    mode="create_pristine",
                    run_id=run_id,
                    case_id=case_id,
                    stage=stage,
                    state_id=state_id,
                    generation=generation,
                    force_mode=force_mode,
                    generation_id=str(manifest["generation_id"]),
                    next_attempt_index=0,
                    generation_path=str(generation_path),
                    pristine_inputs=inputs,
                    metadata=generation_metadata,
                )

            generation_path = generations[-1]
            manifest = self._load_json(generation_path / "generation.json")
            stored_inputs = tuple(
                ArtifactRecord.from_dict(item) for item in manifest.get("pristine_inputs", [])
            )
            stored_metadata = FrozenDict(manifest.get("metadata", {}))
            effective_metadata = stored_metadata if metadata is None else meta
            attempts = self._attempts(generation_path)
            stored_identity = str(
                manifest.get("pristine_input_identity")
                or _pristine_input_identity(stored_inputs, stored_metadata)
            )
            incoming_identity = _pristine_input_identity(inputs, effective_metadata)
            identity_changed = incoming_identity != stored_identity
            latest_completion = attempts[-1][1] if attempts else None
            invalid_current_result = bool(
                force_mode == 0
                and not current_result_valid
                and latest_completion is not None
                and latest_completion.status == "success"
            )
            if identity_changed or invalid_current_result:
                # A changed source path/hash, charge/spin/method identity, or
                # other caller-declared metadata invalidates the whole retry
                # lineage.  Never return a previous success or continue from a
                # checkpoint produced under different pristine inputs.
                generation = self._next_generation_number()
                renewed_path = self._create_generation(
                    generation=generation,
                    force_mode=force_mode,
                    run_id=run_id,
                    case_id=case_id,
                    stage=stage,
                    state_id=state_id,
                    pristine_inputs=inputs,
                    metadata=effective_metadata,
                    previous_generation_id=str(manifest["generation_id"]),
                    renewal_reason=(
                        "pristine_input_identity_changed"
                        if identity_changed
                        else "canonical_result_missing_or_invalid"
                    ),
                    budget_lineage_id=(
                        None
                        if identity_changed
                        else str(
                            manifest.get("budget_lineage_id")
                            or manifest["generation_id"]
                        )
                    ),
                )
                renewed = self._load_json(renewed_path / "generation.json")
                return GenerationSelection(
                    mode="create_pristine",
                    run_id=run_id,
                    case_id=case_id,
                    stage=stage,
                    state_id=state_id,
                    generation=generation,
                    force_mode=force_mode,
                    generation_id=str(renewed["generation_id"]),
                    next_attempt_index=0,
                    generation_path=str(renewed_path),
                    pristine_inputs=inputs,
                    metadata=effective_metadata,
                )
            common = dict(
                run_id=run_id,
                case_id=case_id,
                stage=stage,
                state_id=state_id,
                generation=int(manifest["generation"]),
                force_mode=force_mode,
                generation_id=str(manifest["generation_id"]),
                generation_path=str(generation_path),
                pristine_inputs=stored_inputs,
                metadata=effective_metadata,
            )
            if not attempts:
                return GenerationSelection(
                    mode="create_pristine",
                    next_attempt_index=self._next_attempt_index(generation_path),
                    **common,
                )
            latest_attempt, latest_completion = attempts[-1]
            if latest_completion is None:
                return GenerationSelection(
                    mode="resume_existing",
                    next_attempt_index=latest_attempt.attempt_index,
                    existing_attempt=latest_attempt,
                    parent_attempt=latest_attempt,
                    **common,
                )
            if latest_completion.status == "success":
                return GenerationSelection(
                    mode="complete",
                    next_attempt_index=latest_attempt.attempt_index,
                    existing_attempt=latest_attempt,
                    parent_attempt=latest_attempt,
                    parent_completion=latest_completion,
                    **common,
                )
            return GenerationSelection(
                mode="create_checkpoint",
                next_attempt_index=self._next_attempt_index(generation_path),
                parent_attempt=latest_attempt,
                parent_completion=latest_completion,
                **common,
            )

    def create_attempt(
        self,
        selection: GenerationSelection,
        *,
        correction: Optional[CorrectionAction] = None,
        input_artifacts: Optional[Sequence[ArtifactRecord]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        restart_mode: Optional[str] = None,
    ) -> Attempt:
        if selection.mode in {"resume_existing", "complete"}:
            if restart_mode is not None:
                raise ValueError(
                    "restart_mode cannot override an existing immutable attempt"
                )
            if selection.existing_attempt is None:
                raise RuntimeError("selection has no existing attempt")
            return selection.existing_attempt
        derived_restart_mode = "pristine"
        if restart_mode is not None:
            if restart_mode not in {"pristine", "checkpoint"}:
                raise ValueError("restart_mode must be pristine or checkpoint")
            if selection.mode == "create_pristine" and restart_mode != "pristine":
                raise ValueError(
                    "a newly selected pristine generation cannot start as a checkpoint"
                )
            derived_restart_mode = restart_mode
        generation_path = Path(selection.generation_path)
        combined_metadata = selection.metadata.to_dict()
        if metadata:
            combined_metadata.update(FrozenDict(metadata).to_dict())
        records = tuple(input_artifacts) if input_artifacts is not None else selection.pristine_inputs
        attempt = Attempt(
            run_id=selection.run_id,
            case_id=selection.case_id,
            stage=selection.stage,
            state_id=selection.state_id,
            generation=selection.generation,
            attempt_index=selection.next_attempt_index,
            force_mode=selection.force_mode,
            # `create_checkpoint` means a failed lineage has a next attempt
            # slot; it does not prove that the caller actually bound a restart
            # artifact.  Default to the scientifically safe/accurate pristine
            # declaration unless the adapter explicitly supplies checkpoint.
            restart_mode=derived_restart_mode,
            input_artifacts=records,
            metadata=combined_metadata,
            parent_attempt_id=(selection.parent_attempt.attempt_id if selection.parent_attempt else None),
            correction_action_id=correction.action_id if correction else None,
        )
        with self._locked():
            attempt_path = generation_path / "attempts" / f"attempt-{attempt.attempt_index:03d}"
            if attempt_path.exists():
                existing = Attempt.from_dict(self._load_json(attempt_path / "attempt.json"))
                if existing.attempt_id == attempt.attempt_id:
                    return existing
                raise RuntimeError(f"attempt slot already belongs to a different attempt: {attempt_path}")
            attempt_path.mkdir(parents=True, exist_ok=False)
            atomic_write_json(attempt_path / "attempt.json", attempt.to_dict())
        return attempt

    def _find_attempt_path(self, attempt_id: str) -> Path:
        matches = []
        for generation_path in self._generation_dirs():
            for attempt_dir in (generation_path / "attempts").glob("attempt-*"):
                path = attempt_dir / "attempt.json"
                if not path.is_file():
                    continue
                value = self._load_json(path)
                if str(value.get("attempt_id")) == attempt_id:
                    matches.append(attempt_dir)
        if len(matches) != 1:
            raise KeyError(f"expected exactly one attempt {attempt_id!r}, found {len(matches)}")
        return matches[0]

    def complete_attempt(self, completion: AttemptCompletion) -> Path:
        with self._locked():
            attempt_path = self._find_attempt_path(completion.attempt_id)
            target = attempt_path / "completion.json"
            if target.exists():
                existing = AttemptCompletion.from_dict(self._load_json(target))
                if existing == completion:
                    return target
                raise RuntimeError(f"attempt completion is immutable: {target}")
            atomic_write_json(target, completion.to_dict())
            return target

    def append_correction(self, record: CorrectionRecord) -> Path:
        with self._locked():
            attempt_path = self._find_attempt_path(record.source_attempt_id)
            root = attempt_path.parent.parent / "corrections"
            root.mkdir(parents=True, exist_ok=True)
            for existing_path in root.glob("correction-*.json"):
                existing = CorrectionRecord.from_dict(self._load_json(existing_path))
                # ``action_id`` intentionally identifies the deterministic
                # remedy, not one application of that remedy.  The same
                # action can therefore be valid for more than one failed
                # attempt (``max_applications > 1``).  Only replaying the
                # correction for the *same source attempt* is idempotent;
                # collapsing later applications would prevent retry budgets
                # from advancing and could create an infinite retry loop.
                if (
                    existing.source_attempt_id == record.source_attempt_id
                    and existing.action.action_id == record.action.action_id
                ):
                    return existing_path
            indices = []
            for path in root.glob("correction-*.json"):
                try:
                    indices.append(int(path.stem.split("-", 1)[1]))
                except (IndexError, ValueError):
                    continue
            index = max(indices, default=-1) + 1
            target = root / f"correction-{index:03d}.json"
            if target.exists():
                raise RuntimeError(f"correction slot collision: {target}")
            atomic_write_json(target, record.to_dict())
            return target

    def correction_history(
        self,
        generation: Optional[int] = None,
        *,
        include_budget_lineage: bool = True,
    ) -> CorrectionHistory:
        """Load corrections for a generation's bounded retry lineage.

        Correction-selected pristine restarts receive a new immutable
        generation but retain ``budget_lineage_id``.  Including those linked
        generations by default prevents a rebuild/restart cycle from resetting
        all budgets.  Explicit FORCE=1 invocations and changed pristine-input
        identities have a new lineage and therefore start with empty budgets.
        Set ``include_budget_lineage=False`` only for diagnostic inspection of
        a single generation.
        """
        selected_budget_lineage: Optional[str] = None
        if generation is not None and include_budget_lineage:
            for generation_path in self._generation_dirs():
                manifest = self._load_json(generation_path / "generation.json")
                if int(manifest["generation"]) == int(generation):
                    selected_budget_lineage = str(
                        manifest.get("budget_lineage_id")
                        or manifest["generation_id"]
                    )
                    break
        records = []
        for generation_path in self._generation_dirs():
            manifest = self._load_json(generation_path / "generation.json")
            if generation is not None:
                if include_budget_lineage:
                    manifest_lineage = str(
                        manifest.get("budget_lineage_id")
                        or manifest["generation_id"]
                    )
                    if (
                        selected_budget_lineage is None
                        or manifest_lineage != selected_budget_lineage
                    ):
                        continue
                elif int(manifest["generation"]) != int(generation):
                    continue
            root = generation_path / "corrections"
            if root.is_dir():
                for path in sorted(root.glob("correction-*.json")):
                    records.append(CorrectionRecord.from_dict(self._load_json(path)))
        return CorrectionHistory(tuple(records))
