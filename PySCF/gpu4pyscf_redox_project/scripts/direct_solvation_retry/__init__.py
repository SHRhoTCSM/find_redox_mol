"""Generic, fail-closed retry engine for direct-solvation workflows.

This package contains orchestration policy only.  Stage adapters remain
responsible for translating a :class:`CorrectionAction` into supported PySCF,
GPU4PySCF, geomeTRIC, PCM, and scheduler options.
"""

from .artifacts import (
    atomic_write_json,
    declared_artifacts,
    file_sha256,
    inspect_artifact,
    inspect_artifacts,
)
from .engine import HandlerRegistry, RetryEngine, default_registry
from .evidence import StageEvidence
from .handlers import (
    ArtifactCorruptionHandler,
    CoordinateSystemHandler,
    ElectronicStateHandler,
    ErrorHandler,
    FrequencyFlatteningHandler,
    GeometryMaxStepsHandler,
    GeometryStagnationHandler,
    HessianCapabilityHandler,
    InputAndProvenanceHandler,
    OOMHandler,
    PCMBackendHandler,
    SCFConvergenceHandler,
    WalltimePreemptionHandler,
)
from .models import (
    ArtifactIssue,
    ArtifactRecord,
    Attempt,
    AttemptCompletion,
    CorrectionAction,
    CorrectionHistory,
    CorrectionRecord,
    FailureEvent,
    FrozenDict,
    RetryDecision,
    RetryPolicy,
)
from .state import GenerationSelection, RetryStateStore

__all__ = [
    "ArtifactCorruptionHandler",
    "ArtifactIssue",
    "ArtifactRecord",
    "Attempt",
    "AttemptCompletion",
    "CoordinateSystemHandler",
    "CorrectionAction",
    "CorrectionHistory",
    "CorrectionRecord",
    "ElectronicStateHandler",
    "ErrorHandler",
    "FailureEvent",
    "FrequencyFlatteningHandler",
    "FrozenDict",
    "GenerationSelection",
    "GeometryMaxStepsHandler",
    "GeometryStagnationHandler",
    "HandlerRegistry",
    "HessianCapabilityHandler",
    "InputAndProvenanceHandler",
    "OOMHandler",
    "PCMBackendHandler",
    "RetryDecision",
    "RetryEngine",
    "RetryPolicy",
    "RetryStateStore",
    "SCFConvergenceHandler",
    "StageEvidence",
    "WalltimePreemptionHandler",
    "atomic_write_json",
    "declared_artifacts",
    "default_registry",
    "file_sha256",
    "inspect_artifact",
    "inspect_artifacts",
]
