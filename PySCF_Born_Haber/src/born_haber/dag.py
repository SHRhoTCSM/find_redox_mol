"""Static task-type DAG for the Born-Haber workflow."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Mapping, Sequence


TASK_DEPENDENCIES: Mapping[str, tuple[str, ...]] = {
    "ingest": (),
    "gas_opt": ("ingest",),
    "gas_frequency": ("gas_opt",),
    "gas_sp": ("gas_opt",),
    "solution_sp": ("gas_opt",),
    "solvation_pair": ("gas_sp", "solution_sp"),
    "thermo": ("gas_frequency",),
    "ensemble": ("thermo", "gas_sp", "solvation_pair"),
    # Conservative union of the mode-specific graph.  The experimental offset
    # mode has no artifact predecessor; computed_reference_cycle consumes the
    # reference couple's two ensemble artifacts.  Keeping ensemble here makes
    # the static order safe for both modes, while calibration.build_task applies
    # the exact conditional role contract.
    "calibration": ("ensemble",),
    "cycle": ("ensemble", "calibration"),
}

CALIBRATION_DEPENDENCIES_BY_MODE: Mapping[str, tuple[str, ...]] = {
    "computed_reference_cycle": (
        "reference_oxidized_ensemble",
        "reference_reduced_ensemble",
    ),
    "experimental_reference": (),
}


def topological_task_order(dependencies: Mapping[str, Sequence[str]] = TASK_DEPENDENCIES) -> list[str]:
    unknown = {
        dependency
        for task_dependencies in dependencies.values()
        for dependency in task_dependencies
        if dependency not in dependencies
    }
    if unknown:
        raise ValueError(f"unknown DAG dependency task types: {sorted(unknown)}")

    indegree = {task: len(tuple(task_dependencies)) for task, task_dependencies in dependencies.items()}
    children: dict[str, list[str]] = defaultdict(list)
    for task, task_dependencies in dependencies.items():
        for dependency in task_dependencies:
            children[dependency].append(task)
    queue = deque(sorted(task for task, degree in indegree.items() if degree == 0))
    result: list[str] = []
    while queue:
        task = queue.popleft()
        result.append(task)
        for child in sorted(children[task]):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if len(result) != len(dependencies):
        raise ValueError("task dependency graph contains a cycle")
    return result
