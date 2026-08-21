#!/usr/bin/env python3
"""Shared utilities for all five GPU4PySCF redox stages.

State naming uses reference charge state Q, reduction Q-1, and oxidation Q+1.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from pyscf import dft, gto

SCHEMA_VERSION = 1
SCHEMA_VERSION_V2 = 2
HARTREE2EV = 27.211386245988

# A geometry-retry identity is deliberately versioned independently from the
# result schema.  Old failed JSON files may contain a partial identity, but
# they do not authenticate the raw/reference geometry or the retry protocol.
GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION = 2
GEOMETRY_RETRY_CHECKPOINT_SCHEMA_VERSION = 2
EXACT_INITIAL_HESSIAN_POLICY_VERSION = "exact-initial-hessian-v1"
LINKED_INITIAL_HESSIAN_MODE = "linked_stage5_exact_hessian"
LINKED_INITIAL_HESSIAN_POLICY_VERSION = "linked-exact-initial-hessian-v1"

# EC SMD descriptors: [n, n25, alpha, beta, gamma, epsilon, phi, psi]
EC_SMD_DESCRIPTORS = [1.415, 1.415, 0.0, 0.735, 20.2, 18.5, 0.0, 0.0]
EC_SMD_PLACEHOLDER_NAME = "acetonitrile"

# IEF-PCM defaults (used when --solvent-model pcm is selected)
PCM_DEFAULT_METHOD = "IEF-PCM"
PCM_DEFAULT_EPS = 20.0
PCM_DEFAULT_LEBEDEV_ORDER = 29

# Thermal/derivative execution defaults copied from the locally supplied
# ``bench_code/redox/utils/pyscf_utils.py``.  The source digest makes this
# otherwise external policy auditable in every resolved method signature.
BENCH_THERMAL_SOURCE = {
    "path_label": "bench_code/redox/utils/pyscf_utils.py",
    "sha256": "6dbce3113ae15843b2dcadf9ab74eaad382576b5c3b12aaddbfb4b648ee497f8",
}
BENCH_DFT_ATOM_GRID = (99, 590)
BENCH_NLC_ATOM_GRID = (50, 194)
BENCH_SCF_CONV_TOL = 1.0e-8
BENCH_DIRECT_SCF_TOL = 1.0e-8
BENCH_SCF_MAX_CYCLE = 50
BENCH_DF_AUXBASIS = "def2-universal-jkfit"

# Pin PySCF/geomeTRIC's documented equilibrium-optimization defaults instead of
# inheriting version-dependent implicit values.  ``max_geometry_steps`` is only
# an iteration cap; these are the actual convergence thresholds.
GEOMETRIC_CONVERGENCE_THRESHOLDS: Dict[str, float] = {
    "convergence_energy": 1.0e-6,  # Eh
    "convergence_grms": 3.0e-4,  # Eh/Bohr
    "convergence_gmax": 4.5e-4,  # Eh/Bohr
    "convergence_drms": 1.2e-3,  # Angstrom
    "convergence_dmax": 1.8e-3,  # Angstrom
}


def electronic_only_correction_status(quantity: str) -> Dict[str, Any]:
    """Machine-readable warning that a reported redox value is not a Gibbs potential."""
    return {
        "reported_quantity": str(quantity),
        "electronic_energy_only": True,
        "frequency_hessian_computed": False,
        "rrho_applied": False,
        "qrrho_applied": False,
        "conformer_search_performed": False,
        "conformer_ensemble_applied": False,
        "standard_state_correction_applied": False,
        "reference_electrode_correction_applied": False,
    }

# "level" tags what tier of the pipeline a settings dict belongs to. Stages 3/4/5
# use this (not the literal xc/basis strings) to check that the "final energy"
# settings handed to them by stage 2 are actually the large-basis final level,
# so xc/basis can be overridden per run (see --xc/--basis) without duplicating
# the whole codebase into a separate tree for every method.
OPT_SETTINGS: Dict[str, Any] = {
    "xc": "wb97x-d3bj",
    "basis": "def2-svpd",
    "grid_level": 3,
    "atom_grid": list(BENCH_DFT_ATOM_GRID),
    "nlc_atom_grid": list(BENCH_NLC_ATOM_GRID),
    "conv_tol": BENCH_SCF_CONV_TOL,
    "direct_scf_tol": BENCH_DIRECT_SCF_TOL,
    "max_cycle": BENCH_SCF_MAX_CYCLE,
    "density_fitting": True,
    "auxbasis": BENCH_DF_AUXBASIS,
    "bench_thermal_source": dict(BENCH_THERMAL_SOURCE),
    "max_geometry_steps": 200,
    "solvent": "IEF-PCM",
    "solvent_eps": 18.5,
    "level": "geometry",
}


def load_json(path: os.PathLike[str] | str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        obj = json.load(handle)
    if not isinstance(obj, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return obj


def atomic_write_json(path: os.PathLike[str] | str, data: Mapping[str, Any]) -> None:
    """Write JSON atomically so an interrupted job does not leave a valid-looking file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=target.parent, delete=False, suffix=".tmp"
        ) as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            temp_name = handle.name
        os.replace(temp_name, target)
    finally:
        if temp_name is not None:
            temporary = Path(temp_name)
            if temporary.exists():
                temporary.unlink()


def read_xyz(path: os.PathLike[str] | str) -> Tuple[List[str], np.ndarray]:
    with open(path, "r", encoding="utf-8") as handle:
        first = handle.readline().strip()
        if not first:
            raise ValueError(f"Empty XYZ file: {path}")
        natm = int(first)
        handle.readline()
        elems: List[str] = []
        xyz: List[List[float]] = []
        for atom_index in range(natm):
            tokens = handle.readline().split()
            if len(tokens) < 4:
                raise ValueError(
                    f"Malformed XYZ line {atom_index + 3} in {path}: {tokens}"
                )
            elems.append(tokens[0])
            xyz.append([float(tokens[1]), float(tokens[2]), float(tokens[3])])
    return elems, np.asarray(xyz, dtype=float)


def write_xyz(
    path: os.PathLike[str] | str,
    elems: Sequence[str],
    xyz: np.ndarray,
    comment: str = "",
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(f"{len(elems)}\n{comment}\n")
        for element, coord in zip(elems, np.asarray(xyz)):
            handle.write(
                f"{element:<3s} {coord[0]: .10f} {coord[1]: .10f} {coord[2]: .10f}\n"
            )


def append_xyz_frame(
    path: os.PathLike[str] | str,
    elems: Sequence[str],
    xyz: np.ndarray,
    comment: str = "",
) -> None:
    """multi-frame XYZ 궤적 파일에 한 스텝(frame)을 이어붙인다."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(f"{len(elems)}\n{comment}\n")
        for element, coord in zip(elems, np.asarray(xyz)):
            handle.write(
                f"{element:<3s} {coord[0]: .10f} {coord[1]: .10f} {coord[2]: .10f}\n"
            )


def make_trajectory_callback(
    trajectory_path: os.PathLike[str] | str,
    tag: str,
    geometry_attempt_id: Optional[str] = None,
):
    """geomeTRIC ``optimize(..., callback=...)`` 에 넘길 콜백을 생성한다.

    ``pyscf.geomopt.geometric_solver.PySCFEngine.calc_new`` 는 매 스텝마다
    ``self.callback(locals())`` 를 호출하며, 여기서 ``locals()`` 에는 이미
    새 좌표로 갱신된 ``mol`` 객체와 ``energy`` 가 들어 있다. 이를 이용해
    스텝별 geometry를 별도의 multi-frame XYZ 파일에 이어쓴다.

    최적화 시작 전에 기존 궤적 파일이 있으면 삭제하여 재실행 시 이전
    결과와 섞이지 않도록 한다.
    """
    target = Path(trajectory_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    def _callback(envs: Dict[str, Any]) -> None:
        mol = envs.get("mol")
        if mol is None:
            return
        engine = envs.get("self")
        cycle = getattr(engine, "cycle", None)
        energy = envs.get("energy")
        # PySCF's geomeTRIC adapter currently exposes ``gradients`` from
        # ``PySCFEngine.calc_new``.  Keep this defensive because older PySCF
        # releases and test doubles may use ``gradient`` or omit it entirely.
        raw_gradient = envs.get("gradients", envs.get("gradient"))
        elems = [mol.atom_symbol(i) for i in range(mol.natm)]
        xyz = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=float)
        energy_str = "n/a"
        try:
            energy_array = np.asarray(to_cpu_array(energy), dtype=float).reshape(-1)
            if energy_array.size == 1 and np.isfinite(energy_array[0]):
                energy_str = f"{float(energy_array[0]):.10f}"
        except Exception:
            # The retry selector fails closed when no finite energy was
            # recorded, so an unrecognized callback representation is safer
            # than serializing a misleading value.
            energy_str = "n/a"
        gradient_fields = ""
        if raw_gradient is not None:
            try:
                gradient = np.asarray(to_cpu_array(raw_gradient), dtype=float)
                gradient = gradient.reshape(-1, 3)
                if (
                    gradient.shape[0] == int(mol.natm)
                    and gradient.size
                    and np.all(np.isfinite(gradient))
                ):
                    atom_norms = np.linalg.norm(gradient, axis=1)
                    gradient_fields = (
                        " gradient_metric=atom_norm"
                        f" gradient_rms_au={float(np.sqrt(np.mean(atom_norms**2))):.10e}"
                        f" gradient_max_au={float(np.max(atom_norms)):.10e}"
                    )
            except Exception:
                # Trajectory logging must never turn a valid optimization point
                # into a failed calculation merely because a backend changed the
                # callback-local gradient representation.
                gradient_fields = ""
        attempt_field = (
            f" geometry_attempt_id={geometry_attempt_id}"
            if geometry_attempt_id
            else ""
        )
        comment = (
            f"{tag} opt cycle={cycle} energy_Ha={energy_str}{gradient_fields}"
            f"{attempt_field}"
        )
        append_xyz_frame(target, elems, xyz, comment=comment)

    return _callback


class SCFConvergenceError(RuntimeError):
    """SCF retry exhaustion with machine-readable attempt diagnostics."""

    def __init__(
        self,
        message: str,
        attempts: Sequence[Mapping[str, Any]],
        *,
        context: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.attempts = [dict(attempt) for attempt in attempts]
        self.context = dict(context or {})


class _SCFConvergenceGatedGradientScanner:
    """Energy/gradient scanner that never evaluates a gradient from a bad SCF.

    PySCF's normal gradient scanner runs SCF and then evaluates the gradient in
    one call.  By the time geomeTRIC's ``assert_convergence`` check runs, a
    gradient based on a non-stationary density has already been computed.  This
    scanner deliberately splits those operations: it first converges SCF at the
    requested geometry (including the standard stabilized retry and unshifted
    cleanup), and only then constructs/evaluates the nuclear gradient object.
    """

    def __init__(
        self,
        mf: Any,
        *,
        initial_density: Optional[Any] = None,
        initial_density_provenance: Optional[Mapping[str, Any]] = None,
        initial_scf_solver: str = "diis",
        exact_hessian_reference_energy_hartree: Optional[float] = None,
        exact_hessian_reference_geometry_sha256: Optional[str] = None,
        exact_hessian_reference_coordinates_angstrom: Optional[Any] = None,
        exact_hessian_energy_tolerance_hartree: float = 1.0e-7,
    ) -> None:
        self._energy_scanner = mf.as_scanner()
        # ``PySCFEngine`` and its diagnostics expect GradScanner-like fields.
        self.base = self._energy_scanner
        self.atmlst = None
        self.evaluations: List[Dict[str, Any]] = []
        self._initial_density = initial_density
        self._initial_density_provenance = dict(initial_density_provenance or {})
        self._initial_scf_solver = str(initial_scf_solver)
        self._initial_recovery_consumed = False
        self._exact_hessian_reference_energy_hartree = (
            None
            if exact_hessian_reference_energy_hartree is None
            else float(exact_hessian_reference_energy_hartree)
        )
        self._exact_hessian_reference_geometry_sha256 = (
            None
            if exact_hessian_reference_geometry_sha256 is None
            else str(exact_hessian_reference_geometry_sha256)
        )
        self._exact_hessian_reference_coordinates_angstrom = (
            None
            if exact_hessian_reference_coordinates_angstrom is None
            else np.asarray(
                exact_hessian_reference_coordinates_angstrom, dtype=float
            ).copy()
        )
        self._exact_hessian_energy_tolerance_hartree = float(
            exact_hessian_energy_tolerance_hartree
        )

    @property
    def mol(self) -> Any:
        return self._energy_scanner.mol

    @property
    def verbose(self) -> int:
        return int(getattr(self._energy_scanner, "verbose", 0) or 0)

    @property
    def converged(self) -> bool:
        return bool(getattr(self._energy_scanner, "converged", False))

    def __getattr__(self, name: str) -> Any:
        # Preserve logger/stdout and other scanner attributes expected by
        # PySCF/geomeTRIC without duplicating the full GradScanner API.
        return getattr(self._energy_scanner, name)

    def __call__(self, mol: Any) -> Tuple[float, np.ndarray]:
        evaluation = len(self.evaluations) + 1
        use_initial_recovery = not self._initial_recovery_consumed
        initial_density = self._initial_density if use_initial_recovery else None
        solver = self._initial_scf_solver if use_initial_recovery else "diis"
        # A projected density or Newton solve is a one-shot restart aid.  Once
        # the first geometry is accepted, subsequent points should reuse the
        # preceding production density with the ordinary target solver.
        self._initial_recovery_consumed = True
        try:
            energy, scf_summary = run_scf_with_retry(
                self._energy_scanner,
                mol=mol,
                initial_dm=initial_density,
                solver=solver,
            )
        except SCFConvergenceError as exc:
            self.evaluations.append(
                {
                    "evaluation": evaluation,
                    "scf_converged": False,
                    "gradient_evaluated": False,
                    "initial_density_provenance": (
                        dict(self._initial_density_provenance)
                        if use_initial_recovery and self._initial_density_provenance
                        else None
                    ),
                    "initial_scf_solver": solver,
                    "attempts": [dict(attempt) for attempt in exc.attempts],
                }
            )
            raise SCFConvergenceError(
                f"Geometry-point SCF failed after robust retry at evaluation "
                f"{evaluation}; no nuclear gradient was evaluated.",
                exc.attempts,
                context={
                    "scf_phase": "geometry_evaluation",
                    "geometry_evaluation": evaluation,
                    "gradient_evaluated": False,
                },
            ) from exc

        # This check is intentionally redundant with run_scf_with_retry.  It is
        # the final gate immediately before any derivative code is entered.
        if not self.converged:
            attempts = list(scf_summary.get("attempts", []))
            self.evaluations.append(
                {
                    "evaluation": evaluation,
                    "scf_converged": False,
                    "gradient_evaluated": False,
                    "initial_density_provenance": (
                        dict(self._initial_density_provenance)
                        if use_initial_recovery and self._initial_density_provenance
                        else None
                    ),
                    "initial_scf_solver": solver,
                    "attempts": attempts,
                }
            )
            raise SCFConvergenceError(
                f"Geometry-point SCF reported non-convergence at evaluation "
                f"{evaluation}; no nuclear gradient was evaluated.",
                attempts,
                context={
                    "scf_phase": "geometry_evaluation",
                    "geometry_evaluation": evaluation,
                    "gradient_evaluated": False,
                },
            )

        root_consistency: Optional[Dict[str, Any]] = None
        if (
            evaluation == 1
            and self._exact_hessian_reference_energy_hartree is not None
        ):
            runtime_geometry_sha256, _, runtime_coordinates = (
                _runtime_geometry_identity(mol)
            )
            reference_coordinates = (
                self._exact_hessian_reference_coordinates_angstrom
            )
            coordinate_delta = (
                float("inf")
                if reference_coordinates is None
                or reference_coordinates.shape != runtime_coordinates.shape
                else float(
                    np.max(np.abs(runtime_coordinates - reference_coordinates))
                )
            )
            energy_delta = abs(
                float(energy) - self._exact_hessian_reference_energy_hartree
            )
            root_consistency = {
                "reference_energy_hartree": (
                    self._exact_hessian_reference_energy_hartree
                ),
                "first_gradient_energy_hartree": float(energy),
                "absolute_energy_delta_hartree": energy_delta,
                "energy_tolerance_hartree": (
                    self._exact_hessian_energy_tolerance_hartree
                ),
                "reference_geometry_sha256": (
                    self._exact_hessian_reference_geometry_sha256
                ),
                "first_gradient_geometry_sha256": runtime_geometry_sha256,
                "max_abs_coordinate_delta_angstrom": coordinate_delta,
                "coordinate_tolerance_angstrom": 1.0e-8,
            }
            if (
                runtime_geometry_sha256
                != self._exact_hessian_reference_geometry_sha256
                or coordinate_delta > 1.0e-8
                or energy_delta > self._exact_hessian_energy_tolerance_hartree
            ):
                self.evaluations.append(
                    {
                        "evaluation": evaluation,
                        "scf_converged": True,
                        "gradient_evaluated": False,
                        "initial_density_provenance": None,
                        "initial_scf_solver": solver,
                        "exact_initial_hessian_root_consistency": root_consistency,
                        "attempts": [
                            dict(attempt)
                            for attempt in scf_summary.get("attempts", [])
                        ],
                    }
                )
                error = RuntimeError(
                    "Exact initial Hessian root-consistency gate failed: the "
                    "first optimizer energy/geometry does not reproduce the "
                    "SCF solution used to build the Hessian."
                )
                setattr(error, "exact_initial_hessian_root_consistency", root_consistency)
                raise error

        gradient_method = self._energy_scanner.nuc_grad_method()
        if self.atmlst is not None:
            gradient_method.atmlst = self.atmlst
        gradients = np.asarray(to_cpu_array(gradient_method.kernel()), dtype=float)

        self.evaluations.append(
            {
                "evaluation": evaluation,
                "scf_converged": True,
                "gradient_evaluated": True,
                "initial_density_provenance": (
                    dict(self._initial_density_provenance)
                    if use_initial_recovery and self._initial_density_provenance
                    else None
                ),
                "initial_scf_solver": solver,
                "exact_initial_hessian_root_consistency": root_consistency,
                "attempts": [
                    dict(attempt) for attempt in scf_summary.get("attempts", [])
                ],
            }
        )
        return float(energy), gradients

    def summary(self) -> Dict[str, Any]:
        retry_count = sum(
            max(0, len(entry.get("attempts", [])) - 1)
            for entry in self.evaluations
        )
        return {
            "enabled": True,
            "all_returned_gradients_scf_converged": all(
                bool(entry.get("scf_converged"))
                and bool(entry.get("gradient_evaluated"))
                for entry in self.evaluations
            ),
            "geometry_evaluations": len(self.evaluations),
            "scf_retry_attempts": int(retry_count),
            "evaluations": [dict(entry) for entry in self.evaluations],
        }


class _SCFConvergenceGatedGradientMethod:
    def __init__(self, scanner: _SCFConvergenceGatedGradientScanner) -> None:
        self._scanner = scanner

    def as_scanner(self) -> _SCFConvergenceGatedGradientScanner:
        return self._scanner


class _SCFConvergenceGatedMethod:
    """Minimal method adapter consumed by ``geometric_solver.kernel``."""

    def __init__(self, mf: Any, scanner: _SCFConvergenceGatedGradientScanner) -> None:
        self._mf = mf
        self._scanner = scanner

    @property
    def mol(self) -> Any:
        return self._mf.mol

    def nuc_grad_method(self) -> _SCFConvergenceGatedGradientMethod:
        return _SCFConvergenceGatedGradientMethod(self._scanner)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._mf, name)


class _PrecomputedHessian:
    """Read-only Hessian adapter for PySCF's geomeTRIC bridge.

    PySCF's ``geometric_solver`` accepts ``hessian=True`` by calling
    ``g_scanner.base.Hessian().kernel()`` and writing the returned Cartesian
    Hessian to geomeTRIC's temporary ``file:`` input.  Returning a defensive
    copy here lets us perform the expensive calculation and all hard-gate
    validation *before* the optimizer starts, while retaining PySCF's official
    transport path.
    """

    def __init__(self, hessian: np.ndarray, usage: Dict[str, int]) -> None:
        self._hessian = np.asarray(hessian, dtype=float).copy()
        self._usage = usage

    def kernel(self) -> np.ndarray:
        self._usage["kernel_calls"] = int(self._usage.get("kernel_calls", 0)) + 1
        return self._hessian.copy()


class _PrecomputedHessianMethod:
    """Delegate an SCF scanner while pinning its initial Hessian."""

    def __init__(
        self, method: Any, hessian: np.ndarray, usage: Dict[str, int]
    ) -> None:
        self._method = method
        self._hessian = np.asarray(hessian, dtype=float).copy()
        self._usage = usage

    @property
    def mol(self) -> Any:
        return self._method.mol

    def Hessian(self) -> _PrecomputedHessian:  # noqa: N802 - PySCF API name
        self._usage["factory_calls"] = int(
            self._usage.get("factory_calls", 0)
        ) + 1
        return _PrecomputedHessian(self._hessian, self._usage)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._method, name)


def _runtime_geometry_identity(mol: Any) -> Tuple[str, List[str], np.ndarray]:
    natm = int(getattr(mol, "natm", 0) or 0)
    if natm <= 0:
        raise RuntimeError("Exact initial Hessian requires a non-empty molecule.")
    elements = [str(mol.atom_symbol(index)) for index in range(natm)]
    coordinates = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=float)
    if coordinates.shape != (natm, 3) or not np.all(np.isfinite(coordinates)):
        raise RuntimeError(
            "Exact initial Hessian starting geometry is malformed or non-finite."
        )
    return geometry_sha256(elements, coordinates), elements, coordinates


def _compute_backend_exact_hessian(mf: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Use the reviewed Stage-5 backend Hessian policy without a fallback."""

    # Imported lazily to avoid the module-level redox_frequency -> redox_common
    # dependency cycle.  This is the same capability gate used by Stage 5, so
    # PCM/SMD response and active D3/D3BJ contributions must be evidenced.
    from redox_frequency import (
        analytic_hessian,
        symmetrize_and_validate_hessian,
    )

    raw_hessian, backend_provenance = analytic_hessian(mf)
    hessian, validation = symmetrize_and_validate_hessian(
        raw_hessian,
        int(mf.mol.natm),
        max_relative_antisymmetry=1.0e-5,
    )
    return hessian, {
        "backend": dict(backend_provenance),
        "validation": dict(validation),
    }


def _write_immutable_initial_hessian(
    path: os.PathLike[str] | str,
    hessian: np.ndarray,
) -> Dict[str, Any]:
    """Persist one validated Cartesian Hessian without replacing differing data."""

    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(hessian, dtype=float)
    natm = int(array.shape[0])
    if array.shape != (natm, natm, 3, 3):
        raise RuntimeError(
            "Validated initial Hessian must have shape (natm, natm, 3, 3)."
        )
    flat = array.transpose(0, 2, 1, 3).reshape(3 * natm, 3 * natm)
    if not np.all(np.isfinite(flat)):
        raise RuntimeError("Validated initial Hessian contains non-finite values.")

    temporary_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            delete=False,
            suffix=".tmp",
        ) as handle:
            np.savetxt(handle, flat, fmt="%.18e")
            temporary_name = handle.name
        temporary = Path(temporary_name)
        candidate_sha256 = file_sha256(temporary)
        if target.exists():
            if file_sha256(target) != candidate_sha256:
                raise RuntimeError(
                    "Refusing to replace an existing immutable initial-Hessian artifact."
                )
            temporary.unlink()
            temporary_name = None
        else:
            os.replace(temporary, target)
            temporary_name = None
    finally:
        if temporary_name is not None:
            temporary = Path(temporary_name)
            if temporary.exists():
                temporary.unlink()

    return {
        "path": str(target),
        "sha256": file_sha256(target),
        "sha256_float64_le": hashlib.sha256(
            np.ascontiguousarray(array, dtype="<f8").tobytes()
        ).hexdigest(),
        "format": "geometric_cartesian_hessian_text",
        "shape": [int(value) for value in flat.shape],
        "units": "hartree_per_bohr2",
        "immutable": True,
    }


def _prepare_exact_initial_hessian(
    mf: Any,
    *,
    artifact_path: os.PathLike[str] | str,
    context: Mapping[str, Any],
    initial_density: Optional[Any],
    initial_density_provenance: Optional[Mapping[str, Any]],
    initial_scf_solver: str,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """SCF-gate, calculate, validate, and persist a fresh starting Hessian."""

    required_context = {
        "stage",
        "tag",
        "state_label",
        "state",
        "method_signature",
        "starting_geometry_sha256",
        "calculation_attempt_identity",
        "calculation_attempt_token",
        "frequency_recovery",
    }
    missing = sorted(required_context - set(context))
    if missing:
        raise ValueError(
            "Exact initial Hessian provenance is missing: " + ", ".join(missing)
        )
    state = context.get("state")
    if not isinstance(state, Mapping):
        raise ValueError("Exact initial Hessian state provenance must be an object.")
    runtime_geometry_sha256, _, _ = _runtime_geometry_identity(mf.mol)
    if str(context["starting_geometry_sha256"]) != runtime_geometry_sha256:
        raise RuntimeError("Exact initial Hessian starting-geometry hash mismatch.")
    runtime_charge = int(getattr(mf.mol, "charge"))
    runtime_spin = int(getattr(mf.mol, "spin"))
    if (
        int(state.get("charge")) != runtime_charge
        or int(state.get("spin")) != runtime_spin
    ):
        raise RuntimeError("Exact initial Hessian electronic-state mismatch.")
    method_signature = str(context.get("method_signature") or "")
    if len(method_signature) != 64 or any(
        character not in "0123456789abcdef" for character in method_signature.lower()
    ):
        raise ValueError("Exact initial Hessian method signature is invalid.")
    calculation_attempt_identity = str(
        context.get("calculation_attempt_identity") or ""
    )
    calculation_attempt_token = str(context.get("calculation_attempt_token") or "")
    expected_attempt_token = hashlib.sha256(
        calculation_attempt_identity.encode("utf-8")
    ).hexdigest()[:16]
    if (
        not calculation_attempt_identity
        or calculation_attempt_token != expected_attempt_token
    ):
        raise ValueError("Exact initial Hessian calculation-attempt identity is invalid.")
    recovery = context.get("frequency_recovery")
    if not isinstance(recovery, Mapping) or not recovery:
        raise ValueError(
            "Exact initial Hessian requires authenticated frequency-recovery provenance."
        )

    try:
        scf_energy, scf_summary = run_scf_with_retry(
            mf,
            initial_dm=initial_density,
            solver=initial_scf_solver,
        )
    except SCFConvergenceError as exc:
        raise SCFConvergenceError(
            "Exact initial Hessian blocked because its starting-geometry SCF "
            "did not reach the required unshifted production solution.",
            exc.attempts,
            context={
                **dict(exc.context),
                "scf_phase": "exact_initial_hessian",
                "gradient_evaluated": False,
                "hessian_evaluated": False,
            },
        ) from exc
    if not bool(getattr(mf, "converged", False)):
        raise SCFConvergenceError(
            "Exact initial Hessian blocked because its starting-geometry SCF is unconverged.",
            list(scf_summary.get("attempts", [])),
            context={
                "scf_phase": "exact_initial_hessian",
                "gradient_evaluated": False,
                "hessian_evaluated": False,
            },
        )

    preparation_provenance: Dict[str, Any] = {
        "requested": True,
        "prepared": False,
        "used": False,
        "policy_version": EXACT_INITIAL_HESSIAN_POLICY_VERSION,
        "mode": "fresh_same_method_exact_hessian",
        "optimizer_transport": "pyscf_geometric_hessian_true_prevalidated_proxy",
        "starting_geometry_sha256": runtime_geometry_sha256,
        "charge": runtime_charge,
        "spin": runtime_spin,
        "method_signature": method_signature,
        "context": dict(context),
        "scf_convergence_gate": {
            **dict(scf_summary),
            "phase": "exact_initial_hessian",
            "density_provenance": dict(initial_density_provenance or {}),
            "hessian_evaluated_only_after_convergence": True,
            "reference_energy_hartree": float(scf_energy),
        },
    }
    try:
        hessian, hessian_evidence = _compute_backend_exact_hessian(mf)
        preparation_provenance["hessian"] = dict(hessian_evidence)
        artifact = _write_immutable_initial_hessian(artifact_path, hessian)
    except Exception as exc:
        try:
            setattr(
                exc,
                "exact_initial_hessian_provenance",
                dict(preparation_provenance),
            )
        except Exception:
            pass
        raise
    preparation_provenance.update(
        {
            "prepared": True,
            "artifact": artifact,
        }
    )
    return hessian, preparation_provenance


def _prepare_linked_initial_hessian(
    mf: Any,
    *,
    artifact_path: os.PathLike[str] | str,
    context: Mapping[str, Any],
    source: Mapping[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load and authenticate the exact Hessian from a Stage-5 diagnostic.

    Unlike :func:`_prepare_exact_initial_hessian`, this path deliberately runs
    neither SCF nor a Hessian kernel.  Stage 5 already evaluated the exact
    same-method Hessian at the supplied center geometry.  The first optimizer
    SCF is instead hard-gated against Stage 5's center energy below.
    """

    required_context = {
        "stage",
        "tag",
        "state_label",
        "state",
        "method_signature",
        "starting_geometry_sha256",
        "calculation_attempt_identity",
        "calculation_attempt_token",
        "frequency_recovery",
    }
    missing_context = sorted(required_context - set(context))
    if missing_context:
        raise ValueError(
            "Linked initial Hessian provenance is missing: "
            + ", ".join(missing_context)
        )
    required_source = {
        "source",
        "diagnostic_json_path",
        "diagnostic_json_sha256",
        "diagnostic_npz_path",
        "diagnostic_npz_sha256",
        "seed_xyz_path",
        "seed_xyz_sha256",
        "center_geometry_sha256",
        "center_electronic_energy_hartree",
        "selected_sign",
    }
    missing_source = sorted(required_source - set(source))
    if missing_source:
        raise ValueError(
            "Linked Stage-5 Hessian source is missing: "
            + ", ".join(missing_source)
        )
    if (
        source.get("source") != "stage5_linked_exact_hessian"
        or source.get("selected_sign") != "center"
    ):
        raise RuntimeError("Linked initial Hessian requires an authenticated center seed.")

    runtime_geometry_sha256, runtime_elements, runtime_coordinates = (
        _runtime_geometry_identity(mf.mol)
    )
    if (
        str(context["starting_geometry_sha256"]) != runtime_geometry_sha256
        or str(source["center_geometry_sha256"]) != runtime_geometry_sha256
    ):
        raise RuntimeError("Linked initial Hessian starting-geometry hash mismatch.")

    state = context.get("state")
    if not isinstance(state, Mapping):
        raise ValueError("Linked initial Hessian state provenance must be an object.")
    runtime_charge = int(getattr(mf.mol, "charge"))
    runtime_spin = int(getattr(mf.mol, "spin"))
    if (
        int(state.get("charge")) != runtime_charge
        or int(state.get("spin")) != runtime_spin
    ):
        raise RuntimeError("Linked initial Hessian electronic-state mismatch.")
    method_signature = str(context.get("method_signature") or "")
    if (
        len(method_signature) != 64
        or any(
            character not in "0123456789abcdef"
            for character in method_signature.lower()
        )
        or source.get("method_signature") != method_signature
    ):
        raise RuntimeError("Linked initial Hessian method signature mismatch.")

    attempt_identity = str(context.get("calculation_attempt_identity") or "")
    attempt_token = str(context.get("calculation_attempt_token") or "")
    expected_attempt_token = hashlib.sha256(
        attempt_identity.encode("utf-8")
    ).hexdigest()[:16]
    if not attempt_identity or attempt_token != expected_attempt_token:
        raise ValueError("Linked initial Hessian calculation-attempt identity is invalid.")

    diagnostic_path = Path(str(source["diagnostic_json_path"])).expanduser().resolve()
    npz_path = Path(str(source["diagnostic_npz_path"])).expanduser().resolve()
    center_xyz_path = Path(str(source["seed_xyz_path"])).expanduser().resolve()
    artifact_bindings = (
        (diagnostic_path, str(source["diagnostic_json_sha256"]), "diagnostic JSON"),
        (npz_path, str(source["diagnostic_npz_sha256"]), "diagnostic NPZ"),
        (center_xyz_path, str(source["seed_xyz_sha256"]), "center XYZ"),
    )
    for bound_path, expected_sha256, label in artifact_bindings:
        if (
            not bound_path.is_file()
            or len(expected_sha256) != 64
            or file_sha256(bound_path) != expected_sha256
        ):
            raise RuntimeError(f"Linked initial Hessian {label} hash mismatch.")

    diagnostic = load_json(diagnostic_path)
    diagnostic_state = diagnostic.get("state")
    diagnostic_array = diagnostic.get("diagnostic_array_artifact")
    diagnostic_center = diagnostic.get("center_geometry_xyz")
    if (
        diagnostic.get("stage") != "stage5_imaginary_frequency_diagnostic"
        or diagnostic.get("status") != "failed_nonpositive_frequency_hard_gate"
        or diagnostic.get("tag") != context.get("tag")
        or diagnostic.get("state_label") != context.get("state_label")
        or not isinstance(diagnostic_state, Mapping)
        or int(diagnostic_state.get("charge")) != runtime_charge
        or int(diagnostic_state.get("spin")) != runtime_spin
        or diagnostic.get("geometry_sha256") != runtime_geometry_sha256
        or diagnostic.get("method_signature") != method_signature
        or not isinstance(diagnostic_array, Mapping)
        or Path(str(diagnostic_array.get("path", ""))).expanduser().resolve()
        != npz_path
        or diagnostic_array.get("sha256") != source.get("diagnostic_npz_sha256")
        or not isinstance(diagnostic_center, Mapping)
        or Path(str(diagnostic_center.get("path", ""))).expanduser().resolve()
        != center_xyz_path
        or diagnostic_center.get("sha256") != source.get("seed_xyz_sha256")
        or diagnostic_center.get("geometry_sha256") != runtime_geometry_sha256
    ):
        raise RuntimeError("Linked initial Hessian diagnostic provenance mismatch.")

    source_hessian_record = diagnostic.get("hessian")
    source_symmetry = (
        source_hessian_record.get("symmetry")
        if isinstance(source_hessian_record, Mapping)
        else None
    )
    try:
        source_relative_antisymmetry = float(
            source_symmetry["relative_antisymmetry_before_symmetrization"]
        )
        source_max_antisymmetry = float(source_symmetry["max_relative_antisymmetry"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Linked initial Hessian has no valid symmetry provenance.") from exc
    if (
        not isinstance(source_hessian_record, Mapping)
        or source_hessian_record.get("mode")
        != "mf_hessian_backend_component_fd_allowed"
        or source_hessian_record.get("hessian_api") != "mf.Hessian().kernel"
        or source_hessian_record.get("allowlist_match") is not True
        or source_hessian_record.get("project_numerical_hessian") is not False
        or source_hessian_record.get("full_numerical_hessian") is not False
        or source_hessian_record.get("finite_difference_fallback_allowed") is not False
        or not np.isfinite(source_relative_antisymmetry)
        or not np.isfinite(source_max_antisymmetry)
        or source_max_antisymmetry <= 0.0
        or source_relative_antisymmetry < 0.0
        or source_relative_antisymmetry > source_max_antisymmetry
    ):
        raise RuntimeError("Linked initial Hessian backend/symmetry provenance is invalid.")

    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            required_arrays = {
                "hessian_hartree_per_bohr2",
                "center_coordinates_angstrom",
                "center_elements",
            }
            if not required_arrays.issubset(set(archive.files)):
                raise RuntimeError("Linked diagnostic NPZ lacks required Hessian-center arrays.")
            raw_hessian = np.asarray(
                archive["hessian_hartree_per_bohr2"], dtype=float
            ).copy()
            source_coordinates = np.asarray(
                archive["center_coordinates_angstrom"], dtype=float
            ).copy()
            source_elements = [
                str(value) for value in np.asarray(archive["center_elements"]).tolist()
            ]
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError("Linked diagnostic NPZ cannot be read safely.") from exc

    natm = int(mf.mol.natm)
    if raw_hessian.shape != (natm, natm, 3, 3) or not np.all(
        np.isfinite(raw_hessian)
    ):
        raise RuntimeError("Linked diagnostic Hessian shape/data are invalid.")
    if (
        source_elements != runtime_elements
        or source_coordinates.shape != runtime_coordinates.shape
        or not np.all(np.isfinite(source_coordinates))
        or float(np.max(np.abs(source_coordinates - runtime_coordinates))) > 1.0e-8
        or geometry_sha256(source_elements, source_coordinates)
        != runtime_geometry_sha256
    ):
        raise RuntimeError("Linked diagnostic Hessian center geometry is invalid.")

    from redox_frequency import symmetrize_and_validate_hessian

    hessian, loaded_symmetry = symmetrize_and_validate_hessian(
        raw_hessian,
        natm,
        max_relative_antisymmetry=min(source_max_antisymmetry, 1.0e-5),
    )
    try:
        center_energy = float(source["center_electronic_energy_hartree"])
        diagnostic_center_energy = float(
            diagnostic["center_electronic_energy_hartree"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Linked initial Hessian center energy is invalid.") from exc
    if (
        not np.isfinite(center_energy)
        or not np.isfinite(diagnostic_center_energy)
        or abs(center_energy - diagnostic_center_energy) > 1.0e-12
    ):
        raise RuntimeError("Linked initial Hessian center-energy provenance mismatch.")
    center_scf = diagnostic.get("center_scf")
    if not isinstance(center_scf, Mapping) or center_scf.get("converged") is not True:
        raise RuntimeError("Linked initial Hessian source SCF was not converged.")

    persisted_artifact = _write_immutable_initial_hessian(artifact_path, hessian)
    source_artifact = {
        "diagnostic_json_path": str(diagnostic_path),
        "diagnostic_json_sha256": str(source["diagnostic_json_sha256"]),
        "diagnostic_npz_path": str(npz_path),
        "diagnostic_npz_sha256": str(source["diagnostic_npz_sha256"]),
        "array_name": "hessian_hartree_per_bohr2",
        "source_geometry_sha256": runtime_geometry_sha256,
        "source_method_signature": method_signature,
        "source_state": {"charge": runtime_charge, "spin": runtime_spin},
    }
    return hessian, {
        "requested": True,
        "prepared": True,
        "used": False,
        "policy_version": LINKED_INITIAL_HESSIAN_POLICY_VERSION,
        "mode": LINKED_INITIAL_HESSIAN_MODE,
        "optimizer_transport": "pyscf_geometric_hessian_true_prevalidated_proxy",
        "starting_geometry_sha256": runtime_geometry_sha256,
        "charge": runtime_charge,
        "spin": runtime_spin,
        "method_signature": method_signature,
        "context": dict(context),
        "source_artifact": source_artifact,
        "scf_convergence_gate": {
            "converged": True,
            "phase": "linked_stage5_exact_hessian_source",
            "attempts": [dict(value) for value in center_scf.get("attempts", [])],
            "hessian_evaluated_only_after_convergence": True,
            "reference_energy_hartree": center_energy,
            "source_center_scf": dict(center_scf),
        },
        "hessian": {
            "backend": dict(source_hessian_record),
            "validation": dict(loaded_symmetry),
        },
        "artifact": persisted_artifact,
    }



def run_geometry_optimization(
    mf,
    maxsteps: int,
    callback: Optional[Any] = None,
    optimizer_options: Optional[Mapping[str, Any]] = None,
    initial_density: Optional[Any] = None,
    initial_density_provenance: Optional[Mapping[str, Any]] = None,
    initial_scf_solver: str = "diis",
    exact_initial_hessian: bool = False,
    initial_hessian_artifact_path: Optional[os.PathLike[str] | str] = None,
    initial_hessian_context: Optional[Mapping[str, Any]] = None,
    linked_initial_hessian_source: Optional[Mapping[str, Any]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Run a geomeTRIC geometry optimization and require explicit convergence.

    In addition to checking geomeTRIC's final convergence flag, every requested
    energy/gradient point passes through an SCF convergence gate.  A failed SCF
    is retried at the same nuclear coordinates and a gradient is evaluated only
    after the required unshifted SCF has converged.
    """
    from pyscf.geomopt import geometric_solver

    if initial_scf_solver not in {"diis", "newton"}:
        raise ValueError("initial_scf_solver must be 'diis' or 'newton'")
    if exact_initial_hessian and initial_hessian_artifact_path is None:
        raise ValueError(
            "exact_initial_hessian requires initial_hessian_artifact_path"
        )
    if exact_initial_hessian and initial_hessian_context is None:
        raise ValueError("exact_initial_hessian requires initial_hessian_context")
    if linked_initial_hessian_source is not None and not exact_initial_hessian:
        raise ValueError(
            "linked_initial_hessian_source requires exact_initial_hessian=True"
        )
    if linked_initial_hessian_source is not None and not isinstance(
        linked_initial_hessian_source, Mapping
    ):
        raise ValueError("linked_initial_hessian_source must be an object")
    if exact_initial_hessian and not callable(
        getattr(geometric_solver, "_make_hessian", None)
    ):
        raise RuntimeError(
            "Installed PySCF geomeTRIC bridge cannot transport an exact initial "
            "Hessian; refusing a model-Hessian fallback."
        )
    if not exact_initial_hessian and (
        initial_hessian_artifact_path is not None
        or initial_hessian_context is not None
        or linked_initial_hessian_source is not None
    ):
        raise ValueError(
            "Initial-Hessian path/context may only be supplied when exact_initial_hessian=True"
        )

    precomputed_hessian: Optional[np.ndarray] = None
    fresh_exact_initial_hessian = bool(
        exact_initial_hessian and linked_initial_hessian_source is None
    )
    exact_hessian_reference_coordinates: Optional[np.ndarray] = None
    hessian_transport_usage = {"factory_calls": 0, "kernel_calls": 0}
    initial_hessian_info: Dict[str, Any] = {
        "requested": bool(exact_initial_hessian),
        "used": False,
        "mode": "model_hessian",
        "policy_version": EXACT_INITIAL_HESSIAN_POLICY_VERSION,
    }
    if exact_initial_hessian:
        assert initial_hessian_artifact_path is not None
        assert initial_hessian_context is not None
        # Freeze the seed coordinates before either loading the Stage-5 tensor
        # or making a fresh backend call.  The first optimizer evaluation must
        # reproduce this exact center in both cases.
        exact_hessian_reference_coordinates = np.asarray(
            mf.mol.atom_coords(unit="Angstrom"), dtype=float
        ).copy()
        if linked_initial_hessian_source is not None:
            precomputed_hessian, initial_hessian_info = (
                _prepare_linked_initial_hessian(
                    mf,
                    artifact_path=initial_hessian_artifact_path,
                    context=initial_hessian_context,
                    source=linked_initial_hessian_source,
                )
            )
        else:
            precomputed_hessian, initial_hessian_info = (
                _prepare_exact_initial_hessian(
                    mf,
                    artifact_path=initial_hessian_artifact_path,
                    context=initial_hessian_context,
                    initial_density=initial_density,
                    initial_density_provenance=initial_density_provenance,
                    initial_scf_solver=initial_scf_solver,
                )
            )

    scf_gate = _SCFConvergenceGatedGradientScanner(
        mf,
        # The exact-Hessian SCF gate already consumed any one-shot projected
        # density/Newton seed.  Geometry starts from that converged production
        # density and must not apply the recovery seed a second time.
        initial_density=None if fresh_exact_initial_hessian else initial_density,
        initial_density_provenance=(
            None if fresh_exact_initial_hessian else initial_density_provenance
        ),
        initial_scf_solver=(
            "diis" if fresh_exact_initial_hessian else initial_scf_solver
        ),
        exact_hessian_reference_energy_hartree=(
            float(initial_hessian_info["scf_convergence_gate"]["reference_energy_hartree"])
            if exact_initial_hessian
            else None
        ),
        exact_hessian_reference_geometry_sha256=(
            str(initial_hessian_info["starting_geometry_sha256"])
            if exact_initial_hessian
            else None
        ),
        exact_hessian_reference_coordinates_angstrom=(
            exact_hessian_reference_coordinates
        ),
    )
    if precomputed_hessian is not None:
        scf_gate.base = _PrecomputedHessianMethod(
            scf_gate.base, precomputed_hessian, hessian_transport_usage
        )
    gated_method = _SCFConvergenceGatedMethod(mf, scf_gate)
    extra_options = dict(optimizer_options or {})
    unsupported = set(extra_options) - {"trust", "tmax", "coordsys"}
    if unsupported:
        raise ValueError(
            "Unsupported geometry optimizer option(s): "
            + ", ".join(sorted(str(value) for value in unsupported))
        )
    if "coordsys" in extra_options:
        coordinate_system = str(extra_options["coordsys"]).strip().lower()
        if coordinate_system not in {"tric", "cart"}:
            raise ValueError("Geometry optimizer coordsys must be 'tric' or 'cart'")
        extra_options["coordsys"] = coordinate_system
    for key, value in list(extra_options.items()):
        if key == "coordsys":
            continue
        numeric = float(value)
        if not np.isfinite(numeric) or numeric <= 0.0:
            raise ValueError(f"Geometry optimizer option {key!r} must be positive")
        extra_options[key] = numeric
    if (
        "trust" in extra_options
        and "tmax" in extra_options
        and extra_options["trust"] > extra_options["tmax"]
    ):
        raise ValueError(
            "Geometry optimizer option 'trust' must be less than or equal to 'tmax'"
        )

    geometric_options: Dict[str, Any] = dict(extra_options)
    if precomputed_hessian is not None:
        # PySCF writes the already validated proxy return to a private file and
        # passes it to geomeTRIC as ``file:<path>``.  Unsupported Hessian APIs
        # cannot be silently ignored because preparation above has already
        # hard-failed unless a complete backend Hessian was produced.
        geometric_options["hessian"] = True

    try:
        converged, mol = geometric_solver.kernel(
            gated_method,
            # Backstop the explicit gate against future scanner/API changes.
            assert_convergence=True,
            callback=callback,
            maxsteps=int(maxsteps),
            **GEOMETRIC_CONVERGENCE_THRESHOLDS,
            **geometric_options,
        )
    except Exception as exc:
        if precomputed_hessian is not None:
            initial_hessian_info["optimizer_transport_evidence"] = dict(
                hessian_transport_usage
            )
            initial_hessian_info["used"] = bool(
                hessian_transport_usage["factory_calls"] >= 1
                and hessian_transport_usage["kernel_calls"] >= 1
            )
            root_consistency = getattr(
                exc, "exact_initial_hessian_root_consistency", None
            )
            if isinstance(root_consistency, Mapping):
                initial_hessian_info["root_consistency_gate"] = dict(
                    root_consistency
                )
            try:
                setattr(
                    exc,
                    "exact_initial_hessian_provenance",
                    dict(initial_hessian_info),
                )
            except Exception:
                pass
        raise
    if precomputed_hessian is not None:
        initial_hessian_info["optimizer_transport_evidence"] = dict(
            hessian_transport_usage
        )
        initial_hessian_info["used"] = bool(
            hessian_transport_usage["factory_calls"] >= 1
            and hessian_transport_usage["kernel_calls"] >= 1
        )
        if (
            hessian_transport_usage["factory_calls"] < 1
            or hessian_transport_usage["kernel_calls"] < 1
        ):
            error = RuntimeError(
                "PySCF/geomeTRIC did not consume the validated exact initial "
                "Hessian; refusing to accept a model-Hessian optimization."
            )
            setattr(
                error,
                "exact_initial_hessian_provenance",
                dict(initial_hessian_info),
            )
            raise error
        if linked_initial_hessian_source is not None:
            first_evaluation = (
                scf_gate.evaluations[0] if scf_gate.evaluations else None
            )
            root_consistency = (
                first_evaluation.get("exact_initial_hessian_root_consistency")
                if isinstance(first_evaluation, Mapping)
                else None
            )
            if not isinstance(root_consistency, Mapping):
                error = RuntimeError(
                    "Linked Stage-5 Hessian optimization returned without the "
                    "required first-point SCF energy/geometry consistency gate."
                )
                setattr(
                    error,
                    "exact_initial_hessian_provenance",
                    dict(initial_hessian_info),
                )
                raise error
            initial_hessian_info["root_consistency_gate"] = dict(
                root_consistency
            )
    info = {
        "converged": bool(converged),
        "maxsteps": int(maxsteps),
        "convergence_thresholds": dict(GEOMETRIC_CONVERGENCE_THRESHOLDS),
        "optimizer_options": extra_options,
        "initial_hessian": initial_hessian_info,
        "initial_scf_recovery": {
            "solver": initial_scf_solver,
            "projected_density_supplied": initial_density is not None,
            "density_provenance": dict(initial_density_provenance or {}),
            "one_shot_first_geometry_only": True,
            "consumed_by_exact_initial_hessian_scf_gate": bool(
                fresh_exact_initial_hessian and (
                    initial_density is not None or initial_scf_solver != "diis"
                )
            ),
        },
        "scf_convergence_gate": scf_gate.summary(),
    }
    if not converged:
        error = RuntimeError(
            f"Geometry optimization did not converge within {maxsteps} steps "
            "(geomeTRIC reported converged=False)."
        )
        if precomputed_hessian is not None:
            setattr(
                error,
                "exact_initial_hessian_provenance",
                dict(initial_hessian_info),
            )
        raise error
    return mol, info


def geometry_retry_method_signature(method: Mapping[str, Any]) -> str:
    """Hash the physical geometry Hamiltonian, excluding retry controls.

    A continuation is allowed to change the step cap and optimizer trust radius
    without pretending that the XC/basis/solvent Hamiltonian changed.
    """
    excluded = {
        "max_geometry_steps",
        "geometry_retry_max",
        "geometry_continue_steps",
        "geometry_trend_window",
        "optimizer_trust",
        "optimizer_tmax",
        "optimizer_coordinate_system",
    }
    physical = {key: value for key, value in method.items() if key not in excluded}
    return settings_signature(physical)


def file_sha256(path: os.PathLike[str] | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry_sha256(elems: Sequence[str], xyz: np.ndarray) -> str:
    """Hash elements and coordinates rounded tightly enough to detect geometry changes."""
    payload = {
        "elements": list(elems),
        "xyz_angstrom": np.round(np.asarray(xyz, dtype=float), 10).tolist(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def settings_signature(settings: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(settings), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def resolved_method_settings(
    settings: Mapping[str, Any],
    *,
    solvent_model: str = "smd",
    solvent_eps: Optional[float] = None,
    pcm_method: Optional[str] = None,
    pcm_eps: Optional[float] = None,
    pcm_lebedev_order: Optional[int] = None,
) -> Dict[str, Any]:
    """Return the complete, JSON-serializable method actually used by ``make_mf``.

    A redox energy is meaningful only when both charge states use the same
    Hamiltonian.  Earlier stage files recorded only part of the solvent setup,
    which allowed a PCM reference energy to be subtracted from an SMD target
    energy.  This resolver is therefore the single source of truth for both
    provenance hashes and resume checks.  In particular, the custom SMD
    descriptor vector is part of the signature so changing it invalidates old
    cached results.
    """
    model = str(solvent_model).lower()
    if model not in {"gas", "smd", "pcm"}:
        raise ValueError(
            f"solvent_model must be 'gas', 'smd', or 'pcm', got {solvent_model}"
        )

    method = dict(settings)
    for key in (
        "smd_solvent_name",
        "smd_placeholder_name",
        "smd_descriptors",
        "smd_lebedev_order",
        "pcm_method",
        "pcm_eps",
        "pcm_lebedev_order",
        "phase",
        "software_versions",
    ):
        method.pop(key, None)

    method["method_schema_version"] = 5
    method["solvent_model"] = model
    method["phase"] = "gas" if model == "gas" else "implicit_solution"
    method.setdefault("atom_grid", list(BENCH_DFT_ATOM_GRID))
    method.setdefault("nlc_atom_grid", list(BENCH_NLC_ATOM_GRID))
    method.setdefault("conv_tol", BENCH_SCF_CONV_TOL)
    method.setdefault("direct_scf_tol", BENCH_DIRECT_SCF_TOL)
    method.setdefault("max_cycle", BENCH_SCF_MAX_CYCLE)
    method.setdefault("density_fitting", True)
    method.setdefault("auxbasis", BENCH_DF_AUXBASIS)
    method.setdefault("bench_thermal_source", dict(BENCH_THERMAL_SOURCE))
    if model == "gas":
        method.pop("solvent", None)
        method.pop("solvent_eps", None)
        method["solvent"] = None
    elif model == "smd":
        eps = float(
            solvent_eps
            if solvent_eps is not None
            else settings.get("solvent_eps", EC_SMD_DESCRIPTORS[5])
        )
        descriptors = list(EC_SMD_DESCRIPTORS)
        descriptors[5] = eps
        method.update(
            {
                "solvent": "SMD(custom EC-like descriptors)",
                "solvent_eps": eps,
                "smd_solvent_name": "ethylene carbonate",
                "smd_placeholder_name": EC_SMD_PLACEHOLDER_NAME,
                "smd_descriptors": descriptors,
                "smd_lebedev_order": int(
                    settings.get("smd_lebedev_order", PCM_DEFAULT_LEBEDEV_ORDER)
                ),
            }
        )
    else:  # PCM
        eps = float(
            pcm_eps
            if pcm_eps is not None
            else (
                solvent_eps
                if solvent_eps is not None
                else settings.get("pcm_eps", PCM_DEFAULT_EPS)
            )
        )
        method_name = str(pcm_method or settings.get("pcm_method") or PCM_DEFAULT_METHOD)
        lebedev_order = int(
            pcm_lebedev_order
            if pcm_lebedev_order is not None
            else settings.get("pcm_lebedev_order", PCM_DEFAULT_LEBEDEV_ORDER)
        )
        method.update(
            {
                "solvent": f"PCM({method_name})",
                "solvent_eps": eps,
                "pcm_method": method_name,
                "pcm_eps": eps,
                "pcm_lebedev_order": lebedev_order,
            }
        )
    return method


def write_effective_method_log(
    mol: gto.Mole,
    method: Mapping[str, Any],
    *,
    device: str,
    scf_class: str,
    solvent_runtime: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Write a machine-readable record of the Hamiltonian to the PySCF log.

    PySCF's normal banner does not reliably expose custom SMD descriptors or
    every PCM discretization option.  The delimited JSON block makes the log,
    result JSON, and pipeline summary independently comparable by the same
    ``method_signature``.
    """
    payload: Dict[str, Any] = {
        "event": "REDOX_EFFECTIVE_METHOD",
        "method_signature": settings_signature(method),
        "method": dict(method),
        "device": str(device),
        "charge": int(mol.charge),
        "spin_2S": int(mol.spin),
        "scf_class": str(scf_class),
        # Runtime provenance is deliberately not part of method_signature.
        # The pipeline driver and a --python subprocess may be different
        # interpreters; hashing versions here would make an otherwise valid
        # child result permanently fail the parent's resume check.  Versions
        # remain explicit in every calculation log for audit/comparison.
        "software_versions": software_versions(),
    }
    if solvent_runtime is not None:
        payload["solvent_runtime"] = dict(solvent_runtime)
    stream = getattr(mol, "stdout", None)
    if stream is not None and hasattr(stream, "write"):
        stream.write("\n=== REDOX_EFFECTIVE_METHOD_BEGIN ===\n")
        stream.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True))
        stream.write("\n=== REDOX_EFFECTIVE_METHOD_END ===\n")
        if hasattr(stream, "flush"):
            stream.flush()
    return payload


def _distribution_version(import_name: str) -> Dict[str, Optional[str]]:
    """Return the distribution name and version that provide an import package.

    GPU4PySCF binary wheels are commonly installed as ``gpu4pyscf-cuda11x``,
    ``gpu4pyscf-cuda12x``, or ``gpu4pyscf-cuda13x`` rather than as a
    distribution literally named ``gpu4pyscf``.  Querying only
    ``metadata.version('gpu4pyscf')`` therefore loses provenance on normal
    installations.  The package-to-distribution map plus explicit wheel-name
    fallbacks covers both source and binary installs.
    """
    candidates = sorted(importlib.metadata.packages_distributions().get(import_name, []))
    if import_name == "gpu4pyscf":
        candidates.extend(
            [
                "gpu4pyscf",
                "gpu4pyscf-cuda13x",
                "gpu4pyscf-cuda12x",
                "gpu4pyscf-cuda11x",
            ]
        )
    else:
        candidates.append(import_name)

    seen: set[str] = set()
    for distribution in candidates:
        normalized = str(distribution)
        if normalized.lower() in seen:
            continue
        seen.add(normalized.lower())
        try:
            return {
                "distribution": normalized,
                "version": importlib.metadata.version(normalized),
            }
        except importlib.metadata.PackageNotFoundError:
            continue
    return {"distribution": None, "version": None}


def software_versions() -> Dict[str, Dict[str, Optional[str]]]:
    """Collect runtime distributions/versions for logs and result provenance."""
    return {
        package: _distribution_version(package)
        for package in (
            "pyscf",
            "gpu4pyscf",
            "numpy",
            "cupy",
            "geometric",
            "pyscf_dispersion",
            "dftd3",
            "dftd4",
        )
    }


def require_software_versions_match(
    stored_versions: Any, *, source: str
) -> Dict[str, Dict[str, Optional[str]]]:
    """Require a reused upstream energy to come from this exact runtime.

    Versions are intentionally separate from the Hamiltonian signature because
    a pipeline driver may launch stages through a different ``--python``.  They
    are nevertheless a hard energy-reuse contract: after an environment
    upgrade, a newly computed target state must never be subtracted from an old
    reference-state energy.
    """
    current = software_versions()
    if not isinstance(stored_versions, Mapping):
        raise RuntimeError(
            f"{source} has no software_versions provenance; rerun the upstream stage."
        )
    if dict(stored_versions) != current:
        raise RuntimeError(
            f"Software versions differ from {source}; rerun upstream and downstream "
            f"stages in one environment. stored={dict(stored_versions)!r}, current={current!r}"
        )
    return current


def require_execution_backend_match(
    stored_device: Any, current_device: str, *, source: str
) -> str:
    """Require reused energies to use the same CPU/GPU implementation path."""
    stored = str(stored_device).lower()
    current = str(current_device).lower()
    if stored not in {"cpu", "gpu"}:
        raise RuntimeError(
            f"{source} has no valid device provenance; rerun the upstream stage."
        )
    if current not in {"cpu", "gpu"}:
        raise ValueError(f"current_device must be cpu or gpu, got {current_device!r}")
    if stored != current:
        raise RuntimeError(
            f"Execution backend differs from {source}: stored={stored}, current={current}. "
            "Rerun all energy-difference stages on one backend."
        )
    return current


def solvent_runtime_snapshot(mf: Any) -> Dict[str, Any]:
    """Capture the solvent object's effective scalar settings after attachment.

    The resolved method dictionary is the cross-stage contract.  This runtime
    snapshot is an additional audit record for backend defaults (cavity scale,
    probe radius, discretization, and solver tolerances) that are not all
    printed by the normal PySCF banner.  Large internal arrays such as cavity
    grids and radii tables are intentionally represented by type rather than
    copied into every log.
    """
    solvent = getattr(mf, "with_solvent", None)
    if solvent is None:
        return {"attached": False}

    snapshot: Dict[str, Any] = {
        "attached": True,
        "class": f"{type(solvent).__module__}.{type(solvent).__name__}",
    }
    scalar_fields = (
        "method",
        "eps",
        "lebedev_order",
        "vdw_scale",
        "r_probe",
        "sasa_ng",
        "surface_discretization_method",
        "equilibrium_solvation",
        "frozen",
        "max_cycle",
        "conv_tol",
        "solvent",
    )
    for name in scalar_fields:
        if not hasattr(solvent, name):
            continue
        value = getattr(solvent, name)
        if isinstance(value, (str, bool, int, float)) or value is None:
            snapshot[name] = value
        elif isinstance(value, np.generic):
            snapshot[name] = value.item()
        else:
            snapshot[name] = {"type": type(value).__name__}

    descriptors = getattr(solvent, "solvent_descriptors", None)
    if descriptors is not None:
        try:
            snapshot["solvent_descriptors"] = [float(value) for value in descriptors]
        except (TypeError, ValueError):
            snapshot["solvent_descriptors"] = {"type": type(descriptors).__name__}
    radii_table = getattr(solvent, "radii_table", None)
    snapshot["radii_table"] = (
        "backend_default" if radii_table is None else {"type": type(radii_table).__name__}
    )
    return snapshot


def require_runtime_method_match(
    stored_method: Mapping[str, Any],
    stored_signature: str,
    *,
    solvent_model: str,
    solvent_eps: Optional[float] = None,
    pcm_method: Optional[str] = None,
    pcm_eps: Optional[float] = None,
    pcm_lebedev_order: Optional[int] = None,
) -> Dict[str, Any]:
    """Resolve downstream CLI solvent options and require an exact upstream match."""
    if settings_signature(stored_method) != str(stored_signature):
        raise RuntimeError("Stored upstream method signature is internally inconsistent.")
    runtime_method = resolved_method_settings(
        stored_method,
        solvent_model=solvent_model,
        solvent_eps=solvent_eps,
        pcm_method=pcm_method,
        pcm_eps=pcm_eps,
        pcm_lebedev_order=pcm_lebedev_order,
    )
    runtime_signature = settings_signature(runtime_method)
    if runtime_signature != str(stored_signature):
        raise RuntimeError(
            "Downstream solvent/method options do not match the stored stage-2 "
            "reference energy. Re-run stage 2 with the requested method or pass "
            "exactly the same --solvent-model/PCM options."
        )
    return runtime_method


def resolve_path(path_value: str, metadata_path: os.PathLike[str] | str) -> str:
    path = Path(os.path.expandvars(os.path.expanduser(path_value)))
    if not path.is_absolute():
        path = Path(metadata_path).resolve().parent / path
    return str(path.resolve())


def infer_lowest_spin(elems: Sequence[str], charge: int) -> int:
    """Infer the lowest parity-compatible 2S value for ordinary electrolyte clusters."""
    electron_count = sum(gto.charge(symbol) for symbol in elems) - int(charge)
    if electron_count < 0:
        raise ValueError(f"Negative electron count inferred for charge {charge}")
    return int(electron_count % 2)


def validate_charge_spin(elems: Sequence[str], charge: int, spin: int) -> None:
    electron_count = sum(gto.charge(symbol) for symbol in elems) - int(charge)
    if spin < 0:
        raise ValueError(f"spin=2S must be non-negative, got {spin}")
    if spin > electron_count:
        raise ValueError(f"spin={spin} exceeds electron count={electron_count}")
    if (electron_count - spin) % 2 != 0:
        raise ValueError(
            f"Incompatible electron parity: electrons={electron_count}, charge={charge}, spin={spin}"
        )


def is_extremizing_direction(reference_charge: int, mode: str) -> bool:
    """Return True when applying ``mode`` pushes the cluster further from neutral.

    Reducing an already-anionic cluster (Q<0) or oxidizing an already-cationic
    cluster (Q>0) drives the total charge to a more extreme value rather than
    back toward neutrality.  Those are exactly the cases where an extra electron
    has no low-lying orbital to occupy (or a bonding electron is stripped),
    so SCF/geometry convergence is fragile and the optimizer can settle into a
    fragmented (bond-broken) structure that still looks "converged".

    Q==0 is never extremizing: reduction/oxidation of a neutral cluster is the
    ordinary redox direction.  Callers gate these directions behind an explicit
    opt-in (``--allow-extreme-charge``) instead of running them by default.
    """
    if mode == "reduction":
        return int(reference_charge) < 0
    if mode == "oxidation":
        return int(reference_charge) > 0
    raise ValueError(f"mode must be 'reduction' or 'oxidation', got {mode!r}")


# Cordero et al. (2008) covalent radii in Angstrom for the elements that occur
# in Li/PF6/carbonate electrolyte clusters.  Used only for the pre/post
# geometry-optimization connectivity check, so a small table plus a fallback
# is sufficient.
COVALENT_RADII_ANGSTROM: Dict[str, float] = {
    "H": 0.31, "Li": 1.28, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66,
    "F": 0.57, "Na": 1.66, "P": 1.07, "S": 1.05, "Cl": 1.02, "K": 2.03,
}
DEFAULT_COVALENT_RADIUS_ANGSTROM = 0.77
BOND_DETECTION_TOLERANCE = 1.3
# Alkali cations coordinate ionically (Li+...O ~2.0 A); their "contacts" shift
# every relaxation without any covalent bond breaking.  Excluding them from the
# connectivity check keeps the intact flag focused on the covalent framework
# (P-F cleavage, carbonate ring opening) instead of firing on Li coordination.
NON_COVALENT_CENTER_ELEMENTS = {"Li", "Na", "K"}


def detect_covalent_bonds(
    elems: Sequence[str],
    xyz: np.ndarray,
    tolerance: float = BOND_DETECTION_TOLERANCE,
) -> set:
    """Return the set of (i, j) atom-index pairs judged covalently bonded.

    A pair is bonded when its distance is below ``tolerance * (r_i + r_j)``
    using tabulated covalent radii.  Pairs involving an alkali cation
    (:data:`NON_COVALENT_CENTER_ELEMENTS`) are skipped.
    """
    coords = np.asarray(xyz, dtype=float)
    natm = len(elems)
    radii = [COVALENT_RADII_ANGSTROM.get(e, DEFAULT_COVALENT_RADIUS_ANGSTROM) for e in elems]
    bonds = set()
    for i in range(natm):
        if elems[i] in NON_COVALENT_CENTER_ELEMENTS:
            continue
        for j in range(i + 1, natm):
            if elems[j] in NON_COVALENT_CENTER_ELEMENTS:
                continue
            distance = float(np.linalg.norm(coords[i] - coords[j]))
            if distance < tolerance * (radii[i] + radii[j]):
                bonds.add((i, j))
    return bonds


def fragment_integrity_report(
    elems: Sequence[str],
    xyz_initial: np.ndarray,
    xyz_final: np.ndarray,
    tolerance: float = BOND_DETECTION_TOLERANCE,
) -> Dict[str, Any]:
    """Compare covalent connectivity before and after a geometry optimization.

    ``intact`` is True only when no covalent bond present in the initial
    geometry is missing in the final one (no cleavage) and no new covalent bond
    appears (no unexpected bond formation).  This is a cheap screening signal to
    let a human filter out fragmented results before trusting a redox energy; it
    does not attempt to model decomposition chemistry.
    """
    initial_coords = np.asarray(xyz_initial, dtype=float)
    final_coords = np.asarray(xyz_final, dtype=float)
    initial_bonds = detect_covalent_bonds(elems, initial_coords, tolerance)
    final_bonds = detect_covalent_bonds(elems, final_coords, tolerance)
    broken = sorted(initial_bonds - final_bonds)
    formed = sorted(final_bonds - initial_bonds)

    def describe(pair: Tuple[int, int]) -> Dict[str, Any]:
        i, j = pair
        return {
            "atoms": [int(i), int(j)],
            "elements": [elems[i], elems[j]],
            "distance_initial_A": round(float(np.linalg.norm(initial_coords[i] - initial_coords[j])), 4),
            "distance_final_A": round(float(np.linalg.norm(final_coords[i] - final_coords[j])), 4),
        }

    untabulated = sorted({e for e in elems if e not in COVALENT_RADII_ANGSTROM})
    return {
        "intact": len(broken) == 0 and len(formed) == 0,
        "tolerance": float(tolerance),
        "n_bonds_initial": len(initial_bonds),
        "n_bonds_final": len(final_bonds),
        "bonds_broken": [describe(pair) for pair in broken],
        "bonds_formed": [describe(pair) for pair in formed],
        "elements_without_tabulated_radius": untabulated,
        "note": "Alkali cations (Li/Na/K) excluded; ionic coordination is not a covalent bond.",
    }


def _get_first(metadata: Mapping[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        if name in metadata and metadata[name] is not None:
            return metadata[name]
    return None


def normalize_fragment_indices(
    fragments: Any, natm: int
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Normalize common fragment JSON variants to zero-based atom_indices.

    Missing atom mappings are not fatal.  Stage 2 will still save atom-resolved
    populations and report that fragment aggregation was unavailable.
    """
    warnings: List[str] = []
    if not isinstance(fragments, list):
        return [], ["No fragment list was supplied."]

    normalized: List[Dict[str, Any]] = []
    all_indices: List[int] = []
    raw_records: List[Tuple[Dict[str, Any], List[int]]] = []

    for position, fragment in enumerate(fragments):
        if not isinstance(fragment, dict):
            warnings.append(f"Fragment entry {position} is not a JSON object; skipped.")
            continue

        indices: List[int] = []
        raw_indices = _get_first(fragment, ["atom_indices", "atom_ids", "indices"])
        if isinstance(raw_indices, list):
            for item in raw_indices:
                if isinstance(item, int):
                    indices.append(item)
                elif isinstance(item, dict):
                    value = _get_first(item, ["atom_index", "index", "atom_id"])
                    if value is not None:
                        indices.append(int(value))
        elif isinstance(fragment.get("atoms"), list):
            for item in fragment["atoms"]:
                if isinstance(item, int):
                    indices.append(item)
                elif isinstance(item, dict):
                    value = _get_first(item, ["atom_index", "index", "atom_id"])
                    if value is not None:
                        indices.append(int(value))
        elif "start_atom" in fragment and "end_atom" in fragment:
            indices = list(
                range(int(fragment["start_atom"]), int(fragment["end_atom"]) + 1)
            )

        raw_records.append((fragment, indices))
        all_indices.extend(indices)

    index_base = 0
    if all_indices and 0 not in all_indices and min(all_indices) >= 1 and max(all_indices) == natm:
        index_base = 1
        warnings.append("Fragment atom indices were inferred to be one-based and converted to zero-based.")

    seen_atoms: Dict[int, int] = {}
    for position, (fragment, indices) in enumerate(raw_records):
        converted = sorted(set(int(index) - index_base for index in indices))
        valid: List[int] = []
        for index in converted:
            if not 0 <= index < natm:
                warnings.append(
                    f"Fragment {position} contains out-of-range atom index {index}; ignored."
                )
                continue
            valid.append(index)
            if index in seen_atoms:
                warnings.append(
                    f"Atom {index} occurs in fragments {seen_atoms[index]} and {position}."
                )
            else:
                seen_atoms[index] = position

        normalized.append(
            {
                "fragment_id": fragment.get("fragment_id", position),
                "name": fragment.get("name", fragment.get("fragment_name", f"fragment_{position}")),
                "atom_indices": valid,
            }
        )

    return normalized, warnings


def normalize_metadata(
    metadata: Mapping[str, Any], metadata_path: os.PathLike[str] | str
) -> Dict[str, Any]:
    geometry = metadata.get("geometry")
    geometry_mapping = geometry if isinstance(geometry, Mapping) else {}
    xyz_value = _get_first(geometry_mapping, ["xyz_path", "file", "xyz"])
    if xyz_value is None:
        xyz_value = _get_first(metadata, ["xyz_path", "file", "xyz"])
    if not isinstance(xyz_value, str):
        raise ValueError("Metadata must provide an XYZ path in 'file', 'xyz_path', or 'xyz'.")
    xyz_path = resolve_path(xyz_value, metadata_path)
    elems, xyz = read_xyz(xyz_path)

    states = metadata.get("states")
    states_mapping = states if isinstance(states, Mapping) else {}

    def _state_from_aliases(*aliases: str) -> Mapping[str, Any]:
        for alias in aliases:
            value = states_mapping.get(alias)
            if isinstance(value, Mapping):
                return value
        return {}

    reference_raw = _state_from_aliases("reference", "reference_q")
    if reference_raw:
        q_value = reference_raw.get("charge")
    else:
        q_value = _get_first(metadata, ["reference_charge", "cluster_charge", "charge"])
    if q_value is None:
        raise ValueError("Metadata must provide reference charge Q in cluster_charge/reference_charge.")
    reference_charge = int(q_value)

    if reference_raw:
        spin_value = reference_raw.get("spin")
    else:
        spin_value = _get_first(metadata, ["reference_spin", "spin", "neutral_spin"])
    reference_spin_source = "metadata"
    if spin_value is None:
        reference_spin = infer_lowest_spin(elems, reference_charge)
        reference_spin_source = "lowest_parity_inference"
    else:
        reference_spin = int(spin_value)

    reduction_raw = _state_from_aliases("reduction", "reduction_q_minus_1")
    if not reduction_raw:
        reduction_value = metadata.get("reduction")
        reduction_raw = reduction_value if isinstance(reduction_value, Mapping) else {}
    oxidation_raw = _state_from_aliases("oxidation", "oxidation_q_plus_1")
    if not oxidation_raw:
        oxidation_value = metadata.get("oxidation")
        oxidation_raw = oxidation_value if isinstance(oxidation_value, Mapping) else {}

    reduction_charge = int(reduction_raw.get("charge", reference_charge - 1))
    reduction_spin = reduction_raw.get("spin")
    reduction_spin_source = "metadata"
    if reduction_spin is None:
        reduction_spin = infer_lowest_spin(elems, reduction_charge)
        reduction_spin_source = "lowest_parity_inference"
    reduction_spin = int(reduction_spin)

    oxidation_charge = int(oxidation_raw.get("charge", reference_charge + 1))
    oxidation_spin = oxidation_raw.get("spin")
    oxidation_spin_source = "metadata"
    if oxidation_spin is None:
        oxidation_spin = infer_lowest_spin(elems, oxidation_charge)
        oxidation_spin_source = "lowest_parity_inference"
    oxidation_spin = int(oxidation_spin)

    for charge, spin in [
        (reference_charge, reference_spin),
        (reduction_charge, reduction_spin),
        (oxidation_charge, oxidation_spin),
    ]:
        validate_charge_spin(elems, charge, spin)

    fragment_value = geometry_mapping.get("fragments")
    if not isinstance(fragment_value, list):
        fragment_value = metadata.get("fragments")
    fragments, fragment_warnings = normalize_fragment_indices(fragment_value, len(elems))
    tag = str(metadata.get("tag") or Path(xyz_path).stem)

    return {
        "tag": tag,
        "metadata_path": str(Path(metadata_path).resolve()),
        "xyz_path": xyz_path,
        "elements": elems,
        "xyz_angstrom": xyz.tolist(),
        "states": {
            "reference_q": {
                "charge": reference_charge,
                "spin": reference_spin,
                "spin_source": reference_spin_source,
            },
            "reduction_q_minus_1": {
                "charge": reduction_charge,
                "spin": reduction_spin,
                "spin_source": reduction_spin_source,
            },
            "oxidation_q_plus_1": {
                "charge": oxidation_charge,
                "spin": oxidation_spin,
                "spin_source": oxidation_spin_source,
            },
        },
        "fragments": fragments,
        "fragment_warnings": fragment_warnings,
        "source_metadata": dict(metadata),
    }


def build_mol(
    elems: Sequence[str],
    xyz: np.ndarray,
    charge: int,
    spin: int,
    basis: str,
    log_path: Optional[os.PathLike[str] | str] = None,
    verbose: int = 4,
) -> gto.Mole:
    validate_charge_spin(elems, charge, spin)
    atoms = [(element, tuple(map(float, coord))) for element, coord in zip(elems, xyz)]
    kwargs: Dict[str, Any] = {
        "atom": atoms,
        "basis": basis,
        "charge": int(charge),
        "spin": int(spin),
        "unit": "Angstrom",
        "verbose": int(verbose),
    }
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        kwargs["output"] = str(log_path)
    return gto.M(**kwargs)


def make_mf(
    mol: gto.Mole,
    settings: Mapping[str, Any],
    device: str = "gpu",
    solvent_eps: Optional[float] = None,
    solvent_model: str = "smd",
    pcm_method: Optional[str] = None,
    pcm_eps: Optional[float] = None,
    pcm_lebedev_order: Optional[int] = None,
):
    """Build an RKS/UKS object with the configured solvent model.

    ``solvent_model`` selects gas (no continuum attachment), the custom EC SMD
    definition, or IEF-PCM (``"pcm"``). PCM 옵션은
    ``pcm_method`` / ``pcm_eps`` / ``pcm_lebedev_order`` 로 조정할 수 있으며,
    지정하지 않으면 ``PCM_DEFAULT_*`` 상수를 사용한다.
    """
    if device not in {"gpu", "cpu"}:
        raise ValueError(f"device must be 'gpu' or 'cpu', got {device}")
    if solvent_model not in {"gas", "smd", "pcm"}:
        raise ValueError(
            f"solvent_model must be 'gas', 'smd', or 'pcm', got {solvent_model}"
        )

    # Match the supplied bench_code construction order: create the PySCF KS
    # object, set explicit grids, enable density fitting, move it to GPU, then
    # attach the requested continuum model.  Falling back silently to CPU would
    # invalidate backend provenance, so GPU import/conversion errors propagate.
    mf = dft.RKS(mol, xc=str(settings["xc"])) if mol.spin == 0 else dft.UKS(
        mol, xc=str(settings["xc"])
    )
    atom_grid = settings.get("atom_grid", BENCH_DFT_ATOM_GRID)
    nlc_atom_grid = settings.get("nlc_atom_grid", BENCH_NLC_ATOM_GRID)
    mf.grids.atom_grid = tuple(int(value) for value in atom_grid)
    if hasattr(mf, "nlcgrids"):
        mf.nlcgrids.atom_grid = tuple(int(value) for value in nlc_atom_grid)
    use_density_fitting = bool(settings.get("density_fitting", True))
    if use_density_fitting:
        mf = mf.density_fit(
            auxbasis=str(settings.get("auxbasis", BENCH_DF_AUXBASIS))
        )
    if device == "gpu":
        mf = mf.to_gpu()

    if solvent_model == "smd":
        descriptors = list(EC_SMD_DESCRIPTORS)
        eps = float(solvent_eps if solvent_eps is not None else settings.get("solvent_eps", 18.5))
        descriptors[5] = eps

        # Attach SMD through the SCF object's public API.  Constructing a separate
        # gpu4pyscf SMD object and passing it through ``solvent_obj=`` can trigger
        # attribute-copy warnings when PySCF and GPU4PySCF minor versions expose
        # slightly different PCM/SMD attributes (for example
        # ``surface_discretization_method``).
        mf = mf.SMD(solvent=EC_SMD_PLACEHOLDER_NAME)
        mf.with_solvent.solvent = "ethylene carbonate"
        mf.with_solvent.solvent_descriptors = descriptors
        mf.with_solvent.eps = eps
        mf.with_solvent.lebedev_order = int(
            settings.get("smd_lebedev_order", PCM_DEFAULT_LEBEDEV_ORDER)
        )
    elif solvent_model == "pcm":
        # IEF-PCM: mf.PCM()으로 SCF 객체에 solvent 보정을 부착한 뒤,
        # with_solvent 속성(method/eps/lebedev_order)을 직접 설정한다.
        eps = float(
            pcm_eps
            if pcm_eps is not None
            else (
                solvent_eps
                if solvent_eps is not None
                else settings.get("pcm_eps", PCM_DEFAULT_EPS)
            )
        )
        mf = mf.PCM()
        mf.with_solvent.method = str(
            pcm_method or settings.get("pcm_method") or PCM_DEFAULT_METHOD
        )
        mf.with_solvent.eps = eps
        mf.with_solvent.lebedev_order = int(
            pcm_lebedev_order
            if pcm_lebedev_order is not None
            else settings.get("pcm_lebedev_order", PCM_DEFAULT_LEBEDEV_ORDER)
        )

    # Keep ``grid_level`` in provenance for compatibility, while the explicit
    # bench atom grids above are the effective integration-grid contract.
    if "grid_level" in settings:
        mf.grids.level = int(settings["grid_level"])
        mf.grids.atom_grid = tuple(int(value) for value in atom_grid)
    mf.conv_tol = float(settings["conv_tol"])
    mf.direct_scf_tol = float(
        settings.get("direct_scf_tol", BENCH_DIRECT_SCF_TOL)
    )
    mf.max_cycle = int(settings.get("max_cycle", BENCH_SCF_MAX_CYCLE))
    # GPU4PySCF's density-fitting and direct-SCF J/K builders are mutually
    # exclusive. ``density_fit()`` creates a DF mixin with ``direct_scf=False``
    # and its ``get_veff()`` asserts that this invariant is preserved. Never
    # replace this conditional with an unconditional ``direct_scf=True``: every
    # stage 1--5 SCF/gradient/Hessian path is constructed through ``make_mf``.
    mf.direct_scf = not use_density_fitting
    effective_method = resolved_method_settings(
        settings,
        solvent_model=solvent_model,
        solvent_eps=solvent_eps,
        pcm_method=pcm_method,
        pcm_eps=pcm_eps,
        pcm_lebedev_order=pcm_lebedev_order,
    )
    write_effective_method_log(
        mol,
        effective_method,
        device=device,
        scf_class=type(mf).__name__,
        solvent_runtime=solvent_runtime_snapshot(mf),
    )
    return mf


def to_cpu_array(value: Any) -> np.ndarray:
    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value)


def write_spin_density_cube(
    mf,
    output_path: os.PathLike[str] | str,
    *,
    resolution_bohr: float = 0.25,
    margin_bohr: float = 5.0,
) -> Dict[str, Any]:
    """Write rho_alpha-rho_beta from a converged unrestricted SCF result.

    The GPU density matrices are copied to NumPy before the real-space cube is
    evaluated by PySCF on the CPU.  This does not rerun SCF or geometry
    optimization.  ``resolution_bohr`` and ``margin_bohr`` follow the units of
    :mod:`pyscf.tools.cubegen`.

    Returns diagnostic metadata including the exact AO density-matrix spin
    trace and a numerical integral over the generated cube.
    """
    if not bool(getattr(mf, "converged", False)):
        raise RuntimeError("Cannot write spin density from an unconverged SCF object.")
    if float(resolution_bohr) <= 0.0:
        raise ValueError("resolution_bohr must be positive.")
    if float(margin_bohr) < 0.0:
        raise ValueError("margin_bohr must be non-negative.")

    dm = to_cpu_array(mf.make_rdm1())
    if dm.ndim != 3 or dm.shape[0] != 2:
        raise ValueError(
            "Spin-density cube requires an unrestricted alpha/beta density "
            f"matrix with shape (2, nao, nao); got {dm.shape}."
        )
    dm_alpha = np.asarray(dm[0])
    dm_beta = np.asarray(dm[1])
    spin_dm = dm_alpha - dm_beta

    overlap = to_cpu_array(mf.mol.intor_symmetric("int1e_ovlp"))
    n_alpha = float(np.einsum("ij,ji->", dm_alpha, overlap).real)
    n_beta = float(np.einsum("ij,ji->", dm_beta, overlap).real)
    spin_trace = n_alpha - n_beta

    from pyscf import lib
    from pyscf.dft import numint
    from pyscf.pbc.gto import Cell
    from pyscf.tools import cubegen

    cube_path = Path(output_path)
    cube_path.parent.mkdir(parents=True, exist_ok=True)
    cube = cubegen.Cube(
        mf.mol,
        resolution=float(resolution_bohr),
        margin=float(margin_bohr),
    )
    coords = cube.get_coords()
    ngrids = cube.get_ngrids()
    rho_spin = np.empty(ngrids, dtype=float)
    gto_value = "PBCGTOval" if isinstance(mf.mol, Cell) else "GTOval"
    for start, stop in lib.prange(0, ngrids, min(8000, ngrids)):
        ao = mf.mol.eval_gto(gto_value, coords[start:stop])
        rho_spin[start:stop] = numint.eval_rho(mf.mol, ao, spin_dm)
    rho_spin = rho_spin.reshape(cube.nx, cube.ny, cube.nz)
    cube.write(
        rho_spin,
        str(cube_path),
        comment="Spin density rho_alpha-rho_beta in real space (e/Bohr^3)",
    )

    dx = float(cube.xs[1] - cube.xs[0]) if cube.nx > 1 else 1.0
    dy = float(cube.ys[1] - cube.ys[0]) if cube.ny > 1 else 1.0
    dz = float(cube.zs[1] - cube.zs[0]) if cube.nz > 1 else 1.0
    voxel_volume_bohr3 = abs(float(np.linalg.det(cube.box))) * dx * dy * dz
    cube_integral = float(np.sum(rho_spin) * voxel_volume_bohr3)
    positive_integral = float(np.sum(np.clip(rho_spin, 0.0, None)) * voxel_volume_bohr3)
    negative_integral = float(np.sum(np.clip(rho_spin, None, 0.0)) * voxel_volume_bohr3)

    return {
        "status": "written",
        "path": str(cube_path.resolve()),
        "resolution_bohr": float(resolution_bohr),
        "margin_bohr": float(margin_bohr),
        "grid_shape": [int(cube.nx), int(cube.ny), int(cube.nz)],
        "grid_point_count": int(ngrids),
        "voxel_volume_bohr3": voxel_volume_bohr3,
        "n_alpha_from_dm": n_alpha,
        "n_beta_from_dm": n_beta,
        "spin_trace_from_dm": spin_trace,
        "expected_spin_trace": float(mf.mol.spin),
        "cube_integral_signed": cube_integral,
        "cube_integral_positive": positive_integral,
        "cube_integral_negative": negative_integral,
        "cube_integral_absolute": positive_integral - negative_integral,
        "rho_min_e_per_bohr3": float(np.min(rho_spin)),
        "rho_max_e_per_bohr3": float(np.max(rho_spin)),
        "file_size_bytes": int(cube_path.stat().st_size),
    }


def run_scf_with_retry(
    mf,
    *,
    mol: Optional[Any] = None,
    initial_dm: Optional[Any] = None,
    solver: str = "diis",
    retry_profile: Optional[str] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Run SCF with a staged stabilization/de-shifting ladder.

    ``mol`` is used by geometry optimization scanners to reset all geometry-
    dependent SCF/DF/solvent intermediates before the first attempt.  Later
    attempts operate at that same geometry from the latest density.  A
    stabilized solution is never exposed to callers: after stabilization the
    level shift and damping are reduced in steps, and the function returns only
    after a final zero-shift/zero-damping SCF has converged.
    """
    if solver not in {"diis", "newton"}:
        raise ValueError("SCF solver must be 'diis' or 'newton'")
    attempts: List[Dict[str, Any]] = []
    retry_profile = str(
        retry_profile
        if retry_profile is not None
        else os.environ.get("DIRECT_SOLVATION_SCF_RETRY_PROFILE", "standard")
    ).strip().lower()
    if retry_profile not in {"standard", "extended"}:
        raise ValueError(
            "DIRECT_SOLVATION_SCF_RETRY_PROFILE must be standard or extended"
        )

    original_max_cycle = int(getattr(mf, "max_cycle", 0) or 0)
    original_diis_space = int(getattr(mf, "diis_space", 0) or 0)
    original_diis_start_cycle = int(
        getattr(mf, "diis_start_cycle", 1)
        if getattr(mf, "diis_start_cycle", 1) is not None
        else 1
    )

    def _record_attempt(
        purpose: str,
        energy_hartree: float,
        *,
        owner: Optional[Any] = None,
        solver_name: str = "diis",
    ) -> None:
        source = mf if owner is None else owner
        attempt: Dict[str, Any] = {
            "attempt": len(attempts) + 1,
            "purpose": purpose,
            "solver": solver_name,
            "converged": bool(getattr(source, "converged", False)),
            "energy_hartree": float(energy_hartree),
            "level_shift": float(getattr(source, "level_shift", 0.0) or 0.0),
            "damp": float(getattr(source, "damp", 0.0) or 0.0),
            "max_cycle": int(getattr(source, "max_cycle", 0) or 0),
            "diis_space": int(getattr(source, "diis_space", 0) or 0),
            "diis_start_cycle": int(
                getattr(source, "diis_start_cycle", 1)
                if getattr(source, "diis_start_cycle", 1) is not None
                else 1
            ),
        }
        cycles = getattr(source, "cycles", None)
        if cycles is not None:
            try:
                attempt["cycles"] = int(cycles)
            except (TypeError, ValueError):
                # Some backend wrappers may expose a non-scalar diagnostic.
                pass
        attempts.append(attempt)

    def _kernel_from_latest_density(purpose: str) -> float:
        dm0 = mf.make_rdm1()
        value = float(mf.kernel(dm0=dm0))
        _record_attempt(purpose, value)
        return value

    def _reset_for_density(molecule: Optional[Any]) -> None:
        if molecule is None:
            return
        reset = getattr(mf, "reset", None)
        if callable(reset):
            reset(molecule)
        else:
            # Unit-test doubles and older scanner wrappers may not expose a
            # public reset method.  The production PySCF scanner does.
            mf.mol = molecule

    def _set_controls(
        *,
        level_shift: float,
        damp: float,
        max_cycle: int,
        diis_space: int,
        diis_start_cycle: int,
    ) -> None:
        mf.level_shift = float(level_shift)
        mf.damp = float(damp)
        mf.max_cycle = int(max_cycle)
        mf.diis_space = int(diis_space)
        mf.diis_start_cycle = int(diis_start_cycle)

    try:
        if retry_profile == "extended":
            # An engine-selected extended attempt is a new immutable process,
            # so spending more cycles on its first physical (unshifted) SCF is
            # preferable to immediately perturbing the Fock operator.
            mf.max_cycle = max(original_max_cycle, 150)
        if solver == "newton":
            _reset_for_density(mol)
            newton_factory = getattr(mf, "newton", None)
            if not callable(newton_factory):
                raise SCFConvergenceError(
                    "The configured backend does not expose a Newton/SOSCF solver.",
                    [
                        {
                            "attempt": 1,
                            "purpose": "newton_seed",
                            "solver": "newton",
                            "converged": False,
                            "error_type": "SCFRecoveryCapabilityError",
                            "error_message": "mf.newton is unavailable",
                        }
                    ],
                )
            try:
                newton_mf = newton_factory()
                newton_mf.max_cycle = max(
                    int(getattr(newton_mf, "max_cycle", 0) or 0), 100
                )
                newton_energy = float(newton_mf.kernel(dm0=initial_dm))
                _record_attempt(
                    "newton_seed",
                    newton_energy,
                    owner=newton_mf,
                    solver_name="newton_ciah",
                )
            except SCFConvergenceError:
                raise
            except Exception as exc:
                raise SCFConvergenceError(
                    "Newton/SOSCF recovery failed before target-solver cleanup.",
                    [
                        {
                            "attempt": 1,
                            "purpose": "newton_seed",
                            "solver": "newton_ciah",
                            "converged": False,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc),
                        }
                    ],
                ) from exc
            if not bool(getattr(newton_mf, "converged", False)):
                raise SCFConvergenceError(
                    "Newton/SOSCF recovery did not converge.", attempts
                )
            newton_density = newton_mf.make_rdm1()
            _reset_for_density(mol)
            _set_controls(
                level_shift=0.0,
                damp=0.0,
                max_cycle=max(original_max_cycle, 300),
                diis_space=max(original_diis_space, 16),
                diis_start_cycle=original_diis_start_cycle,
            )
            energy = float(mf.kernel(dm0=newton_density))
            _record_attempt("newton_target_cleanup", energy)
        elif initial_dm is not None:
            _reset_for_density(mol)
            energy = float(mf.kernel(dm0=initial_dm))
            _record_attempt("provided_density_initial", energy)
        else:
            energy = float(mf(mol) if mol is not None else mf.kernel())
            _record_attempt("default", energy)

        initial_is_unshifted = (
            abs(float(getattr(mf, "level_shift", 0.0) or 0.0)) < 1.0e-15
            and abs(float(getattr(mf, "damp", 0.0) or 0.0)) < 1.0e-15
        )
        if bool(getattr(mf, "converged", False)) and initial_is_unshifted:
            return energy, {
                "converged": True,
                "attempts": attempts,
                "retry_profile": retry_profile,
                "solver": solver,
                "initial_density_supplied": initial_dm is not None,
            }

        stabilized_at = 0.0
        if not bool(getattr(mf, "converged", False)):
            _set_controls(
                level_shift=0.2,
                damp=0.2,
                max_cycle=max(
                    original_max_cycle, 300 if retry_profile == "extended" else 150
                ),
                diis_space=max(original_diis_space, 12),
                diis_start_cycle=max(original_diis_start_cycle, 4),
            )
            energy = _kernel_from_latest_density("mild_stabilization")
            if bool(getattr(mf, "converged", False)):
                stabilized_at = 0.2
            else:
                _set_controls(
                    level_shift=0.5,
                    damp=0.5,
                    max_cycle=max(
                        original_max_cycle,
                        600 if retry_profile == "extended" else 300,
                    ),
                    diis_space=max(original_diis_space, 16),
                    diis_start_cycle=max(original_diis_start_cycle, 8),
                )
                energy = _kernel_from_latest_density("strong_stabilization")
                if not bool(getattr(mf, "converged", False)):
                    raise SCFConvergenceError(
                        "SCF did not converge after the configured stabilization retries.",
                        attempts,
                    )
                if stabilized_at == 0.0:
                    stabilized_at = 0.5
        else:
            # A caller-supplied shifted default happened to converge.  It still
            # has to pass through physical, unshifted cleanup before returning.
            stabilized_at = max(
                abs(float(getattr(mf, "level_shift", 0.0) or 0.0)),
                abs(float(getattr(mf, "damp", 0.0) or 0.0)),
            )

        # Avoid an abrupt 0.5 -> 0.0 or 0.2 -> 0.0 change.  Reusing the latest
        # converged density promotes a smooth numerical continuation, while
        # delayed DIIS lets damping act first.  It does not guarantee electronic
        # root identity; localization/state-overlap diagnostics remain separate.
        deshift_levels: List[float] = []
        if stabilized_at > 0.5 + 1.0e-15:
            deshift_levels.append(0.5)
        if stabilized_at > 0.2 + 1.0e-15:
            deshift_levels.append(0.2)
        if stabilized_at > 0.1 + 1.0e-15:
            deshift_levels.append(0.1)
        for level in deshift_levels:
            _set_controls(
                level_shift=level,
                damp=level,
                max_cycle=max(original_max_cycle, 300),
                diis_space=max(original_diis_space, 16),
                diis_start_cycle=max(original_diis_start_cycle, 4 if level >= 0.2 else 2),
            )
            label = str(level).replace(".", "p")
            energy = _kernel_from_latest_density(f"deshift_{label}")
            if not bool(getattr(mf, "converged", False)):
                raise SCFConvergenceError(
                    f"SCF stabilization converged, but de-shifting to {level:.1f} Eh failed.",
                    attempts,
                )

        # Level shifting is only a convergence aid.  Leaving it active corrupts
        # virtual orbital eigenvalues and makes the returned energy correspond
        # to a modified Fock operator.  The final result must therefore be an
        # explicitly converged zero-shift, zero-damping calculation.
        _set_controls(
            level_shift=0.0,
            damp=0.0,
            max_cycle=max(original_max_cycle, 300),
            diis_space=max(original_diis_space, 16),
            diis_start_cycle=original_diis_start_cycle,
        )
        energy = _kernel_from_latest_density("zero_shift_cleanup")
        if not bool(getattr(mf, "converged", False)):
            raise SCFConvergenceError(
                "SCF stabilization converged, but the required zero-shift cleanup SCF failed.",
                attempts,
            )
        return energy, {
            "converged": True,
            "attempts": attempts,
            "retry_profile": retry_profile,
            "solver": solver,
            "initial_density_supplied": initial_dm is not None,
        }
    finally:
        # Do not leak retry-only iteration controls into the next geometry
        # point.  level_shift/damp deliberately remain physical zeros.
        mf.level_shift = 0.0
        mf.damp = 0.0
        mf.max_cycle = original_max_cycle
        mf.diis_space = original_diis_space
        mf.diis_start_cycle = original_diis_start_cycle


def spin_square_summary(mf) -> Optional[Dict[str, float]]:
    if getattr(mf.mol, "spin", 0) == 0:
        return None
    try:
        value = mf.spin_square()
        s2 = float(to_cpu_array(value[0]).reshape(-1)[0])
        multiplicity = float(to_cpu_array(value[1]).reshape(-1)[0])
        return {"s2": s2, "multiplicity_estimate": multiplicity}
    except Exception as exc:  # Diagnostic failure should not discard an energy.
        return {"error": f"{type(exc).__name__}: {exc}"}  # type: ignore[return-value]


def result_failure(
    stage: str,
    tag: str,
    input_path: str,
    started_at: float,
    exc: BaseException,
) -> Dict[str, Any]:
    result = {
        "schema_version": SCHEMA_VERSION,
        "stage": stage,
        "tag": tag,
        "status": "failed",
        "input_path": input_path,
        "wall_time_sec": time.time() - started_at,
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        },
    }
    if isinstance(exc, SCFConvergenceError):
        result["error"]["scf_attempts"] = [
            dict(attempt) for attempt in exc.attempts
        ]
        if exc.context:
            result["error"]["scf_context"] = dict(exc.context)
    return result



def append_catalog_entry(
    output_dir: os.PathLike[str] | str,
    result: Mapping[str, Any],
    json_path: os.PathLike[str] | str,
) -> None:
    """Append one lookup record to a project-wide calculation catalog.

    This does not change where any stage output lives; it only adds a single
    JSONL line to ``<project_root>/pipeline/catalog.jsonl`` so calculations run
    under different xc/basis/solvent conditions (or different --output-dir
    trees) can be found by ``calc_id`` instead of by reconstructing directory
    paths by hand. ``project_root`` is derived the same way
    ``run_redox_pipeline.py`` derives it (the parent of the stageN
    ``--output-dir``), so standalone stage runs and driver-launched runs land
    in the same catalog file.
    """
    project_root = Path(output_dir).resolve().parent
    catalog_path = project_root / "pipeline" / "catalog.jsonl"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)

    signature_fields = {
        key: value
        for key, value in result.items()
        if key.endswith("_signature") or key.endswith("_sha256")
    }
    identity_fields = {
        key: result.get(key)
        for key in (
            "schema_version",
            "tag",
            "stage",
            "direction",
            "state_label",
            "artifact_id",
            "phase",
            "device",
            "state",
            "reference_state",
            "target_state",
            "thermal_model",
            "hessian_mode",
            "temperature_K",
            "pressure_Pa",
            "frequency_scale_factor",
            "qrrho_reference_frequency_cm1",
            "qrrho_alpha",
            "qrrho_rotor_inertia_kg_m2",
            "qrrho_numerical_cutoff_cm1",
        )
        if result.get(key) is not None
    }
    calc_id = hashlib.sha256(
        json.dumps(
            {**identity_fields, **signature_fields},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()

    entry = {
        "calc_id": calc_id,
        "tag": result.get("tag"),
        "stage": result.get("stage"),
        "status": result.get("status"),
        "direction": result.get("direction"),
        "state_label": result.get("state_label"),
        "artifact_id": result.get("artifact_id"),
        "output_json_path": str(Path(json_path).resolve()),
        "wall_time_sec": result.get("wall_time_sec"),
        "recorded_at": time.time(),
        **signature_fields,
    }
    integrity = result.get("integrity")
    if isinstance(integrity, Mapping):
        entry["intact"] = integrity.get("intact")
    with open(catalog_path, "a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(entry, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        )


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def default_stage_output_dir(stage: int) -> Path:
    """Return the standard project result directory for a stage."""
    if stage not in {1, 2, 3, 4, 5}:
        raise ValueError(f"stage must be 1-5, got {stage}")
    return PROJECT_ROOT / f"results_stage{stage}"


def default_v2_stage_output_dir(stage: int) -> Path:
    """Return the schema-v2 result root without reusing legacy stage paths.

    Stage numbers 3--5 changed meaning in schema v2.  Keeping their artifacts
    below ``results_v2`` prevents a legacy stage-4 oxidation JSON from being
    mistaken for a schema-v2 stage-4 adiabatic result during resume.
    """
    if stage not in {1, 2, 3, 4, 5}:
        raise ValueError(f"stage must be 1-5, got {stage}")
    return PROJECT_ROOT / "results_v2" / f"stage{stage}"


def prepare_result_layout(
    output_dir: os.PathLike[str] | str,
    *,
    include_xyz: bool = False,
    mode: Optional[str] = None,
) -> Dict[str, Path]:
    """Create and return json/logs/(optional xyz) directories.

    Stage 5 passes mode='reduction' or mode='oxidation', yielding
    results_stage5/<mode>/{json,xyz,logs}.
    """
    root = Path(output_dir)
    if mode is not None:
        if mode not in {"reduction", "oxidation"}:
            raise ValueError(f"Unsupported result mode: {mode}")
        root = root / mode
    paths: Dict[str, Path] = {
        "root": root,
        "json": root / "json",
        "logs": root / "logs",
    }
    if include_xyz:
        paths["xyz"] = root / "xyz"
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths
