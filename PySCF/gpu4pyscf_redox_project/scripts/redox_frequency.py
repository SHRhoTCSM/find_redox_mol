#!/usr/bin/env python3
"""Frequency/Hessian helpers for the schema-v2 thermochemistry lanes.

The Hessian path mirrors ``bench_code``: call the backend's
``mf.Hessian().kernel()`` with ``auxbasis_response=2`` and never construct a
project-level finite-difference Hessian.  GPU4PySCF may itself evaluate a
small, named component by finite differences (currently the SMD CDS term and
D3/D3BJ dispersion second derivatives).  Those backend-internal components are
allowed, but are made explicit in the returned provenance.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from redox_common import software_versions, to_cpu_array


ATOMIC_MASS_KG = 1.66053906660e-27
ANGSTROM_TO_M = 1.0e-10
BENCH_TEMPERATURE_K = 298.15
BENCH_PRESSURE_PA = 101325.0
BENCH_FREQUENCY_SCALE_FACTOR = 1.0
LINEAR_ROTOR_MOMENT_RATIO_THRESHOLD = 1.0e-6
BACKEND_INTERNAL_FD_DISPLACEMENT_BOHR = {
    "smd_cds": 1.0e-4,
    "d3_dispersion": 1.0e-5,
}
BACKEND_INTERNAL_FD_IMPLEMENTATION = {
    "smd_cds": "gpu4pyscf.solvent.hessian.smd.get_cds",
    "d3_dispersion": "pyscf.hessian.dispersion.get_dispersion",
}

# Bench-compatible policy: the complete Hessian may not be assembled by
# finite-differencing gradients, but known GPU4PySCF component implementations
# are permitted and must be reported separately.
HESSIAN_CAPABILITY_POLICY = {
    "policy_id": "bench_mf_hessian_internal_component_fd_v3",
    "hessian_api": "mf.Hessian().kernel",
    "auxbasis_response": 2,
    "cpscf_conv_tol": 1.0e-8,
    "cpscf_max_cycle": 100,
    "cpscf_level_shift": 0.0,
    "project_numerical_hessian_allowed": False,
    "full_numerical_hessian_allowed": False,
    "finite_difference_fallback_allowed": False,
    "backend_internal_component_finite_difference_allowed": True,
    "allowed_backend_internal_fd_components": [
        "smd_cds",
        "d3_dispersion",
    ],
    "backend_internal_fd_displacement_bohr": dict(
        BACKEND_INTERNAL_FD_DISPLACEMENT_BOHR
    ),
    "backend_internal_fd_implementation": dict(BACKEND_INTERNAL_FD_IMPLEMENTATION),
    "backend_internal_fd_displacement_semantics": (
        "expected implementation default; backend APIs do not consistently expose "
        "the runtime displacement, so re-audit when package versions change"
    ),
    "supported_thermal_phases": ["gas", "pcm", "smd"],
    "backend_scope": "gpu4pyscf",
}


class ImaginaryFrequencyError(RuntimeError):
    """Structured hard-gate failure for a non-minimum harmonic analysis.

    Stage 5 attaches signature-addressed diagnostic artifacts before raising
    this exception.  Keeping the diagnostic payload on the exception lets the
    top-level failure JSON expose the affected electronic state without
    weakening the strictly-positive-frequency requirement used by RRHO/qRRHO.
    """

    def __init__(
        self,
        *,
        state_label: str,
        classification: str,
        frequencies_cm1: Any,
        negative_mode_indices: Any,
        diagnostic_json_path: str,
        diagnostic_npz_path: str,
        displaced_seed_xyz: Any,
        nonpositive_mode_indices: Any = None,
        gate_reason: Optional[str] = None,
    ) -> None:
        frequencies = [float(value) for value in frequencies_cm1]
        indices = [int(value) for value in negative_mode_indices]
        nonpositive_indices = (
            [index for index, value in enumerate(frequencies) if value <= 0.0]
            if nonpositive_mode_indices is None
            else [int(value) for value in nonpositive_mode_indices]
        )
        zero_indices = [
            index for index in nonpositive_indices if frequencies[index] == 0.0
        ]
        reason = str(
            gate_reason
            or (
                "negative_projected_vibrational_frequency"
                if indices
                else "zero_projected_vibrational_frequency"
            )
        )
        self.diagnostics = {
            "state_label": str(state_label),
            "classification": str(classification),
            "gate_reason": reason,
            "frequencies_cm1": frequencies,
            "nonpositive_mode_indices": nonpositive_indices,
            "nonpositive_frequencies_cm1": [
                frequencies[index] for index in nonpositive_indices
            ],
            "negative_mode_indices": indices,
            "negative_frequencies_cm1": [frequencies[index] for index in indices],
            "zero_mode_indices": zero_indices,
            "diagnostic_json_path": str(diagnostic_json_path),
            "diagnostic_npz_path": str(diagnostic_npz_path),
            "displaced_seed_xyz": json_safe(displaced_seed_xyz),
            "nonpositive_mode_abs_or_drop_applied": False,
            "negative_mode_abs_or_drop_applied": False,
        }
        super().__init__(
            f"{state_label} failed the non-positive-frequency hard gate "
            f"({classification}; reason={reason}); non-positive modes are never "
            f"absolute-valued or dropped before RRHO/qRRHO: "
            f"frequencies_cm1={frequencies}; "
            f"diagnostic_json={diagnostic_json_path}"
        )


def normal_mode_displacement_seeds(
    xyz_angstrom: Any,
    normalized_mode: Any,
    max_atom_displacement_angstrom: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Return +/- Cartesian seeds scaled by the largest atomic displacement.

    ``pyscf.hessian.thermo.harmonic_analysis`` reports Cartesian normal-mode
    directions.  Their overall normalization is arbitrary for the purpose of
    generating a geometry seed, so the direction is rescaled such that the
    atom moving farthest is displaced by the requested distance.  Both signs
    are required because a normal-mode eigenvector has no physical sign.
    """
    coordinates = np.asarray(xyz_angstrom, dtype=float)
    mode = np.asarray(normalized_mode, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(
            f"xyz_angstrom must have shape (natm, 3), got {coordinates.shape}"
        )
    if mode.shape != coordinates.shape:
        raise ValueError(
            "normalized_mode must match xyz_angstrom shape; "
            f"got {mode.shape} and {coordinates.shape}"
        )
    if not np.all(np.isfinite(coordinates)) or not np.all(np.isfinite(mode)):
        raise ValueError("Normal-mode seed coordinates/direction must be finite")
    requested = float(max_atom_displacement_angstrom)
    if not np.isfinite(requested) or requested <= 0.0:
        raise ValueError("max_atom_displacement_angstrom must be finite and positive")
    per_atom_norm = np.linalg.norm(mode, axis=1)
    raw_maximum = float(np.max(per_atom_norm)) if per_atom_norm.size else 0.0
    if not np.isfinite(raw_maximum) or raw_maximum <= np.finfo(float).eps:
        raise ValueError("Normal-mode direction has zero or non-finite norm")
    scale = requested / raw_maximum
    displacement = mode * scale
    applied_maximum = float(np.max(np.linalg.norm(displacement, axis=1)))
    return (
        coordinates + displacement,
        coordinates - displacement,
        displacement,
        {
            "requested_max_atom_displacement_angstrom": requested,
            "raw_max_atom_mode_norm": raw_maximum,
            "mode_scale_factor": float(scale),
            "applied_max_atom_displacement_angstrom": applied_maximum,
        },
    )


def _dispersion_is_active(mf: Any) -> bool:
    """Fail-closed detector for plugin-style SCF dispersion corrections."""
    runtime_disp_value = getattr(mf, "disp", None)
    do_disp = getattr(mf, "do_disp", None)
    if callable(do_disp):
        try:
            if bool(do_disp()):
                return True
        except Exception:
            return True
    return str(runtime_disp_value).strip().lower() not in {
        "",
        "none",
        "false",
        "0",
    }


def _dispersion_family(mf: Any) -> Optional[str]:
    """Identify D3 or the explicitly unsupported D4/unknown families.

    PySCF/GPU4PySCF can expose the active correction through either ``disp``
    or the XC label, depending on how the method was constructed.  ``do_disp``
    remains the authoritative active/inactive check; the text is used only to
    identify which permitted backend-internal component must be recorded.
    """
    if not _dispersion_is_active(mf):
        return None
    evidence = " ".join(
        [
            str(getattr(mf, "disp", "")),
            str(getattr(mf, "xc", "")),
            f"{type(mf).__module__}.{type(mf).__name__}",
        ]
    ).lower()
    if "d4" in evidence:
        return "d4"
    if "d3" in evidence:
        return "d3"
    return "unknown"


def _thermal_phase(mf: Any) -> Tuple[str, Optional[Any]]:
    """Classify the attached backend as gas, IEF-PCM/PCM, or SMD."""
    solvent = getattr(mf, "with_solvent", None)
    if solvent is None:
        return "gas", None
    solvent_class = f"{type(solvent).__module__}.{type(solvent).__name__}"
    method = str(getattr(solvent, "method", ""))
    evidence = f"{solvent_class} {method}".lower()
    if "smd" in evidence or hasattr(solvent, "solvent_descriptors"):
        return "smd", solvent
    if "pcm" in evidence:
        return "pcm", solvent
    raise RuntimeError(
        "Unsupported solvent Hessian backend. The bench-compatible thermal "
        "path accepts only gas, PCM/IEF-PCM, or SMD; "
        f"solvent_class={solvent_class!r}, method={method!r}."
    )


def atomic_write_npz(path: str | Path, **arrays: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=target.parent, suffix=".npz", delete=False
    )
    temporary = Path(handle.name)
    handle.close()
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def _as_hessian4(value: Any, natm: int) -> np.ndarray:
    array = np.asarray(to_cpu_array(value), dtype=float)
    if array.shape == (natm, natm, 3, 3):
        return array
    if array.shape == (3 * natm, 3 * natm):
        return array.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
    raise ValueError(
        f"Hessian must have shape {(natm, natm, 3, 3)} or "
        f"{(3 * natm, 3 * natm)}, got {array.shape}"
    )


def _hessian4_to_flat(hessian: np.ndarray) -> np.ndarray:
    natm = int(hessian.shape[0])
    return hessian.transpose(0, 2, 1, 3).reshape(3 * natm, 3 * natm)


def _hessian_component_evidence(
    value: Any,
    natm: int,
    source: str,
) -> Dict[str, Any]:
    """Return compact, deterministic evidence for a Hessian contribution."""
    raw = np.asarray(to_cpu_array(value))
    hessian = _as_hessian4(raw, natm)
    if not np.all(np.isfinite(hessian)):
        raise RuntimeError(f"{source} contains non-finite Hessian values.")
    flat = _hessian4_to_flat(hessian)
    canonical = np.ascontiguousarray(hessian, dtype="<f8")
    norm = float(np.linalg.norm(flat))
    antisymmetric_norm = float(np.linalg.norm(flat - flat.T))
    return {
        "source": source,
        "observed_shape": list(raw.shape),
        "normalized_shape": list(hessian.shape),
        "frobenius_norm": norm,
        "relative_antisymmetry": antisymmetric_norm
        / max(norm, np.finfo(float).eps),
        "sha256_float64_le": hashlib.sha256(canonical.tobytes()).hexdigest(),
        "finite": True,
    }


def _exposed_component_evidence(
    hessian_object: Any,
    natm: int,
    attribute_names: Tuple[str, ...],
    *,
    strict: bool,
) -> Optional[Dict[str, Any]]:
    """Inspect only explicitly exposed backend component arrays; never recompute."""
    for name in attribute_names:
        if not hasattr(hessian_object, name):
            continue
        value = getattr(hessian_object, name)
        if value is None or callable(value):
            continue
        try:
            return _hessian_component_evidence(
                value,
                natm,
                f"hessian_object.{name}",
            )
        except Exception as exc:
            if strict:
                raise RuntimeError(
                    f"Backend component evidence hessian_object.{name} is unusable."
                ) from exc
            return {
                "source": f"hessian_object.{name}",
                "finite": False,
                "usable": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return None


def symmetrize_and_validate_hessian(
    hessian: Any,
    natm: int,
    max_relative_antisymmetry: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if max_relative_antisymmetry <= 0:
        raise ValueError("max_relative_antisymmetry must be positive")
    h4 = _as_hessian4(hessian, natm)
    if not np.all(np.isfinite(h4)):
        raise RuntimeError("Hessian contains non-finite values.")
    flat = _hessian4_to_flat(h4)
    norm = float(np.linalg.norm(flat))
    antisymmetric_norm = float(np.linalg.norm(flat - flat.T))
    relative = antisymmetric_norm / max(norm, np.finfo(float).eps)
    if relative > max_relative_antisymmetry:
        raise RuntimeError(
            "Hessian antisymmetry exceeds the requested hard gate: "
            f"{relative:.6e} > {max_relative_antisymmetry:.6e}"
        )
    symmetric = 0.5 * (flat + flat.T)
    h4_symmetric = symmetric.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
    return h4_symmetric, {
        "frobenius_norm": norm,
        "antisymmetric_frobenius_norm": antisymmetric_norm,
        "relative_antisymmetry_before_symmetrization": relative,
        "max_relative_antisymmetry": float(max_relative_antisymmetry),
    }


def analytic_hessian(mf: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run the bench-compatible backend Hessian and return component provenance.

    The historical function name is retained for callers.  It now means that
    the *Hessian API* is the backend's analytical ``mf.Hessian`` entry point;
    it does not claim that every backend component is analytical.  In
    particular, SMD CDS and active D3/D3BJ dispersion terms are identified as
    backend-internal finite-difference components.
    """
    thermal_phase, solvent = _thermal_phase(mf)
    factory = getattr(mf, "Hessian", None)
    if not callable(factory):
        raise RuntimeError(
            "This SCF object does not expose the required mf.Hessian() backend API."
        )
    hessian_object = factory()
    if hessian_object is None or not callable(getattr(hessian_object, "kernel", None)):
        raise RuntimeError("mf.Hessian() did not return a usable Hessian object.")

    scf_class = f"{type(mf).__module__}.{type(mf).__name__}"
    solvent_class = (
        None if solvent is None else f"{type(solvent).__module__}.{type(solvent).__name__}"
    )
    hessian_class = f"{type(hessian_object).__module__}.{type(hessian_object).__name__}"
    hessian_mro = [
        f"{item.__module__}.{item.__name__}" for item in type(hessian_object).__mro__
    ]
    class_provenance = " ".join(
        [scf_class, solvent_class or "", hessian_class, *hessian_mro]
    ).lower()
    is_gpu_backend = "gpu4pyscf" in class_provenance
    if not is_gpu_backend:
        raise RuntimeError(
            "The bench-compatible thermal Hessian policy requires a GPU4PySCF "
            f"backend, but observed classes were {class_provenance!r}."
        )
    has_solvent_hessian_wrapper = any(
        (
            "withsolventhess" in class_name.lower()
            or (
                "solvent" in class_name.lower()
                and any(
                    token in class_name.lower()
                    for token in ("pcm", "smd", "hess")
                )
            )
        )
        for class_name in [hessian_class, *hessian_mro]
    )
    if thermal_phase != "gas" and not has_solvent_hessian_wrapper:
        raise RuntimeError(
            "A solvent object is attached, but mf.Hessian() did not expose a "
            "recognizable GPU4PySCF solvent-Hessian wrapper. Refusing to report "
            "solution-phase frequencies without solvent-response evidence."
        )

    # Do not accept a patched/project-level numerical Hessian factory.  Named
    # internal SMD/D3 contributions do not expose such a top-level class and
    # are handled explicitly below.
    if any(
        token in class_provenance
        for token in ("finite_diff", "finitediff", "numericalhess", "numerical_hess")
    ):
        raise RuntimeError(
            "A project/full numerical Hessian backend was detected. Only the "
            "native mf.Hessian().kernel() path is permitted."
        )

    dispersion_family = _dispersion_family(mf)
    if dispersion_family == "unknown":
        raise RuntimeError(
            "An active dispersion correction was detected, but it could not be "
            "classified as D3/D3BJ. Only the reviewed backend-internal D3 "
            "finite-difference component is allowed."
        )
    if dispersion_family == "d4":
        raise RuntimeError(
            "D4 is active, but this project policy was approved only for the "
            "GPU4PySCF-internal SMD CDS and D3/D3BJ Hessian components. D4 is "
            "therefore blocked until separately reviewed and approved."
        )

    internal_fd_components = []
    component_provenance: Dict[str, Dict[str, Any]] = {
        "electronic_and_nuclear": {
            "evaluation": "gpu4pyscf_backend_hessian",
            "finite_difference": False,
        }
    }
    if thermal_phase == "pcm":
        component_provenance["pcm_electrostatic_response"] = {
            "evaluation": "gpu4pyscf_backend_hessian",
            "finite_difference": False,
        }
    elif thermal_phase == "smd":
        component_provenance["pcm_electrostatic_response"] = {
            "evaluation": "gpu4pyscf_backend_hessian",
            "finite_difference": False,
        }
        component_provenance["smd_cds"] = {
            "evaluation": "gpu4pyscf_backend_internal_central_difference",
            "finite_difference": True,
            "scope": "SMD cavitation-dispersion-solvent-structure contribution only",
            "displacement_bohr": BACKEND_INTERNAL_FD_DISPLACEMENT_BOHR["smd_cds"],
            "displacement_status": "expected_backend_implementation_default",
            "implementation": BACKEND_INTERNAL_FD_IMPLEMENTATION["smd_cds"],
        }
        internal_fd_components.append("smd_cds")
    if dispersion_family is not None:
        component_name = f"{dispersion_family}_dispersion"
        component_provenance[component_name] = {
            "evaluation": "pyscf_backend_internal_dispersion_gradient_difference",
            "finite_difference": True,
            "scope": f"{dispersion_family.upper()} dispersion contribution only",
            "displacement_bohr": BACKEND_INTERNAL_FD_DISPLACEMENT_BOHR[
                component_name
            ],
            "displacement_status": "expected_backend_implementation_default",
            "implementation": BACKEND_INTERNAL_FD_IMPLEMENTATION[component_name],
        }
        internal_fd_components.append(component_name)

    try:
        hessian_object.auxbasis_response = int(
            HESSIAN_CAPABILITY_POLICY["auxbasis_response"]
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not set the bench-required Hessian auxbasis_response=2."
        ) from exc
    if getattr(hessian_object, "auxbasis_response", None) != 2:
        raise RuntimeError("Hessian auxbasis_response was not retained as 2.")
    hessian_base = getattr(hessian_object, "base", None)
    if hessian_base is not mf:
        raise RuntimeError(
            "Hessian CPSCF owner is not the authenticated production SCF object."
        )
    cpscf_conv_tol = float(HESSIAN_CAPABILITY_POLICY["cpscf_conv_tol"])
    try:
        mf.conv_tol_cpscf = cpscf_conv_tol
    except Exception as exc:
        raise RuntimeError(
            f"Could not set the reviewed SCF CPSCF tolerance {cpscf_conv_tol!r}."
        ) from exc
    try:
        retained_conv_tol = float(getattr(mf, "conv_tol_cpscf"))
    except (TypeError, ValueError) as exc:
        raise RuntimeError("SCF CPSCF tolerance is not numeric after assignment.") from exc
    if abs(retained_conv_tol - cpscf_conv_tol) > 1.0e-15:
        raise RuntimeError(
            f"SCF CPSCF tolerance was not retained as {cpscf_conv_tol!r}."
        )
    hessian_controls = {
        "max_cycle": int(HESSIAN_CAPABILITY_POLICY["cpscf_max_cycle"]),
        "level_shift": float(HESSIAN_CAPABILITY_POLICY["cpscf_level_shift"]),
    }
    for attribute, requested in hessian_controls.items():
        try:
            setattr(hessian_object, attribute, requested)
        except Exception as exc:
            raise RuntimeError(
                f"Could not set the reviewed Hessian CPSCF control {attribute}={requested!r}."
            ) from exc
        observed = getattr(hessian_object, attribute, None)
        if isinstance(requested, int):
            retained = observed == requested
        else:
            try:
                retained = abs(float(observed) - requested) <= 1.0e-15
            except (TypeError, ValueError):
                retained = False
        if not retained:
            raise RuntimeError(
                f"Hessian CPSCF control {attribute} was not retained as {requested!r}."
            )

    active_fd_displacements = {
        name: BACKEND_INTERNAL_FD_DISPLACEMENT_BOHR[name]
        for name in internal_fd_components
    }
    versions = software_versions()
    solvent_method = None if solvent is None else str(getattr(solvent, "method", ""))
    provenance = {
        "mode": "mf_hessian_backend_component_fd_allowed",
        "hessian_api": HESSIAN_CAPABILITY_POLICY["hessian_api"],
        "hessian_class": hessian_class,
        "hessian_class_mro": hessian_mro,
        "scf_class": scf_class,
        "solvent_class": solvent_class,
        "thermal_phase": thermal_phase,
        "solvent_method": solvent_method,
        "pcm_method": solvent_method if thermal_phase == "pcm" else None,
        "gpu4pyscf_version": versions.get("gpu4pyscf", {}).get("version"),
        "is_gpu_backend": True,
        "runtime_xc": str(getattr(mf, "xc", "")),
        "runtime_disp": str(getattr(mf, "disp", None)),
        "runtime_nlc": str(getattr(mf, "nlc", "")),
        "dispersion_active": dispersion_family is not None,
        "dispersion_family": dispersion_family,
        "auxbasis_response": 2,
        "cpscf_runtime_controls": {
            "conv_tol_cpscf": retained_conv_tol,
            **dict(hessian_controls),
            "conv_tol_owner": "authenticated_scf_object",
            "hessian_base_is_scf_object": True,
        },
        "project_numerical_hessian": False,
        "full_numerical_hessian": False,
        "finite_difference_fallback_allowed": False,
        "backend_internal_finite_difference": bool(internal_fd_components),
        "backend_internal_fd_components": internal_fd_components,
        "backend_internal_fd_displacements_bohr": active_fd_displacements,
        "backend_internal_fd_displacement_provenance": {
            "status": "expected_backend_implementation_default",
            "runtime_value_exposed_by_backend": False,
            "version_caveat": (
                "Re-audit these constants whenever PySCF/GPU4PySCF versions change."
            ),
        },
        "component_provenance": component_provenance,
        "capability_policy": dict(HESSIAN_CAPABILITY_POLICY),
        "allowlist_match": True,
    }

    # Capture the actual dispersion contribution returned *during* the full
    # backend kernel when the public component hook is available. This avoids
    # a second expensive finite-difference evaluation and proves that the term
    # was included in the assembled Hessian.
    captured_dispersion: Dict[str, Any] = {}
    original_get_dispersion = None
    dispersion_hook_wrapped = False
    if dispersion_family is not None:
        candidate = getattr(hessian_object, "get_dispersion", None)
        if callable(candidate):
            original_get_dispersion = candidate

            def _capture_dispersion(*args: Any, **kwargs: Any) -> Any:
                result = original_get_dispersion(*args, **kwargs)
                captured_dispersion["value"] = result
                return result

            try:
                hessian_object.get_dispersion = _capture_dispersion
                dispersion_hook_wrapped = True
            except Exception:
                dispersion_hook_wrapped = False
    try:
        value = hessian_object.kernel()
    finally:
        if dispersion_hook_wrapped and original_get_dispersion is not None:
            hessian_object.get_dispersion = original_get_dispersion

    dispersion_evidence = None
    if dispersion_family is not None:
        if "value" in captured_dispersion:
            dispersion_evidence = _hessian_component_evidence(
                captured_dispersion["value"],
                mf.mol.natm,
                "hessian_object.get_dispersion return captured during kernel",
            )
        else:
            dispersion_evidence = _exposed_component_evidence(
                hessian_object,
                mf.mol.natm,
                ("hess_disp", "dispersion_hessian", "hessian_dispersion"),
                strict=True,
            )
        if dispersion_evidence is None:
            raise RuntimeError(
                "D3/D3BJ is active, but the backend exposed no finite, correctly "
                "shaped dispersion-Hessian contribution during/after kernel. "
                "The total Hessian cannot be claimed to include dispersion."
            )
        component_name = f"{dispersion_family}_dispersion"
        component_provenance[component_name][
            "backend_inclusion_evidence"
        ] = dispersion_evidence

    solvent_component_evidence = None
    if thermal_phase != "gas":
        solvent_component_evidence = _exposed_component_evidence(
            hessian_object,
            mf.mol.natm,
            ("de_solvent",),
            strict=True,
        )
        if solvent_component_evidence is None:
            raise RuntimeError(
                "The recognized GPU4PySCF solvent-Hessian wrapper did not expose "
                "its documented de_solvent contribution after kernel."
            )
        solute_component_evidence = _exposed_component_evidence(
            hessian_object,
            mf.mol.natm,
            ("de_solute",),
            strict=True,
        )
        if solute_component_evidence is None:
            raise RuntimeError(
                "The recognized GPU4PySCF solvent-Hessian wrapper did not expose "
                "its documented de_solute contribution after kernel."
            )
        solvent_wrapper_evidence = {
            "hessian_wrapper_class": hessian_class,
            "recognized_solvent_wrapper": has_solvent_hessian_wrapper,
            "de_solvent": solvent_component_evidence,
            "de_solute": solute_component_evidence,
        }
        component_provenance["pcm_electrostatic_response"][
            "backend_inclusion_evidence"
        ] = solvent_wrapper_evidence
        if thermal_phase == "smd":
            cds_component_evidence = _exposed_component_evidence(
                hessian_object,
                mf.mol.natm,
                ("de_cds",),
                strict=True,
            )
            if cds_component_evidence is None:
                raise RuntimeError(
                    "The recognized GPU4PySCF SMD Hessian wrapper did not expose "
                    "its documented de_cds contribution after kernel."
                )
            component_provenance["smd_cds"]["backend_inclusion_evidence"] = {
                "hessian_wrapper_class": hessian_class,
                "recognized_solvent_wrapper": has_solvent_hessian_wrapper,
                "de_cds": cds_component_evidence,
            }

        total_hessian = _as_hessian4(value, mf.mol.natm)
        assembled_hessian = _as_hessian4(
            getattr(hessian_object, "de_solute"), mf.mol.natm
        ) + _as_hessian4(getattr(hessian_object, "de_solvent"), mf.mol.natm)
        assembly_components = ["de_solute", "de_solvent"]
        if thermal_phase == "smd":
            assembled_hessian = assembled_hessian + _as_hessian4(
                getattr(hessian_object, "de_cds"), mf.mol.natm
            )
            assembly_components.append("de_cds")
        assembly_residual = total_hessian - assembled_hessian
        total_norm = float(np.linalg.norm(_hessian4_to_flat(total_hessian)))
        residual_norm = float(np.linalg.norm(_hessian4_to_flat(assembly_residual)))
        relative_residual = residual_norm / max(total_norm, np.finfo(float).eps)
        if not np.isfinite(relative_residual) or relative_residual > 1.0e-10:
            raise RuntimeError(
                "GPU4PySCF solvent Hessian components do not reconstruct the "
                "returned total Hessian: relative residual "
                f"{relative_residual:.6e}."
            )
        provenance["solvent_hessian_assembly_evidence"] = {
            "components": assembly_components,
            "relative_residual": relative_residual,
            "maximum_relative_residual": 1.0e-10,
            "reconstructs_returned_hessian": True,
        }

    gradient_object = mf.nuc_grad_method()
    return _as_hessian4(value, mf.mol.natm), {
        **provenance,
        "gradient_class": (
            f"{type(gradient_object).__module__}.{type(gradient_object).__name__}"
        ),
    }


def center_gradient(mf: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    gradient_object = mf.nuc_grad_method()
    gradient = np.asarray(to_cpu_array(gradient_object.kernel()), dtype=float)
    if gradient.shape != (mf.mol.natm, 3) or not np.all(np.isfinite(gradient)):
        raise RuntimeError(f"Center gradient has invalid shape/data: {gradient.shape}")
    return gradient, {
        "gradient_class": type(gradient_object).__name__,
        "norm_au": float(np.linalg.norm(gradient)),
        "max_abs_component_au": float(np.max(np.abs(gradient))),
    }


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {
                "real": np.asarray(value.real).tolist(),
                "imag": np.asarray(value.imag).tolist(),
            }
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def harmonic_mode_analysis(
    mf: Any,
    hessian: np.ndarray,
    temperature_K: float = BENCH_TEMPERATURE_K,
    pressure_Pa: float = BENCH_PRESSURE_PA,
    frequency_scale_factor: float = BENCH_FREQUENCY_SCALE_FACTOR,
    qrrho_numerical_cutoff_cm1: Optional[float] = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Expose projected harmonic modes before any RRHO positivity gate.

    Negative projected modes are valid *diagnostic* output from the Hessian,
    even though they are not valid input to RRHO/qRRHO.  The caller therefore
    gets the complete analysis and scaled frequency arrays first and can save
    the Hessian/mode evidence needed to repair the upstream geometry.
    """
    from pyscf.hessian import thermo

    if frequency_scale_factor <= 0:
        raise ValueError("frequency_scale_factor must be positive")
    if qrrho_numerical_cutoff_cm1 is not None and qrrho_numerical_cutoff_cm1 <= 0:
        raise ValueError("qRRHO numerical frequency cutoff must be positive")

    analysis = thermo.harmonic_analysis(
        mf.mol, hessian, imaginary_freq=False
    )
    scaled_freq_au = np.asarray(analysis["freq_au"], dtype=float) * float(
        frequency_scale_factor
    )
    scaled_freq_cm1 = np.asarray(analysis["freq_wavenumber"], dtype=float) * float(
        frequency_scale_factor
    )
    if not np.all(np.isfinite(scaled_freq_au)) or not np.all(np.isfinite(scaled_freq_cm1)):
        raise RuntimeError("Harmonic analysis returned non-finite frequencies.")
    included_mask = np.ones(scaled_freq_cm1.shape, dtype=bool)
    if qrrho_numerical_cutoff_cm1 is not None:
        included_mask = scaled_freq_cm1 >= float(qrrho_numerical_cutoff_cm1)
    safe_analysis = json_safe(analysis)
    safe_analysis["unscaled_freq_au"] = safe_analysis.pop("freq_au")
    safe_analysis["unscaled_freq_wavenumber_cm1"] = safe_analysis.pop("freq_wavenumber")
    safe_analysis["applied_freq_au"] = json_safe(scaled_freq_au)
    safe_analysis["applied_freq_wavenumber_cm1"] = json_safe(
        scaled_freq_cm1
    )
    safe_analysis["frequency_scale_factor"] = float(frequency_scale_factor)
    safe_analysis["temperature_K"] = float(temperature_K)
    safe_analysis["pressure_Pa"] = float(pressure_Pa)
    safe_analysis["rrho_implementation"] = "pyscf.hessian.thermo"
    safe_analysis["qrrho_numerical_cutoff_cm1"] = qrrho_numerical_cutoff_cm1
    safe_analysis["qrrho_included_mode_indices"] = np.flatnonzero(included_mask).tolist()
    safe_analysis["qrrho_excluded_mode_indices"] = np.flatnonzero(~included_mask).tolist()
    return safe_analysis, scaled_freq_au, scaled_freq_cm1


def rrho_from_harmonic_frequencies(
    mf: Any,
    scaled_freq_au: Any,
    scaled_freq_cm1: Any,
    temperature_K: float = BENCH_TEMPERATURE_K,
    pressure_Pa: float = BENCH_PRESSURE_PA,
    qrrho_numerical_cutoff_cm1: Optional[float] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Evaluate RRHO only after enforcing strictly positive frequencies."""
    from pyscf.hessian import thermo

    frequencies_au = np.asarray(scaled_freq_au, dtype=float).reshape(-1)
    frequencies_cm1 = np.asarray(scaled_freq_cm1, dtype=float).reshape(-1)
    if frequencies_au.shape != frequencies_cm1.shape:
        raise ValueError("Atomic-unit and wavenumber frequency arrays must match")
    if not np.all(np.isfinite(frequencies_au)) or not np.all(
        np.isfinite(frequencies_cm1)
    ):
        raise RuntimeError("RRHO frequency arrays contain non-finite values.")
    if np.any(frequencies_cm1 <= 0.0):
        raise RuntimeError(
            "RRHO/qRRHO requires strictly positive projected vibrational frequencies; "
            f"got {frequencies_cm1.tolist()}"
        )
    if qrrho_numerical_cutoff_cm1 is not None and qrrho_numerical_cutoff_cm1 <= 0:
        raise ValueError("qRRHO numerical frequency cutoff must be positive")
    rrho = thermo.thermo(
        mf,
        frequencies_au,
        temperature=float(temperature_K),
        pressure=float(pressure_Pa),
    )
    cutoff_rrho: Optional[Dict[str, Any]] = None
    if qrrho_numerical_cutoff_cm1 is not None:
        included_mask = frequencies_cm1 >= float(qrrho_numerical_cutoff_cm1)
        cutoff_rrho = json_safe(
            thermo.thermo(
                mf,
                frequencies_au[included_mask],
                temperature=float(temperature_K),
                pressure=float(pressure_Pa),
            )
        )
    return json_safe(rrho), cutoff_rrho


def harmonic_rrho(
    mf: Any,
    hessian: np.ndarray,
    temperature_K: float = BENCH_TEMPERATURE_K,
    pressure_Pa: float = BENCH_PRESSURE_PA,
    frequency_scale_factor: float = BENCH_FREQUENCY_SCALE_FACTOR,
    qrrho_numerical_cutoff_cm1: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
    """Backward-compatible combined harmonic-analysis and RRHO helper."""
    analysis, scaled_freq_au, scaled_freq_cm1 = harmonic_mode_analysis(
        mf,
        hessian,
        temperature_K=temperature_K,
        pressure_Pa=pressure_Pa,
        frequency_scale_factor=frequency_scale_factor,
        qrrho_numerical_cutoff_cm1=qrrho_numerical_cutoff_cm1,
    )
    rrho, cutoff_rrho = rrho_from_harmonic_frequencies(
        mf,
        scaled_freq_au,
        scaled_freq_cm1,
        temperature_K=temperature_K,
        pressure_Pa=pressure_Pa,
        qrrho_numerical_cutoff_cm1=qrrho_numerical_cutoff_cm1,
    )
    return analysis, rrho, cutoff_rrho


def rotational_data(mol: Any) -> Dict[str, Any]:
    """Return masses, center of mass, and principal moments used by RRHO."""
    masses_amu = np.asarray(mol.atom_mass_list(isotope_avg=True), dtype=float)
    xyz_angstrom = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=float)
    center = np.average(xyz_angstrom, axis=0, weights=masses_amu)
    centered_m = (xyz_angstrom - center) * ANGSTROM_TO_M
    masses_kg = masses_amu * ATOMIC_MASS_KG
    inertia = np.zeros((3, 3), dtype=float)
    for mass, vector in zip(masses_kg, centered_m):
        inertia += mass * (
            np.dot(vector, vector) * np.eye(3) - np.outer(vector, vector)
        )
    principal = np.linalg.eigvalsh(inertia)
    absolute_principal = np.abs(principal)
    largest = float(np.max(absolute_principal))
    if not np.isfinite(largest) or largest <= 0.0:
        raise RuntimeError(
            "Cannot classify rotor from non-positive or non-finite principal moments: "
            f"{principal.tolist()}"
        )

    # This must be a dimensionless, molecule-relative comparison. Principal
    # moments are stored in SI units (~1e-47--1e-43 kg m^2); using the
    # dimensionless machine epsilon (~1e-16) as a denominator floor makes every
    # ordinary molecule appear linear and incorrectly changes 3N-6 to 3N-5.
    linearity_ratio = float(np.min(absolute_principal)) / largest
    rotor_type = (
        "linear"
        if linearity_ratio < LINEAR_ROTOR_MOMENT_RATIO_THRESHOLD
        else "nonlinear"
    )
    return {
        "masses_amu": masses_amu.tolist(),
        "center_of_mass_angstrom": center.tolist(),
        "inertia_tensor_kg_m2": inertia.tolist(),
        "principal_moments_kg_m2": principal.tolist(),
        "rotor_type": rotor_type,
        "linearity_ratio_min_over_max": linearity_ratio,
        "linearity_ratio_threshold": LINEAR_ROTOR_MOMENT_RATIO_THRESHOLD,
        "isotope_policy": "pyscf_average_isotopic_masses",
    }


def thermo_value(record: Mapping[str, Any], key: str) -> float:
    value = record[key]
    if isinstance(value, (list, tuple)) and value:
        return float(value[0])
    if isinstance(value, Mapping) and "value" in value:
        return float(value["value"])
    return float(value)
