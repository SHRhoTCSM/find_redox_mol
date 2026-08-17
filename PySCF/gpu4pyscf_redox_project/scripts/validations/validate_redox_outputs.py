#!/usr/bin/env python3
"""Validate numerical and bookkeeping consistency of the redox workflow outputs.

The checker reads stage JSON/XYZ/log files; it does not run DFT.  It verifies
hashes, method signatures, state charges, SCF convergence, <S^2>, energy
formulas, reused reference energies, software-version/CPU-GPU provenance,
final optimization gradient diagnostics, spin-density cube metadata, and EC
bending when both reference and relaxed reduction structures are available.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from compare_ec_bending import compare_geometries

HARTREE2EV = 27.211386245988


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def read_xyz(path: str | Path) -> Tuple[List[str], np.ndarray]:
    with Path(path).open("r", encoding="utf-8") as handle:
        natm = int(handle.readline().strip())
        handle.readline()
        elements: List[str] = []
        coordinates: List[List[float]] = []
        for index in range(natm):
            tokens = handle.readline().split()
            if len(tokens) < 4:
                raise ValueError(f"Malformed XYZ atom line {index + 3}: {path}")
            elements.append(tokens[0])
            coordinates.append([float(tokens[1]), float(tokens[2]), float(tokens[3])])
    return elements, np.asarray(coordinates, dtype=float)


def geometry_sha256(elements: Sequence[str], coordinates: np.ndarray) -> str:
    payload = {
        "elements": list(elements),
        "xyz_angstrom": np.round(np.asarray(coordinates, dtype=float), 10).tolist(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def settings_signature(settings: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(settings), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


SEVERITY_ORDER = {"INFO": 0, "PASS": 1, "WARN": 2, "FAIL": 3}


@dataclass
class Check:
    severity: str
    code: str
    message: str
    stage: str | None = None
    value: Any = None


class Report:
    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.checks: List[Check] = []
        self.metrics: Dict[str, Any] = {}

    def add(
        self,
        severity: str,
        code: str,
        message: str,
        *,
        stage: str | None = None,
        value: Any = None,
    ) -> None:
        self.checks.append(Check(severity, code, message, stage, value))

    def counts(self) -> Dict[str, int]:
        return {
            severity: sum(check.severity == severity for check in self.checks)
            for severity in SEVERITY_ORDER
        }

    def overall(self) -> str:
        if any(check.severity == "FAIL" for check in self.checks):
            return "FAIL"
        if any(check.severity == "WARN" for check in self.checks):
            return "WARN"
        return "PASS"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "tag": self.tag,
            "overall": self.overall(),
            "counts": self.counts(),
            "metrics": self.metrics,
            "checks": [asdict(check) for check in self.checks],
        }


def canonical_paths(root: Path, tag: str) -> Dict[str, Path]:
    return {
        "stage1": root / "results_stage1" / "json" / f"{tag}.opt_q.json",
        "stage2": root / "results_stage2" / "json" / f"{tag}.frontier_q.json",
        "stage3": root / "results_stage3" / "json" / f"{tag}.vertical_qm1.json",
        "stage4": root / "results_stage4" / "json" / f"{tag}.vertical_qp1.json",
        "stage5_reduction": root / "results_stage5" / "reduction" / "json" / f"{tag}.adiabatic_reduction.json",
        "stage5_oxidation": root / "results_stage5" / "oxidation" / "json" / f"{tag}.adiabatic_oxidation.json",
    }


def safe_load(path: Path, report: Report, stage: str, required: bool) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        report.add(
            "FAIL" if required else "INFO",
            "missing_output",
            f"Output is {'required but ' if required else ''}absent: {path}",
            stage=stage,
        )
        return None
    try:
        result = load_json(path)
    except Exception as exc:
        report.add("FAIL", "invalid_json", f"{type(exc).__name__}: {exc}", stage=stage)
        return None
    if result.get("status") != "success":
        report.add(
            "FAIL",
            "stage_status",
            f"Stage JSON status is {result.get('status')!r}",
            stage=stage,
            value=result.get("error"),
        )
        return result
    report.add("PASS", "stage_status", "Stage JSON reports success", stage=stage)
    return result


def check_signature(
    report: Report,
    result: Mapping[str, Any],
    method_key: str,
    signature_key: str,
    stage: str,
) -> Optional[str]:
    try:
        method = result[method_key]
        stored = str(result[signature_key])
        actual = settings_signature(method)
    except Exception as exc:
        report.add("FAIL", "method_signature_missing", str(exc), stage=stage)
        return None
    if stored == actual:
        report.add("PASS", "method_signature", "Method signature is internally consistent", stage=stage)
    else:
        report.add(
            "FAIL",
            "method_signature",
            "Stored method signature does not match the method dictionary",
            stage=stage,
            value={"stored": stored, "actual": actual},
        )
    return stored


def check_xyz_hash(
    report: Report,
    xyz_path_value: Any,
    expected_hash: Any,
    stage: str,
    code_prefix: str,
) -> Optional[Tuple[List[str], Any]]:
    path = Path(str(xyz_path_value)).expanduser()
    if not path.is_file():
        report.add("FAIL", f"{code_prefix}_xyz_missing", f"XYZ does not exist: {path}", stage=stage)
        return None
    try:
        elements, coordinates = read_xyz(path)
        actual = geometry_sha256(elements, coordinates)
    except Exception as exc:
        report.add("FAIL", f"{code_prefix}_xyz_invalid", f"{type(exc).__name__}: {exc}", stage=stage)
        return None
    if actual == expected_hash:
        report.add("PASS", f"{code_prefix}_geometry_hash", "XYZ geometry hash matches JSON", stage=stage)
    else:
        report.add(
            "FAIL",
            f"{code_prefix}_geometry_hash",
            "XYZ geometry hash does not match JSON",
            stage=stage,
            value={"expected": expected_hash, "actual": actual},
        )
    return elements, coordinates


def check_scf(report: Report, result: Mapping[str, Any], stage: str) -> None:
    scf = result.get("scf")
    if isinstance(scf, Mapping) and scf.get("converged") is True:
        attempts = scf.get("attempts", [])
        report.add(
            "PASS",
            "scf_converged",
            f"SCF converged in {len(attempts) if isinstance(attempts, list) else '?'} attempt(s)",
            stage=stage,
        )
    else:
        report.add("FAIL", "scf_converged", "SCF convergence is not confirmed in JSON", stage=stage)


def check_spin_square(
    report: Report,
    result: Mapping[str, Any],
    stage: str,
    spin_2s: int,
    tolerance: float,
) -> None:
    if spin_2s == 0:
        report.add("INFO", "spin_square", "Closed-shell state; <S^2> diagnostic not required", stage=stage)
        return
    record = result.get("spin_square")
    if not isinstance(record, Mapping) or "s2" not in record:
        report.add("WARN", "spin_square_missing", "Open-shell state has no usable <S^2> value", stage=stage)
        return
    s2 = float(record["s2"])
    spin_s = spin_2s / 2.0
    ideal = spin_s * (spin_s + 1.0)
    delta = abs(s2 - ideal)
    severity = "PASS" if delta <= tolerance else "WARN"
    report.add(
        severity,
        "spin_square",
        f"<S^2>={s2:.8f}, ideal={ideal:.8f}, |delta|={delta:.3e}",
        stage=stage,
        value={"s2": s2, "ideal": ideal, "absolute_error": delta},
    )


def check_log(
    report: Report,
    log_value: Any,
    stage: str,
    gradient_warn: float,
    expected_method_signature: Optional[str] = None,
    expected_software_versions: Optional[Mapping[str, Any]] = None,
    expected_device: Optional[str] = None,
) -> Optional[float]:
    if not log_value:
        report.add("INFO", "log_missing", "No log path recorded", stage=stage)
        return None
    path = Path(str(log_value))
    if not path.is_file():
        report.add("WARN", "log_missing", f"Recorded log does not exist: {path}", stage=stage)
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    method_blocks = re.findall(
        r"=== REDOX_EFFECTIVE_METHOD_BEGIN ===\s*(\{.*?\})\s*"
        r"=== REDOX_EFFECTIVE_METHOD_END ===",
        text,
        flags=re.DOTALL,
    )
    if not method_blocks:
        report.add(
            "WARN",
            "effective_method_log_missing",
            "Calculation log has no REDOX_EFFECTIVE_METHOD block",
            stage=stage,
        )
    else:
        signatures: List[str] = []
        logged_software_versions: List[Mapping[str, Any]] = []
        logged_devices: List[str] = []
        for raw_block in method_blocks:
            try:
                block = json.loads(raw_block)
                signatures.append(str(block["method_signature"]))
                versions = block.get("software_versions")
                if isinstance(versions, Mapping):
                    logged_software_versions.append(versions)
                if block.get("device") is not None:
                    logged_devices.append(str(block["device"]))
            except Exception as exc:
                report.add(
                    "FAIL",
                    "effective_method_log_invalid",
                    f"Cannot parse effective-method block: {exc}",
                    stage=stage,
                )
        if expected_method_signature is None and signatures:
            report.add(
                "PASS",
                "effective_method_log",
                f"Found {len(signatures)} parseable effective-method block(s)",
                stage=stage,
            )
        elif expected_method_signature is not None and str(expected_method_signature) in signatures:
            report.add(
                "PASS",
                "effective_method_log",
                "Log method signature matches result JSON",
                stage=stage,
            )
        elif expected_method_signature is not None:
            report.add(
                "FAIL",
                "effective_method_log_mismatch",
                "No log method signature matches result JSON",
                stage=stage,
                value={"expected": expected_method_signature, "logged": signatures},
            )
        if expected_software_versions is None:
            report.add(
                "FAIL",
                "software_provenance_missing",
                "Result JSON has no software_versions provenance",
                stage=stage,
            )
        elif any(
            dict(item) == dict(expected_software_versions)
            for item in logged_software_versions
        ):
            report.add(
                "PASS",
                "software_provenance_log",
                "Log software versions match result JSON",
                stage=stage,
            )
        else:
            report.add(
                "FAIL",
                "software_provenance_log_mismatch",
                "No log software_versions block matches result JSON",
                stage=stage,
                value={
                    "expected": dict(expected_software_versions),
                    "logged": [dict(item) for item in logged_software_versions],
                },
            )
        if expected_device is None:
            report.add(
                "FAIL",
                "execution_backend_missing",
                "Result JSON has no device provenance",
                stage=stage,
            )
        elif str(expected_device) in logged_devices:
            report.add(
                "PASS",
                "execution_backend_log",
                "Log execution backend matches result JSON",
                stage=stage,
            )
        else:
            report.add(
                "FAIL",
                "execution_backend_log_mismatch",
                "No log device matches result JSON",
                stage=stage,
                value={"expected": expected_device, "logged": logged_devices},
            )
    fatal_patterns = {
        "traceback": r"Traceback \(most recent call last\):",
        "cuda_ptx": r"CUDA Error in .*unsupported toolchain",
        "gpu_kernel_failure": r"failed in block_diag kernel",
    }
    for code, pattern in fatal_patterns.items():
        if re.search(pattern, text, flags=re.IGNORECASE):
            report.add("FAIL", f"log_{code}", f"Fatal pattern found in {path.name}", stage=stage)
    if "does not have attributes  surface_discretization_method" in text:
        report.add(
            "WARN",
            "smd_attribute_warning",
            "GPU4PySCF/PySCF SMD attribute-compatibility warning appears in the log",
            stage=stage,
        )

    matches = re.findall(
        r"cycle\s+(\d+):\s+E\s*=\s*([-+0-9.Ee]+).*?norm\(grad\)\s*=\s*([-+0-9.Ee]+)",
        text,
    )
    if matches:
        cycle, energy, grad = matches[-1]
        gradient = float(grad)
        severity = "PASS" if gradient <= gradient_warn else "WARN"
        report.add(
            severity,
            "last_logged_gradient_norm",
            f"Last logged scanner gradient norm={gradient:.6g} at cycle {cycle}",
            stage=stage,
            value={"cycle": int(cycle), "energy_hartree": float(energy), "norm_grad": gradient},
        )
        return gradient
    return None


def check_electronic_only_status(
    report: Report, result: Mapping[str, Any], stage: str
) -> None:
    """Require an explicit statement that thermochemistry/electrode terms are absent."""
    record = result.get("corrections")
    if not isinstance(record, Mapping):
        report.add(
            "WARN",
            "correction_status_missing",
            "Result does not explicitly state which thermal/reference corrections were applied",
            stage=stage,
        )
        return
    expected_false = (
        "frequency_hessian_computed",
        "rrho_applied",
        "qrrho_applied",
        "conformer_search_performed",
        "conformer_ensemble_applied",
        "standard_state_correction_applied",
        "reference_electrode_correction_applied",
    )
    invalid = [key for key in expected_false if record.get(key) is not False]
    if record.get("electronic_energy_only") is True and not invalid:
        report.add(
            "PASS",
            "electronic_only_status",
            "Result explicitly records that thermal, conformer, and electrode corrections are absent",
            stage=stage,
        )
    else:
        report.add(
            "FAIL",
            "electronic_only_status",
            "Correction provenance is inconsistent with the current electronic-only pipeline",
            stage=stage,
            value={"invalid_fields": invalid, "record": dict(record)},
        )


def finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def valid_software_provenance(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    required = {"pyscf", "gpu4pyscf", "numpy"}
    return required.issubset(value) and all(
        isinstance(value.get(package), Mapping)
        and {"distribution", "version"}.issubset(value[package])
        for package in required
    )


def check_energy_formula(
    report: Report,
    stage: str,
    stored_value: Any,
    calculated_value: float,
    tolerance_ev: float,
    code: str,
) -> None:
    if not finite_number(stored_value):
        report.add("FAIL", code, "Stored energy difference is missing or non-finite", stage=stage)
        return
    stored = float(stored_value)
    difference = stored - calculated_value
    severity = "PASS" if abs(difference) <= tolerance_ev else "FAIL"
    report.add(
        severity,
        code,
        f"stored={stored:.10f} eV, recomputed={calculated_value:.10f} eV, delta={difference:.3e} eV",
        stage=stage,
        value={"stored_eV": stored, "recomputed_eV": calculated_value, "delta_eV": difference},
    )


def validate_cube(report: Report, result: Mapping[str, Any], stage: str, spin_tolerance: float) -> None:
    cube = result.get("spin_density_cube")
    if cube is None:
        report.add("INFO", "spin_cube", "No spin-density cube was requested for this result", stage=stage)
        return
    if not isinstance(cube, Mapping):
        report.add("FAIL", "spin_cube_metadata", "spin_density_cube field is not an object", stage=stage)
        return
    if cube.get("status") == "skipped":
        report.add("INFO", "spin_cube_skipped", str(cube.get("reason", "skipped")), stage=stage)
        return
    path = Path(str(cube.get("path", "")))
    if not path.is_file() or path.stat().st_size < 100:
        report.add("FAIL", "spin_cube_file", f"Cube missing or too small: {path}", stage=stage)
        return
    report.add("PASS", "spin_cube_file", f"Cube exists ({path.stat().st_size} bytes)", stage=stage)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            comment = handle.readline().strip()
            handle.readline()
            natm = abs(int(handle.readline().split()[0]))
        if "Spin density" in comment:
            report.add("PASS", "spin_cube_header", "Cube header identifies spin density", stage=stage)
        else:
            report.add("WARN", "spin_cube_header", f"Unexpected cube comment: {comment}", stage=stage)
        report.metrics[f"{stage}_cube_atom_count"] = natm
    except Exception as exc:
        report.add("WARN", "spin_cube_header", f"Could not parse cube header: {exc}", stage=stage)

    expected = cube.get("expected_spin_trace")
    trace = cube.get("spin_trace_from_dm")
    if finite_number(expected) and finite_number(trace):
        delta = abs(float(trace) - float(expected))
        report.add(
            "PASS" if delta <= spin_tolerance else "FAIL",
            "spin_dm_trace",
            f"Tr[(Dalpha-Dbeta)S]={float(trace):.8f}; expected={float(expected):.8f}",
            stage=stage,
            value={"trace": float(trace), "expected": float(expected), "absolute_error": delta},
        )
    cube_integral = cube.get("cube_integral_signed")
    if finite_number(expected) and finite_number(cube_integral):
        delta = abs(float(cube_integral) - float(expected))
        report.add(
            "PASS" if delta <= max(0.05, 5.0 * spin_tolerance) else "WARN",
            "spin_cube_integral",
            f"Numerical cube integral={float(cube_integral):.6f}; expected≈{float(expected):.6f}",
            stage=stage,
            value={"integral": float(cube_integral), "expected": float(expected), "absolute_error": delta},
        )


def required_stage_names(spec: str) -> set[str]:
    mapping = {
        "1": "stage1",
        "2": "stage2",
        "3": "stage3",
        "4": "stage4",
        "5r": "stage5_reduction",
        "5o": "stage5_oxidation",
    }
    result: set[str] = set()
    for token in (item.strip().lower() for item in spec.split(",") if item.strip()):
        if token not in mapping:
            raise ValueError(f"Unknown required stage token {token!r}; use 1,2,3,4,5r,5o")
        result.add(mapping[token])
    return result


def validate_tag(
    project_root: Path,
    tag: str,
    required: set[str],
    *,
    energy_tolerance_hartree: float,
    energy_tolerance_ev: float,
    spin_tolerance: float,
    gradient_warn: float,
    large_relaxation_ev: float,
) -> Report:
    report = Report(tag)
    paths = canonical_paths(project_root, tag)
    records: Dict[str, Optional[Dict[str, Any]]] = {
        name: safe_load(path, report, name, name in required)
        for name, path in paths.items()
    }

    s1 = records["stage1"]
    s2 = records["stage2"]
    s3 = records["stage3"]
    s4 = records["stage4"]
    s5r = records["stage5_reduction"]
    s5o = records["stage5_oxidation"]

    if s1 and s1.get("status") == "success":
        stage1_signature = check_signature(
            report, s1, "method", "method_signature", "stage1"
        )
        check_xyz_hash(report, s1.get("optimized_xyz_path"), s1.get("geometry_sha256"), "stage1", "optimized")
        check_log(
            report,
            s1.get("log_path"),
            "stage1",
            gradient_warn,
            stage1_signature,
            s1.get("software_versions"),
            s1.get("device"),
        )
        report.metrics["reference_charge_q"] = s1.get("reference_state", {}).get("charge")
        report.metrics["reference_spin_2s"] = s1.get("reference_state", {}).get("spin")

    stage2_signature: Optional[str] = None
    reference_energy: Optional[float] = None
    if s2 and s2.get("status") == "success":
        stage2_signature = check_signature(
            report, s2, "reference_energy_method", "reference_energy_method_signature", "stage2"
        )
        check_xyz_hash(report, s2.get("optimized_xyz_path"), s2.get("geometry_sha256"), "stage2", "reference")
        check_scf(report, s2, "stage2")
        check_spin_square(
            report,
            s2,
            "stage2",
            int(s2.get("reference_state", {}).get("spin", 0)),
            spin_tolerance,
        )
        check_log(
            report,
            s2.get("log_path"),
            "stage2",
            gradient_warn,
            stage2_signature,
            s2.get("software_versions"),
            s2.get("device"),
        )
        if finite_number(s2.get("reference_energy_hartree")):
            reference_energy = float(s2["reference_energy_hartree"])
            report.metrics["reference_energy_hartree"] = reference_energy
            report.add("PASS", "reference_energy", "Reference-Q energy is finite", stage="stage2")
        else:
            report.add("FAIL", "reference_energy", "Reference-Q energy is missing/non-finite", stage="stage2")
        if s1 and s1.get("geometry_sha256") == s2.get("geometry_sha256"):
            report.add("PASS", "stage1_stage2_geometry", "Stage 2 uses the Stage 1 optimized geometry", stage="stage2")
        elif s1:
            report.add("FAIL", "stage1_stage2_geometry", "Stage 1 and Stage 2 geometry hashes differ", stage="stage2")
        if (
            s1
            and valid_software_provenance(s1.get("software_versions"))
            and valid_software_provenance(s2.get("software_versions"))
            and s1.get("software_versions") == s2.get("software_versions")
        ):
            report.add(
                "PASS",
                "stage1_stage2_software",
                "Stage 1 and Stage 2 software versions match",
                stage="stage2",
            )
        elif s1:
            report.add(
                "FAIL",
                "stage1_stage2_software",
                "Stage 1 and Stage 2 software versions differ or are missing",
                stage="stage2",
            )
        if s1 and s1.get("device") == s2.get("device") and s2.get("device") in {"cpu", "gpu"}:
            report.add(
                "PASS",
                "stage1_stage2_backend",
                "Stage 1 and Stage 2 execution backends match",
                stage="stage2",
            )
        elif s1:
            report.add(
                "FAIL",
                "stage1_stage2_backend",
                "Stage 1 and Stage 2 execution backends differ or are missing",
                stage="stage2",
            )

    def validate_vertical(record: Optional[Dict[str, Any]], mode: str) -> None:
        if not record or record.get("status") != "success":
            return
        stage = "stage3" if mode == "reduction" else "stage4"
        record_signature = check_signature(
            report, record, "method", "method_signature", stage
        )
        check_scf(report, record, stage)
        check_spin_square(
            report,
            record,
            stage,
            int(record.get("target_state", {}).get("spin", 0)),
            spin_tolerance,
        )
        check_log(
            report,
            record.get("log_path"),
            stage,
            gradient_warn,
            record_signature,
            record.get("software_versions"),
            record.get("device"),
        )
        check_electronic_only_status(report, record, stage)
        if stage2_signature and record.get("method_signature") == stage2_signature:
            report.add("PASS", "method_matches_stage2", "Final method matches Stage 2", stage=stage)
        elif stage2_signature:
            report.add("FAIL", "method_matches_stage2", "Final method differs from Stage 2", stage=stage)
        if (
            s2
            and valid_software_provenance(record.get("software_versions"))
            and valid_software_provenance(s2.get("software_versions"))
            and record.get("software_versions") == s2.get("software_versions")
        ):
            report.add(
                "PASS",
                "software_matches_stage2",
                "Software versions match Stage 2",
                stage=stage,
            )
        elif s2:
            report.add(
                "FAIL",
                "software_matches_stage2",
                "Software versions differ from Stage 2 or are missing",
                stage=stage,
            )
        if s2 and record.get("device") == s2.get("device") and record.get("device") in {"cpu", "gpu"}:
            report.add(
                "PASS",
                "backend_matches_stage2",
                "Execution backend matches Stage 2",
                stage=stage,
            )
        elif s2:
            report.add(
                "FAIL",
                "backend_matches_stage2",
                "Execution backend differs from Stage 2 or is missing",
                stage=stage,
            )
        if reference_energy is not None and finite_number(record.get("reference_energy_hartree")):
            delta_ref = float(record["reference_energy_hartree"]) - reference_energy
            report.add(
                "PASS" if abs(delta_ref) <= energy_tolerance_hartree else "FAIL",
                "reference_energy_reuse",
                f"Reused Q energy delta={delta_ref:.3e} Ha",
                stage=stage,
                value=delta_ref,
            )
        q = int(record.get("reference_state", {}).get("charge", 0))
        target_q = int(record.get("target_state", {}).get("charge", 999999))
        expected_q = q - 1 if mode == "reduction" else q + 1
        report.add(
            "PASS" if target_q == expected_q else "FAIL",
            "target_charge",
            f"target charge={target_q}; expected={expected_q}",
            stage=stage,
        )
        if reference_energy is not None and finite_number(record.get("target_energy_hartree")):
            target_e = float(record["target_energy_hartree"])
            if mode == "reduction":
                calculated = (reference_energy - target_e) * HARTREE2EV
                key = "vertical_ea_eV"
                report.metrics[key] = float(record.get(key, float("nan")))
            else:
                calculated = (target_e - reference_energy) * HARTREE2EV
                key = "vertical_ip_eV"
                report.metrics[key] = float(record.get(key, float("nan")))
            check_energy_formula(report, stage, record.get(key), calculated, energy_tolerance_ev, key)

    validate_vertical(s3, "reduction")
    validate_vertical(s4, "oxidation")

    def validate_adiabatic(record: Optional[Dict[str, Any]], mode: str) -> None:
        if not record or record.get("status") != "success":
            return
        stage = "stage5_reduction" if mode == "reduction" else "stage5_oxidation"
        optimization_signature = check_signature(
            report,
            record,
            "geometry_optimization_method",
            "geometry_optimization_method_signature",
            stage,
        )
        final_energy_signature = check_signature(
            report,
            record,
            "final_energy_method",
            "final_energy_method_signature",
            stage,
        )
        check_xyz_hash(report, record.get("relaxed_xyz_path"), record.get("relaxed_geometry_sha256"), stage, "relaxed")
        check_scf(report, record, stage)
        check_spin_square(
            report,
            record,
            stage,
            int(record.get("target_state", {}).get("spin", 0)),
            spin_tolerance,
        )
        check_log(
            report,
            record.get("opt_log_path"),
            stage + "_opt",
            gradient_warn,
            optimization_signature,
            record.get("software_versions"),
            record.get("device"),
        )
        check_log(
            report,
            record.get("sp_log_path"),
            stage + "_sp",
            gradient_warn,
            final_energy_signature,
            record.get("software_versions"),
            record.get("device"),
        )
        check_electronic_only_status(report, record, stage)
        validate_cube(report, record, stage, spin_tolerance)
        if stage2_signature and record.get("final_energy_method_signature") == stage2_signature:
            report.add("PASS", "final_method_matches_stage2", "Stage 5 final SPE method matches Stage 2", stage=stage)
        elif stage2_signature:
            report.add("FAIL", "final_method_matches_stage2", "Stage 5 final SPE method differs from Stage 2", stage=stage)
        if (
            s2
            and valid_software_provenance(record.get("software_versions"))
            and valid_software_provenance(s2.get("software_versions"))
            and record.get("software_versions") == s2.get("software_versions")
        ):
            report.add(
                "PASS",
                "software_matches_stage2",
                "Software versions match Stage 2",
                stage=stage,
            )
        elif s2:
            report.add(
                "FAIL",
                "software_matches_stage2",
                "Software versions differ from Stage 2 or are missing",
                stage=stage,
            )
        if s2 and record.get("device") == s2.get("device") and record.get("device") in {"cpu", "gpu"}:
            report.add(
                "PASS",
                "backend_matches_stage2",
                "Execution backend matches Stage 2",
                stage=stage,
            )
        elif s2:
            report.add(
                "FAIL",
                "backend_matches_stage2",
                "Execution backend differs from Stage 2 or is missing",
                stage=stage,
            )
        if s2 and record.get("reference_geometry_sha256") == s2.get("geometry_sha256"):
            report.add("PASS", "reference_geometry_reuse", "Stage 5 starts from the Stage 2 reference geometry", stage=stage)
        elif s2:
            report.add("FAIL", "reference_geometry_reuse", "Stage 5 reference geometry differs from Stage 2", stage=stage)
        if reference_energy is not None and finite_number(record.get("reference_energy_hartree")):
            delta_ref = float(record["reference_energy_hartree"]) - reference_energy
            report.add(
                "PASS" if abs(delta_ref) <= energy_tolerance_hartree else "FAIL",
                "reference_energy_reuse",
                f"Reused Q energy delta={delta_ref:.3e} Ha",
                stage=stage,
                value=delta_ref,
            )
        q = int(record.get("reference_state", {}).get("charge", 0))
        target_q = int(record.get("target_state", {}).get("charge", 999999))
        expected_q = q - 1 if mode == "reduction" else q + 1
        report.add(
            "PASS" if target_q == expected_q else "FAIL",
            "target_charge",
            f"target charge={target_q}; expected={expected_q}",
            stage=stage,
        )
        if reference_energy is not None and finite_number(record.get("target_relaxed_energy_hartree")):
            target_e = float(record["target_relaxed_energy_hartree"])
            if mode == "reduction":
                calculated = (reference_energy - target_e) * HARTREE2EV
                key = "adiabatic_ea_eV"
            else:
                calculated = (target_e - reference_energy) * HARTREE2EV
                key = "adiabatic_ip_eV"
            report.metrics[key] = float(record.get(key, float("nan")))
            check_energy_formula(report, stage, record.get(key), calculated, energy_tolerance_ev, key)

    validate_adiabatic(s5r, "reduction")
    validate_adiabatic(s5o, "oxidation")

    if s3 and s5r and finite_number(s3.get("vertical_ea_eV")) and finite_number(s5r.get("adiabatic_ea_eV")):
        relaxation = float(s5r["adiabatic_ea_eV"]) - float(s3["vertical_ea_eV"])
        report.metrics["reduction_relaxation_stabilization_eV"] = relaxation
        if relaxation < -energy_tolerance_ev:
            severity = "WARN"
            message = f"Adiabatic EA is below vertical EA by {-relaxation:.4f} eV; inspect composite-method/state switching"
        elif relaxation >= large_relaxation_ev:
            severity = "WARN"
            message = f"Large reduction relaxation stabilization: {relaxation:.4f} eV; structural validation is required"
        else:
            severity = "PASS"
            message = f"Reduction relaxation stabilization: {relaxation:.4f} eV"
        report.add(severity, "reduction_relaxation", message, stage="cross_stage", value=relaxation)

    if s1 and s5r and s1.get("status") == "success" and s5r.get("status") == "success":
        try:
            bending = compare_geometries(s1["optimized_xyz_path"], s5r["relaxed_xyz_path"])
            compact_rows: List[Dict[str, Any]] = []
            bent_ec: List[int] = []
            for row in bending["ec_results"]:
                target_improper = float(row["target"]["max_improper_deg"])
                compact_rows.append(
                    {
                        "ec_number": int(row["ec_number"]),
                        "reference_improper_deg": float(row["reference"]["max_improper_deg"]),
                        "target_improper_deg": target_improper,
                        "delta_improper_deg": float(row["delta_max_improper_deg"]),
                    }
                )
                if target_improper >= 20.0:
                    bent_ec.append(int(row["ec_number"]))
            report.metrics["ec_bending"] = compact_rows
            report.metrics["strongly_bent_ec_numbers"] = bent_ec
            report.add(
                "PASS" if bent_ec else "WARN",
                "ec_bending",
                f"Detected {len(compact_rows)} EC molecules; strongly bent ECs={bent_ec}",
                stage="cross_stage",
                value=compact_rows,
            )
        except Exception as exc:
            report.add("WARN", "ec_bending", f"Bending comparison failed: {type(exc).__name__}: {exc}", stage="cross_stage")

    return report


def discover_tags(project_root: Path) -> List[str]:
    json_dir = project_root / "results_stage1" / "json"
    suffix = ".opt_q.json"
    return sorted(path.name[: -len(suffix)] for path in json_dir.glob(f"*{suffix}"))


def write_report_files(reports: Sequence[Report], output_prefix: Path) -> Tuple[Path, Path]:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_prefix.with_suffix(".json")
    csv_path = output_prefix.with_suffix(".csv")
    payload = {
        "summary": {
            "cluster_count": len(reports),
            "pass": sum(report.overall() == "PASS" for report in reports),
            "warn": sum(report.overall() == "WARN" for report in reports),
            "fail": sum(report.overall() == "FAIL" for report in reports),
        },
        "clusters": [report.as_dict() for report in reports],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    metric_keys = [
        "reference_charge_q",
        "reference_spin_2s",
        "reference_energy_hartree",
        "vertical_ea_eV",
        "vertical_ip_eV",
        "adiabatic_ea_eV",
        "adiabatic_ip_eV",
        "reduction_relaxation_stabilization_eV",
        "strongly_bent_ec_numbers",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["tag", "overall", "pass_checks", "warn_checks", "fail_checks"] + metric_keys,
        )
        writer.writeheader()
        for report in reports:
            counts = report.counts()
            row: Dict[str, Any] = {
                "tag": report.tag,
                "overall": report.overall(),
                "pass_checks": counts["PASS"],
                "warn_checks": counts["WARN"],
                "fail_checks": counts["FAIL"],
            }
            for key in metric_keys:
                value = report.metrics.get(key)
                row[key] = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
            writer.writerow(row)
    return json_path, csv_path


def print_report(report: Report) -> None:
    print(f"\n[{report.overall()}] {report.tag}")
    for check in report.checks:
        stage = f"[{check.stage}] " if check.stage else ""
        print(f"  {check.severity:4s} {stage}{check.code}: {check.message}")
    if "ec_bending" in report.metrics:
        print("  EC improper torsions (reference -> relaxed):")
        for row in report.metrics["ec_bending"]:
            print(
                f"    EC{row['ec_number']}: {row['reference_improper_deg']:.3f} -> "
                f"{row['target_improper_deg']:.3f} deg"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parent.parent.parent))
    parser.add_argument("--tag", action="append", default=[], help="Cluster tag; may be repeated")
    parser.add_argument("--all", action="store_true", help="Validate every tag found in results_stage1/json")
    parser.add_argument(
        "--require-stages",
        default="1,2",
        help="Comma list chosen from 1,2,3,4,5r,5o; default 1,2",
    )
    parser.add_argument("--energy-tolerance-hartree", type=float, default=1e-8)
    parser.add_argument("--energy-tolerance-ev", type=float, default=1e-6)
    parser.add_argument("--spin-tolerance", type=float, default=0.10)
    parser.add_argument("--gradient-warn", type=float, default=5e-4)
    parser.add_argument("--large-relaxation-ev", type=float, default=0.8)
    parser.add_argument("--output-prefix", default="validation/redox_output_validation")
    parser.add_argument("--strict-warnings", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = Path(args.project_root).expanduser().resolve()
    tags = list(dict.fromkeys(args.tag))
    if args.all:
        tags.extend(tag for tag in discover_tags(root) if tag not in tags)
    if not tags:
        raise SystemExit("Provide --tag TAG or --all")
    required = required_stage_names(args.require_stages)
    reports = [
        validate_tag(
            root,
            tag,
            required,
            energy_tolerance_hartree=args.energy_tolerance_hartree,
            energy_tolerance_ev=args.energy_tolerance_ev,
            spin_tolerance=args.spin_tolerance,
            gradient_warn=args.gradient_warn,
            large_relaxation_ev=args.large_relaxation_ev,
        )
        for tag in tags
    ]
    for report in reports:
        print_report(report)
    output_prefix = Path(args.output_prefix)
    if not output_prefix.is_absolute():
        output_prefix = root / output_prefix
    json_path, csv_path = write_report_files(reports, output_prefix)
    print(f"\nJSON: {json_path}")
    print(f"CSV : {csv_path}")

    has_fail = any(report.overall() == "FAIL" for report in reports)
    has_warn = any(report.overall() == "WARN" for report in reports)
    if has_fail or (args.strict_warnings and has_warn):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
