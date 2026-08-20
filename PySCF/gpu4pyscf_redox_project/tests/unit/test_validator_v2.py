from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from redox_common import HARTREE2EV, file_sha256, settings_signature
from redox_reference import calibrate_reaction_delta_g, reference_profile_signature
from redox_thermo import grimme_qrrho_correction_hartree
from validate_redox_outputs_v2 import _validate_frequency_contract, validate_tag


TAG = "known_good"
DIRECTION = "reduction"


def _write_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _fixture(tmp_path: Path, thermal_phase: str = "pcm") -> Dict[str, Any]:
    assert thermal_phase in {"gas", "pcm", "smd"}
    results_root = tmp_path / "results_v2"
    stage3_path = (
        results_root / "stage3" / DIRECTION / "json" / f"{TAG}.fixed_geometry_{DIRECTION}.json"
    )
    stage4_path = (
        results_root / "stage4" / DIRECTION / "json" / f"{TAG}.adiabatic_{DIRECTION}.json"
    )
    stage5_path = (
        results_root
        / "stage5"
        / DIRECTION
        / "json"
        / f"{TAG}.direct_solution_{DIRECTION}.json"
    )
    frontier_path = (tmp_path / "upstream" / f"{TAG}.frontier_q.json").resolve()

    reference_state = {"charge": 0, "spin": 0}
    target_state = {"charge": -1, "spin": 1}
    phase_settings: Dict[str, Any] = {"solvent_model": thermal_phase}
    if thermal_phase == "pcm":
        phase_settings.update(
            {
                "solvent_eps": 18.5,
                "pcm_method": "IEF-PCM",
                "pcm_eps": 18.5,
                "pcm_lebedev_order": 29,
            }
        )
    elif thermal_phase == "smd":
        phase_settings.update(
            {
                "solvent": "SMD(custom EC-like descriptors)",
                "solvent_eps": 18.5,
                "smd_solvent_name": "ethylene carbonate",
                "smd_descriptors": [
                    1.415,
                    1.415,
                    0.0,
                    0.735,
                    20.2,
                    18.5,
                    0.0,
                    0.0,
                ],
                "smd_lebedev_order": 29,
            }
        )
    high_method = {
        "xc": "wb97x-d3bj",
        "basis": "def2-tzvpd",
        **phase_settings,
        "level": "final",
    }
    thermal_method = {
        "xc": "b3lyp",
        "basis": "6-311++G(d,p)",
        **phase_settings,
        "level": "optimization",
    }
    high_signature = settings_signature(high_method)
    thermal_method_signature = settings_signature(thermal_method)
    reference_geometry = "ref-geometry-sha256"
    target_geometry = "target-geometry-sha256"
    reference_high = -10.0
    target_high = -10.2
    software_versions = {
        "pyscf": {"distribution": "pyscf", "version": "2.10.0"},
        "gpu4pyscf": {"distribution": "gpu4pyscf", "version": "1.4.3"},
        "numpy": {"distribution": "numpy", "version": "2.2.0"},
    }
    device = "gpu"

    frontier = {
        "schema_version": 1,
        "stage": "stage2_frontier_screen_q",
        "tag": TAG,
        "status": "success",
        "geometry_sha256": reference_geometry,
        "reference_state": reference_state,
        "states": {"reduction_q_minus_1": target_state},
        "reference_energy_hartree": reference_high,
        "reference_energy_method": high_method,
        "reference_energy_method_signature": high_signature,
        "software_versions": software_versions,
        "device": device,
    }
    _write_json(frontier_path, frontier)
    frontier_sha = file_sha256(frontier_path)

    stage3_delta = (target_high - reference_high) * HARTREE2EV
    stage3 = {
        "schema_version": 2,
        "stage": "stage3_fixed_geometry_redox",
        "tag": TAG,
        "status": "success",
        "direction": DIRECTION,
        "input_frontier_json": str(frontier_path),
        "input_frontier_json_sha256": frontier_sha,
        "geometry_sha256": reference_geometry,
        "reference_state": reference_state,
        "target_state": target_state,
        "method": high_method,
        "method_signature": high_signature,
        "reaction_delta_e_eV": stage3_delta,
        "fixed_geometry_ea_eV": -stage3_delta,
        "software_versions": software_versions,
        "device": device,
    }
    _write_json(stage3_path, stage3)

    stage4 = {
        "schema_version": 2,
        "stage": "stage4_adiabatic_relaxation",
        "tag": TAG,
        "status": "success",
        "direction": DIRECTION,
        "input_frontier_json": str(frontier_path),
        "input_frontier_json_sha256": frontier_sha,
        "reference_geometry_sha256": reference_geometry,
        "relaxed_geometry_sha256": target_geometry,
        "reference_state": reference_state,
        "target_state": target_state,
        "reference_energy_hartree": reference_high,
        "target_relaxed_energy_hartree": target_high,
        "geometry_optimization": {"converged": True},
        "geometry_optimization_method": thermal_method,
        "geometry_optimization_method_signature": thermal_method_signature,
        "final_energy_method": high_method,
        "final_energy_method_signature": high_signature,
        "separate_solvation_free_energy_added": False,
        "software_versions": software_versions,
        "device": device,
    }
    _write_json(stage4_path, stage4)

    qrrho_settings = {
        "variant": "orca6_grimme_entropy_interpolation",
        "reference_frequency_cm1": 100.0,
        "alpha": 4.0,
        "numerical_frequency_cutoff_cm1": 1.0,
        "frequency_scale_factor": 1.0,
        "rotor_inertia": "state_isotropic_trace_principal_moments_over_3",
        "source_status": "paper_inferred_not_explicit",
        "source_citation": "ORCA 6 manual; Grimme 2012",
        "source_locator": "DOI 10.1002/chem.201200497",
    }
    thermal_protocol = {
        "schema_version": 2,
        "thermal_phase": thermal_phase,
        "method": thermal_method,
        "thermal_model": "both",
        "hessian_mode": "mf_hessian_backend_component_fd_allowed",
        "temperature_K": 298.15,
        "pressure_Pa": 101325.0,
        "frequency_scale_factor": 1.0,
        "max_center_gradient_au": 3.0e-4,
        "max_hessian_antisymmetry": 1.0e-5,
        "qrrho_settings": qrrho_settings,
        "qrrho_implementation_id": "project_grimme_entropy_postprocessor_v1",
            "hessian_policy_id": "bench_mf_hessian_internal_component_fd_v3",
        "project_numerical_hessian_allowed": False,
        "backend_internal_component_finite_difference_allowed": True,
        "imaginary_frequency_policy": {
            "diagnostic_classifier_thresholds_cm1": [20.0, 50.0],
            "thermochemistry_hard_gate": "fail_on_any_nonpositive_frequency",
            "nonpositive_mode_abs_or_drop_allowed": False,
        },
    }
    thermal_signature = settings_signature(thermal_protocol)
    def make_state(
        state_label: str,
        state: Dict[str, int],
        geometry_hash: str,
        corrections: Dict[str, float],
    ) -> tuple[Path, Dict[str, Any]]:
        identity = {
            "schema_version": 2,
            "stage": "stage5_direct_solution_state_thermochemistry",
            "tag": TAG,
            "state_label": state_label,
            "state": {"charge": state["charge"], "spin": state["spin"]},
            "thermal_phase": thermal_phase,
            "geometry_sha256": geometry_hash,
            "method_signature": thermal_method_signature,
            "thermal_signature": thermal_signature,
            "device": device,
            "software_versions": software_versions,
        }
        artifact_id = settings_signature(identity)
        state_root = results_root / "stage5" / "states" / TAG / state_label / artifact_id
        npz_path = (state_root / f"{TAG}.{state_label}.frequency_data.npz").resolve()
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            hessian_hartree_per_bohr2=np.zeros((3, 3, 3, 3)),
            frequencies_cm1=np.asarray([100.0, 200.0, 300.0]),
            normalized_modes=np.zeros((3, 3, 3)),
            center_gradient_hartree_per_bohr=np.zeros((3, 3)),
        )
        state_json_path = (state_root / f"{TAG}.{state_label}.thermochemistry.json").resolve()
        array_evidence = {
            "source": "unit fixture",
            "observed_shape": [3, 3, 3, 3],
            "normalized_shape": [3, 3, 3, 3],
            "frobenius_norm": 0.0,
            "relative_antisymmetry": 0.0,
            "sha256_float64_le": "a" * 64,
            "finite": True,
        }
        solvent_runtime: Dict[str, Any] = {"attached": False}
        component_provenance: Dict[str, Any] = {
            "electronic_and_nuclear": {
                "evaluation": "gpu4pyscf_backend_hessian",
                "finite_difference": False,
            }
        }
        internal_components: list[str] = []
        solvent_assembly: Dict[str, Any] = {}
        if thermal_phase in {"pcm", "smd"}:
            solvent_runtime = {
                "attached": True,
                "class": (
                    "gpu4pyscf.solvent.pcm.PCM"
                    if thermal_phase == "pcm"
                    else "gpu4pyscf.solvent.smd.SMD"
                ),
                "method": "IEF-PCM" if thermal_phase == "pcm" else "SMD",
                "eps": 18.5,
                "lebedev_order": 29,
                "radii_table": "backend_default",
            }
            if thermal_phase == "smd":
                solvent_runtime["solvent_descriptors"] = phase_settings[
                    "smd_descriptors"
                ]
            component_provenance["pcm_electrostatic_response"] = {
                "evaluation": "gpu4pyscf_backend_hessian",
                "finite_difference": False,
                "backend_inclusion_evidence": {
                    "hessian_wrapper_class": (
                        "gpu4pyscf.solvent.hessian.pcm.WithSolventHess"
                    ),
                    "recognized_solvent_wrapper": True,
                    "de_solvent": array_evidence,
                    "de_solute": array_evidence,
                },
            }
            assembly_components = ["de_solute", "de_solvent"]
            if thermal_phase == "smd":
                internal_components.append("smd_cds")
                assembly_components.append("de_cds")
                component_provenance["smd_cds"] = {
                    "evaluation": "gpu4pyscf_backend_internal_central_difference",
                    "finite_difference": True,
                    "displacement_bohr": 1.0e-4,
                    "backend_inclusion_evidence": {
                        "hessian_wrapper_class": (
                            "gpu4pyscf.solvent.hessian.smd.WithSolventHess"
                        ),
                        "recognized_solvent_wrapper": True,
                        "de_cds": array_evidence,
                    },
                }
            solvent_assembly = {
                "solvent_hessian_assembly_evidence": {
                    "components": assembly_components,
                    "relative_residual": 0.0,
                    "maximum_relative_residual": 1.0e-10,
                    "reconstructs_returned_hessian": True,
                }
            }
        payload: Dict[str, Any] = {
            "schema_version": 2,
            "stage": "stage5_direct_solution_state_thermochemistry",
            "tag": TAG,
            "status": "success",
            "artifact_id": artifact_id,
            "artifact_identity": identity,
            "state_label": state_label,
            "state": state,
            "phase": (
                "gas" if thermal_phase == "gas" else "implicit_solution"
            ),
            "thermal_phase": thermal_phase,
            "geometry_sha256": geometry_hash,
            "method": thermal_method,
            "method_signature": thermal_method_signature,
            "solvent_runtime": solvent_runtime,
            "thermal_protocol": thermal_protocol,
            "thermal_signature": thermal_signature,
            "hessian": {
                "mode": "mf_hessian_backend_component_fd_allowed",
                "hessian_api": "mf.Hessian().kernel",
                "thermal_phase": thermal_phase,
                "gpu4pyscf_version": "1.4.3",
                "is_gpu_backend": True,
                "auxbasis_response": 2,
                "cpscf_runtime_controls": {
                    "conv_tol_cpscf": 1.0e-8,
                    "max_cycle": 100,
                    "level_shift": 0.0,
                    "conv_tol_owner": "authenticated_scf_object",
                    "hessian_base_is_scf_object": True,
                },
                "allowlist_match": True,
                "dispersion_active": False,
                "project_numerical_hessian": False,
                "full_numerical_hessian": False,
                "finite_difference_fallback_allowed": False,
                "backend_internal_finite_difference": bool(internal_components),
                "backend_internal_fd_components": internal_components,
                "backend_internal_fd_displacements_bohr": {
                    component: 1.0e-4 for component in internal_components
                },
                "component_provenance": component_provenance,
                **solvent_assembly,
                "capability_policy": {
                    "policy_id": "bench_mf_hessian_internal_component_fd_v3",
                    "cpscf_conv_tol": 1.0e-8,
                    "cpscf_max_cycle": 100,
                    "cpscf_level_shift": 0.0,
                    "project_numerical_hessian_allowed": False,
                    "full_numerical_hessian_allowed": False,
                    "finite_difference_fallback_allowed": False,
                    "backend_internal_component_finite_difference_allowed": True,
                },
            },
            "thermochemistry_engines": {
                "frequency_engine": "pyscf.hessian.thermo.harmonic_analysis",
                "rrho_engine": "pyscf.hessian.thermo.thermo",
                "qrrho_engine": "project_grimme_entropy_postprocessor_v1",
                "qrrho_native_to_pyscf": False,
            },
            "frequencies_cm1": [100.0, 200.0, 300.0],
            "raw_rrho": {"engine": "pyscf.hessian.thermo.thermo"},
            "rotational_data": {
                "masses_amu": [12.0, 1.0, 1.0],
                "rotor_type": "nonlinear",
                "principal_moments_kg_m2": [1.0e-46, 2.0e-46, 3.0e-46],
                "state_isotropic_rotor_inertia_kg_m2": 2.0e-46,
                "state_isotropic_rotor_inertia_definition": (
                    "trace_principal_moments_over_3"
                ),
            },
            "qrrho": {
                **grimme_qrrho_correction_hartree(
                    corrections["rrho"],
                    [100.0, 200.0, 300.0],
                    298.15,
                    100.0,
                    4.0,
                    2.0e-46,
                    1.0,
                ),
                "parameter_source_status": "paper_inferred_not_explicit",
                "parameter_source_citation": "ORCA 6 manual; Grimme 2012",
                "parameter_source_locator": "DOI 10.1002/chem.201200497",
            },
            "thermal_corrections_g_minus_e_hartree": corrections,
            "frequency_artifact_npz": str(npz_path),
            "frequency_artifact_npz_sha256": file_sha256(npz_path),
            "software_versions": software_versions,
            "device": device,
            "project_displaced_geometries_evaluated": False,
            "backend_internal_displaced_components_evaluated": bool(
                internal_components
            ),
            "separate_solvation_free_energy_added": False,
        }
        payload["thermochemistry_json_path"] = str(state_json_path)
        _write_json(state_json_path, payload)
        return state_json_path, payload

    def correction_pair(rrho_value: float) -> Dict[str, float]:
        qrrho = grimme_qrrho_correction_hartree(
            rrho_value, [100.0, 200.0, 300.0], 298.15, 100.0, 4.0, 2.0e-46, 1.0
        )["qrrho_g_minus_e_hartree"]
        return {"rrho": rrho_value, "qrrho": float(qrrho)}

    reference_corrections = correction_pair(0.010)
    target_corrections = correction_pair(0.020)
    reference_state_path, reference_thermal = make_state(
        "reference_q", reference_state, reference_geometry, reference_corrections
    )
    target_state_path, target_thermal = make_state(
        "reduction_q_minus_1", target_state, target_geometry, target_corrections
    )

    reactions: Dict[str, float] = {}
    aliases: Dict[str, float] = {}
    components: Dict[str, Dict[str, float]] = {}
    for model in ("rrho", "qrrho"):
        reference_g = reference_high + reference_corrections[model]
        target_g = target_high + target_corrections[model]
        delta_g = (target_g - reference_g) * HARTREE2EV
        reactions[model] = delta_g
        aliases[model] = -delta_g
        components[model] = {
            "reference_gibbs_hartree": reference_g,
            "target_gibbs_hartree": target_g,
        }

    profile_applicability: Dict[str, Any] = {
        "phase": "implicit_solution",
        "temperature_K": 298.15,
        "pressure_Pa": 101325.0,
        "solvent_models": ["pcm"],
        "solvent_identity": "unit-test EC-like dielectric",
        "electrolyte_context": "unit-test molecular cluster",
        "pcm_method": "IEF-PCM",
        "pcm_eps": 18.5,
        "pcm_lebedev_order": 29,
        "cavity_definition": "unit-test PySCF default PCM radii and scales",
        "standard_state": "1_mol_L",
    }
    if thermal_phase == "smd":
        profile_applicability = {
            "phase": "implicit_solution",
            "temperature_K": 298.15,
            "pressure_Pa": 101325.0,
            "solvent_models": ["smd"],
            "solvent_identity": "ethylene carbonate",
            "electrolyte_context": "unit-test molecular cluster",
            "smd_solvent_name": "ethylene carbonate",
            "smd_descriptors": phase_settings["smd_descriptors"],
            "smd_lebedev_order": 29,
            "cavity_definition": "unit-test PySCF default SMD radii and scales",
            "standard_state": "1_mol_L",
        }

    reference_profile = {
        "schema_version": "redox-reference-electrode-profile-v1",
        "profile_id": "validator-unit-reference",
        "calibration_mode": "absolute_reference_electrode_potential",
        "electron_count": 1,
        "reference_electrode": {
            "label": "unit reference",
            "absolute_potential_V": 4.0,
            "potential_zero": "electron_at_rest_in_vacuum",
        },
        "applicability": profile_applicability,
        "thermal_qrrho": qrrho_settings,
        "provenance": {
            "citation": "unit citation",
            "locator": "unit locator",
            "value_origin": "unit fixture",
        },
    }
    reference_profile_path = (tmp_path / "profiles" / "reference.json").resolve()
    _write_json(reference_profile_path, reference_profile)
    calibration = (
        None
        if thermal_phase == "gas"
        else calibrate_reaction_delta_g(
            reactions, direction=DIRECTION, profile=reference_profile
        )
    )
    is_solution = thermal_phase in {"pcm", "smd"}
    internal_components = ["smd_cds"] if thermal_phase == "smd" else []

    stage5 = {
        "schema_version": 2,
        "stage": "stage5_direct_solution_thermochemistry",
        "tag": TAG,
        "status": "success",
        "direction": DIRECTION,
        "input_frontier_json": str(frontier_path),
        "input_frontier_json_sha256": frontier_sha,
        "input_adiabatic_json": str(stage4_path.resolve()),
        "input_adiabatic_json_sha256": file_sha256(stage4_path),
        "reference_geometry_sha256": reference_geometry,
        "target_geometry_sha256": target_geometry,
        "thermal_model": "both",
        "thermal_phase": thermal_phase,
        "hessian_mode": "mf_hessian_backend_component_fd_allowed",
        "hessian_policy_id": "bench_mf_hessian_internal_component_fd_v3",
        "temperature_K": 298.15,
        "pressure_Pa": 101325.0,
        "frequency_scale_factor": 1.0,
        "max_center_gradient_au": 3.0e-4,
        "max_hessian_antisymmetry": 1.0e-5,
        "thermal_qrrho": qrrho_settings,
        "project_numerical_hessian_allowed": False,
        "backend_internal_component_finite_difference_allowed": True,
        "phase": "implicit_solution" if is_solution else "gas",
        "reaction_definition": "target_minus_reference",
        "reaction_delta_g_eV_by_model": reactions,
        "reduction_free_energy_affinity_eV_by_model": aliases,
        "state_gibbs_components": components,
        "high_level_reference_energy_hartree": reference_high,
        "high_level_target_energy_hartree": target_high,
        "high_level_method_signature": high_signature,
        "reference_thermal_signature": thermal_signature,
        "target_thermal_signature": thermal_signature,
        "reference_state_artifact_id": reference_thermal["artifact_id"],
        "target_state_artifact_id": target_thermal["artifact_id"],
        "reference_state_thermochemistry_json": str(reference_state_path),
        "reference_state_thermochemistry_json_sha256": file_sha256(reference_state_path),
        "target_state_thermochemistry_json": str(target_state_path),
        "target_state_thermochemistry_json_sha256": file_sha256(target_state_path),
        "standard_state": {"reaction_correction_eV": 0.0},
        "corrections": {
            "frequency_hessian_computed": True,
            "rrho_available": True,
            "qrrho_applied": True,
            "conformer_ensemble_applied": False,
            "standard_state_correction_applied": is_solution,
            "reference_electrode_correction_applied": is_solution,
        },
        "backend_internal_finite_difference_by_state": {
            "reference": {
                "used": bool(internal_components),
                "components": internal_components,
            },
            "target": {
                "used": bool(internal_components),
                "components": internal_components,
            },
        },
        "gas_phase_energy_used": not is_solution,
        "separate_solvation_free_energy_added": False,
        "input_reference_profile_json": str(reference_profile_path),
        "input_reference_profile_json_sha256": file_sha256(reference_profile_path),
        "reference_profile_signature": reference_profile_signature(reference_profile),
        "reference_profile": reference_profile,
        "reference_profile_usage": (
            "thermal_qrrho_provenance_and_solution_electrode_calibration"
            if is_solution
            else "thermal_qrrho_and_provenance_only_no_gas_phase_calibration"
        ),
        "electrode_potential_V_by_model": (
            calibration["electrode_potential_V_by_model"]
            if calibration is not None
            else None
        ),
        "electrode_potential_V": None,
        "electrode_potential_scalar_model": None,
        "reference_electrode_calibration": calibration,
        "reported_scope": (
            "direct_solution_reaction_free_energy_and_profile_calibrated_"
            "electrode_potential_no_conformer_ensemble"
            if is_solution
            else "gas_phase_free_energy_only"
        ),
        "software_versions": software_versions,
        "device": device,
    }
    _write_json(stage5_path, stage5)
    return {
        "results_root": results_root,
        "stage5_path": stage5_path,
        "stage5": stage5,
        "target_state_path": target_state_path,
        "target_state": target_thermal,
        "target_npz_path": Path(target_thermal["frequency_artifact_npz"]),
    }


@pytest.mark.unit
@pytest.mark.parametrize("thermal_phase", ["gas", "pcm", "smd"])
def test_schema_v2_validator_accepts_linked_known_good_fixture(
    tmp_path: Path, thermal_phase: str
) -> None:
    fixture = _fixture(tmp_path, thermal_phase)
    report = validate_tag(fixture["results_root"], TAG, DIRECTION)
    assert report["status"] == "valid", report["errors"]
    assert report["errors"] == []


@pytest.mark.unit
def test_frequency_validator_rejects_rotor_type_inconsistent_with_moments() -> None:
    state = {
        "frequencies_cm1": [100.0, 200.0, 300.0, 400.0],
        "rotational_data": {
            "masses_amu": [16.0, 12.0, 16.0],
            "rotor_type": "linear",
            "principal_moments_kg_m2": [1.0e-46, 2.0e-46, 3.0e-46],
            "state_isotropic_rotor_inertia_kg_m2": 2.0e-46,
            "state_isotropic_rotor_inertia_definition": (
                "trace_principal_moments_over_3"
            ),
        },
    }
    errors: list[str] = []

    _validate_frequency_contract(state, "fixture", errors)

    assert any("rotor_type disagrees" in error for error in errors)


@pytest.mark.unit
@pytest.mark.parametrize(
    "mismatch",
    [
        "tag",
        "frontier_sha",
        "stage4_geometry",
        "stage4_method",
        "state_spin",
        "npz_sha",
        "frequency_sign",
        "frequency_mode_count",
        "reaction_component",
        "alias_sign",
    ],
)
def test_schema_v2_validator_rejects_linkage_and_numeric_mismatches(
    tmp_path: Path, mismatch: str
) -> None:
    fixture = _fixture(tmp_path)
    stage5 = fixture["stage5"]
    target_state = fixture["target_state"]

    if mismatch == "tag":
        stage5["tag"] = "different-tag"
    elif mismatch == "frontier_sha":
        stage5["input_frontier_json_sha256"] = "0" * 64
    elif mismatch == "stage4_geometry":
        stage5["target_geometry_sha256"] = "different-geometry"
    elif mismatch == "stage4_method":
        stage5["high_level_method_signature"] = "0" * 64
    elif mismatch == "state_spin":
        target_state["state"]["spin"] = 3
    elif mismatch == "npz_sha":
        fixture["target_npz_path"].write_bytes(b"tampered")
    elif mismatch == "frequency_sign":
        target_state["frequencies_cm1"][0] = -10.0
    elif mismatch == "frequency_mode_count":
        target_state["frequencies_cm1"].pop()
    elif mismatch == "reaction_component":
        stage5["state_gibbs_components"]["rrho"]["target_gibbs_hartree"] += 0.01
    elif mismatch == "alias_sign":
        stage5["reduction_free_energy_affinity_eV_by_model"]["rrho"] *= -1.0
    else:  # pragma: no cover - parametrization is exhaustive
        raise AssertionError(mismatch)

    if mismatch in {"state_spin", "frequency_sign", "frequency_mode_count"}:
        _write_json(fixture["target_state_path"], target_state)
        stage5["target_state_thermochemistry_json_sha256"] = file_sha256(
            fixture["target_state_path"]
        )
    _write_json(fixture["stage5_path"], stage5)

    report = validate_tag(fixture["results_root"], TAG, DIRECTION)
    assert report["status"] == "invalid"
    assert report["errors"]


@pytest.mark.unit
def test_schema_v2_validator_reports_malformed_state_json_instead_of_crashing(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    fixture["target_state_path"].write_text("{not-json", encoding="utf-8")
    fixture["stage5"]["target_state_thermochemistry_json_sha256"] = file_sha256(
        fixture["target_state_path"]
    )
    _write_json(fixture["stage5_path"], fixture["stage5"])

    report = validate_tag(fixture["results_root"], TAG, DIRECTION)
    assert report["status"] == "invalid"
    assert any("invalid stage5 reduction_q_minus_1 thermochemistry JSON" in error for error in report["errors"])


@pytest.mark.unit
def test_schema_v2_validator_rejects_cpu_stage5(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    fixture["stage5"]["device"] = "cpu"
    _write_json(fixture["stage5_path"], fixture["stage5"])

    report = validate_tag(fixture["results_root"], TAG, DIRECTION)
    assert report["status"] == "invalid"
    assert any("stage5 device must be gpu" in error for error in report["errors"])


@pytest.mark.unit
def test_schema_v2_validator_rejects_cpu_state_artifact(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    fixture["target_state"]["device"] = "cpu"
    _write_json(fixture["target_state_path"], fixture["target_state"])
    fixture["stage5"]["target_state_thermochemistry_json_sha256"] = file_sha256(
        fixture["target_state_path"]
    )
    _write_json(fixture["stage5_path"], fixture["stage5"])

    report = validate_tag(fixture["results_root"], TAG, DIRECTION)
    assert report["status"] == "invalid"
    assert any("device must be gpu" in error for error in report["errors"])


@pytest.mark.unit
def test_schema_v2_validator_rejects_old_gpu4pyscf_version(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    fixture["stage5"]["software_versions"]["gpu4pyscf"]["version"] = "1.3.0"
    _write_json(fixture["stage5_path"], fixture["stage5"])

    report = validate_tag(fixture["results_root"], TAG, DIRECTION)
    assert report["status"] == "invalid"
    assert any("gpu4pyscf version must be >= 1.3.1" in error for error in report["errors"])


@pytest.mark.unit
def test_schema_v2_validator_rejects_missing_hessian_provenance(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    fixture["target_state"].pop("hessian")
    _write_json(fixture["target_state_path"], fixture["target_state"])
    fixture["stage5"]["target_state_thermochemistry_json_sha256"] = file_sha256(
        fixture["target_state_path"]
    )
    _write_json(fixture["stage5_path"], fixture["stage5"])

    report = validate_tag(fixture["results_root"], TAG, DIRECTION)
    assert report["status"] == "invalid"
    assert any("hessian provenance is not an object" in error for error in report["errors"])


@pytest.mark.unit
def test_schema_v2_validator_rejects_unrecorded_d3_internal_component(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    fixture["target_state"]["method"]["xc"] = "wb97x-d3bj"
    # D3 is permitted only as a named GPU4PySCF-internal component. Leaving
    # the old no-dispersion provenance behind must therefore fail closed.
    _write_json(fixture["target_state_path"], fixture["target_state"])
    fixture["stage5"]["target_state_thermochemistry_json_sha256"] = file_sha256(
        fixture["target_state_path"]
    )
    _write_json(fixture["stage5_path"], fixture["stage5"])

    report = validate_tag(fixture["results_root"], TAG, DIRECTION)
    assert report["status"] == "invalid"
    assert any(
        "backend-internal FD component list mismatch" in error
        for error in report["errors"]
    )


@pytest.mark.unit
def test_schema_v2_validator_rejects_d4_outside_audited_allowlist(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    fixture["target_state"]["method"]["xc"] = "wb97x-d4"
    _write_json(fixture["target_state_path"], fixture["target_state"])
    fixture["stage5"]["target_state_thermochemistry_json_sha256"] = file_sha256(
        fixture["target_state_path"]
    )
    _write_json(fixture["stage5_path"], fixture["stage5"])

    report = validate_tag(fixture["results_root"], TAG, DIRECTION)
    assert report["status"] == "invalid"
    assert any("D4 dispersion is outside" in error for error in report["errors"])


@pytest.mark.unit
def test_schema_v2_validator_rejects_reference_profile_qrrho_mismatch(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    fixture["stage5"]["thermal_qrrho"] = {
        **fixture["stage5"]["thermal_qrrho"],
        "source_citation": "different source",
    }
    _write_json(fixture["stage5_path"], fixture["stage5"])

    report = validate_tag(fixture["results_root"], TAG, DIRECTION)
    assert report["status"] == "invalid"
    assert any(
        "thermal_qrrho differs from the required reference profile" in error
        for error in report["errors"]
    )
