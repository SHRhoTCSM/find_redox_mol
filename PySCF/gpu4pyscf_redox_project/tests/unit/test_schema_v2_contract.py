from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import pytest

import run_redox_pipeline_v2 as driver_v2
import stage3_fixed_geometry_redox as stage3_v2
import stage4_adiabatic_relaxation as stage4_v2
import stage5_direct_solution_thermochemistry as stage5_v2
from redox_frequency import (
    HESSIAN_CAPABILITY_POLICY,
    _dispersion_family,
    _dispersion_is_active,
)
from redox_reference import (
    calibrate_reaction_delta_g,
    validate_reference_profile,
)
from redox_thermo import grimme_qrrho_correction_hartree


@pytest.mark.unit
def test_v2_driver_uses_only_canonical_stage_scripts() -> None:
    assert driver_v2.STAGE_SCRIPTS[3].name == "stage3_fixed_geometry_redox.py"
    assert driver_v2.STAGE_SCRIPTS[4].name == "stage4_adiabatic_relaxation.py"
    assert driver_v2.STAGE_SCRIPTS[5].name == "stage5_direct_solution_thermochemistry.py"
    assert "vertical" not in str(driver_v2.STAGE_SCRIPTS[3])
    assert "stage5_adiabatic" not in str(driver_v2.STAGE_SCRIPTS[4])


@pytest.mark.unit
def test_v2_direction_and_thermal_choices_are_explicit() -> None:
    for parser in (stage3_v2.build_parser(), stage4_v2.build_parser()):
        direction = next(
            action for action in parser._actions if "--direction" in action.option_strings
        )
        assert direction.required is True
        assert set(direction.choices) == {"reduction", "oxidation"}

    parser = stage5_v2.build_parser()
    thermal = next(action for action in parser._actions if "--thermal-model" in action.option_strings)
    thermal_phase = next(
        action for action in parser._actions if "--thermal-phase" in action.option_strings
    )
    reference = next(
        action
        for action in parser._actions
        if "--reference-profile-json" in action.option_strings
    )
    assert thermal.required is True
    assert set(thermal.choices) == {"rrho", "qrrho", "both"}
    assert thermal_phase.required is True
    assert set(thermal_phase.choices) == {"gas", "pcm", "smd"}
    assert reference.required is True
    assert not any(
        "--hessian-mode" in action.option_strings for action in parser._actions
    )
    assert not any(
        "--finite-difference-step-bohr" in action.option_strings
        for action in parser._actions
    )


@pytest.mark.unit
def test_safe_direction_policy_and_v2_paths() -> None:
    assert driver_v2._directions("safe", 1) == ["reduction"]
    assert driver_v2._directions("safe", -1) == ["oxidation"]
    assert driver_v2._directions("safe", 0) == ["reduction", "oxidation"]
    paths = driver_v2.stage_paths(Path("results_v2"), "case", "oxidation")
    assert paths[3] == Path("results_v2/stage3/oxidation/json/case.fixed_geometry_oxidation.json")
    assert paths[4] == Path("results_v2/stage4/oxidation/json/case.adiabatic_oxidation.json")
    assert paths[5] == Path("results_v2/stage5/oxidation/json/case.direct_solution_oxidation.json")


@pytest.mark.unit
def test_grimme_qrrho_records_all_convention_parameters() -> None:
    result = grimme_qrrho_correction_hartree(
        0.02,
        [50.0, 100.0, 1000.0],
        temperature_K=298.15,
        reference_frequency_cm1=100.0,
        alpha=4.0,
        state_isotropic_rotor_inertia_kg_m2=2.0e-46,
        numerical_frequency_cutoff_cm1=1.0,
    )
    assert result["model"] == "orca6_grimme_entropy_interpolation"
    assert result["implementation_id"] == "project_grimme_entropy_postprocessor_v1"
    assert result["reference_frequency_cm1"] == 100.0
    assert result["alpha"] == 4.0
    assert result["state_isotropic_rotor_inertia_kg_m2"] == 2.0e-46
    assert result["rotor_inertia_definition"] == "trace_principal_moments_over_3"
    assert result["numerical_frequency_cutoff_cm1"] == 1.0
    assert len(result["mode_records"]) == 3
    assert math.isfinite(result["qrrho_g_minus_e_hartree"])


@pytest.mark.unit
def test_grimme_qrrho_keeps_cutoff_distinct_from_reference_frequency() -> None:
    result = grimme_qrrho_correction_hartree(
        0.02,
        [0.5, 50.0, 100.0],
        temperature_K=298.15,
        reference_frequency_cm1=100.0,
        alpha=4.0,
        state_isotropic_rotor_inertia_kg_m2=2.0e-46,
        numerical_frequency_cutoff_cm1=1.0,
    )
    assert [record["frequency_cm1"] for record in result["excluded_mode_records"]] == [0.5]
    assert [record["frequency_cm1"] for record in result["mode_records"]] == [50.0, 100.0]


@pytest.mark.unit
def test_grimme_qrrho_single_mode_known_answer() -> None:
    """Numerical oracle for the published entropy-interpolation equation."""
    rrho_base = 0.02
    result = grimme_qrrho_correction_hartree(
        rrho_base,
        [100.0],
        temperature_K=298.15,
        reference_frequency_cm1=100.0,
        alpha=4.0,
        state_isotropic_rotor_inertia_kg_m2=1.0e-44,
        numerical_frequency_cutoff_cm1=1.0,
    )
    mode = result["mode_records"][0]
    assert math.isclose(mode["harmonic_entropy_over_kB"], 1.7382800244955983, abs_tol=1e-12)
    assert math.isclose(mode["free_rotor_entropy_over_kB"], 1.436541582527682, abs_tol=1e-12)
    assert math.isclose(mode["weight_harmonic"], 0.5, abs_tol=1e-15)
    assert math.isclose(
        result["qrrho_g_minus_e_hartree"] - rrho_base,
        0.0001424484354258416,
        rel_tol=0.0,
        abs_tol=1e-15,
    )


@pytest.mark.unit
def test_state_cache_identity_includes_state_and_npz_checksum(tmp_path: Path) -> None:
    state_json = tmp_path / "state.json"
    artifact = tmp_path / "frequency.npz"
    artifact.write_bytes(b"immutable-frequency-artifact")
    state = {"charge": 0, "spin": 0}
    method = {
        "xc": "b3lyp",
        "basis": "6-311++G(d,p)",
        "solvent_model": "pcm",
    }
    finite_tensor_evidence = {
        "finite": True,
        "observed_shape": [1, 1, 3, 3],
    }
    result = {
        "schema_version": 2,
        "stage": "stage5_direct_solution_state_thermochemistry",
        "status": "success",
        "artifact_id": "artifact-id",
        "tag": "case",
        "state_label": "reference_q",
        "state": state,
        "phase": "implicit_solution",
        "thermal_phase": "pcm",
        "geometry_sha256": "geometry-hash",
        "method": method,
        "method_signature": "method-signature",
        "thermal_signature": "thermal-signature",
        "device": "gpu",
        "software_versions": stage5_v2.software_versions(),
        "thermal_protocol": {"thermal_model": "rrho"},
        "hessian": {
            "mode": "mf_hessian_backend_component_fd_allowed",
            "hessian_api": "mf.Hessian().kernel",
            "thermal_phase": "pcm",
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
            "backend_internal_finite_difference": False,
            "backend_internal_fd_components": [],
            "backend_internal_fd_displacements_bohr": {},
            "component_provenance": {
                "electronic_and_nuclear": {
                    "evaluation": "gpu4pyscf_backend_hessian",
                    "finite_difference": False,
                },
                "pcm_electrostatic_response": {
                    "evaluation": "gpu4pyscf_backend_hessian",
                    "finite_difference": False,
                    "backend_inclusion_evidence": {
                        "de_solute": finite_tensor_evidence,
                        "de_solvent": finite_tensor_evidence,
                    },
                },
            },
            "solvent_hessian_assembly_evidence": {
                "components": ["de_solute", "de_solvent"],
                "relative_residual": 0.0,
                "maximum_relative_residual": 1.0e-10,
                "reconstructs_returned_hessian": True,
            },
            "finite_difference_fallback_allowed": False,
            "capability_policy": HESSIAN_CAPABILITY_POLICY,
        },
        "project_displaced_geometries_evaluated": False,
        "backend_internal_displaced_components_evaluated": False,
        "separate_solvation_free_energy_added": False,
        "thermochemistry_json_path": str(state_json.resolve()),
        "frequency_artifact_npz": str(artifact.resolve()),
        "frequency_artifact_npz_sha256": stage5_v2.file_sha256(artifact),
    }
    kwargs = {
        "artifact_id": "artifact-id",
        "tag": "case",
        "state_label": "reference_q",
        "state": state,
        "geometry_hash": "geometry-hash",
        "method_signature": "method-signature",
        "thermal_signature": "thermal-signature",
        "thermal_phase": "pcm",
        "device": "gpu",
        "state_json_path": state_json,
        "artifact_path": artifact,
    }
    assert stage5_v2._cached_state_is_valid(result, **kwargs)
    assert not stage5_v2._cached_state_is_valid(
        result, **{**kwargs, "state": {"charge": -1, "spin": 1}}
    )
    artifact.write_bytes(b"corrupted")
    assert not stage5_v2._cached_state_is_valid(result, **kwargs)


@pytest.mark.unit
def test_phase_aware_source_has_no_project_numerical_hessian() -> None:
    source = Path(stage5_v2.__file__).read_text(encoding="utf-8")
    assert '"separate_solvation_free_energy_added": False' in source
    assert '"project_numerical_hessian_allowed": False' in source
    assert 'if thermal_phase != "gas"' in source
    frequency_source = (
        Path(stage5_v2.__file__).with_name("redox_frequency.py").read_text(
            encoding="utf-8"
        )
    )
    assert "def finite_difference_hessian" not in frequency_source


@pytest.mark.unit
def test_hessian_policy_recognizes_known_dispersion_and_fails_closed_on_unknown() -> None:
    class NoDispersion:
        disp = None

        @staticmethod
        def do_disp() -> bool:
            return False

    class D3BJ:
        disp = "d3bj"

        @staticmethod
        def do_disp() -> bool:
            return True

    class Unknown:
        disp = None

        @staticmethod
        def do_disp() -> bool:
            raise RuntimeError("unknown backend")

    class D4:
        disp = "d4"

        @staticmethod
        def do_disp() -> bool:
            return True

    assert _dispersion_is_active(NoDispersion()) is False
    assert _dispersion_is_active(D3BJ()) is True
    assert _dispersion_family(D3BJ()) == "d3"
    assert _dispersion_family(D4()) == "d4"
    assert "d4_dispersion" not in HESSIAN_CAPABILITY_POLICY[
        "allowed_backend_internal_fd_components"
    ]
    assert _dispersion_is_active(Unknown()) is True
    assert _dispersion_family(Unknown()) == "unknown"


def _reference_profile() -> dict:
    return {
        "schema_version": "redox-reference-electrode-profile-v1",
        "profile_id": "unit-reference",
        "calibration_mode": "absolute_reference_electrode_potential",
        "electron_count": 1,
        "reference_electrode": {
            "label": "unit electrode",
            "absolute_potential_V": 4.0,
            "potential_zero": "electron_at_rest_in_vacuum",
        },
        "applicability": {
            "phase": "implicit_solution",
            "temperature_K": 298.15,
            "pressure_Pa": 101325.0,
            "solvent_models": ["pcm"],
            "solvent_identity": "unit solvent",
            "electrolyte_context": "unit electrolyte",
            "pcm_method": "IEF-PCM",
            "pcm_eps": 18.5,
            "pcm_lebedev_order": 29,
            "cavity_definition": "unit test cavity",
            "standard_state": "1_mol_L",
        },
        "thermal_qrrho": {
            "variant": "orca6_grimme_entropy_interpolation",
            "reference_frequency_cm1": 100.0,
            "alpha": 4.0,
            "numerical_frequency_cutoff_cm1": 1.0,
            "frequency_scale_factor": 1.0,
            "rotor_inertia": "state_isotropic_trace_principal_moments_over_3",
            "source_status": "paper_inferred_not_explicit",
            "source_citation": "ORCA 6 manual; Grimme 2012",
            "source_locator": "DOI 10.1002/chem.201200497",
        },
        "provenance": {
            "citation": "unit citation",
            "locator": "unit locator",
            "value_origin": "unit test",
        },
    }


@pytest.mark.unit
def test_reference_profile_and_direction_sign_equations() -> None:
    profile = validate_reference_profile(
        _reference_profile(),
        temperature_K=298.15,
        pressure_Pa=101325.0,
        solvent_model="pcm",
        pcm_method="IEF-PCM",
        pcm_eps=18.5,
        pcm_lebedev_order=29,
    )
    reduction = calibrate_reaction_delta_g(
        {"qrrho": -2.0}, direction="reduction", profile=profile
    )
    oxidation = calibrate_reaction_delta_g(
        {"qrrho": 6.0}, direction="oxidation", profile=profile
    )
    assert reduction["candidate_absolute_potential_V_by_model"]["qrrho"] == 2.0
    assert reduction["electrode_potential_V_by_model"]["qrrho"] == -2.0
    assert oxidation["candidate_absolute_potential_V_by_model"]["qrrho"] == 6.0
    assert oxidation["electrode_potential_V_by_model"]["qrrho"] == 2.0


@pytest.mark.unit
def test_shipped_li_reference_profile_subtracts_positive_1p4_volts() -> None:
    profile_path = (
        Path(stage5_v2.__file__).resolve().parents[1]
        / "profiles"
        / "reference_electrode.LiEC_PCM_33p6_vacuum1p4V.json"
    )
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    assert profile["reference_electrode"]["absolute_potential_V"] == 1.4

    calibrated = calibrate_reaction_delta_g(
        {"electronic": -2.0}, direction="reduction", profile=profile
    )
    assert calibrated["candidate_absolute_potential_V_by_model"]["electronic"] == 2.0
    assert calibrated["electrode_potential_V_by_model"]["electronic"] == pytest.approx(0.6)


@pytest.mark.unit
def test_reference_profile_has_phase_conditional_pcm_smd_and_gas_validation() -> None:
    pcm = _reference_profile()
    with pytest.raises(ValueError, match="requires method, epsilon"):
        validate_reference_profile(
            pcm,
            phase="implicit_solution",
            solvent_model="pcm",
        )
    # Gas thermochemistry still consumes T/P and qRRHO provenance, but its
    # Hamiltonian is intentionally not matched to solution solvent fields.
    gas_loaded = validate_reference_profile(
        pcm,
        temperature_K=298.15,
        pressure_Pa=101325.0,
        phase="gas",
        solvent_model="smd",
    )
    assert gas_loaded["applicability"]["solvent_models"] == ["pcm"]

    smd = deepcopy(pcm)
    smd["profile_id"] = "unit-smd-reference"
    smd["applicability"].pop("pcm_method")
    smd["applicability"].pop("pcm_eps")
    smd["applicability"].pop("pcm_lebedev_order")
    smd["applicability"].update(
        {
            "solvent_models": ["smd"],
            "smd_solvent_name": "ethylene carbonate",
            "smd_descriptors": [1.415, 1.415, 0.0, 0.735, 20.2, 18.5, 0.0, 0.0],
            "smd_lebedev_order": 29,
        }
    )
    normalized = validate_reference_profile(
        smd,
        phase="implicit_solution",
        solvent_model="smd",
        smd_solvent_name="ethylene carbonate",
        smd_descriptors=[1.415, 1.415, 0.0, 0.735, 20.2, 18.5, 0.0, 0.0],
        smd_lebedev_order=29,
    )
    assert normalized["applicability"]["smd_descriptors"][5] == 18.5
    with pytest.raises(ValueError, match="SMD descriptors"):
        validate_reference_profile(
            smd,
            phase="implicit_solution",
            solvent_model="smd",
            smd_solvent_name="ethylene carbonate",
            smd_descriptors=[1.415, 1.415, 0.0, 0.735, 20.2, 20.0, 0.0, 0.0],
            smd_lebedev_order=29,
        )


@pytest.mark.unit
def test_reference_profile_rejects_missing_value_and_manual_qrrho_inertia() -> None:
    missing_value = _reference_profile()
    missing_value["reference_electrode"]["absolute_potential_V"] = None
    with pytest.raises(ValueError):
        validate_reference_profile(missing_value)
    manual_inertia = _reference_profile()
    manual_inertia["thermal_qrrho"]["rotor_inertia"] = "fixed_1e-44"
    with pytest.raises(ValueError):
        validate_reference_profile(manual_inertia)
    template = _reference_profile()
    template["profile_id"] = "INVALID_TEMPLATE_FILLED_ONLY_NUMBER"
    with pytest.raises(ValueError):
        validate_reference_profile(template)


@pytest.mark.unit
def test_qrrho_sensitivity_requires_an_explicit_profile_status() -> None:
    sensitivity = _reference_profile()
    sensitivity["thermal_qrrho"]["reference_frequency_cm1"] = 50.0
    with pytest.raises(ValueError):
        validate_reference_profile(sensitivity)
    sensitivity["thermal_qrrho"]["source_status"] = "project_sensitivity"
    normalized = validate_reference_profile(sensitivity)
    assert normalized["thermal_qrrho"]["reference_frequency_cm1"] == 50.0
