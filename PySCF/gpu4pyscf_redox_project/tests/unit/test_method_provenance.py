from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest

from redox_common import (
    EC_SMD_DESCRIPTORS,
    OPT_SETTINGS,
    require_execution_backend_match,
    require_software_versions_match,
    require_runtime_method_match,
    resolved_method_settings,
    settings_signature,
    software_versions,
    write_effective_method_log,
)


@pytest.mark.unit
def test_smd_descriptor_is_part_of_signature() -> None:
    first = resolved_method_settings(OPT_SETTINGS, solvent_model="smd", solvent_eps=18.5)
    second = resolved_method_settings(OPT_SETTINGS, solvent_model="smd", solvent_eps=20.0)
    assert first["smd_descriptors"][5] == 18.5
    assert first["smd_descriptors"][:5] == EC_SMD_DESCRIPTORS[:5]
    assert settings_signature(first) != settings_signature(second)


@pytest.mark.unit
def test_pcm_details_are_part_of_signature() -> None:
    first = resolved_method_settings(
        OPT_SETTINGS,
        solvent_model="pcm",
        pcm_method="IEF-PCM",
        pcm_eps=18.5,
        pcm_lebedev_order=29,
    )
    second = resolved_method_settings(
        OPT_SETTINGS,
        solvent_model="pcm",
        pcm_method="IEF-PCM",
        pcm_eps=18.5,
        pcm_lebedev_order=41,
    )
    assert first["pcm_eps"] == 18.5
    assert settings_signature(first) != settings_signature(second)


@pytest.mark.unit
def test_downstream_solvent_mismatch_is_rejected() -> None:
    stored = resolved_method_settings(OPT_SETTINGS, solvent_model="pcm", pcm_eps=18.5)
    with pytest.raises(RuntimeError, match="do not match"):
        require_runtime_method_match(
            stored,
            settings_signature(stored),
            solvent_model="smd",
            solvent_eps=18.5,
        )


@pytest.mark.unit
def test_matching_runtime_method_round_trips() -> None:
    stored = resolved_method_settings(OPT_SETTINGS, solvent_model="pcm", pcm_eps=20.0)
    resolved = require_runtime_method_match(
        stored,
        settings_signature(stored),
        solvent_model="pcm",
        solvent_eps=20.0,
    )
    assert resolved == stored


@pytest.mark.unit
def test_effective_method_is_written_to_calculation_log() -> None:
    stream = io.StringIO()
    mol = SimpleNamespace(charge=-1, spin=1, stdout=stream)
    method = resolved_method_settings(
        OPT_SETTINGS,
        solvent_model="pcm",
        pcm_method="IEF-PCM",
        pcm_eps=20.0,
        pcm_lebedev_order=29,
    )
    payload = write_effective_method_log(
        mol,
        method,
        device="cpu",
        scf_class="UKS",
        solvent_runtime={
            "attached": True,
            "class": "pyscf.solvent.pcm.PCM",
            "method": "IEF-PCM",
            "eps": 20.0,
            "lebedev_order": 29,
            "vdw_scale": 1.2,
            "r_probe": 0.0,
        },
    )

    logged = stream.getvalue()
    assert "REDOX_EFFECTIVE_METHOD_BEGIN" in logged
    assert payload["method_signature"] == settings_signature(method)
    assert f'"method_signature": "{settings_signature(method)}"' in logged
    assert '"solvent_model": "pcm"' in logged
    assert '"pcm_eps": 20.0' in logged
    assert payload["solvent_runtime"]["method"] == "IEF-PCM"
    assert '"vdw_scale": 1.2' in logged
    assert "pyscf" in payload["software_versions"]
    assert set(payload["software_versions"]["gpu4pyscf"]) == {
        "distribution",
        "version",
    }
    assert "software_versions" not in method


@pytest.mark.unit
def test_upstream_software_versions_are_a_separate_hard_gate() -> None:
    versions = software_versions()
    assert require_software_versions_match(versions, source="fixture") == versions
    with pytest.raises(RuntimeError, match="no software_versions provenance"):
        require_software_versions_match(None, source="legacy fixture")

    mismatched = json.loads(json.dumps(versions))
    mismatched["pyscf"]["version"] = "definitely-not-current"
    with pytest.raises(RuntimeError, match="Software versions differ"):
        require_software_versions_match(mismatched, source="fixture")


@pytest.mark.unit
def test_cpu_gpu_energy_reuse_is_rejected() -> None:
    assert require_execution_backend_match("gpu", "gpu", source="fixture") == "gpu"
    with pytest.raises(RuntimeError, match="Execution backend differs"):
        require_execution_backend_match("gpu", "cpu", source="fixture")
