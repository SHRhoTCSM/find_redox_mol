from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import scf_recovery
import stage4_adiabatic_relaxation as stage4


class _FakeMol:
    def __init__(
        self,
        *,
        spin: int,
        nelec: tuple[int, int],
        coords: np.ndarray | None = None,
    ) -> None:
        self.natm = 2
        self.charge = 0
        self.spin = spin
        self.nelec = nelec
        self._coords = np.asarray(
            coords if coords is not None else [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=float,
        )

    @staticmethod
    def atom_symbol(index: int) -> str:
        return ("H", "H")[index]

    def atom_coords(self) -> np.ndarray:
        return np.asarray(self._coords)

    @staticmethod
    def intor_symmetric(name: str) -> np.ndarray:
        assert name == "int1e_ovlp"
        return np.eye(2)


@pytest.mark.unit
def test_gpu_recovery_defaults_to_huckel_and_never_selects_plain_sap() -> None:
    assert scf_recovery.FRESH_GUESS_CANDIDATES == ("atom", "huckel")
    assert "huckel" in scf_recovery.SUPPORTED_FRESH_GUESSES
    assert "vsap" in scf_recovery.SUPPORTED_FRESH_GUESSES
    assert "sap" not in scf_recovery.SUPPORTED_FRESH_GUESSES


class _FakeGuessMF:
    init_guess_by_atom = staticmethod(lambda *args, **kwargs: None)
    init_guess_by_huckel = staticmethod(lambda *args, **kwargs: None)
    init_guess_by_vsap = staticmethod(lambda *args, **kwargs: None)

    def __init__(self, density: np.ndarray | None = None, error: Exception | None = None):
        self._density = np.eye(2) if density is None else np.asarray(density)
        self._error = error

    def get_init_guess(self, mol, *, key):
        if self._error is not None:
            raise self._error
        return np.asarray(self._density)


@pytest.mark.unit
def test_fresh_huckel_density_is_materialized_before_stage4_scf() -> None:
    density, provenance = stage4._build_fresh_initial_density(
        _FakeGuessMF(), object(), "huckel", phase="geometry_evaluation"
    )

    assert np.array_equal(density, np.eye(2))
    assert provenance["initial_guess"] == "huckel"
    assert provenance["scf_phase"] == "geometry_evaluation"
    assert provenance["production_cleanup_required"] is True


@pytest.mark.unit
def test_vsap_without_complete_backend_capability_fails_as_structured_scf() -> None:
    with pytest.raises(stage4.SCFConvergenceError) as caught:
        stage4._build_fresh_initial_density(
            _FakeGuessMF(), object(), "vsap", phase="geometry_evaluation"
        )

    assert caught.value.context["scf_phase"] == "geometry_evaluation"
    assert caught.value.context["initial_guess"] == "vsap"
    assert caught.value.attempts[0]["error_type"] == "SCFRecoveryCapabilityError"


@pytest.mark.unit
def test_guess_generation_failure_remains_classifiable_by_scf_handler() -> None:
    with pytest.raises(stage4.SCFConvergenceError) as caught:
        stage4._build_fresh_initial_density(
            _FakeGuessMF(error=AttributeError("backend guess failed")),
            object(),
            "huckel",
            phase="final_single_point",
        )

    assert caught.value.context["scf_phase"] == "final_single_point"
    assert caught.value.context["scf_recovery_strategy"] == (
        "fresh_density_guess:huckel"
    )
    assert caught.value.attempts[0]["error_type"] == "AttributeError"


class _FakeSeedMF:
    def __init__(self, density: np.ndarray) -> None:
        self.converged = False
        self._density = np.asarray(density)

    def make_rdm1(self) -> np.ndarray:
        return np.asarray(self._density)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("spin", "nelec", "density"),
    [
        (0, (1, 1), np.eye(2)),
        (2, (2, 0), np.stack([np.eye(2), np.zeros((2, 2))])),
    ],
)
def test_density_projection_preserves_restricted_and_uhf_electron_counts(
    monkeypatch: pytest.MonkeyPatch,
    spin: int,
    nelec: tuple[int, int],
    density: np.ndarray,
) -> None:
    source = _FakeMol(spin=spin, nelec=nelec)
    target = _FakeMol(spin=spin, nelec=nelec)
    monkeypatch.setattr(
        scf_recovery.addons,
        "project_dm_nr2nr",
        lambda source_mol, dm, target_mol: np.asarray(dm),
    )

    projected = scf_recovery.project_density_to_basis(source, density, target)

    assert projected.shape == density.shape
    assert scf_recovery.density_electron_counts(source, density) == pytest.approx(
        scf_recovery.density_electron_counts(target, projected)
    )


@pytest.mark.unit
def test_density_projection_rejects_changed_geometry_and_nonhermitian_density(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _FakeMol(spin=0, nelec=(1, 1))
    changed = _FakeMol(
        spin=0,
        nelec=(1, 1),
        coords=np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.1]]),
    )
    with pytest.raises(ValueError, match="identical atoms"):
        scf_recovery.project_density_to_basis(source, np.eye(2), changed)

    monkeypatch.setattr(
        scf_recovery.addons,
        "project_dm_nr2nr",
        lambda source_mol, dm, target_mol: np.asarray([[1.0, 1.0], [0.0, 1.0]]),
    )
    with pytest.raises(ValueError, match="Hermitian"):
        scf_recovery.project_density_to_basis(source, np.eye(2), source)


@pytest.mark.unit
def test_lower_basis_seed_preserves_production_xc_pcm_and_transfers_density_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target_mol = _FakeMol(spin=0, nelec=(1, 1))
    seed_mol = _FakeMol(spin=0, nelec=(1, 1))
    seed_mf = _FakeSeedMF(np.eye(2))
    calls: dict[str, Any] = {}
    production_settings = {
        "basis": "def2-tzvpp",
        "xc": "wb97x-v",
        "conv_tol": 1.0e-10,
        "density_fitting": True,
    }

    def fake_build_mol(
        elements,
        xyz_angstrom,
        *,
        charge,
        spin,
        basis,
        log_path,
    ):
        calls["build"] = {
            "elements": list(elements),
            "xyz_angstrom": np.asarray(xyz_angstrom),
            "charge": charge,
            "spin": spin,
            "basis": basis,
            "log_path": log_path,
        }
        return seed_mol

    def fake_make_mf(mol, **kwargs):
        calls["make_mf"] = {"mol": mol, **kwargs}
        return seed_mf

    def fake_run_scf(mf, *, retry_profile):
        calls["run_scf"] = {"mf": mf, "retry_profile": retry_profile}
        mf.converged = True
        return -11.25, {"converged": True, "attempts": [{"purpose": "default"}]}

    monkeypatch.setattr(
        scf_recovery.addons,
        "project_dm_nr2nr",
        lambda source_mol, dm, target: np.asarray(dm),
    )

    seed = scf_recovery.build_lower_basis_density_seed(
        elements=["H", "H"],
        xyz_angstrom=np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        charge=0,
        spin=0,
        seed_basis="def2-svp",
        target_basis="def2-tzvpp",
        target_mol=target_mol,
        production_settings=production_settings,
        device="gpu",
        solvent_model="pcm",
        pcm_method="C-PCM",
        pcm_eps=90.7,
        pcm_lebedev_order=29,
        log_path=tmp_path / "lower-basis.log",
        geometry_sha256="geometry-hash",
        build_mol_fn=fake_build_mol,
        make_mf_fn=fake_make_mf,
        run_scf_fn=fake_run_scf,
    )

    assert calls["run_scf"] == {"mf": seed_mf, "retry_profile": "standard"}
    make_call = calls["make_mf"]
    assert make_call["mol"] is seed_mol
    assert make_call["settings"] == {
        **production_settings,
        "basis": "def2-svp",
    }
    assert make_call["settings"]["xc"] == production_settings["xc"]
    assert make_call["device"] == "gpu"
    assert make_call["solvent_model"] == "pcm"
    assert make_call["pcm_method"] == "C-PCM"
    assert make_call["pcm_eps"] == pytest.approx(90.7)
    assert make_call["pcm_lebedev_order"] == 29
    assert np.array_equal(seed.density_matrix, np.eye(2))

    provenance = seed.provenance
    assert provenance["strategy"] == "lower_basis_density_projection"
    assert provenance["source_basis"] == "def2-svp"
    assert provenance["target_basis"] == "def2-tzvpp"
    assert provenance["source_geometry_sha256"] == "geometry-hash"
    assert provenance["source_electron_counts"] == pytest.approx([2.0])
    assert provenance["projected_electron_counts"] == pytest.approx([2.0])
    assert provenance["projection"] == "pyscf.scf.addons.project_dm_nr2nr"
    assert provenance["production_cleanup_required"] is True
    assert provenance["lower_basis_energy_accepted"] is False
    assert provenance["source_energy_hartree_diagnostic_only"] == pytest.approx(-11.25)
    assert "energy_hartree" not in provenance
    assert not hasattr(seed, "energy_hartree")
    assert production_settings["basis"] == "def2-tzvpp"


@pytest.mark.unit
def test_lower_basis_seed_rejects_projected_electron_count_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target_mol = _FakeMol(spin=0, nelec=(1, 1))
    seed_mol = _FakeMol(spin=0, nelec=(1, 1))
    seed_mf = _FakeSeedMF(np.eye(2))

    monkeypatch.setattr(
        scf_recovery.addons,
        "project_dm_nr2nr",
        lambda source_mol, dm, target: np.asarray(dm) * 0.9,
    )

    def fake_run_scf(mf, *, retry_profile):
        assert retry_profile == "standard"
        mf.converged = True
        return -3.0, {"converged": True}

    with pytest.raises(RuntimeError, match="does not preserve the source electron count"):
        scf_recovery.build_lower_basis_density_seed(
            elements=["H", "H"],
            xyz_angstrom=np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            charge=0,
            spin=0,
            seed_basis="def2-svp",
            target_basis="def2-tzvpp",
            target_mol=target_mol,
            production_settings={"basis": "def2-tzvpp", "xc": "wb97x-v"},
            device="gpu",
            solvent_model="pcm",
            pcm_method="C-PCM",
            pcm_eps=90.7,
            pcm_lebedev_order=29,
            log_path=tmp_path / "lower-basis.log",
            geometry_sha256="geometry-hash",
            build_mol_fn=lambda *args, **kwargs: seed_mol,
            make_mf_fn=lambda *args, **kwargs: seed_mf,
            run_scf_fn=fake_run_scf,
        )
