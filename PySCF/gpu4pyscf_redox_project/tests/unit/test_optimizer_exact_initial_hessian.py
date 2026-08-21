from __future__ import annotations

import hashlib
import json
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

import redox_common
import stage1_optimize_reference_q as stage1
import stage4_adiabatic_relaxation as stage4


class _Mol:
    natm = 1
    charge = 0
    spin = 0

    def __init__(self) -> None:
        self.coordinates = np.asarray([[0.0, 0.0, 0.0]])

    @staticmethod
    def atom_symbol(index: int) -> str:
        assert index == 0
        return "He"

    def atom_coords(self, unit: str) -> np.ndarray:
        assert unit == "Angstrom"
        return self.coordinates.copy()


class _EnergyScanner:
    def __init__(self, mol: _Mol) -> None:
        self.mol = mol
        self.verbose = 0
        self.converged = True

    def nuc_grad_method(self):
        return SimpleNamespace(kernel=lambda: np.zeros((self.mol.natm, 3)))


class _MF:
    def __init__(self) -> None:
        self.mol = _Mol()
        self.converged = False
        self.scanner = _EnergyScanner(self.mol)

    def as_scanner(self) -> _EnergyScanner:
        return self.scanner


def _context(mf: _MF) -> dict:
    geometry_hash, _, _ = redox_common._runtime_geometry_identity(mf.mol)
    attempt_identity = "test-exact-hessian-attempt"
    return {
        "stage": "stage1_optimize_reference_q",
        "tag": "fixture",
        "state_label": "reference_q",
        "state": {"charge": 0, "spin": 0},
        "method_signature": "a" * 64,
        "starting_geometry_sha256": geometry_hash,
        "calculation_attempt_identity": attempt_identity,
        "calculation_attempt_token": hashlib.sha256(
            attempt_identity.encode("utf-8")
        ).hexdigest()[:16],
        "frequency_recovery": {
            "source": "validated_frequency_mode_displacement",
            "diagnostic_json_sha256": "b" * 64,
            "seed_xyz_sha256": "c" * 64,
            "parent_result_json_sha256": "d" * 64,
        },
    }


@pytest.mark.unit
def test_exact_initial_hessian_is_scf_gated_persisted_and_given_to_geometric(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import pyscf.geomopt.geometric_solver as geometric_solver

    mf = _MF()
    events: list[str] = []
    hessian = np.asarray([[[[2.5, 0.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, 4.5]]]])

    def fake_run_scf(owner, **kwargs):
        events.append("scf")
        owner.converged = True
        return -2.0, {
            "converged": True,
            "solver": kwargs["solver"],
            "attempts": [{"attempt": 1, "converged": True}],
        }

    def fake_hessian(owner):
        assert owner.converged is True
        events.append("hessian")
        return hessian, {
            "backend": {"thermal_phase": "pcm", "dispersion_family": "d3"},
            "validation": {"relative_antisymmetry_before_symmetrization": 0.0},
        }

    optimized = SimpleNamespace(label="optimized")

    def fake_kernel(method, **kwargs):
        events.append("optimizer")
        assert kwargs["hessian"] is True
        scanner = method.nuc_grad_method().as_scanner()
        supplied = scanner.base.Hessian().kernel()
        assert np.array_equal(supplied, hessian)
        energy, gradient = scanner(mf.mol)
        assert energy == pytest.approx(-2.0)
        assert np.array_equal(gradient, np.zeros((1, 3)))
        return True, optimized

    monkeypatch.setattr(redox_common, "run_scf_with_retry", fake_run_scf)
    monkeypatch.setattr(redox_common, "_compute_backend_exact_hessian", fake_hessian)
    monkeypatch.setattr(geometric_solver, "kernel", fake_kernel)

    artifact = tmp_path / "hessian" / "fixture.exact_initial_hessian.txt"
    mol, info = redox_common.run_geometry_optimization(
        mf,
        maxsteps=8,
        exact_initial_hessian=True,
        initial_hessian_artifact_path=artifact,
        initial_hessian_context=_context(mf),
    )

    assert mol is optimized
    assert events == ["scf", "hessian", "optimizer", "scf"]
    assert artifact.is_file()
    assert np.loadtxt(artifact).shape == (3, 3)
    evidence = info["initial_hessian"]
    assert evidence["requested"] is True
    assert evidence["used"] is True
    assert evidence["mode"] == "fresh_same_method_exact_hessian"
    assert evidence["starting_geometry_sha256"] == _context(mf)[
        "starting_geometry_sha256"
    ]
    assert evidence["artifact"]["path"] == str(artifact.resolve())
    assert evidence["artifact"]["sha256"] == redox_common.file_sha256(artifact)
    assert evidence["artifact"]["immutable"] is True
    assert evidence["optimizer_transport_evidence"] == {
        "factory_calls": 1,
        "kernel_calls": 1,
    }
    assert evidence["scf_convergence_gate"][
        "hessian_evaluated_only_after_convergence"
    ] is True
    root_gate = info["scf_convergence_gate"]["evaluations"][0][
        "exact_initial_hessian_root_consistency"
    ]
    assert root_gate["absolute_energy_delta_hartree"] == pytest.approx(0.0)


@pytest.mark.unit
def test_linked_stage5_hessian_is_loaded_without_backend_recomputation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import pyscf.geomopt.geometric_solver as geometric_solver

    mf = _MF()
    geometry_hash, elements, coordinates = redox_common._runtime_geometry_identity(
        mf.mol
    )
    hessian = np.asarray(
        [[[[2.5, 0.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, 4.5]]]]
    )
    center_xyz = tmp_path / "center.xyz"
    center_xyz.write_text("1\ncenter\nHe 0 0 0\n", encoding="utf-8")
    diagnostic_npz = tmp_path / "diagnostic.npz"
    np.savez_compressed(
        diagnostic_npz,
        hessian_hartree_per_bohr2=hessian,
        center_coordinates_angstrom=coordinates,
        center_elements=np.asarray(elements),
    )
    diagnostic_json = tmp_path / "diagnostic.json"
    diagnostic = {
        "stage": "stage5_imaginary_frequency_diagnostic",
        "status": "failed_nonpositive_frequency_hard_gate",
        "tag": "fixture",
        "state_label": "reference_q",
        "state": {"charge": 0, "spin": 0},
        "geometry_sha256": geometry_hash,
        "method_signature": "a" * 64,
        "center_electronic_energy_hartree": -2.0,
        "center_scf": {
            "converged": True,
            "attempts": [
                {
                    "attempt": 1,
                    "converged": True,
                    "level_shift": 0.0,
                    "damp": 0.0,
                }
            ],
        },
        "center_geometry_xyz": {
            "path": str(center_xyz.resolve()),
            "sha256": redox_common.file_sha256(center_xyz),
            "geometry_sha256": geometry_hash,
            "purpose": "stage5_linked_exact_hessian_initial_geometry",
        },
        "diagnostic_array_artifact": {
            "path": str(diagnostic_npz.resolve()),
            "sha256": redox_common.file_sha256(diagnostic_npz),
        },
        "hessian": {
            "mode": "mf_hessian_backend_component_fd_allowed",
            "hessian_api": "mf.Hessian().kernel",
            "allowlist_match": True,
            "project_numerical_hessian": False,
            "full_numerical_hessian": False,
            "finite_difference_fallback_allowed": False,
            "symmetry": {
                "relative_antisymmetry_before_symmetrization": 0.0,
                "max_relative_antisymmetry": 1.0e-5,
            },
        },
    }
    diagnostic_json.write_text(json.dumps(diagnostic), encoding="utf-8")
    source = {
        "source": "stage5_linked_exact_hessian",
        "diagnostic_json_path": str(diagnostic_json.resolve()),
        "diagnostic_json_sha256": redox_common.file_sha256(diagnostic_json),
        "diagnostic_npz_path": str(diagnostic_npz.resolve()),
        "diagnostic_npz_sha256": redox_common.file_sha256(diagnostic_npz),
        "seed_xyz_path": str(center_xyz.resolve()),
        "seed_xyz_sha256": redox_common.file_sha256(center_xyz),
        "center_geometry_sha256": geometry_hash,
        "center_electronic_energy_hartree": -2.0,
        "method_signature": "a" * 64,
        "selected_sign": "center",
    }
    context = _context(mf)
    context["frequency_recovery"] = dict(source)
    events: list[str] = []

    def forbidden_backend_hessian(owner):
        raise AssertionError("linked Stage-5 Hessian must not be recomputed")

    def fake_run_scf(owner, **kwargs):
        events.append("scf")
        owner.converged = True
        return -2.0, {
            "converged": True,
            "solver": kwargs["solver"],
            "attempts": [{"attempt": 1, "converged": True}],
        }

    optimized = SimpleNamespace(label="optimized")

    def fake_kernel(method, **kwargs):
        events.append("optimizer")
        assert kwargs["hessian"] is True
        scanner = method.nuc_grad_method().as_scanner()
        assert np.array_equal(scanner.base.Hessian().kernel(), hessian)
        energy, gradient = scanner(mf.mol)
        assert energy == pytest.approx(-2.0)
        assert np.array_equal(gradient, np.zeros((1, 3)))
        return True, optimized

    monkeypatch.setattr(
        redox_common, "_compute_backend_exact_hessian", forbidden_backend_hessian
    )
    monkeypatch.setattr(redox_common, "run_scf_with_retry", fake_run_scf)
    monkeypatch.setattr(geometric_solver, "kernel", fake_kernel)

    artifact = tmp_path / "linked.exact_initial_hessian.txt"
    mol, info = redox_common.run_geometry_optimization(
        mf,
        maxsteps=8,
        exact_initial_hessian=True,
        initial_hessian_artifact_path=artifact,
        initial_hessian_context=context,
        linked_initial_hessian_source=source,
    )

    assert mol is optimized
    assert events == ["optimizer", "scf"]
    evidence = info["initial_hessian"]
    assert evidence["mode"] == redox_common.LINKED_INITIAL_HESSIAN_MODE
    assert (
        evidence["policy_version"]
        == redox_common.LINKED_INITIAL_HESSIAN_POLICY_VERSION
    )
    assert evidence["used"] is True
    assert evidence["source_artifact"]["diagnostic_npz_sha256"] == (
        redox_common.file_sha256(diagnostic_npz)
    )
    assert evidence["source_artifact"]["array_name"] == (
        "hessian_hartree_per_bohr2"
    )
    assert evidence["root_consistency_gate"][
        "absolute_energy_delta_hartree"
    ] == pytest.approx(0.0)


@pytest.mark.unit
def test_exact_hessian_rejects_a_first_gradient_root_energy_switch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import pyscf.geomopt.geometric_solver as geometric_solver

    mf = _MF()
    calls = 0

    def switched_scf(owner, **kwargs):
        nonlocal calls
        calls += 1
        owner.converged = True
        return (-2.0 if calls == 1 else -1.999), {
            "converged": True,
            "attempts": [{"attempt": calls, "converged": True}],
        }

    monkeypatch.setattr(redox_common, "run_scf_with_retry", switched_scf)
    monkeypatch.setattr(
        redox_common,
        "_compute_backend_exact_hessian",
        lambda owner: (
            np.eye(3).reshape(1, 3, 1, 3).transpose(0, 2, 1, 3),
            {"backend": {}, "validation": {}},
        ),
    )

    def kernel(method, **kwargs):
        scanner = method.nuc_grad_method().as_scanner()
        scanner.base.Hessian().kernel()
        scanner(mf.mol)
        raise AssertionError("root-consistency gate should fail first")

    monkeypatch.setattr(geometric_solver, "kernel", kernel)
    with pytest.raises(RuntimeError, match="root-consistency gate") as caught:
        redox_common.run_geometry_optimization(
            mf,
            maxsteps=8,
            exact_initial_hessian=True,
            initial_hessian_artifact_path=tmp_path / "root-switch.txt",
            initial_hessian_context=_context(mf),
        )

    provenance = caught.value.exact_initial_hessian_provenance
    assert provenance["root_consistency_gate"][
        "absolute_energy_delta_hartree"
    ] == pytest.approx(1.0e-3)
    assert provenance["used"] is True


@pytest.mark.unit
def test_exact_hessian_rejects_backend_geometry_mutation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import pyscf.geomopt.geometric_solver as geometric_solver

    mf = _MF()

    def converged_scf(owner, **kwargs):
        owner.converged = True
        return -2.0, {
            "converged": True,
            "attempts": [{"attempt": 1, "converged": True}],
        }

    def mutating_hessian(owner):
        value = np.eye(3).reshape(1, 3, 1, 3).transpose(0, 2, 1, 3)
        owner.mol.coordinates[0, 0] = 0.01
        return value, {"backend": {}, "validation": {}}

    monkeypatch.setattr(redox_common, "run_scf_with_retry", converged_scf)
    monkeypatch.setattr(
        redox_common, "_compute_backend_exact_hessian", mutating_hessian
    )

    def kernel(method, **kwargs):
        scanner = method.nuc_grad_method().as_scanner()
        scanner.base.Hessian().kernel()
        scanner(mf.mol)
        raise AssertionError("mutated geometry must fail before a gradient")

    monkeypatch.setattr(geometric_solver, "kernel", kernel)
    with pytest.raises(RuntimeError, match="root-consistency gate") as caught:
        redox_common.run_geometry_optimization(
            mf,
            maxsteps=8,
            exact_initial_hessian=True,
            initial_hessian_artifact_path=tmp_path / "mutated.txt",
            initial_hessian_context=_context(_MF()),
        )

    root_gate = caught.value.exact_initial_hessian_provenance[
        "root_consistency_gate"
    ]
    assert root_gate["max_abs_coordinate_delta_angstrom"] == pytest.approx(0.01)
    assert root_gate["reference_geometry_sha256"] != root_gate[
        "first_gradient_geometry_sha256"
    ]


@pytest.mark.unit
def test_exact_initial_hessian_fails_before_hessian_and_optimizer_when_scf_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import pyscf.geomopt.geometric_solver as geometric_solver

    mf = _MF()
    hessian_called = False
    optimizer_called = False

    def failed_scf(owner, **kwargs):
        raise redox_common.SCFConvergenceError(
            "no convergence",
            [{"attempt": 1, "converged": False}],
            context={"scf_phase": "exact_initial_hessian"},
        )

    def forbidden_hessian(owner):
        nonlocal hessian_called
        hessian_called = True
        raise AssertionError("Hessian must not run after failed SCF")

    def forbidden_optimizer(method, **kwargs):
        nonlocal optimizer_called
        optimizer_called = True
        raise AssertionError("Optimizer must not run after failed SCF")

    monkeypatch.setattr(redox_common, "run_scf_with_retry", failed_scf)
    monkeypatch.setattr(redox_common, "_compute_backend_exact_hessian", forbidden_hessian)
    monkeypatch.setattr(geometric_solver, "kernel", forbidden_optimizer)

    artifact = tmp_path / "never-written.txt"
    with pytest.raises(
        redox_common.SCFConvergenceError, match="Exact initial Hessian blocked"
    ) as caught:
        redox_common.run_geometry_optimization(
            mf,
            maxsteps=8,
            exact_initial_hessian=True,
            initial_hessian_artifact_path=artifact,
            initial_hessian_context=_context(mf),
        )

    assert hessian_called is False
    assert optimizer_called is False
    assert not artifact.exists()
    assert caught.value.context["scf_phase"] == "exact_initial_hessian"
    assert caught.value.context["hessian_evaluated"] is False


@pytest.mark.unit
def test_failed_optimizer_carries_prepared_hessian_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import pyscf.geomopt.geometric_solver as geometric_solver

    mf = _MF()
    hessian = np.eye(3).reshape(1, 3, 1, 3).transpose(0, 2, 1, 3)

    def fake_run_scf(owner, **kwargs):
        owner.converged = True
        return -2.0, {"converged": True, "attempts": []}

    monkeypatch.setattr(redox_common, "run_scf_with_retry", fake_run_scf)
    monkeypatch.setattr(
        redox_common,
        "_compute_backend_exact_hessian",
        lambda owner: (hessian, {"backend": {}, "validation": {}}),
    )

    def failed_kernel(method, **kwargs):
        scanner = method.nuc_grad_method().as_scanner()
        scanner.base.Hessian().kernel()
        return False, SimpleNamespace(label="not-converged")

    monkeypatch.setattr(geometric_solver, "kernel", failed_kernel)

    with pytest.raises(RuntimeError, match="did not converge") as caught:
        redox_common.run_geometry_optimization(
            mf,
            maxsteps=8,
            exact_initial_hessian=True,
            initial_hessian_artifact_path=tmp_path / "prepared.txt",
            initial_hessian_context=_context(mf),
        )

    provenance = caught.value.exact_initial_hessian_provenance
    assert provenance["prepared"] is True
    assert provenance["used"] is True
    assert provenance["artifact"]["sha256"]


@pytest.mark.unit
def test_immutable_hessian_artifact_rejects_different_matrix(tmp_path) -> None:
    artifact = tmp_path / "initial_hessian.txt"
    first = np.zeros((1, 1, 3, 3))
    second = np.ones((1, 1, 3, 3))

    first_record = redox_common._write_immutable_initial_hessian(artifact, first)
    repeated_record = redox_common._write_immutable_initial_hessian(artifact, first)

    assert first_record["sha256"] == repeated_record["sha256"]
    with pytest.raises(RuntimeError, match="Refusing to replace"):
        redox_common._write_immutable_initial_hessian(artifact, second)


@pytest.mark.unit
def test_pyscf_make_hessian_transports_the_prevalidated_cartesian_matrix() -> None:
    """Exercise PySCF's real hessian=True -> file: bridge, not a mock copy."""

    import pyscf.geomopt.geometric_solver as geometric_solver

    hessian = np.arange(36, dtype=float).reshape(2, 2, 3, 3)
    usage = {"factory_calls": 0, "kernel_calls": 0}
    base = SimpleNamespace(mol=SimpleNamespace(natm=2))
    scanner = SimpleNamespace(
        base=redox_common._PrecomputedHessianMethod(base, hessian, usage)
    )
    with tempfile.TemporaryDirectory() as temporary_directory:
        option = geometric_solver._make_hessian(
            scanner, True, temporary_directory
        )
        assert option.startswith("file:")
        transported = np.loadtxt(option.removeprefix("file:"))

    expected = hessian.transpose(0, 2, 1, 3).reshape(6, 6)
    assert np.array_equal(transported, expected)
    assert usage == {"factory_calls": 1, "kernel_calls": 1}


@pytest.mark.unit
@pytest.mark.parametrize("module", [stage1, stage4])
def test_stage_parsers_expose_exact_initial_hessian_flag(module) -> None:
    parser = module.build_parser()
    action = next(
        candidate
        for candidate in parser._actions
        if "--optimizer-exact-initial-hessian" in candidate.option_strings
    )
    assert action.default is False
