from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

import redox_common


class _FakeGradient:
    def __init__(self, owner: "_FakeEnergyScanner") -> None:
        self.owner = owner
        self.atmlst = None

    def kernel(self) -> np.ndarray:
        self.owner.gradient_calls += 1
        assert self.owner.converged, "test fixture detected a gradient from bad SCF"
        return np.asarray([[0.1, 0.2, 0.3]])


class _FakeEnergyScanner:
    def __init__(self, convergence_sequence: list[bool]) -> None:
        self._sequence = iter(convergence_sequence)
        self.mol = SimpleNamespace(label="initial")
        self.verbose = 0
        self.stdout = None
        self.converged = False
        self.level_shift = 0.0
        self.damp = 0.0
        self.diis_space = 8
        self.diis_start_cycle = 1
        self.max_cycle = 50
        self.cycles = 0
        self.gradient_calls = 0
        self.calls: list[dict[str, object]] = []

    def _run(self, *, kind: str, dm0=None) -> float:
        self.converged = next(self._sequence)
        self.cycles = len(self.calls) + 1
        self.calls.append(
            {
                "kind": kind,
                "dm0": dm0,
                "level_shift": self.level_shift,
                "damp": self.damp,
                "max_cycle": self.max_cycle,
                "diis_space": self.diis_space,
                "diis_start_cycle": self.diis_start_cycle,
            }
        )
        return -1.0 - 0.01 * len(self.calls)

    def __call__(self, mol) -> float:
        self.mol = mol
        return self._run(kind="geometry")

    def kernel(self, dm0=None) -> float:
        return self._run(kind="retry", dm0=dm0)

    def make_rdm1(self):
        return np.eye(1) * len(self.calls)

    def nuc_grad_method(self) -> _FakeGradient:
        return _FakeGradient(self)


class _FakeMF:
    def __init__(self, convergence_sequence: list[bool]) -> None:
        self.mol = SimpleNamespace(label="reference")
        self.energy_scanner = _FakeEnergyScanner(convergence_sequence)

    def as_scanner(self) -> _FakeEnergyScanner:
        return self.energy_scanner


@pytest.mark.unit
def test_geometry_scanner_returns_gradient_after_first_converged_scf() -> None:
    mf = _FakeMF([True])
    scanner = redox_common._SCFConvergenceGatedGradientScanner(mf)

    energy, gradient = scanner(SimpleNamespace(label="point-1"))

    assert energy == pytest.approx(-1.01)
    assert gradient.shape == (1, 3)
    assert mf.energy_scanner.gradient_calls == 1
    assert [entry["kind"] for entry in mf.energy_scanner.calls] == ["geometry"]
    assert scanner.summary()["all_returned_gradients_scf_converged"] is True


@pytest.mark.unit
def test_geometry_scanner_retries_and_cleans_up_before_gradient() -> None:
    mf = _FakeMF([False, True, True, True])
    scanner = redox_common._SCFConvergenceGatedGradientScanner(mf)

    energy, _ = scanner(SimpleNamespace(label="point-1"))

    assert energy == pytest.approx(-1.04)
    assert mf.energy_scanner.gradient_calls == 1
    assert [entry["kind"] for entry in mf.energy_scanner.calls] == [
        "geometry",
        "retry",
        "retry",
        "retry",
    ]
    assert mf.energy_scanner.calls[1]["level_shift"] == pytest.approx(0.2)
    assert mf.energy_scanner.calls[1]["diis_start_cycle"] == 4
    assert mf.energy_scanner.calls[2]["level_shift"] == pytest.approx(0.1)
    assert mf.energy_scanner.calls[3]["level_shift"] == pytest.approx(0.0)
    assert scanner.summary()["scf_retry_attempts"] == 3
    attempts = scanner.evaluations[0]["attempts"]
    assert [attempt["purpose"] for attempt in attempts] == [
        "default",
        "mild_stabilization",
        "deshift_0p1",
        "zero_shift_cleanup",
    ]
    assert all("diis_start_cycle" in attempt for attempt in attempts)
    assert all("cycles" in attempt for attempt in attempts)
    assert mf.energy_scanner.level_shift == pytest.approx(0.0)
    assert mf.energy_scanner.damp == pytest.approx(0.0)
    assert mf.energy_scanner.max_cycle == 50
    assert mf.energy_scanner.diis_space == 8
    assert mf.energy_scanner.diis_start_cycle == 1


@pytest.mark.unit
def test_geometry_scanner_uses_strong_retry_and_gradual_deshift() -> None:
    mf = _FakeMF([False, False, True, True, True, True])
    scanner = redox_common._SCFConvergenceGatedGradientScanner(mf)

    energy, _ = scanner(SimpleNamespace(label="point-1"))

    assert energy == pytest.approx(-1.06)
    assert mf.energy_scanner.gradient_calls == 1
    assert [call["level_shift"] for call in mf.energy_scanner.calls] == pytest.approx(
        [0.0, 0.2, 0.5, 0.2, 0.1, 0.0]
    )
    assert mf.energy_scanner.calls[2]["diis_start_cycle"] == 8
    assert [attempt["purpose"] for attempt in scanner.evaluations[0]["attempts"]] == [
        "default",
        "mild_stabilization",
        "strong_stabilization",
        "deshift_0p2",
        "deshift_0p1",
        "zero_shift_cleanup",
    ]


@pytest.mark.unit
def test_geometry_scanner_never_evaluates_gradient_when_retry_fails() -> None:
    mf = _FakeMF([False, False, False])
    scanner = redox_common._SCFConvergenceGatedGradientScanner(mf)

    with pytest.raises(
        redox_common.SCFConvergenceError, match="no nuclear gradient"
    ) as caught:
        scanner(SimpleNamespace(label="point-1"))

    assert mf.energy_scanner.gradient_calls == 0
    assert caught.value.context == {
        "geometry_evaluation": 1,
        "gradient_evaluated": False,
    }
    assert scanner.evaluations[0]["scf_converged"] is False
    assert scanner.evaluations[0]["gradient_evaluated"] is False


@pytest.mark.unit
def test_geometry_scanner_never_evaluates_gradient_when_cleanup_fails() -> None:
    mf = _FakeMF([False, True, True, False])
    scanner = redox_common._SCFConvergenceGatedGradientScanner(mf)

    with pytest.raises(redox_common.SCFConvergenceError, match="no nuclear gradient"):
        scanner(SimpleNamespace(label="point-1"))

    assert mf.energy_scanner.gradient_calls == 0
    assert len(scanner.evaluations[0]["attempts"]) == 4
    assert scanner.evaluations[0]["attempts"][-1]["purpose"] == "zero_shift_cleanup"


@pytest.mark.unit
def test_run_geometry_optimization_installs_gate_and_reports_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyscf.geomopt.geometric_solver as geometric_solver

    mf = _FakeMF([False, True, True, True])
    optimized_mol = SimpleNamespace(label="optimized")

    def fake_kernel(method, **kwargs):
        assert kwargs["assert_convergence"] is True
        assert kwargs["convergence_energy"] == pytest.approx(1.0e-6)
        assert kwargs["convergence_grms"] == pytest.approx(3.0e-4)
        assert kwargs["convergence_gmax"] == pytest.approx(4.5e-4)
        assert kwargs["convergence_drms"] == pytest.approx(1.2e-3)
        assert kwargs["convergence_dmax"] == pytest.approx(1.8e-3)
        scanner = method.nuc_grad_method().as_scanner()
        scanner(SimpleNamespace(label="point-1"))
        return True, optimized_mol

    monkeypatch.setattr(geometric_solver, "kernel", fake_kernel)

    mol, info = redox_common.run_geometry_optimization(mf, maxsteps=12)

    assert mol is optimized_mol
    assert info["converged"] is True
    assert info["maxsteps"] == 12
    assert info["convergence_thresholds"] == redox_common.GEOMETRIC_CONVERGENCE_THRESHOLDS
    gate = info["scf_convergence_gate"]
    assert gate["geometry_evaluations"] == 1
    assert gate["scf_retry_attempts"] == 3
    assert gate["all_returned_gradients_scf_converged"] is True


@pytest.mark.unit
def test_scf_failure_attempts_are_serialized_in_stage_failure_json() -> None:
    error = redox_common.SCFConvergenceError(
        "failed",
        [{"attempt": 1, "converged": False}],
        context={"geometry_evaluation": 4, "gradient_evaluated": False},
    )

    result = redox_common.result_failure(
        "stage4",
        "fixture",
        "input.json",
        time.time(),
        error,
    )

    assert result["status"] == "failed"
    assert result["error"]["scf_attempts"] == [
        {"attempt": 1, "converged": False}
    ]
    assert result["error"]["scf_context"] == {
        "geometry_evaluation": 4,
        "gradient_evaluated": False,
    }
