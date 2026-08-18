from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import redox_common


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_STAGE_FILES = (
    "stage1_optimize_reference_q.py",
    "stage2_frontier_screen_q.py",
    "stage3_fixed_geometry_redox.py",
    "stage4_adiabatic_relaxation.py",
    "stage5_direct_solution_thermochemistry.py",
)


class _FakeSCF:
    def __init__(self, mol: Any, xc: str) -> None:
        self.mol = mol
        self.xc = xc
        self.grids = SimpleNamespace(atom_grid=None, level=None)
        self.nlcgrids = SimpleNamespace(atom_grid=None)
        self.direct_scf = True
        self.with_df = None
        self.with_solvent = None
        self.density_fit_called = False

    def density_fit(self, auxbasis: str) -> "_FakeSCF":
        self.density_fit_called = True
        self.with_df = SimpleNamespace(auxbasis=auxbasis)
        # This is the GPU4PySCF DF mixin contract that make_mf must preserve.
        self.direct_scf = False
        return self

    def to_gpu(self) -> "_FakeSCF":
        return self

    def PCM(self) -> "_FakeSCF":
        self.with_solvent = SimpleNamespace()
        return self

    def SMD(self, solvent: str) -> "_FakeSCF":
        self.with_solvent = SimpleNamespace(solvent=solvent)
        return self


def _make_fake_mol(spin: int = 0) -> SimpleNamespace:
    return SimpleNamespace(spin=spin, charge=0, stdout=None)


def _patch_scf_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(redox_common.dft, "RKS", _FakeSCF)
    monkeypatch.setattr(redox_common.dft, "UKS", _FakeSCF)
    monkeypatch.setattr(
        redox_common, "write_effective_method_log", lambda *args, **kwargs: {}
    )


@pytest.mark.unit
@pytest.mark.parametrize("solvent_model", ["gas", "pcm", "smd"])
def test_density_fitting_disables_direct_scf_for_every_phase(
    monkeypatch: pytest.MonkeyPatch, solvent_model: str
) -> None:
    _patch_scf_backends(monkeypatch)
    settings = dict(redox_common.OPT_SETTINGS)
    settings["density_fitting"] = True

    mf = redox_common.make_mf(
        _make_fake_mol(),
        settings,
        device="gpu",
        solvent_model=solvent_model,
    )

    assert mf.density_fit_called is True
    assert mf.direct_scf is False


@pytest.mark.unit
def test_non_df_path_keeps_direct_scf_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_scf_backends(monkeypatch)
    settings = dict(redox_common.OPT_SETTINGS)
    settings["density_fitting"] = False

    mf = redox_common.make_mf(
        _make_fake_mol(spin=1),
        settings,
        device="gpu",
        solvent_model="pcm",
    )

    assert mf.density_fit_called is False
    assert mf.direct_scf is True


@pytest.mark.unit
@pytest.mark.parametrize("stage_file", CANONICAL_STAGE_FILES)
def test_stage_1_to_5_use_shared_scf_factory_without_overrides(stage_file: str) -> None:
    path = PROJECT_ROOT / "scripts" / stage_file
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    make_mf_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "make_mf"
    ]
    direct_scf_assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Attribute) and target.attr == "direct_scf"
    ]

    assert make_mf_calls, f"{stage_file} must construct SCF objects through make_mf()"
    assert not direct_scf_assignments, (
        f"{stage_file} must not override the DF/direct-SCF invariant from make_mf()"
    )
