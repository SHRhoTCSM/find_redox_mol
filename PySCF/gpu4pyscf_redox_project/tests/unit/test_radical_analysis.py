from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import radical_analysis as radical
from radical_analysis import (
    apply_meta_lowdin_conservative_veto,
    analyze_converged_radical,
    classify_radical_fragment,
    compare_lowdin_assignments,
    lowdin_radical_populations,
    meta_lowdin_radical_populations,
    prepare_analysis_fragments,
    symmetric_lowdin_sqrt,
    write_population_svg,
    write_pymol_script,
    write_somo_cubes,
)
from stage4_adiabatic_relaxation import build_parser as build_stage4_parser


class FakeMol:
    natm = 3
    spin = 1

    def __init__(self, overlap: np.ndarray):
        self._overlap = np.asarray(overlap, dtype=float)
        self._symbols = ["Li", "O", "C"]

    def intor_symmetric(self, name: str) -> np.ndarray:
        assert name == "int1e_ovlp"
        return self._overlap

    def aoslice_by_atom(self):
        return [(0, 0, 0, 1), (0, 0, 1, 2), (0, 0, 2, 3)]

    def atom_symbol(self, index: int) -> str:
        return self._symbols[index]

    def atom_coords(self, unit: str = "Bohr") -> np.ndarray:
        assert unit == "Angstrom"
        return np.asarray([[0.0, 0.0, 0.0], [1.9, 0.0, 0.0], [3.1, 0.0, 0.0]])


class FakeMF:
    def __init__(self, converged: bool = True):
        self.converged = converged
        self.mol = FakeMol(np.eye(3))
        self.mo_coeff = np.stack([np.eye(3), np.eye(3)])
        self.mo_occ = np.asarray([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        self.mo_energy = np.asarray(
            [[-0.8, -0.2, 0.1], [-0.75, 0.05, 0.2]], dtype=float
        )
        self._density = np.asarray(
            [
                np.diag([1.0, 0.8, 0.2]),
                np.diag([0.9, 0.0, 0.1]),
            ]
        )

    def make_rdm1(self):
        return self._density


FRAGMENTS = [
    {"fragment_id": "li", "name": "Li", "formula": "Li", "atom_indices": [0]},
    {"fragment_id": "mol", "name": "generic", "formula": "CO", "atom_indices": [1, 2]},
]


def test_symmetric_lowdin_trace_identity_for_nonorthogonal_overlap():
    overlap = np.asarray([[1.0, 0.25], [0.25, 1.0]])
    density = np.asarray([[0.7, 0.1], [0.1, 0.3]])
    root, diagnostics = symmetric_lowdin_sqrt(overlap)
    transformed = root @ density @ root
    assert np.trace(transformed).real == pytest.approx(np.trace(density @ overlap).real)
    assert diagnostics["minimum_overlap_eigenvalue"] == pytest.approx(0.75)
    assert diagnostics["maximum_overlap_eigenvalue"] == pytest.approx(1.25)


def test_standard_lowdin_spin_and_somo_identify_same_generic_fragment():
    analysis = lowdin_radical_populations(FakeMF(), FRAGMENTS)
    assert analysis["method"] == "standard_symmetric_lowdin"
    assert analysis["not_meta_lowdin"] is True
    assert analysis["expected_spin_trace_from_ao_density"] == pytest.approx(1.0)
    assert analysis["atomic_spin_population_sum"] == pytest.approx(1.0)
    spin = {item["fragment_id"]: item for item in analysis["fragment_spin_populations"]}
    assert spin["li"]["population"] == pytest.approx(0.1)
    assert spin["mol"]["population"] == pytest.approx(0.9)
    assert analysis["somo_count"] == 1
    assert analysis["somo_orbitals"][0]["channel"] == "alpha"
    assert analysis["somo_orbitals"][0]["mo_index"] == 1
    somo = {
        item["fragment_id"]: item
        for item in analysis["somo_set_fragment_populations"]
    }
    assert somo["mol"]["normalized_population"] == pytest.approx(1.0)

    assignment = classify_radical_fragment(analysis)
    assert assignment["classification"] == "localized"
    assert assignment["dominant_radical_fragment"]["fragment_id"] == "mol"
    assert assignment["metrics_agree_on_dominant_fragment"] is True


def test_meta_lowdin_reuses_primary_somo_and_agrees_for_identity_transform():
    mf = FakeMF()
    primary = lowdin_radical_populations(mf, FRAGMENTS)
    primary_assignment = classify_radical_fragment(primary)
    meta = meta_lowdin_radical_populations(
        mf,
        FRAGMENTS,
        orthogonalization_coefficients=np.eye(3),
        primary_population_analysis=primary,
    )
    meta_assignment = classify_radical_fragment(meta)
    agreement = compare_lowdin_assignments(primary_assignment, meta_assignment)

    assert meta["method"] == "pyscf_meta_lowdin"
    assert meta["pre_orthogonalization_method"] == "ANO"
    assert meta["somo_selection_source"].startswith("exact_channel_and_mo_indices")
    assert meta["somo_orbitals"][0]["channel"] == primary["somo_orbitals"][0]["channel"]
    assert meta["somo_orbitals"][0]["mo_index"] == primary["somo_orbitals"][0]["mo_index"]
    assert agreement["diagnostic"] == "agreement"
    assert agreement["all_available_winner_assignments_agree"] is True


def test_meta_lowdin_matches_manual_complex_Cdagger_S_transform():
    overlap = np.asarray(
        [[1.0, 0.2, 0.0], [0.2, 1.0, 0.1], [0.0, 0.1, 1.0]],
        dtype=float,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(overlap)
    inverse_sqrt = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
    phases = np.diag(np.exp(1j * np.asarray([0.0, 0.3, -0.2])))
    orth_coeff = inverse_sqrt @ phases

    mf = FakeMF()
    mf.mol = FakeMol(overlap)
    mf.mo_coeff = np.stack([orth_coeff, orth_coeff])
    alpha_occ = np.diag([1.0, 1.0, 0.0])
    beta_occ = np.diag([1.0, 0.0, 0.0])
    mf._density = np.stack(
        [
            orth_coeff @ alpha_occ @ orth_coeff.conj().T,
            orth_coeff @ beta_occ @ orth_coeff.conj().T,
        ]
    )

    primary = lowdin_radical_populations(mf, FRAGMENTS)
    meta = meta_lowdin_radical_populations(
        mf,
        FRAGMENTS,
        orthogonalization_coefficients=orth_coeff,
        primary_population_analysis=primary,
    )
    transform = orth_coeff.conj().T @ overlap
    manual_spin = transform @ (mf._density[0] - mf._density[1]) @ transform.conj().T
    manual_somo = transform @ mf.mo_coeff[0, :, 1]

    assert np.asarray(
        [record["population"] for record in meta["atomic_spin_populations"]]
    ) == pytest.approx(np.diag(manual_spin).real)
    assert np.asarray(
        [
            record["population"]
            for record in meta["somo_orbitals"][0]["atom_populations"]
        ]
    ) == pytest.approx(np.abs(manual_somo) ** 2)
    assert meta["atomic_spin_population_sum"] == pytest.approx(1.0)
    assert meta["somo_orbitals"][0]["population_sum"] == pytest.approx(1.0)
    assert meta["orthogonalization_diagnostics"][
        "maximum_abs_Cdagger_S_C_minus_I"
    ] < 1.0e-12


def _synthetic_assignment(dominant_fragment_id: str) -> dict:
    other = "b" if dominant_fragment_id == "a" else "a"
    populations = {
        "fragment_spin_populations": [
            {
                "fragment_id": dominant_fragment_id,
                "name": dominant_fragment_id,
                "formula": "X",
                "atom_indices": [0],
                "aligned_positive_fraction": 0.8,
            },
            {
                "fragment_id": other,
                "name": other,
                "formula": "Y",
                "atom_indices": [1],
                "aligned_positive_fraction": 0.2,
            },
        ],
        "somo_set_fragment_populations": [
            {
                "fragment_id": dominant_fragment_id,
                "name": dominant_fragment_id,
                "formula": "X",
                "atom_indices": [0],
                "normalized_population": 0.8,
            },
            {
                "fragment_id": other,
                "name": other,
                "formula": "Y",
                "atom_indices": [1],
                "normalized_population": 0.2,
            },
        ],
    }
    return classify_radical_fragment(populations)


def test_confident_meta_disagreement_only_vetoes_primary_localized_assignment():
    primary = _synthetic_assignment("a")
    meta = _synthetic_assignment("b")
    agreement = compare_lowdin_assignments(primary, meta)
    final = apply_meta_lowdin_conservative_veto(primary, meta, agreement)

    assert agreement["diagnostic"] == "disagreement"
    assert agreement["dominant_fragment_agrees"] is False
    assert primary["classification"] == "localized"
    assert final["standard_lowdin_primary_classification"] == "localized"
    assert final["classification"] == "ambiguous_or_mixed"
    assert final["meta_lowdin_conservative_veto_applied"] is True

    already_ambiguous = dict(primary)
    already_ambiguous["classification"] = "ambiguous_or_mixed"
    not_upgraded = apply_meta_lowdin_conservative_veto(
        already_ambiguous, meta, agreement
    )
    assert not_upgraded["classification"] == "ambiguous_or_mixed"
    assert not_upgraded["meta_lowdin_conservative_veto_applied"] is False


def test_unavailable_meta_crosscheck_does_not_change_primary_assignment():
    primary = _synthetic_assignment("a")
    final = apply_meta_lowdin_conservative_veto(primary, None, None)

    assert final["classification"] == "localized"
    assert final["meta_lowdin_crosscheck_available"] is False
    assert final["meta_lowdin_conservative_veto_applied"] is False


def test_visualization_writers_create_svg_and_dominant_atom_pymol_selection(tmp_path: Path):
    assignment = classify_radical_fragment(
        lowdin_radical_populations(FakeMF(), FRAGMENTS)
    )
    svg = tmp_path / "population.svg"
    write_population_svg(svg, "generic_cluster", assignment)
    text = svg.read_text(encoding="utf-8")
    assert "standard Löwdin aligned spin fraction" in text
    assert "generic#mol [CO]" in text

    xyz = tmp_path / "cluster.xyz"
    xyz.write_text("3\n\nLi 0 0 0\nO 1.9 0 0\nC 3.1 0 0\n", encoding="utf-8")
    spin_cube = tmp_path / "spin.cube"
    spin_cube.write_text("placeholder", encoding="utf-8")
    somo_cube = tmp_path / "somo.cube"
    somo_cube.write_text("placeholder", encoding="utf-8")
    pml = tmp_path / "view.pml"
    write_pymol_script(
        pml,
        xyz_path=xyz,
        spin_cube={"status": "written", "path": str(spin_cube)},
        somo_cubes=[{"path": str(somo_cube)}],
        classification=assignment,
        png_path=tmp_path / "view.png",
    )
    script = pml.read_text(encoding="utf-8")
    # Zero-based fragment atoms [1,2] become PyMOL ids 2+3.
    assert "id 2+3" in script
    assert "isosurface spin_positive" in script
    assert "isosurface somo_1_positive" in script


def test_unconverged_state_is_rejected_before_output_creation(tmp_path: Path):
    with pytest.raises(RuntimeError, match="unconverged"):
        analyze_converged_radical(
            FakeMF(converged=False),
            FRAGMENTS,
            tmp_path / "analysis",
            "bad_state",
            xyz_path=tmp_path / "missing.xyz",
            direction="reduction",
            write_cubes=False,
        )
    assert not (tmp_path / "analysis").exists()


def test_meta_lowdin_failure_is_nonfatal_and_reported_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def fail_meta(*args, **kwargs):
        raise RuntimeError("fixture ANO projection failure")

    monkeypatch.setattr(radical, "meta_lowdin_radical_populations", fail_meta)
    xyz = tmp_path / "cluster.xyz"
    xyz.write_text(
        "3\nfixture\nLi 0 0 0\nO 1.9 0 0\nC 3.1 0 0\n", encoding="utf-8"
    )
    result = analyze_converged_radical(
        FakeMF(),
        FRAGMENTS,
        tmp_path / "analysis",
        "meta_unavailable",
        xyz_path=xyz,
        direction="reduction",
        write_cubes=False,
    )

    crosscheck = result["population_crosschecks"]["meta_lowdin"]
    assert result["status"] == "success"
    assert crosscheck["status"] == "unavailable"
    assert crosscheck["failure_is_nonfatal"] is True
    assert result["lowdin_method_agreement"]["diagnostic"] == "unavailable"
    assert result["radical_fragment_assignment"]["classification"] == "localized"
    assert Path(result["analysis_json_path"]).is_file()


def test_fragment_ids_that_collide_after_json_string_normalization_are_rejected():
    fragments = [
        {"fragment_id": 1, "atom_indices": [0]},
        {"fragment_id": "1", "atom_indices": [1, 2]},
    ]
    with pytest.raises(ValueError, match="Fragment ID collision"):
        prepare_analysis_fragments(
            ["Li", "O", "C"],
            np.asarray([[0.0, 0.0, 0.0], [1.9, 0.0, 0.0], [3.1, 0.0, 0.0]]),
            fragments,
        )


def test_complex_somo_is_not_silently_projected_to_a_real_cube(tmp_path: Path):
    mf = FakeMF()
    analysis = lowdin_radical_populations(mf, FRAGMENTS)
    coefficients = np.asarray(mf.mo_coeff, dtype=complex)
    coefficients[0, 0, 1] = 0.2j
    mf.mo_coeff = coefficients
    with pytest.raises(RuntimeError, match="non-negligible imaginary"):
        write_somo_cubes(
            mf,
            tmp_path,
            "complex",
            analysis,
            resolution_bohr=0.25,
            margin_bohr=5.0,
        )


def test_stage4_radical_analysis_is_opt_in_with_explicit_cube_controls():
    parser = build_stage4_parser()
    defaults = parser.parse_args(["frontier.json", "--direction", "reduction"])
    assert defaults.save_radical_analysis is False
    enabled = parser.parse_args(
        [
            "frontier.json",
            "--direction",
            "reduction",
            "--save-radical-analysis",
            "--radical-output-dir",
            "radical",
            "--radical-cube-resolution-bohr",
            "0.3",
            "--radical-cube-margin-bohr",
            "4.0",
        ]
    )
    assert enabled.save_radical_analysis is True
    assert enabled.radical_output_dir == "radical"
    assert enabled.radical_cube_resolution_bohr == pytest.approx(0.3)
    assert enabled.radical_cube_margin_bohr == pytest.approx(4.0)


def test_stage4_parser_accepts_phase_specific_scf_recovery_controls():
    args = build_stage4_parser().parse_args(
        [
            "frontier.json",
            "--direction",
            "reduction",
            "--target-density-seed-basis",
            "def2-svp",
            "--target-final-density-seed-basis",
            "def2-tzvp",
            "--target-scf-recovery-phase",
            "final_sp",
        ]
    )

    assert args.target_density_seed_basis == "def2-svp"
    assert args.target_final_density_seed_basis == "def2-tzvp"
    assert args.target_scf_recovery_phase == "final_sp"
