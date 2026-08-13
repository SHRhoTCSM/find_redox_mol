#!/usr/bin/env python3
"""
calc_homo_lumo_v3.py

Extension of the validated Li(EC)4 HOMO/LUMO workflow.

Keeps:
- GPU/CPU fallback structure
- geomeTRIC optimization
- optimized geometry SPE

Adds:
- wB97X-D3(BJ)/def2-SVPD level of theory
- SMD implicit solvent parameterized for ethylene carbonate (EC), replacing
  the previous C-PCM/acetonitrile model (EC is not in pyscf's built-in SMD
  solvent_db, so custom solvent_descriptors are supplied directly)
- vertical EA/IP (fixed neutral-optimized geometry, charge shifted +-1 e)
- meta-Lowdin per-atom population of the HOMO/LUMO
- optimized structure + full result JSON saved to disk
- general fragment JSON input
- frontier orbital window

NOTE:
This file is the implementation base for STEP 3.
Run H2/SSIP/CIP tests before production dataset generation.

[2026-08 리팩터링 — DFT 프리셋 선택 지원]
기존에는 구조최적화(geometry optimization)와 SPE(single point energy) 모두
wB97X-D3(BJ)/def2-SVPD 로 하드코딩되어 있었다. 이제 --dft-preset 인자로 아래
두 프리셋 중 하나를 선택할 수 있다 (DFT_PRESETS 딕셔너리 참고):
  - "b3lyp" : 구조최적화 + SPE 모두 B3LYP/6-311++G(d,p) (기존 STEP3 v2 방식)
  - "wb97x" : 구조최적화는 wB97X-D3BJ/def2-SVPD, SPE는 wB97X-D3BJ/def2-TZVPD
              (구조최적화는 저렴한 basis로, 최종 에너지는 더 큰 basis로 정밀하게)
같은 리팩터링에서 adiabatic IP/EA(전하 상태별로 geometry를 따로 최적화한 뒤
에너지 차이를 구하는 방식)와, HOMO/LUMO 프론티어 오비탈이 어느 분자
프래그먼트에 가장 많이 실려 있는지 찾는 reactive_fragment 분석을 추가했다.
"""

import os
import sys
import json
import time
import argparse
import numpy as np

from pyscf import gto, dft
from pyscf.geomopt.geometric_solver import optimize
from pyscf.lo import orth

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from preprocess_fragment_v3 import estimate_spin, detect_fragments, get_formula, identify_name


# ── DFT 프리셋 정의 ───────────────────────────────────────────────────────────
# 구조최적화(opt)와 SPE(spe) 단계에 서로 다른 functional/basis를 쓸 수 있도록
# 분리했다. 새 프리셋을 추가하려면 이 딕셔너리에 항목만 추가하면 된다.
#
# wB97X-D3(BJ): 이 pyscf/gpu4pyscf 빌드에서 지원되는 유일한 wb97x+D3 조합이다
# (plain "wb97x-d3"는 NotImplementedError 발생 — pyscf.scf.dispersion 의
# white/black list로 확인됨. CPU/GPU 모두 수렴 확인됨).
DFT_PRESETS: dict = {
    "b3lyp": {
        "opt_xc": "b3lyp",
        "opt_basis": "6-311++g(d,p)",
        "spe_xc": "b3lyp",
        "spe_basis": "6-311++g(d,p)",
    },
    "wb97x": {
        "opt_xc": "wb97x-d3bj",
        "opt_basis": "def2-svpd",
        "spe_xc": "wb97x-d3bj",
        "spe_basis": "def2-tzvpd",
    },
}
DEFAULT_DFT_PRESET = "wb97x"

HARTREE2EV = 27.211386245988
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "dft_preset_results")

# SMD solvent descriptors for ethylene carbonate (EC), format:
#   [n, n25, alpha, beta, gamma, epsilon, phi, psi]
# EC is NOT in pyscf's built-in SMD solvent_db, so these are supplied directly
# instead of a solvent name lookup. Values from
# https://www.nature.com/articles/s41597-021-00986-9/tables/2 :
#   n, n25   (refractive index): 1.415
#   epsilon  (dielectric constant): 18.5
#   alpha    (H-bond acidity): 0.0
#   beta     (H-bond basicity): 0.735
#   gamma    (relative surface tension): 20.2
#   phi, psi (aromatic C / halogen fraction): 0.0
EC_SMD_DESCRIPTORS = [1.415, 1.415, 0.0, 0.735, 20.2, 18.5, 0.0, 0.0]
EC_SMD_PLACEHOLDER_NAME = "acetonitrile"  # any valid solvent_db key; overridden below


def read_xyz(path):
    with open(path) as f:
        n = int(f.readline())
        f.readline()

        elems = []
        xyz = []

        for _ in range(n):
            t = f.readline().split()
            elems.append(t[0])
            xyz.append([float(x) for x in t[1:4]])

    return elems, np.array(xyz)


def load_fragment_json(path):
    with open(path) as f:
        return json.load(f)


def write_xyz(path, elems, xyz, comment=""):
    with open(path, "w") as f:
        f.write(f"{len(elems)}\n{comment}\n")
        for e, p in zip(elems, xyz):
            f.write(f"{e} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def meta_lowdin_mo_atom_populations(mol, mo_coeff, mo_idx):
    """meta-Lowdin orthogonal AO basis에서 MO population을 atom별로 합산합니다."""
    coeff = mo_coeff[:, mo_idx]
    if hasattr(coeff, 'get'):
        coeff = coeff.get()
    coeff = np.asarray(coeff)

    overlap = mol.intor_symmetric('int1e_ovlp')
    if hasattr(overlap, 'get'):
        overlap = overlap.get()
    overlap = np.asarray(overlap)

    c_orth = orth.orth_ao(mol, 'meta_lowdin', s=overlap)
    coeff_orth = c_orth.T @ overlap @ coeff

    atom_pop = np.zeros(mol.natm)
    aoslices = mol.aoslice_by_atom()
    for atom_idx, (_, _, ao_start, ao_stop) in enumerate(aoslices):
        atom_pop[atom_idx] = np.sum(coeff_orth[ao_start:ao_stop] ** 2).real
    return atom_pop


def build_mol(elems, xyz, charge, spin, basis):
    # basis는 더 이상 모듈 전역이 아니라 호출자가 (opt 단계 vs SPE 단계에 맞는)
    # DFT_PRESETS 값을 명시적으로 넘겨준다.
    atoms = [
        (e, tuple(p))
        for e, p in zip(elems, xyz)
    ]

    return gto.M(
        atom=atoms,
        basis=basis,
        charge=charge,
        spin=spin,
        unit="Angstrom",
        verbose=4
    )


def make_mf(mol, xc, solvent_eps=None, device="cpu"):
    # xc도 build_mol과 마찬가지로 호출자가 (opt 단계 vs SPE 단계에 맞는) 값을
    # 명시적으로 넘겨준다.

    if device == "gpu":
        from gpu4pyscf import dft as gdft
        from gpu4pyscf.solvent import smd as smd_mod
        mf = gdft.RKS(mol, xc=xc)
    else:
        from pyscf.solvent import smd as smd_mod
        mf = dft.RKS(mol, xc=xc)

    smd_obj = smd_mod.SMD(mol, solvent=EC_SMD_PLACEHOLDER_NAME)
    smd_obj.solvent = "ethylene carbonate"
    smd_obj.solvent_descriptors = EC_SMD_DESCRIPTORS
    if solvent_eps is not None:
        smd_obj.eps = solvent_eps  # optional manual override of dielectric constant

    mf = mf.SMD(solvent_obj=smd_obj)

    mf.grids.atom_grid = (99, 590)
    mf.conv_tol = 1e-9

    return mf


def get_frontier(mf, window=3):

    mo_energy = mf.mo_energy
    if hasattr(mo_energy, 'get'):
        mo_energy = mo_energy.get()
    mo_energy = np.asarray(mo_energy)

    mo_occ = mf.mo_occ
    if hasattr(mo_occ, 'get'):
        mo_occ = mo_occ.get()
    mo_occ = np.asarray(mo_occ)

    homo = np.where(mo_occ > 0)[0][-1]
    lumo = homo + 1

    return {
        "homo_index": int(homo),
        "lumo_index": int(lumo),
        "homo_window": list(range(max(0, homo-window+1), homo+1)),
        "lumo_window": list(range(lumo, lumo+window)),
        "homo_eV": float(mo_energy[homo] * HARTREE2EV),
        "lumo_eV": float(mo_energy[lumo] * HARTREE2EV),
    }


def identify_reactive_fragment(elems, xyz, meta_lowdin_orbital_pop):
    # HOMO 또는 LUMO population(원자별)을 분자 프래그먼트 단위로 합산해,
    # 프론티어 오비탈이 가장 많이 실려 있는(=산화/환원 반응성이 가장 높은)
    # 프래그먼트를 찾는다.
    # elems, xyz: meta_lowdin population과 동일한 원자 순서/개수여야 함
    #   (보통 최적화된 geometry인 elems_opt/xyz_opt를 넘긴다).
    # meta_lowdin_orbital_pop: meta_lowdin_mo_atom_populations()가 만든
    #   atom_index/element/population 딕셔너리 리스트 (HOMO 또는 LUMO 1개분).
    # 반환값의 weight는 해당 프래그먼트에 실린 population 합(전체 합은 보통 ~1).
    fragments = detect_fragments(elems, xyz)  # [[atom_idx, ...], ...] bonded-fragment 목록
    pop_by_atom = {row["atom_index"]: row["population"] for row in meta_lowdin_orbital_pop}

    best_fragment = None
    best_weight = -1.0
    for atom_indices in fragments:
        weight = sum(pop_by_atom.get(i, 0.0) for i in atom_indices)
        if weight > best_weight:
            best_weight = weight
            best_fragment = atom_indices

    # get_formula(indices, elems)는 전체 elems 배열에서 indices에 해당하는
    # 원자만 골라 화학식 문자열을 만든다 (preprocess_fragment_v3 시그니처 참고).
    formula = get_formula(best_fragment, elems)
    name = identify_name(formula)

    return {
        "fragment_atom_indices": list(best_fragment),
        "formula": formula,
        "name": name,
        "weight": float(best_weight),
    }


def _optimize_and_spe(elems, xyz, charge, spin, opt_xc, opt_basis, spe_xc, spe_basis,
                       solvent_eps, device, step_label):
    # 주어진 (charge, spin) 상태의 geometry를 opt_xc/opt_basis로 최적화한 뒤,
    # 그 최적 geometry에서 spe_xc/spe_basis로 단일점 에너지를 구한다.
    # adiabatic IP/EA는 "전하 상태마다 자기 자신의 최적 geometry"를 써야 하므로
    # (vertical과 달리 중성 geometry를 재사용하지 않음) 이 헬퍼로 공통화했다.
    print("  - geometry optimization (%s, %s/%s)" % (step_label, opt_xc, opt_basis))
    mol = build_mol(elems, xyz, charge, spin, opt_basis)
    mf = make_mf(mol, opt_xc, solvent_eps=solvent_eps, device=device)
    mol_opt = optimize(mf, maxsteps=100)

    print("  - single point (%s, %s/%s)" % (step_label, spe_xc, spe_basis))
    elems_opt = [mol_opt.atom_symbol(i) for i in range(mol_opt.natm)]
    xyz_opt = mol_opt.atom_coords(unit="Angstrom")
    mol_sp = build_mol(elems_opt, xyz_opt, charge, spin, spe_basis)
    mf_sp = make_mf(mol_sp, spe_xc, solvent_eps=solvent_eps, device=device)
    energy = mf_sp.kernel()

    return {
        "energy_hartree": float(energy),
        "elems_opt": elems_opt,
        "xyz_opt": xyz_opt,
    }


def run(elems, xyz, charge, spin,
        ea_charge=None, ea_spin=None,
        ip_charge=None, ip_spin=None,
        solvent_eps=None, device="cpu",
        dft_preset=DEFAULT_DFT_PRESET,
        compute_adiabatic=True):

    if dft_preset not in DFT_PRESETS:
        raise ValueError(
            "Unknown dft_preset=%r; choices are %s" % (dft_preset, list(DFT_PRESETS))
        )
    preset = DFT_PRESETS[dft_preset]
    opt_xc, opt_basis = preset["opt_xc"], preset["opt_basis"]
    spe_xc, spe_basis = preset["spe_xc"], preset["spe_basis"]

    t0 = time.time()

    mol = build_mol(elems, xyz, charge, spin, opt_basis)

    mf = make_mf(
        mol,
        opt_xc,
        solvent_eps=solvent_eps,
        device=device
    )

    print("[1/4] Geometry optimization (neutral, %s/%s)" % (opt_xc, opt_basis))
    mol_opt = optimize(
        mf,
        maxsteps=100
    )

    print("[2/4] Single point (neutral, %s/%s)" % (spe_xc, spe_basis))

    elems_opt = [mol_opt.atom_symbol(i) for i in range(mol_opt.natm)]
    xyz_opt = mol_opt.atom_coords(unit="Angstrom")

    # SPE 단계는 opt 단계와 basis가 다를 수 있으므로(예: wb97x 프리셋은
    # def2-svpd로 최적화 후 def2-tzvpd로 SPE) mol을 spe_basis로 다시 만든다.
    mol_sp = build_mol(elems_opt, xyz_opt, charge, spin, spe_basis)
    mf_sp = make_mf(
        mol_sp,
        spe_xc,
        solvent_eps=solvent_eps,
        device=device
    )

    energy = mf_sp.kernel()

    frontier = get_frontier(mf_sp)

    # Vertical EA/IP: fixed neutral-optimized geometry, charge/spin shifted by
    # one electron. Default charge/spin derived the same way as
    # preprocess_fragment_v3.preprocess()'s "reduction"/"oxidation" entries.
    if ea_charge is None:
        ea_charge = charge - 1
    if ea_spin is None:
        ea_spin = estimate_spin(elems_opt, ea_charge)

    if ip_charge is None:
        ip_charge = charge + 1
    if ip_spin is None:
        ip_spin = estimate_spin(elems_opt, ip_charge)

    print("[3/4] Vertical EA (anion @ neutral geometry)")
    mol_ea = build_mol(elems_opt, xyz_opt, ea_charge, ea_spin, spe_basis)
    mf_ea = make_mf(mol_ea, spe_xc, solvent_eps=solvent_eps, device=device)
    energy_ea_state = mf_ea.kernel()

    print("[4/4] Vertical IP (cation @ neutral geometry)")
    mol_ip = build_mol(elems_opt, xyz_opt, ip_charge, ip_spin, spe_basis)
    mf_ip = make_mf(mol_ip, spe_xc, solvent_eps=solvent_eps, device=device)
    energy_ip_state = mf_ip.kernel()

    vertical_ea_eV = float((energy - energy_ea_state) * HARTREE2EV)
    vertical_ip_eV = float((energy_ip_state - energy) * HARTREE2EV)

    mo_coeff = mf_sp.mo_coeff
    meta_lowdin = {}
    for label, mo_idx in (("homo", frontier["homo_index"]),
                          ("lumo", frontier["lumo_index"])):
        pop = meta_lowdin_mo_atom_populations(mol_sp, mo_coeff, mo_idx)
        meta_lowdin[label] = [
            {"atom_index": i, "element": elems_opt[i], "population": float(p)}
            for i, p in enumerate(pop)
        ]

    # reactive fragment: HOMO/LUMO 각각에 대해 어느 분자 프래그먼트가 가장
    # 반응성이 높은지(오비탈 population이 가장 많이 실려 있는지) 식별.
    reactive_fragment = {
        label: identify_reactive_fragment(elems_opt, xyz_opt, meta_lowdin[label])
        for label in ("homo", "lumo")
    }

    adiabatic_ea_eV = None
    adiabatic_ip_eV = None
    ea_adiabatic_state = None
    ip_adiabatic_state = None
    if compute_adiabatic:
        # adiabatic IP/EA: vertical과 달리 각 전하 상태마다 geometry를 별도로
        # 재최적화한 뒤(=이완된 구조) 에너지를 비교한다. 계산 비용이 vertical
        # 대비 2배 이상 늘어나므로 compute_adiabatic=False로 끌 수 있게 했다.
        print("[adiabatic] EA state geometry re-optimization")
        ea_adiabatic = _optimize_and_spe(
            elems_opt, xyz_opt, ea_charge, ea_spin,
            opt_xc, opt_basis, spe_xc, spe_basis,
            solvent_eps, device, "adiabatic EA"
        )
        print("[adiabatic] IP state geometry re-optimization")
        ip_adiabatic = _optimize_and_spe(
            elems_opt, xyz_opt, ip_charge, ip_spin,
            opt_xc, opt_basis, spe_xc, spe_basis,
            solvent_eps, device, "adiabatic IP"
        )

        adiabatic_ea_eV = float((energy - ea_adiabatic["energy_hartree"]) * HARTREE2EV)
        adiabatic_ip_eV = float((ip_adiabatic["energy_hartree"] - energy) * HARTREE2EV)
        ea_adiabatic_state = {
            "charge": ea_charge, "spin": ea_spin,
            "energy_hartree": ea_adiabatic["energy_hartree"],
            "xyz_opt": ea_adiabatic["xyz_opt"],
            "elems_opt": ea_adiabatic["elems_opt"],
        }
        ip_adiabatic_state = {
            "charge": ip_charge, "spin": ip_spin,
            "energy_hartree": ip_adiabatic["energy_hartree"],
            "xyz_opt": ip_adiabatic["xyz_opt"],
            "elems_opt": ip_adiabatic["elems_opt"],
        }

    wall_time_sec = time.time() - t0

    return {
        "dft_preset": dft_preset,
        "opt_xc": opt_xc, "opt_basis": opt_basis,
        "spe_xc": spe_xc, "spe_basis": spe_basis,
        "energy_hartree": float(energy),
        "frontier": frontier,
        "elems_opt": elems_opt,
        "xyz_opt": xyz_opt,
        "ea_state": {
            "charge": ea_charge,
            "spin": ea_spin,
            "energy_hartree": float(energy_ea_state),
        },
        "ip_state": {
            "charge": ip_charge,
            "spin": ip_spin,
            "energy_hartree": float(energy_ip_state),
        },
        "vertical_ea_eV": vertical_ea_eV,
        "vertical_ip_eV": vertical_ip_eV,
        "adiabatic_ea_eV": adiabatic_ea_eV,
        "adiabatic_ip_eV": adiabatic_ip_eV,
        "ea_adiabatic_state": ea_adiabatic_state,
        "ip_adiabatic_state": ip_adiabatic_state,
        "meta_lowdin": meta_lowdin,
        "reactive_fragment": reactive_fragment,
        "wall_time_sec": wall_time_sec,
        "mf": mf_sp,
        "mol_opt": mol_sp
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("xyz")
    parser.add_argument("--charge", type=int, required=True)
    parser.add_argument("--spin", type=int, required=True)
    parser.add_argument("--ea-charge", type=int, default=None,
                        help="Charge for vertical EA state (default: charge-1)")
    parser.add_argument("--ea-spin", type=int, default=None,
                        help="Spin for vertical EA state (default: auto-estimated)")
    parser.add_argument("--ip-charge", type=int, default=None,
                        help="Charge for vertical IP state (default: charge+1)")
    parser.add_argument("--ip-spin", type=int, default=None,
                        help="Spin for vertical IP state (default: auto-estimated)")
    parser.add_argument("--solvent-eps", type=float, default=None,
                        help="Override SMD dielectric constant "
                             "(default: EC's own value, 18.5)")
    parser.add_argument("--dft-preset", choices=list(DFT_PRESETS), default=DEFAULT_DFT_PRESET,
                        help="DFT level preset (opt/SPE functional+basis). "
                             "'b3lyp': B3LYP/6-311++G(d,p) for both opt & SPE. "
                             "'wb97x': wB97X-D3BJ/def2-SVPD opt, wB97X-D3BJ/def2-TZVPD SPE.")
    parser.add_argument("--no-adiabatic", action="store_true",
                        help="Skip adiabatic IP/EA (separate geometry re-optimization "
                             "for the charged states) to save compute time")
    parser.add_argument("--device",
                        choices=["cpu", "gpu"],
                        default="cpu")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help="Directory to save optimized xyz + result JSON")
    parser.add_argument("--tag", default=None,
                        help="Base filename for outputs (default: input xyz stem)")

    args = parser.parse_args()

    elems, xyz = read_xyz(args.xyz)

    result = run(
        elems,
        xyz,
        args.charge,
        args.spin,
        ea_charge=args.ea_charge,
        ea_spin=args.ea_spin,
        ip_charge=args.ip_charge,
        ip_spin=args.ip_spin,
        solvent_eps=args.solvent_eps,
        device=args.device,
        dft_preset=args.dft_preset,
        compute_adiabatic=not args.no_adiabatic
    )

    tag = args.tag or os.path.splitext(os.path.basename(args.xyz))[0]
    os.makedirs(args.output_dir, exist_ok=True)

    xyz_path = os.path.join(args.output_dir, f"{tag}_opt.xyz")
    write_xyz(
        xyz_path,
        result["elems_opt"],
        result["xyz_opt"],
        comment=(f"{result['opt_xc']}/{result['opt_basis']} optimized geometry, "
                 f"charge={args.charge} spin={args.spin}")
    )

    summary = {
        "input_xyz": args.xyz,
        "tag": tag,
        "dft_preset": result["dft_preset"],
        "opt_xc": result["opt_xc"],
        "opt_basis": result["opt_basis"],
        "spe_xc": result["spe_xc"],
        "spe_basis": result["spe_basis"],
        "solvent_eps": args.solvent_eps,
        "device": args.device,
        "neutral": {
            "charge": args.charge,
            "spin": args.spin,
            "energy_hartree": result["energy_hartree"],
        },
        "frontier": result["frontier"],
        "ea_state": result["ea_state"],
        "ip_state": result["ip_state"],
        "vertical_ea_eV": result["vertical_ea_eV"],
        "vertical_ip_eV": result["vertical_ip_eV"],
        "adiabatic_ea_eV": result["adiabatic_ea_eV"],
        "adiabatic_ip_eV": result["adiabatic_ip_eV"],
        "meta_lowdin": result["meta_lowdin"],
        "reactive_fragment": result["reactive_fragment"],
        "wall_time_sec": result["wall_time_sec"],
        "optimized_xyz_path": xyz_path,
    }

    json_path = os.path.join(args.output_dir, f"{tag}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
