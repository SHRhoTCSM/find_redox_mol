#!/usr/bin/env python3
"""
li_ec4_homolumo.py
------------------
Li(EC)4 클러스터의 HOMO/LUMO를 계산합니다. (기본 GPU: gpu4pyscf, 실패 시 자동 CPU)

절차
  1) 시작 구조 확보
       - argv[1]로 xyz 경로를 주면 그 파일을 사용
       - 없으면 cluster_share/clusters_radius/ 의 SSIP_*.xyz 중
         'EC 분자가 정확히 4개'인 파일(= 순수 Li(EC)4, 41원자)을 찾아 사용
         (EC = 고리형 C3H4O3, 원자 10개 / DMC = C3H6O3, 원자 12개 로 구분)
  2) 구조 최적화 : B3LYP/6-311++G(d,p), CPCM(acetonitrile)
  3) HOMO/LUMO   : 최적 구조에서 동일 이론수준으로 단일점 계산

전하/스핀
  Li(EC)4 = Li+ + 4×(중성 EC)  →  charge = +1, spin = 0 (닫힌 껍질)

백엔드
  --device 기본값은 'gpu' (gpu4pyscf). GPU 초기화가 실패하면 자동으로 CPU로 전환합니다.
  이 노드는 커널 드라이버가 CUDA 12.4(550.x)까지만 지원하지만, 스크립트 시작 시
  /usr/local/cuda-12.8/compat 의 forward-compat libcuda(570.x)를 LD_LIBRARY_PATH에
  자동으로 주입하고 재실행하므로 재부팅/sudo 없이 GPU를 사용할 수 있습니다.
  (compat 경로가 없거나 GPU 초기화가 실패하면 자동 CPU 폴백)

실행 예)
  python li_ec4_homolumo.py                       # clusters_radius에서 4-EC SSIP 자동 선택
  python li_ec4_homolumo.py my_Li_EC4.xyz         # 기존 xyz 사용
  python li_ec4_homolumo.py --frame 9500          # 특정 프레임의 SSIP 파일 선택
"""

import os
import sys

# ── CUDA forward-compatibility 자동 적용 ─────────────────────────────────────
# 이 노드의 커널 드라이버는 CUDA 12.4(550.x)까지만 지원하지만, cupy/gpu4pyscf는
# CUDA 12.9 PTX를 담고 있어 그대로는 JIT에 실패한다("failed in block_diag kernel").
# /usr/local/cuda-12.8/compat 의 forward-compat libcuda(570.x)를 LD_LIBRARY_PATH
# 앞에 놓으면 재부팅/sudo 없이 user-space 드라이버만 올려 GPU를 쓸 수 있다.
# LD_LIBRARY_PATH는 프로세스 시작 시점에만 반영되므로, 없으면 추가 후 자기 자신을
# 재실행(os.execv)한다. (무한 재실행 방지: _LI_EC4_COMPAT_REEXEC 가드)
_CUDA_COMPAT = '/usr/local/cuda-12.8/compat'
if __name__ == '__main__' and os.environ.get('_LI_EC4_COMPAT_REEXEC') != '1':
    _changed = False
    # (1) forward-compat libcuda(570.x) 주입 → 재부팅/sudo 없이 GPU 사용
    if (os.path.isdir(_CUDA_COMPAT)
            and _CUDA_COMPAT not in os.environ.get('LD_LIBRARY_PATH', '')):
        os.environ['LD_LIBRARY_PATH'] = (
            _CUDA_COMPAT + os.pathsep + os.environ.get('LD_LIBRARY_PATH', ''))
        _changed = True
    # (2) UTF-8 모드 강제 → pyscf가 한글 주석 스크립트를 로그에 dump할 때 ascii 오류 방지
    if os.environ.get('PYTHONUTF8') != '1':
        os.environ['PYTHONUTF8'] = '1'
        _changed = True
    if _changed:
        os.environ['_LI_EC4_COMPAT_REEXEC'] = '1'
        os.execv(sys.executable, [sys.executable] + sys.argv)

import glob
import argparse
import csv
from collections import deque, Counter

import numpy as np

# ── 계산 설정 ────────────────────────────────────────────────────────────────
XC          = 'b3lyp'
BASIS       = '6-311++g(d,p)'
SOLVENT_EPS = 35.688          # acetonitrile (MeCN) 유전상수
SOLVENT_NAME = 'acetonitrile'
CHARGE      = 1               # Li+
SPIN        = 0               # 닫힌 껍질 (짝수 전자)

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
CLUSTERS_DIR = os.path.join(BASE_DIR, 'cluster_share', 'clusters_radius')
EC_SIZE  = 10                 # EC(C3H4O3) 원자 수 (DMC=12와 구분)
EC_COMPOSITION = {'C': 3, 'H': 4, 'O': 3}
N_EC     = 4                  # Li(EC)4
# ────────────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════
#  1) clusters_radius 에서 Li(EC)4 (EC 4개) SSIP 클러스터 찾기
# ══════════════════════════════════════════════════════════════════════════
def find_molecules(elems: list[str], xyz: np.ndarray) -> list[list[int]]:
    """클러스터 좌표(카테시안, Li 중심)에서 공유결합 연결성으로 분자를 찾습니다.

    Li는 배위 이온이므로 제외하고, 나머지 원자들을 BFS로 묶습니다.
    (클러스터 파일은 이미 최소 이미지 보정된 국소 좌표라 PBC 불필요)
    """
    BOND_CUT = {('C', 'C'): 1.8, ('C', 'O'): 1.7, ('C', 'H'): 1.3,
                ('H', 'O'): 1.1, ('F', 'P'): 2.0}

    def cut(a, b):
        return BOND_CUT.get(tuple(sorted([a, b])), 0.0)

    idx = [i for i in range(len(elems)) if elems[i] != 'Li']
    adj = {i: set() for i in idx}
    for a in range(len(idx)):
        i = idx[a]
        for b in range(a + 1, len(idx)):
            j = idx[b]
            c = cut(elems[i], elems[j])
            if c == 0.0:
                continue
            dr = xyz[i] - xyz[j]
            if dr.dot(dr) < c * c:
                adj[i].add(j)
                adj[j].add(i)

    seen: set[int] = set()
    mols: list[list[int]] = []
    for i in idx:
        if i in seen:
            continue
        comp, q = [], deque([i])
        while q:
            u = q.popleft()
            if u in seen:
                continue
            seen.add(u)
            comp.append(u)
            q.extend(adj[u] - seen)
        mols.append(sorted(comp))
    return mols


def count_ec(elems: list[str], xyz: np.ndarray) -> int:
    """클러스터에 포함된 EC(C3H4O3, 10원자) 분자의 개수를 셀니다."""
    n = 0
    for m in find_molecules(elems, xyz):
        if len(m) != EC_SIZE:
            continue
        comp = Counter(elems[i] for i in m)
        if all(comp.get(k, 0) == v for k, v in EC_COMPOSITION.items()):
            n += 1
    return n


def find_li_ec4_files(clusters_dir: str = CLUSTERS_DIR,
                      frame: int | None = None) -> tuple[str | None, list[str]]:
    """clusters_radius 의 SSIP_*.xyz 중 EC가 정확히 4개인 파일을 찾습니다.

    반환: (선택된 파일 경로, EC=4인 모든 파일 목록)
      frame 이 주어지면 파일명(SSIP_{frame:06d}_*.xyz)이 일치하는 것을 우선 선택,
      없으면 목록의 첫 번째 파일을 선택합니다.
    """
    matches: list[str] = []
    for path in sorted(glob.glob(os.path.join(clusters_dir, 'SSIP_*.xyz'))):
        elems, xyz = read_xyz(path)
        if count_ec(elems, xyz) == N_EC:
            matches.append(path)

    if not matches:
        return None, matches

    if frame is not None:
        tag = f'_{frame:06d}_'
        for path in matches:
            if tag in os.path.basename(path):
                return path, matches

    return matches[0], matches

def read_xyz(path: str) -> tuple[list[str], np.ndarray]:
    with open(path) as f:
        n = int(f.readline())
        f.readline()
        elems, xyz = [], []
        for _ in range(n):
            t = f.readline().split()
            elems.append(t[0])
            xyz.append([float(v) for v in t[1:4]])
    return elems, np.array(xyz)


def write_xyz(path, elems, xyz, comment=''):
    with open(path, 'w') as f:
        f.write(f"{len(elems)}\n{comment}\n")
        for e, p in zip(elems, xyz):
            f.write(f"{e} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def get_ec_groups(elems: list[str], xyz: np.ndarray) -> list[list[int]]:
    """좌표에 포함된 EC 분자들의 atom index 그룹을 반환합니다."""
    ec_groups: list[list[int]] = []
    for mol in find_molecules(elems, xyz):
        if len(mol) != EC_SIZE:
            continue
        comp = Counter(elems[i] for i in mol)
        if all(comp.get(k, 0) == v for k, v in EC_COMPOSITION.items()):
            ec_groups.append(mol)
    return ec_groups


def mulliken_mo_atom_populations(mol, mo_coeff, mo_idx: int) -> np.ndarray:
    """단일 MO의 Mulliken AO population을 atom 단위로 합산해 반환합니다.

    반환값은 각 atom의 기여도(합계 ≈ 1.0)입니다.
    """
    coeff = mo_coeff[:, mo_idx]
    if hasattr(coeff, 'get'):
        coeff = coeff.get()
    coeff = np.asarray(coeff)

    overlap = mol.intor_symmetric('int1e_ovlp')
    if hasattr(overlap, 'get'):
        overlap = overlap.get()
    overlap = np.asarray(overlap)

    ao_pop = coeff * (overlap @ coeff)
    atom_pop = np.zeros(mol.natm)
    aoslices = mol.aoslice_by_atom()
    for atom_idx, (_, _, ao_start, ao_stop) in enumerate(aoslices):
        atom_pop[atom_idx] = ao_pop[ao_start:ao_stop].sum().real
    return atom_pop


def meta_lowdin_mo_atom_populations(mol, mo_coeff, mo_idx: int) -> np.ndarray:
    """meta-Lowdin orthogonal AO basis에서 MO population을 atom별로 합산합니다."""
    from pyscf.lo import orth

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


def iao_mo_atom_populations(mol, mo_coeff, mo_occ, mo_idx: int) -> np.ndarray:
    """IAO 기반 Mulliken population을 atom별로 반환합니다."""
    from pyscf.lo import iao as lo_iao

    coeff = mo_coeff[:, mo_idx]
    if hasattr(coeff, 'get'):
        coeff = coeff.get()
    coeff = np.asarray(coeff)

    mo_coeff_arr = mo_coeff
    if hasattr(mo_coeff_arr, 'get'):
        mo_coeff_arr = mo_coeff_arr.get()
    mo_coeff_arr = np.asarray(mo_coeff_arr)

    mo_occ_arr = mo_occ
    if hasattr(mo_occ_arr, 'get'):
        mo_occ_arr = mo_occ_arr.get()
    mo_occ_arr = np.asarray(mo_occ_arr)

    occ_orbs = mo_coeff_arr[:, mo_occ_arr > 0]
    iaos = lo_iao.iao(mol, occ_orbs)
    dm = np.outer(coeff, coeff.conj())
    _, atom_pop = lo_iao.fast_iao_mullikan_pop(mol, dm, iaos, verbose=0)
    atom_pop = np.asarray(atom_pop, dtype=float)
    total = atom_pop.sum()
    if abs(total) > 1e-12:
        atom_pop = atom_pop / total
    return atom_pop


def atom_populations_by_method(mol, mo_coeff, mo_occ, mo_idx: int,
                               method: str) -> np.ndarray:
    method = method.lower()
    if method == 'mulliken':
        return mulliken_mo_atom_populations(mol, mo_coeff, mo_idx)
    if method == 'iao':
        return iao_mo_atom_populations(mol, mo_coeff, mo_occ, mo_idx)
    if method in {'meta_lowdin', 'metalowdin', 'meta-lowdin'}:
        return meta_lowdin_mo_atom_populations(mol, mo_coeff, mo_idx)
    raise ValueError(f'Unknown population method: {method}')


def summarize_ec_contributions(elems: list[str], xyz: np.ndarray,
                                mol, mo_coeff, mo_occ, mo_idx: int,
                                label: str, method: str) -> tuple[np.ndarray, list[list[int]]]:
    """MO 하나의 atom population을 EC별로 합산해 요약합니다."""
    atom_pop = atom_populations_by_method(mol, mo_coeff, mo_occ, mo_idx, method)
    ec_groups = get_ec_groups(elems, xyz)

    raw_ec_pops = np.array([atom_pop[group].sum() for group in ec_groups], dtype=float)
    total = raw_ec_pops.sum()
    ec_pops = raw_ec_pops.copy()
    if abs(total) > 1e-12:
        ec_pops = ec_pops / total

    method_title = method.replace('_', '-').title()
    print(f"\n[{label}] {method_title} MO population by EC")
    for ec_idx, pop in enumerate(ec_pops, start=1):
        print(f"  EC{ec_idx:02d}: {pop:8.4f}  ({pop * 100:6.2f}%)")

    save_ec_contributions(label, method, ec_groups, raw_ec_pops, ec_pops, total)

    return ec_pops, ec_groups


def save_ec_contributions(label: str,
                          method: str,
                          ec_groups: list[list[int]],
                          raw_ec_pops: np.ndarray,
                          ec_pops: np.ndarray,
                          total: float) -> None:
    """EC별 기여도를 CSV/TXT로 저장합니다."""
    method_key = method.lower().replace('-', '_')
    csv_path = os.path.join(BASE_DIR, f'Li_EC4_{label.lower()}_{method_key}_ec_contributions.csv')
    txt_path = os.path.join(BASE_DIR, f'Li_EC4_{label.lower()}_{method_key}_ec_contributions.txt')

    header = [
        'ec_index',
        'atom_indices',
        'raw_population',
        'normalized_fraction',
        'percentage',
    ]

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for ec_idx, (group, raw_pop, frac_pop) in enumerate(zip(ec_groups, raw_ec_pops, ec_pops), start=1):
            writer.writerow([
                f'EC{ec_idx:02d}',
                ' '.join(str(i) for i in group),
                f'{raw_pop:.10f}',
                f'{frac_pop:.10f}',
                f'{frac_pop * 100:.4f}',
            ])

    with open(txt_path, 'w') as f:
        f.write(f'Label: {label}\n')
        f.write(f'Method: {method_key}\n')
        f.write(f'Total EC population sum: {total:.10f}\n')
        f.write('EC  atom_indices  raw_population  normalized_fraction  percentage\n')
        for ec_idx, (group, raw_pop, frac_pop) in enumerate(zip(ec_groups, raw_ec_pops, ec_pops), start=1):
            atoms = ' '.join(str(i) for i in group)
            f.write(
                f'EC{ec_idx:02d}  {atoms}  {raw_pop:.10f}  '
                f'{frac_pop:.10f}  {frac_pop * 100:.4f}%\n'
            )

    print(f"  -> saved: {os.path.basename(csv_path)}")
    print(f"  -> saved: {os.path.basename(txt_path)}")


# ══════════════════════════════════════════════════════════════════════════
#  2) PySCF 계산 (구조 최적화 + HOMO/LUMO)
# ══════════════════════════════════════════════════════════════════════════
def make_mf(mol, device='cpu'):
    """CPCM(acetonitrile)을 적용한 B3LYP RKS 객체를 만듭니다.

    device='gpu' 이면 gpu4pyscf, 'cpu' 이면 순정 pyscf를 사용합니다.
    (GPU 사용 가능 여부는 run()에서 gpu_available()로 미리 확인합니다.)
    """
    if device == 'gpu':
        from gpu4pyscf import dft
    else:
        from pyscf import dft
    mf = dft.RKS(mol, xc=XC)
    mf = mf.PCM()                          # 분극 연속체 모델
    mf.with_solvent.method = 'C-PCM'       # CPCM
    mf.with_solvent.eps = SOLVENT_EPS      # acetonitrile
    mf.grids.atom_grid = (99, 590)         # 조밀 격자 (정확도)
    mf.conv_tol = 1e-9
    return mf


def gpu_available() -> bool:
    """gpu4pyscf로 소형 SCF를 시도해 GPU 사용 가능 여부를 확인합니다.

    드라이버/툴체인 불일치(PTX) 등으로 실패하면 False를 반환합니다.
    """
    try:
        import pyscf
        from gpu4pyscf import dft as gdft
        m = pyscf.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        gdft.RKS(m, xc='b3lyp').kernel()
        return True
    except Exception as exc:                       # noqa: BLE001
        print(f"[WARN] GPU를 사용할 수 없어 CPU로 전환합니다 "
              f"({type(exc).__name__}: {exc})")
        return False


def run(elems, xyz0, device='cpu', nthreads=None):
    import pyscf
    from pyscf import lib
    from pyscf.geomopt.geometric_solver import optimize

    if nthreads:
        lib.num_threads(nthreads)

    # GPU 기본이지만 초기화 실패 시 CPU로 자동 폴백
    if device == 'gpu' and not gpu_available():
        device = 'cpu'

    atom = [(e, tuple(p)) for e, p in zip(elems, xyz0)]
    mol = pyscf.M(atom=atom, basis=BASIS, charge=CHARGE, spin=SPIN,
                  unit='Angstrom', verbose=4)

    print("=" * 60)
    print(f"System   : Li(EC)4   (atoms={mol.natm}, charge={CHARGE}, spin={SPIN})")
    print(f"Method   : B3LYP / {BASIS}")
    print(f"Solvent  : CPCM ({SOLVENT_NAME}, eps={SOLVENT_EPS})")
    print(f"Backend  : {device.upper()}   (threads={lib.num_threads()})")
    print("=" * 60)

    # ── (2) 구조 최적화 ────────────────────────────────────────────────────
    print("\n[1/2] Geometry optimization ...")
    mf = make_mf(mol, device)
    mol_opt = optimize(mf, maxsteps=100)

    # 최적 구조 저장
    opt_elems = [mol_opt.atom_symbol(i) for i in range(mol_opt.natm)]
    opt_xyz   = mol_opt.atom_coords(unit='Angstrom')
    write_xyz(os.path.join(BASE_DIR, 'Li_EC4_opt.xyz'),
              opt_elems, opt_xyz, comment='Li(EC)4 B3LYP/6-311++G(d,p) CPCM(MeCN)')
    print("  -> optimized geometry saved: Li_EC4_opt.xyz")

    # ── (3) 최적 구조에서 HOMO/LUMO 단일점 ─────────────────────────────────
    print("\n[2/2] Single-point HOMO/LUMO at optimized geometry ...")
    mf2 = make_mf(mol_opt, device)
    e_tot = mf2.kernel()

    mo_e = mf2.mo_energy
    if hasattr(mo_e, 'get'):      # cupy → numpy
        mo_e = mo_e.get()
    occ = mf2.mo_occ
    if hasattr(occ, 'get'):
        occ = occ.get()

    homo_idx = np.where(occ > 0)[0][-1]
    lumo_idx = homo_idx + 1
    HARTREE2EV = 27.211386245988
    homo = mo_e[homo_idx] * HARTREE2EV
    lumo = mo_e[lumo_idx] * HARTREE2EV
    gap  = lumo - homo

    # EC별 MO population 기여도: Mulliken / IAO / meta-Lowdin
    for method in ('mulliken', 'iao', 'meta_lowdin'):
        summarize_ec_contributions(elems, xyz0, mol_opt, mf2.mo_coeff, mf2.mo_occ,
                                    homo_idx, 'HOMO', method)
        summarize_ec_contributions(elems, xyz0, mol_opt, mf2.mo_coeff, mf2.mo_occ,
                                    lumo_idx, 'LUMO', method)

    print("\n" + "=" * 60)
    print("RESULTS  (B3LYP/6-311++G(d,p), CPCM acetonitrile)")
    print("-" * 60)
    print(f"  Total energy : {e_tot:.8f} Hartree")
    print(f"  HOMO         : {homo:.4f} eV   (MO #{homo_idx})")
    print(f"  LUMO         : {lumo:.4f} eV   (MO #{lumo_idx})")
    print(f"  HOMO-LUMO gap: {gap:.4f} eV")
    print("=" * 60)
    return dict(e_tot=e_tot, homo=homo, lumo=lumo, gap=gap)


# ══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description='Li(EC)4 HOMO/LUMO (B3LYP/CPCM)')
    ap.add_argument('xyz', nargs='?', default=None,
                    help='Li(EC)4 xyz 파일 (없으면 clusters_radius에서 자동 선택)')
    ap.add_argument('--frame', type=int, default=9000,
                    help='선택할 SSIP 파일의 프레임 번호 (기본 9000)')
    ap.add_argument('--cluster-dir', default=CLUSTERS_DIR,
                    help='SSIP_*.xyz 클러스터 디렉토리 (기본 cluster_share/clusters_radius)')
    ap.add_argument('--device', choices=['cpu', 'gpu'], default='gpu',
                    help='계산 백엔드 (기본 gpu; GPU 초기화 실패 시 자동 CPU 폴백)')
    ap.add_argument('--threads', type=int, default=None,
                    help='CPU 스레드 수 (기본 pyscf 자동)')
    args = ap.parse_args()

    if args.xyz:
        print(f"Reading start geometry from: {args.xyz}")
        elems, xyz0 = read_xyz(args.xyz)
    else:
        print(f"Searching Li(EC)4 (EC=4) SSIP clusters in: {args.cluster_dir}")
        path, matches = find_li_ec4_files(args.cluster_dir, args.frame)
        if path is None:
            raise SystemExit(
                f"[ERROR] EC가 4개인 SSIP 파일을 찾지 못했습니다: {args.cluster_dir}")
        print(f"  -> {len(matches)}개의 4-EC SSIP 파일 발견, 선택: {os.path.basename(path)}")
        elems, xyz0 = read_xyz(path)
        start_path = os.path.join(BASE_DIR, 'Li_EC4_start.xyz')
        write_xyz(start_path, elems, xyz0,
                  comment=f'Li(EC)4 from {os.path.basename(path)}')
        print(f"  -> start geometry saved: {start_path}  ({len(elems)} atoms)")

    run(elems, xyz0, device=args.device, nthreads=args.threads)


if __name__ == '__main__':
    main()
