#!/usr/bin/env python3
"""
extract_clusters_radius.py
--------------------------
XDATCAR에서 Li 용매화 껍질 클러스터를 반경 기반으로 추출하여
clusters_radius/ 디렉토리에 xyz 파일로 저장합니다.

clusters_vasp/ 는 "가장 가까운 N개의 분자" 기준으로 추출된 파일이고,
clusters_radius/ 는 "고정 반경 R 이내의 모든 분자"를 포함합니다.

출력 파일명 규칙: {TYPE}_{FRAME:06d}_{LI_IDX:04d}.xyz
  TYPE    : CIP  – Li-F 최소거리 < cip_cutoff (Contact Ion Pair)
                   PF6의 F가 Li 1차 배위껍질에 진입
            SSIP – 그 외                       (Solvent-Separated Ion Pair)
  FRAME   : XDATCAR configuration 번호 (0-indexed)
  LI_IDX  : 시스템 내 Li 원자 인덱스 (0-indexed, 3개의 Li 중 0/1/2)

시스템 조성과 원자 개수는 XDATCAR 헤더(원소명/개수 줄)에서 자동으로 읽습니다.
예) C(99) F(18) H(162) Li(3) O(99) P(3)  →  15 DMC + 18 EC + 3 LiPF6 (총 384 원자)
"""

import numpy as np
import os
from collections import defaultdict, deque

# ── 사용자 설정 파라미터 ─────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
CLUSTER_DIR = os.path.join(BASE_DIR, 'cluster_share')
XDATCAR     = os.path.join(CLUSTER_DIR, 'XDATCAR')
OUT_DIR     = os.path.join(CLUSTER_DIR, 'clusters_radius')

# ── 클러스터 선택 방식 (둘 중 하나만 선택) ──────────────────────────
#   'nmol'   : 중심에서 가장 가까운 N개의 분자를 선택
#   'radius' : 중심에서 반경 R(Å) 이내의 모든 분자를 선택
SELECTION_MODE = 'nmol'

N_MOL       = 4     # SELECTION_MODE='nmol' 일 때 포함할 분자 개수 (중심 분자 제외)
RADIUS      = 4.5   # SELECTION_MODE='radius' 일 때 중심으로부터의 반경 (Å)

# ── 중심(center) 선택 ───────────────────────────────────────
# 이 원소를 포함하는 분자(또는 단원자 이온)를 클러스터의 중심으로 사용합니다.
#   'Li' → 3개의 Li 각각을 중심으로 (기존 동작과 동일)
#   'P'  → PF6 음이온을 중심으로,  'C'/'O' → 용매 분자를 중심으로 등
CENTER_ELEMENT = 'Li'

CIP_CUTOFF  = 2.22  # Å – 중심-F 최소거리가 이 값 미만이면 CIP로 분류
START_FRAME = 9000  # 추출 시작 프레임 (inclusive)
END_FRAME   = 10000 # 추출 종료 프레임 (exclusive)
# ────────────────────────────────────────────────────────────────────────────


def read_system_info(path: str):
    """
    XDATCAR(또는 POSCAR) 헤더에서 원소 종류/개수를 읽어
    (species, counts, natoms, elements, idx)를 반환합니다.

    VASP 헤더 형식:
      line0: comment
      line1: scale
      line2-4: 격자 벡터
      line5: 원소명   (예: C F H Li O P)
      line6: 원자 개수 (예: 99 18 162 3 99 3)
    """
    with open(path) as f:
        header = [f.readline() for _ in range(7)]

    species = header[5].split()
    counts  = [int(x) for x in header[6].split()]
    if len(species) != len(counts):
        raise ValueError(f"원소명/개수 줄 불일치: {species} vs {counts}")

    natoms = sum(counts)

    # 원자 인덱스 → 원소 기호
    elements: list[str] = []
    for sym, n in zip(species, counts):
        elements.extend([sym] * n)

    # 원소별 원자 인덱스 (반복 원소도 누적)
    idx: dict[str, list[int]] = {}
    start = 0
    for sym, n in zip(species, counts):
        idx.setdefault(sym, []).extend(range(start, start + n))
        start += n

    return species, counts, natoms, elements, idx


# ── 시스템 정보 자동 파싱 (XDATCAR 헤더에서) ────────────────────────────────
SPECIES, COUNTS, NATOMS, ELEMENTS, IDX = read_system_info(XDATCAR)

LI_IDX = IDX.get('Li', [])  # 중심 양이온
P_IDX  = IDX.get('P', [])   # PF6의 인
F_IDX  = IDX.get('F', [])   # PF6의 플루오린 (CIP/SSIP 판정용)
# ────────────────────────────────────────────────────────────────────────────


def read_xdatcar_header(path: str) -> tuple[np.ndarray, np.ndarray]:
    """XDATCAR 헤더에서 격자 벡터와 첫 번째 프레임의 분수 좌표를 반환합니다."""
    with open(path) as f:
        lines = f.readlines()
    scale  = float(lines[1].strip())
    cell   = np.array([[float(x) for x in lines[i].split()[:3]]
                       for i in range(2, 5)]) * scale
    # 첫 프레임 분수 좌표 (분자 연결성 구축용)
    frac0  = np.array([[float(x) for x in lines[7 + 1 + i].split()[:3]]
                       for i in range(NATOMS)])
    return cell, frac0


def build_molecule_list(frac: np.ndarray, cell: np.ndarray) -> list[list[int]]:
    """
    첫 프레임의 분수 좌표와 격자 벡터를 이용해 분자 연결성(BFS)을 구축합니다.
    모든 원자를 포함하며, Li 등 결합이 없는 단원자 이온은 단독 분자가 됩니다.

    공유결합 거리 임계값 (Å):
      C-C: 1.8,  C-O: 1.7,  C-H: 1.3,  P-F: 2.0
    """
    # 직교 셀 가정 (셀 대각선 성분)
    cell_len = np.array([cell[0, 0], cell[1, 1], cell[2, 2]])

    # 공유결합 cutoff (원소 쌍 → 거리 임계값 Å)
    BOND_CUT: dict[tuple[str, str], float] = {
        ('C', 'C'): 1.8,
        ('C', 'O'): 1.7,
        ('C', 'H'): 1.3,
        ('H', 'O'): 1.1,
        ('F', 'P'): 2.0,   # sorted(['F','P']) = ['F','P'] → ('F','P')
    }

    def get_cut(e1: str, e2: str) -> float:
        return BOND_CUT.get(tuple(sorted([e1, e2])), 0.0)  # type: ignore

    # 모든 원자를 대상 (Li 등 단원자 이온 포함)
    atom_list = list(range(NATOMS))

    # 인접 리스트 구축 (O(N²) – 한 번만 실행)
    adj: dict[int, set[int]] = defaultdict(set)
    frac_nl = frac[atom_list]

    for ii, i in enumerate(atom_list):
        for jj in range(ii + 1, len(atom_list)):
            j  = atom_list[jj]
            ei, ej = ELEMENTS[i], ELEMENTS[j]
            cut = get_cut(ei, ej)
            if cut == 0.0:
                continue
            dr = frac_nl[ii] - frac_nl[jj]
            dr -= np.round(dr)               # 분수 좌표 최소 이미지
            dr_cart = dr * cell_len           # Å 변환 (직교 가정)
            if np.dot(dr_cart, dr_cart) < cut * cut:
                adj[i].add(j)
                adj[j].add(i)

    # BFS로 연결 성분(분자) 탐색
    visited: set[int] = set()
    molecules: list[list[int]] = []
    for i in atom_list:
        if i in visited:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([i])
        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            comp.append(node)
            queue.extend(adj[node] - visited)
        molecules.append(sorted(comp))

    return molecules


def iter_frames(path: str, cell_len: np.ndarray):
    """
    XDATCAR를 스트리밍으로 읽어 (frame_number, cart_coords_Nx3)을 yield합니다.
    START_FRAME ~ END_FRAME-1 범위의 프레임만 반환합니다.
    """
    block = 1 + NATOMS  # 프레임당 줄 수 (헤더 1 + 좌표 NATOMS)
    header_lines = 7

    with open(path) as f:
        # 헤더 건너뜀
        for _ in range(header_lines):
            f.readline()

        frame_count = 0
        while True:
            hdr = f.readline()
            if not hdr:
                break
            if not hdr.strip().startswith('Direct'):
                continue
            # XDATCAR의 configuration 번호는 1-indexed → 0-indexed 프레임으로 보정
            # (clusters_vasp 정답 파일이 0-indexed 프레임 번호를 사용)
            frame = int(hdr.split('=')[1].strip()) - 1
            frac_lines = [f.readline() for _ in range(NATOMS)]

            if frame < START_FRAME:
                frame_count += 1
                continue
            if frame >= END_FRAME:
                break

            frac = np.array([[float(x) for x in l.split()[:3]]
                              for l in frac_lines])
            cart = frac * cell_len  # Å (직교 셀 가정)
            yield frame, cart
            frame_count += 1


def min_image_distances(ref_cart: np.ndarray,
                        all_cart: np.ndarray,
                        cell_len: np.ndarray) -> np.ndarray:
    """
    ref_cart (3,) 로부터 all_cart (N,3) 각 원자까지의
    최소 이미지 거리 (Å)를 반환합니다. (직교 셀 전용)
    """
    dr    = all_cart - ref_cart           # (N, 3)
    # 최소 이미지 보정
    dr   -= np.round(dr / cell_len) * cell_len
    dists = np.sqrt((dr * dr).sum(axis=1))
    return dists, dr


def write_xyz(path: str,
              atoms_cart: np.ndarray,
              elements: list[str],
              comment: str) -> None:
    """xyz 파일을 저장합니다. Li를 첫 번째 원자로 고정합니다."""
    n = len(elements)
    with open(path, 'w') as f:
        f.write(f"{n}\n{comment}\n")
        for elem, pos in zip(elements, atoms_cart):
            f.write(f"{elem} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}\n")


def unwrap_molecule(mol: list[int],
                    cart: np.ndarray,
                    cell_len: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    periodic box 경계에 걸친 분자를 unwrap하여 연속된(끊기지 않은) 좌표를 반환합니다.
    첫 번째 원자를 기준으로 나머지 원자를 최소 이미지로 이동시킵니다.
    (분자 크기 < 셀 절반 가정 — EC/DMC/PF6 등 소분자에 항상 성립)

    반환: (unwrapped_positions (M,3), COG (3,))
          COG = 분자를 이루는 모든 원자의 평균 좌표 (center of geometry)
    """
    ref = cart[mol[0]]
    pos = np.zeros((len(mol), 3))
    for k, atom_idx in enumerate(mol):
        d = cart[atom_idx] - ref
        d -= np.round(d / cell_len) * cell_len   # 최소 이미지 (직교 셀)
        pos[k] = ref + d
    cog = pos.mean(axis=0)
    return pos, cog


def select_molecules(center_mol: list[int],
                     center_cog: np.ndarray,
                     cart: np.ndarray,
                     cell_len: np.ndarray,
                     mol_of_atom: dict[int, int]) -> list[int]:
    """
    SELECTION_MODE에 따라 중심 주변 분자를 선택하여 분자 id 리스트를 반환합니다.
    자기 자신(center_mol)은 제외하며, 탐색 시 periodic boundary를 고려합니다.

    'nmol'   : 중심 COG로부터 가까운 원자부터 순회하면서, 각 원자가 속한
               분자를 누적. 서로 다른 분자 개수가 N_MOL이 되면 탐색 종료.
    'radius' : 중심 COG로부터 어떤 원자라도 RADIUS 이내이면 그 분자를 포함.
    """
    center_set = set(center_mol)

    # 중심 COG로부터 모든 원자까지의 최소 이미지 거리 (PBC 처리)
    dr    = cart - center_cog
    dr   -= np.round(dr / cell_len) * cell_len
    dists = np.sqrt((dr * dr).sum(axis=1))

    # 가까운 원자 순서로 정렬
    order = np.argsort(dists, kind='stable')

    selected: list[int] = []
    seen: set[int] = set()

    for atom_idx in order:
        ai = int(atom_idx)
        if ai in center_set:            # 자기 자신(중심 분자) 제외
            continue

        if SELECTION_MODE == 'radius' and dists[ai] >= RADIUS:
            break                        # 정렬되어 있으므로 이후는 모두 밖

        mid = mol_of_atom[ai]
        if mid in seen:
            continue
        seen.add(mid)
        selected.append(mid)

        if SELECTION_MODE == 'nmol' and len(selected) >= N_MOL:
            break                        # N개 분자 도달 → 탐색 종료

    if SELECTION_MODE not in ('nmol', 'radius'):
        raise ValueError(f"알 수 없는 SELECTION_MODE: {SELECTION_MODE}")

    return selected


def assemble_cluster(center_mol: list[int],
                     selected_mids: list[int],
                     molecules: list[list[int]],
                     cart: np.ndarray,
                     cell_len: np.ndarray,
                     center_cog: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """
    중심 분자를 원점(COG 기준)에 두고, 선택된 분자들을 최소 이미지로 배치합니다.
    각 분자는 개별적으로 unwrap하여 형태를 보존하고, 분자 COG를 최소 이미지로
    중심 COG에 대해 배치하므로 경계에 걸친 분자도 끊기지 않습니다.
    """
    positions: list[np.ndarray] = []
    elements: list[str] = []

    for mol in [center_mol] + [molecules[mid] for mid in selected_mids]:
        u, g = unwrap_molecule(mol, cart, cell_len)
        d  = g - center_cog
        d -= np.round(d / cell_len) * cell_len   # 분자 COG의 최소 이미지 변위
        shift = d - g                            # atom = u + shift → 분자 COG를 d에 배치
        for k, atom_idx in enumerate(mol):
            elements.append(ELEMENTS[atom_idx])
            positions.append(u[k] + shift)

    return np.array(positions), elements


def process_frame(cfg: int,
                  cart: np.ndarray,
                  cell_len: np.ndarray,
                  molecules: list[list[int]],
                  mol_of_atom: dict[int, int],
                  center_mids: list[int]) -> list[str]:
    """
    하나의 프레임에서 모든 중심 분자에 대해 클러스터를 추출하고 xyz로 저장합니다.
    각 중심의 화학종 라벨(SSIP/CIP/AGG) 리스트를 반환합니다.
    """
    labels: list[str] = []
    for center_local_idx, center_mid in enumerate(center_mids):
        center_mol = molecules[center_mid]

        # ── 중심 분자 unwrap → COG ────────────────────────────────────────
        _, center_cog = unwrap_molecule(center_mol, cart, cell_len)
        center_set = set(center_mol)

        # ── SSIP/CIP/AGG 분류 ─────────────────────────────────────────────
        # 중심 COG로부터 CIP_CUTOFF 이내에 F를 가진 서로 다른 음이온(PF6) 개수로 판정
        #   0개 → SSIP,  1개 → CIP,  2개 이상 → AGG
        f_ext = [i for i in F_IDX if i not in center_set]
        coord_anions: set[int] = set()
        if f_ext:
            drf    = cart[f_ext] - center_cog
            drf   -= np.round(drf / cell_len) * cell_len
            fdist  = np.sqrt((drf * drf).sum(axis=1))
            for fi, d in zip(f_ext, fdist):
                if d < CIP_CUTOFF:
                    coord_anions.add(mol_of_atom[fi])
        n_coord_anion = len(coord_anions)
        if n_coord_anion == 0:
            label = 'SSIP'
        elif n_coord_anion == 1:
            label = 'CIP'
        else:
            label = 'AGG'
        labels.append(label)

        # ── 분자 선택 (nmol 또는 radius) ──────────────────────────────────
        selected_mids = select_molecules(center_mol, center_cog,
                                          cart, cell_len, mol_of_atom)

        n_mol_count = len(selected_mids)
        n_anion = sum(1 for mid in selected_mids
                      if any(ELEMENTS[i] == 'P' for i in molecules[mid]))

        # ── 클러스터 좌표 조립 (중심 분자 COG가 원점) ─────────────────────
        cluster_cart, cluster_elems = assemble_cluster(
            center_mol, selected_mids, molecules, cart, cell_len, center_cog)

        # ── 메타 정보 코멘트 줄 ────────────────────────────────────────────
        comment = (f"{label} | frame={cfg} | {CENTER_ELEMENT}={center_local_idx} "
                   f"| mol={n_mol_count} | n_anion={n_anion}")

        # ── 파일 저장 ───────────────────────────────────────────────────────
        fname = f"{label}_{cfg:06d}_{center_local_idx:04d}.xyz"
        write_xyz(os.path.join(OUT_DIR, fname),
                  cluster_cart, cluster_elems, comment)

    return labels


def write_speciation_ratio(path: str,
                           counts: dict[str, int],
                           n_frames: int) -> None:
    """
    SSIP/CIP/AGG 화학종 개수와 비율을 텍스트 파일로 저장합니다.
    counts : 라벨별 누적 개수 (전 프레임·전 중심 합산)
    """
    total = sum(counts.get(k, 0) for k in ('SSIP', 'CIP', 'AGG'))
    with open(path, 'w') as f:
        f.write("# Li 용매화 화학종 비율 (SSIP / CIP / AGG)\n")
        f.write(f"# frames        : {n_frames}\n")
        f.write(f"# center element: {CENTER_ELEMENT}\n")
        f.write(f"# CIP cutoff    : {CIP_CUTOFF} Å\n")
        f.write(f"# total samples : {total}\n")
        f.write("#\n")
        f.write(f"{'species':<8}{'count':>10}{'fraction':>12}{'percent':>12}\n")
        for label in ('SSIP', 'CIP', 'AGG'):
            c = counts.get(label, 0)
            frac = c / total if total else 0.0
            f.write(f"{label:<8}{c:>10d}{frac:>12.4f}{frac*100:>11.2f}%\n")



def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Output directory : {OUT_DIR}")
    print(f"Selection mode   : {SELECTION_MODE}")
    if SELECTION_MODE == 'nmol':
        print(f"N molecules      : {N_MOL}")
    else:
        print(f"Radius cutoff    : {RADIUS} Å")
    print(f"Center element   : {CENTER_ELEMENT}")
    print(f"CIP cutoff       : {CIP_CUTOFF} Å")
    print(f"Frame range      : {START_FRAME} – {END_FRAME - 1}")

    # ── 셀 벡터 및 첫 프레임 좌표 읽기 ────────────────────────────────────
    cell, frac0 = read_xdatcar_header(XDATCAR)
    cell_len    = np.array([cell[0, 0], cell[1, 1], cell[2, 2]])
    print(f"Cell (Å)         : {cell_len}")

    # ── 분자 연결성 한 번만 구축 ───────────────────────────────────────────
    print("Building molecule connectivity (one-time)...")
    molecules = build_molecule_list(frac0, cell)
    print(f"  Found {len(molecules)} molecules (Li 등 단원자 이온 포함)")

    # 원자 → 분자 id 매핑
    mol_of_atom: dict[int, int] = {}
    for mid, mol in enumerate(molecules):
        for a in mol:
            mol_of_atom[a] = mid

    # 중심 분자 목록: CENTER_ELEMENT를 포함하는 분자(또는 단원자 이온)
    center_mids = [mid for mid, mol in enumerate(molecules)
                   if any(ELEMENTS[a] == CENTER_ELEMENT for a in mol)]
    if not center_mids:
        raise ValueError(
            f"CENTER_ELEMENT '{CENTER_ELEMENT}' 를 포함한 분자가 없습니다.")
    print(f"  Center molecules : {len(center_mids)} ({CENTER_ELEMENT} 기준)")

    # 분자 구성 요약 (디버그용)
    mol_sizes = sorted([len(m) for m in molecules])
    from collections import Counter
    size_count = Counter(mol_sizes)
    print(f"  Molecule sizes : {dict(size_count)}")
    # 예상: {1: 3, 7: 3, 10: 18, 12: 15}  → Li(1) + PF6(7) + EC(10) + DMC(12)

    # ── 프레임 반복 처리 ──────────────────────────────────────
    from collections import Counter as _Counter
    species_counts: _Counter = _Counter()
    processed = 0
    for cfg, cart in iter_frames(XDATCAR, cell_len):
        labels = process_frame(cfg, cart, cell_len, molecules,
                               mol_of_atom, center_mids)
        species_counts.update(labels)
        processed += 1
        if processed % 100 == 0:
            print(f"  Processed frame {cfg} ({processed} frames done)")

    print(f"Done. {processed} frames processed → {OUT_DIR}")

    # ── 화학종 비율 저장 (SSIP / CIP / AGG) ───────────────────────────────
    ratio_path = os.path.join(OUT_DIR, 'speciation_ratio.txt')
    write_speciation_ratio(ratio_path, species_counts, processed)
    total = sum(species_counts.get(k, 0) for k in ('SSIP', 'CIP', 'AGG'))
    print("Speciation ratio :")
    for label in ('SSIP', 'CIP', 'AGG'):
        c = species_counts.get(label, 0)
        pct = 100 * c / total if total else 0.0
        print(f"  {label:<5}: {c:>7d}  ({pct:5.2f}%)")
    print(f"  → saved to {ratio_path}")


if __name__ == '__main__':
    main()
