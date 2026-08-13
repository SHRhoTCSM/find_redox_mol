#!/usr/bin/env python3
"""
extract_clusters_radius.py
--------------------------
ASE NPT 궤적(results/{SYS_LABEL}/npt.traj)에서 지정한 중심(cation/anion/용매)
주변의 용매화 껍질 클러스터를 반경 기반으로 추출하여, 같은 시스템 디렉토리
밑의 cluster_radius/ 디렉토리에 xyz 파일로 저장합니다.

사용법:
    python extract_clusters_radius.py SYS_LABEL START_FRAME STRIDE END_FRAME \
        [--radius RADIUS] [--center-molecule SPECIES] \
        [--counter-molecules SPECIES1,SPECIES2,...] [--cip-cutoff CUTOFF] \
        [--traj-name TRAJ_FILE] [--molecules-dir DIR]

    SYS_LABEL           : results/ 아래 시스템 디렉토리 이름 (예: run_pure_EC)
    START_FRAME         : 추출 시작 프레임 (inclusive, npt.traj 내 0-indexed 프레임 번호)
    STRIDE              : 프레임 추출 간격
    END_FRAME           : 추출 종료 프레임 (exclusive)
    --radius            : 클러스터 선택 반경 (Å, 기본값 4.5)
    --center-molecule   : 클러스터 중심으로 삼을 분자 종(species) 이름
                          (molecules/*.xyz 템플릿 파일 이름과 정확히 일치해야
                          함, 기본값 'Li'). 양이온뿐 아니라 음이온(예: 'PF6')이나
                          중성 용매(예: 'EC')도 중심으로 지정할 수 있습니다.
    --counter-molecules : 중심 분자와의 배위(coordination) 상태를 판정할 때
                          "상대(카운터) 종"으로 취급할 분자 종(species) 이름을
                          쉼표로 구분해 나열 (기본값 'PF6'). 중심이 양이온이면
                          배위 음이온을, 음이온이면 배위 양이온을 지정하는
                          식으로 자유롭게 사용합니다.
    --cip-cutoff        : CIP/SSIP/AGG 판정 반경 (Å, 기본값 2.22)
    --traj-name         : results/{SYS_LABEL}/ 안에서 읽을 궤적 파일 이름
                          (기본값 'npt.traj', 예: 'npt_nose_hoover.traj')
    --molecules-dir     : 분자 종(species) 식별용 기준 분자(템플릿) xyz 디렉토리
                          (기본값 'molecules/')

입력 : results/{SYS_LABEL}/npt.traj   (ASE Trajectory, --traj-name으로 변경 가능)
출력 : results/{SYS_LABEL}/cluster_radius/{TYPE}_{FRAME:06d}_{CENTER_IDX:04d}.xyz

  TYPE    : 중심 분자를 이루는 모든 원자를 기준으로 CIP_CUTOFF(Å) 이내에
              원자가 있는 다른 원자들을 bond 기준으로 온전한 분자 단위까지
              완성한 뒤, 그 분자의 종(species, RDKit graph isomorphism으로
              식별)이 COUNTER_MOLECULES 목록에 있으면 "배위 카운터 분자"로
              카운트하여 아래와 같이 분류합니다.
              CIP  – 배위 카운터 분자가 정확히 1개          (Contact Ion Pair)
              SSIP – 배위하는 카운터 분자가 없음            (Solvent-Separated Ion Pair)
              AGG  – 배위 카운터 분자가 2개 이상            (Aggregate)
            이 분류는 CENTER_MOLECULE이 양이온(예: 'Li')이든 음이온(예: 'PF6')
            이든 중성 용매든 관계없이 항상 동일하게 적용됩니다.
  FRAME   : npt.traj 내 프레임 인덱스 (0-indexed)
  CENTER_IDX : 시스템 내 중심 분자 인덱스 (0-indexed, CENTER_MOLECULE 종에
               해당하는 분자들 중 순번)

클러스터 선택은 중심 분자를 이루는 "모든 원자"로부터 RADIUS(Å) 이내에 원자가
하나라도 있는 다른 분자를 전부 포함하는 방식입니다 (중심의 무게중심 한 점이
아니라 전체 원자 기준). 이렇게 하면 Li처럼 점(단원자)에 가까운 중심뿐 아니라
PF6/TFSI/FSI/ClO4/BF4 등 크기와 모양이 서로 다른 다양한 음이온을 중심으로
잡아도 형태에 맞는 클러스터가 추출됩니다.

NPT 궤적은 프레임마다 셀 크기가 변하므로(등방 Berendsen barostat), 최소 이미지
계산에는 매 프레임의 셀을 그대로 사용합니다. 분자 연결성(BFS)은 첫 프레임을
기준으로 한 번만 구축합니다 (시뮬레이션 동안 공유결합은 끊어지지 않는다고 가정).

시스템 조성(원소/개수)은 npt.traj 첫 프레임에서 자동으로 읽습니다.
"""

import argparse
import os
from collections import Counter, defaultdict, deque

import numpy as np
from ase.io import read as ase_read
from ase.io.trajectory import Trajectory

# graph isomorphism 기반 분자 종(species) 식별에 사용 (molecules/*.xyz 템플릿과
# 트라젝토리에서 추출한 분자의 결합 그래프를 비교). sevennet-omni conda 환경에
# 설치되어 있어야 합니다: `conda install -n sevennet-omni -c conda-forge rdkit networkx`
import networkx as nx
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

# ── 경로 설정 ────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR   = os.path.join(BASE_DIR, 'results')
MOLECULES_DIR = os.path.join(BASE_DIR, 'molecules')  # 기준 분자(템플릿) xyz 폴더

# ── 기본값 (CLI --radius/--center-molecule/--counter-molecules/--cip-cutoff로 재정의) ──
# 아래 값들은 CLI 인자를 넘기지 않았을 때 사용되는 기본값이며, main()에서
# argparse로 읽은 값으로 덮어씌워집니다. (모듈로 import해서 함수만 따로 쓸 때는
# 이 기본값이 그대로 사용됩니다.)

# 클러스터 선택 반경 (Å). 중심 분자를 이루는 모든 원자를 기준으로, 이 반경
# 이내에 원자가 하나라도 있는 분자를 전부 클러스터에 포함합니다.
RADIUS = 4.5

# 클러스터 중심으로 삼을 분자 종(species) 이름. molecules/*.xyz 템플릿 파일
# 이름과 정확히 일치해야 합니다 (예: Li.xyz → 'Li', PF6.xyz → 'PF6').
#   'Li'  → 3개의 Li 각각을 중심으로 (기본값)
#   'PF6' → PF6 음이온 각각을 중심으로,  'EC' → EC 용매 분자 각각을 중심으로 등
# 중심이 양이온/음이온/중성 용매 중 무엇이든 관계없이 아래 COUNTER_MOLECULES
# 기준으로 동일하게 SSIP/CIP/AGG 배위 분류가 적용됩니다.
CENTER_MOLECULE = 'Li'

# 중심 분자와의 배위(coordination) 판정에 "카운터 종"으로 취급할 분자의
# 종(species) 이름 집합. species는 molecules/*.xyz 템플릿 파일 이름과 정확히
# 일치해야 하며(예: PF6.xyz → 'PF6'), RDKit graph isomorphism으로 식별된 분자
# 종을 그대로 비교하므로 원소 하나로는 식별하기 어려운 경우나 PF6 + TFSI 같은
# 혼합 카운터 종도 정확히 구분합니다. 중심이 양이온이면 배위 음이온을, 중심이
# 음이온이면 배위 양이온을 지정하는 식으로 자유롭게 사용합니다.
#   여러 종류를 함께 쓰려면 쉼표로 구분: 'PF6,TFSI'
COUNTER_MOLECULES: set[str] = {'PF6'}

# Å – 중심 분자의 모든 원자로부터 이 반경 이내에 있는 원자를 bond 기준으로
# 온전한 분자 단위까지 완성한 뒤, 그 분자가 COUNTER_MOLECULES에 속하면 "배위
# 카운터 분자"로 카운트합니다 (CIP/SSIP/AGG 판정 반경).
CIP_CUTOFF = 2.22

# results/{SYS_LABEL}/ 안에서 읽을 교적(trajectory) 파일 이름.
#   'npt.traj'            → 기본 NPT(Berendsen) 생산 교적
#   'npt_nose_hoover.traj' → Nose-Hoover(MTK) NPT 적분기로 생산한 교적
#                            (run_sevennet_md_nosehoover_added.py 참고)
TRAJ_NAME = 'npt.traj'
# ────────────────────────────────────────────────────────────────────────────

# ── 분자 종(species) 식별: valence 조건 + bond 정보 기반 그래프 동형(isomorphism) 매칭 ──
# molecules/*.xyz 에 있는 각 기준 분자(템플릿)와, npt.traj에서 추출된 클러스터
# 안의 분자를 각각 "결합 그래프"(node=원자, edge=결합)로 만든 뒤, 두 그래프가
# graph isomorphism으로 서로 같은지 비교해 분자 종을 식별합니다. 단순히 화학식
# (원소 개수)만 비교하는 것보다 훨씬 엄격합니다 (이성질체/결합 구조가 다른
# 분자는 구별되고, 원자 순서가 다르거나 회전·반사된 같은 분자는 동일하게
# 인식됩니다).
#
# 1) 결합 그래프 생성: RDKit의 rdDetermineBonds.DetermineConnectivity()를 사용합니다.
#    이 함수는 원자 간 거리와 각 원소의 일반적인 공유결합 가능 개수(valence)를
#    함께 고려해 bond order나 형식전하(charge)는 계산하지 않고 순수 결합
#    (연결성)만 판정하므로, PF6의 P처럼 일반적인 유기화학 valence 모델로는
#    설명하기 어려운 초원자가(hypervalent) 원자에도 안전하게 사용할 수 있습니다
#    (bond order까지 확정하려는 DetermineBonds()는 표준 valence 모델에서 P-F6
#    처럼 6개 결합을 허용하지 않아 실패합니다).
# 2) 그래프 비교: networkx의 GraphMatcher(node_match=원소 기호 일치)로 두 결합
#    그래프가 동형(isomorphic)인지 검사합니다.
def build_molecule_graph(elements: list[str], coords: np.ndarray) -> nx.Graph:
    """
    원소 기호 리스트와 3D 좌표로부터 RDKit의 DetermineConnectivity(거리 +
    원자가/valence 조건을 함께 고려하는 covalent bond perception)를 이용해
    결합 그래프를 만듭니다. 반환되는 그래프의 각 node는 'element' 속성(원소
    기호)을 가지며, edge는 결합(bond)을 의미합니다. bond order/형식전하는
    계산하지 않으므로 PF6같은 hypervalent 분자에도 안전하게 동작합니다.
    """
    rw = Chem.RWMol()
    conf = Chem.Conformer(len(elements))
    for i, (el, pos) in enumerate(zip(elements, coords)):
        rw.AddAtom(Chem.Atom(el))
        conf.SetAtomPosition(i, (float(pos[0]), float(pos[1]), float(pos[2])))
    rw.AddConformer(conf)
    mol = rw.GetMol()
    rdDetermineBonds.DetermineConnectivity(mol)

    graph = nx.Graph()
    for atom in mol.GetAtoms():
        graph.add_node(atom.GetIdx(), element=atom.GetSymbol())
    for bond in mol.GetBonds():
        graph.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    return graph


def load_molecule_templates(molecules_dir: str = MOLECULES_DIR) -> dict[str, dict]:
    """
    molecules_dir(기본값: molecules/) 아래의 각 *.xyz 파일을 하나의 "기준
    분자(템플릿)"로 읽어, build_molecule_graph()로 RDKit 기반 결합 그래프를
    미리 만들어 둡니다. 파일 이름(확장자 제외)이 그대로 분자 종(species)
    이름으로 사용됩니다 (예: PF6.xyz → 'PF6', EC.xyz → 'EC').

    반환값: {species_name: {'graph': nx.Graph, 'formula': Counter}}
    molecules_dir가 없거나 xyz 파일이 하나도 없으면 빈 dict를 반환합니다
    (이 경우 identify_molecule_species()는 항상 None을 반환하므로, main()에서
    모든 분자에 대해 오류가 발생합니다 — 최소 한 개 이상의 템플릿이 필요합니다).
    """
    templates: dict[str, dict] = {}
    if not os.path.isdir(molecules_dir):
        print(f"  [경고] molecules 디렉토리를 찾을 수 없습니다: {molecules_dir} "
              "(분자 종 식별/molecule_id 부여는 건너뜁니다)")
        return templates
    for fname in sorted(os.listdir(molecules_dir)):
        if not fname.lower().endswith('.xyz'):
            continue
        name = os.path.splitext(fname)[0]
        atoms = ase_read(os.path.join(molecules_dir, fname))
        tmpl_elements = atoms.get_chemical_symbols()
        tmpl_coords = atoms.get_positions()
        graph = build_molecule_graph(tmpl_elements, tmpl_coords)
        templates[name] = {'graph': graph, 'formula': Counter(tmpl_elements)}
    return templates


def _element_match(n1: dict, n2: dict) -> bool:
    """networkx GraphMatcher용 node 일치 함수: 원소 기호가 같아야 매칭됩니다."""
    return n1['element'] == n2['element']


def identify_molecule_species(elements_sub: list[str],
                              coords_sub: np.ndarray,
                              templates: dict[str, dict]) -> str | None:
    """
    트라젝토리(클러스터)에서 추출된 분자 하나(elements_sub, coords_sub)가
    templates(load_molecule_templates 결과) 중 어떤 기준 분자와 같은 종인지
    식별합니다.

      1) 먼저 원소 조성(Counter)이 완전히 같은 템플릿만 후보로 추립니다
         (그래프 동형 검사는 비용이 크므로, 빠른 사전 필터로 후보를 줄임).
      2) 원자가 1개뿐이면(Li 등 단원자 이온) 결합 그래프가 무의미하므로
         조성 일치만으로 확정합니다.
      3) 그 외에는 candidate 분자의 결합 그래프(build_molecule_graph, RDKit
         DetermineConnectivity)를 만들고, 각 후보 템플릿의 결합 그래프와
         원소 종류까지 고려한(node_match) graph isomorphism 검사를 수행합니다.
         동형인 템플릿을 찾으면 그 이름을 반환합니다.

    일치하는 템플릿이 없으면 None을 반환합니다 (분해 산물 등 템플릿에 없는
    새로운 화학종). 호출자(main())는 None을 받으면 오류를 발생시켜 실행을
    중단합니다 — 새로운 화학종은 반드시 molecules/ 에 템플릿을 추가해야
    처리됩니다.
    """
    formula = Counter(elements_sub)
    candidates = [name for name, t in templates.items() if t['formula'] == formula]
    if not candidates:
        return None
    if len(elements_sub) == 1:
        return candidates[0]

    try:
        candidate_graph = build_molecule_graph(elements_sub, coords_sub)
    except Exception:
        return None

    for name in candidates:
        template_graph = templates[name]['graph']
        if candidate_graph.number_of_edges() != template_graph.number_of_edges():
            continue
        gm = nx.algorithms.isomorphism.GraphMatcher(
            candidate_graph, template_graph, node_match=_element_match)
        if gm.is_isomorphic():
            return name
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='npt.traj에서 중심 분자(기본값 Li) 주변 용매화 클러스터를 반경 기반으로 추출합니다.')
    parser.add_argument('sys_label',
                         help='results/ 아래 시스템 디렉토리 이름 (예: run_pure_EC)')
    parser.add_argument('start_frame', type=int,
                         help='추출 시작 프레임 (inclusive, 0-indexed)')
    parser.add_argument('stride', type=int,
                         help='프레임 추출 간격')
    parser.add_argument('end_frame', type=int,
                         help='추출 종료 프레임 (exclusive)')
    parser.add_argument('--radius', type=float, default=RADIUS,
                         help=f'클러스터 선택 반경 (Å, 기본값 {RADIUS})')
    parser.add_argument('--center-molecule', default=CENTER_MOLECULE,
                         help="클러스터 중심으로 삼을 분자 종(species) 이름 "
                              "(molecules-dir 안의 NAME.xyz 템플릿 이름과 정확히 "
                              f"일치해야 함, 기본값 '{CENTER_MOLECULE}'). 양이온뿐 "
                              "아니라 음이온(예: 'PF6')이나 중성 용매(예: 'EC')도 "
                              "중심으로 지정할 수 있습니다.")
    parser.add_argument('--counter-molecules', default='PF6',
                         help="중심 분자와의 배위(coordination) 상태를 판정할 때 "
                              "\"카운터 종\"으로 취급할 분자 종(species) 이름을 "
                              "쉼표 구분해 나열. 각 이름은 molecules-dir 안의 "
                              "NAME.xyz 템플릿 파일 이름과 정확히 일치해야 합니다. "
                              "기본값 'PF6'. 중심이 양이온이면 배위 음이온을, "
                              "음이온이면 배위 양이온을 지정하는 식으로 자유롭게 "
                              "사용합니다. 예) 'PF6,TFSI' → PF6 + TFSI 혼합계 "
                              "(단, TFSI.xyz 템플릿이 molecules-dir에 있어야 함)")
    parser.add_argument('--cip-cutoff', type=float, default=CIP_CUTOFF,
                         help=f'CIP/SSIP/AGG 판정 반경 (Å, 기본값 {CIP_CUTOFF})')
    parser.add_argument('--traj-name', default=TRAJ_NAME,
                         help="results/{SYS_LABEL}/ 안에서 읽을 교적 파일 이름 "
                              f"(기본값 '{TRAJ_NAME}'). 예) 'npt_nose_hoover.traj' → "
                              "Nose-Hoover(MTK) NPT 적분기로 생산한 교적 선택")
    parser.add_argument('--molecules-dir', default=MOLECULES_DIR,
                         help="기준 분자(템플릿) xyz 파일들이 들어있는 디렉토리 "
                              f"(기본값 '{MOLECULES_DIR}'). 이 디렉토리 안의 각 "
                              "NAME.xyz 파일이 'NAME'이라는 분자 종(species)으로 "
                              "등록되어, graph isomorphism 매칭으로 트라젝토리 "
                              "상의 분자를 식별하는 데 사용됩니다.")
    return parser.parse_args()


def read_system_info(atoms0):
    """
    npt.traj 첫 프레임(ASE Atoms)에서 원소 기호 리스트와 원소별 원자 인덱스를 읽습니다.
    반환: (elements, natoms, idx)
    """
    elements: list[str] = atoms0.get_chemical_symbols()
    natoms = len(elements)

    idx: dict[str, list[int]] = defaultdict(list)
    for i, sym in enumerate(elements):
        idx[sym].append(i)

    return elements, natoms, idx


def get_cell_len(atoms) -> np.ndarray:
    """ASE Atoms의 셀 대각 성분(직교 셀 가정)을 Å 단위로 반환합니다."""
    cell = np.array(atoms.get_cell())
    cell_len = cell.diagonal().copy()
    if not np.allclose(cell, np.diag(cell_len)):
        raise ValueError(
            '비직교(non-orthogonal) 셀은 지원하지 않습니다. '
            '이 스크립트는 등방(isotropic) NPT의 직교 셀만 가정합니다.')
    return cell_len


def build_molecule_list(cart0: np.ndarray,
                        cell_len: np.ndarray,
                        elements: list[str],
                        natoms: int) -> list[list[int]]:
    """
    첫 프레임의 카티전 좌표와 셀 대각 성분을 이용해 분자 연결성(BFS)을 구축합니다.
    모든 원자를 포함하며, Li 등 결합이 없는 단원자 이온은 단독 분자가 됩니다.

    공유결합 거리 임계값 (Å):
      C-C: 1.8,  C-O: 1.7,  C-H: 1.3,  H-O: 1.1,  F-P: 2.0
    """
    BOND_CUT: dict[tuple[str, str], float] = {
        ('C', 'C'): 1.8,
        ('C', 'O'): 1.7,
        ('C', 'H'): 1.3,
        ('H', 'O'): 1.1,
        ('F', 'P'): 2.0,   # sorted(['F','P']) = ['F','P'] → ('F','P')
    }

    def get_cut(e1: str, e2: str) -> float:
        return BOND_CUT.get(tuple(sorted([e1, e2])), 0.0)  # type: ignore

    atom_list = list(range(natoms))

    # 인접 리스트 구축 (O(N²) – 한 번만 실행)
    adj: dict[int, set[int]] = defaultdict(set)

    for ii, i in enumerate(atom_list):
        for jj in range(ii + 1, len(atom_list)):
            j  = atom_list[jj]
            ei, ej = elements[i], elements[j]
            cut = get_cut(ei, ej)
            if cut == 0.0:
                continue
            dr = cart0[i] - cart0[j]
            dr -= np.round(dr / cell_len) * cell_len   # 최소 이미지 (직교 셀)
            if np.dot(dr, dr) < cut * cut:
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


def iter_frames(traj: Trajectory, start_frame: int, end_frame: int, stride: int):
    """
    ASE Trajectory에서 start_frame ~ end_frame-1 범위를 stride 간격으로
    (frame_index, cart_coords_Nx3, cell_len_3) 튜플로 yield합니다.
    """
    for i in range(start_frame, end_frame, stride):
        atoms = traj[i]
        cart = atoms.get_positions()
        cell_len = get_cell_len(atoms)
        yield i, cart, cell_len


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
    """xyz 파일을 저장합니다."""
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
                     cart: np.ndarray,
                     cell_len: np.ndarray,
                     mol_of_atom: dict[int, int],
                     radius: float) -> list[int]:
    """
    중심 분자를 이루는 "모든 원자"를 기준으로, 그중 하나라도 radius(Å) 이내에
    존재하는 원자를 가진 다른 분자를 전부 선택하여(bond 기준으로 온전한 분자
    단위까지 완성하여) 분자 id 리스트로 반환합니다. 자기 자신(center_mol)은
    제외하며, 탐색 시 periodic boundary를 고려합니다.

    중심 COG(무게중심) 한 점이 아니라 중심 분자의 전체 원자를 기준으로 삼기
    때문에, Li처럼 점에 가까운 단원자 중심뿐 아니라 PF6/TFSI/FSI 등 크기와
    모양이 다양한 분자를 중심으로 잡아도 형태에 맞게 이웃 분자를 찾습니다.

    radius에 RADIUS(클러스터 반경)를 넘기면 클러스터 조립용 이웃 분자 선택에,
    CIP_CUTOFF를 넘기면 SSIP/CIP/AGG 판정을 위한 배위 분자 탐색에 재사용됩니다.
    """
    center_set = set(center_mol)
    pos_center = cart[center_mol]                                   # (n_center, 3)

    # 중심 분자의 각 원자 → 시스템 전체 원자까지의 최소 이미지 거리 (PBC 처리)
    dr = cart[np.newaxis, :, :] - pos_center[:, np.newaxis, :]       # (n_center, N, 3)
    dr -= np.round(dr / cell_len) * cell_len
    d2 = (dr * dr).sum(axis=-1)                                      # (n_center, N)

    # 원자별로 중심 분자까지의 "가장 가까운" 거리
    min_dist_per_atom = np.sqrt(d2.min(axis=0))                      # (N,)

    order = np.argsort(min_dist_per_atom, kind='stable')

    selected: list[int] = []
    seen: set[int] = set()

    for atom_idx in order:
        ai = int(atom_idx)
        if ai in center_set:                # 자기 자신(중심 분자) 제외
            continue
        if min_dist_per_atom[ai] >= radius:
            break                            # 정렬되어 있으므로 이후는 모두 밖
        mid = mol_of_atom[ai]
        if mid in seen:
            continue
        seen.add(mid)
        selected.append(mid)

    return selected


def assemble_cluster(center_mol: list[int],
                     selected_mids: list[int],
                     molecules: list[list[int]],
                     cart: np.ndarray,
                     cell_len: np.ndarray,
                     center_cog: np.ndarray,
                     elements: list[str]) -> tuple[np.ndarray, list[str]]:
    """
    중심 분자를 원점(COG 기준)에 두고, 선택된 분자들을 최소 이미지로 배치합니다.
    각 분자는 개별적으로 unwrap하여 형태를 보존하고, 분자 COG를 최소 이미지로
    중심 COG에 대해 배치하므로 경계에 걸친 분자도 끊기지 않습니다.
    """
    positions: list[np.ndarray] = []
    out_elements: list[str] = []

    for mol in [center_mol] + [molecules[mid] for mid in selected_mids]:
        u, g = unwrap_molecule(mol, cart, cell_len)
        d  = g - center_cog
        d -= np.round(d / cell_len) * cell_len   # 분자 COG의 최소 이미지 변위
        shift = d - g                            # atom = u + shift → 분자 COG를 d에 배치
        for k, atom_idx in enumerate(mol):
            out_elements.append(elements[atom_idx])
            positions.append(u[k] + shift)

    return np.array(positions), out_elements


def process_frame(cfg: int,
                  cart: np.ndarray,
                  cell_len: np.ndarray,
                  molecules: list[list[int]],
                  mol_of_atom: dict[int, int],
                  center_mids: list[int],
                  elements: list[str],
                  counter_mids: list[int],
                  out_dir: str,
                  molecule_ids: dict[int, str],
                  molecule_species: dict[int, str]) -> list[str]:
    """
    하나의 프레임에서 모든 중심 분자에 대해 클러스터를 추출하고 xyz로 저장합니다.
    각 중심의 라벨 리스트를 반환합니다.

    라벨은 중심 분자 주변 COUNTER_MOLECULES 배위 개수에 따라 항상
    SSIP/CIP/AGG로 분류됩니다 (CENTER_MOLECULE이 양이온/음이온/중성 용매 중
    무엇이든 동일하게 적용됩니다).

    molecule_ids/molecule_species는 첫 프레임에서 graph isomorphism으로 한 번만
    확정된 mid → 고정 molecule_id/species 매핑입니다. 각 클러스터 xyz의 코멘트
    줄에 중심 분자의 molecule_id와 클러스터 내 종(species) 구성비를 함께
    기록해 특정 물리적 분자를 프레임 전체에서 추적할 수 있게 합니다.
    """
    counter_mid_set = set(counter_mids)
    labels: list[str] = []
    for center_local_idx, center_mid in enumerate(center_mids):
        center_mol = molecules[center_mid]

        # ── 중심 분자 unwrap → COG (클러스터 조립 시 기준점으로만 사용) ───
        _, center_cog = unwrap_molecule(center_mol, cart, cell_len)

        # ── 라벨 결정 (배위 카운터 분자 개수 기준 SSIP/CIP/AGG) ────────────
        # 중심의 모든 원자로부터 CIP_CUTOFF(Å) 이내에 있는 원자들을 bond
        # 기준으로 온전한 분자 단위까지 완성한 뒤(select_molecules 재사용),
        # 그 분자의 종(species)이 COUNTER_MOLECULES에 속하는 것만 "배위
        # 카운터 분자"로 카운트합니다.
        #   0개 → SSIP,  1개 → CIP,  2개 이상 → AGG
        coord_mids = select_molecules(center_mol, cart, cell_len,
                                      mol_of_atom, CIP_CUTOFF)
        n_coord_counter = sum(1 for mid in coord_mids if mid in counter_mid_set)
        if n_coord_counter == 0:
            label = 'SSIP'
        elif n_coord_counter == 1:
            label = 'CIP'
        else:
            label = 'AGG'
        labels.append(label)

        # ── 분자 선택 (반경 기반, 중심 분자의 전체 원자 기준) ─────────────
        selected_mids = select_molecules(center_mol, cart, cell_len, mol_of_atom, RADIUS)

        n_mol_count = len(selected_mids)
        n_counter = sum(1 for mid in selected_mids if mid in counter_mid_set)

        # ── 클러스터 좌표 조립 (중심 분자 COG가 원점) ─────────────────────
        cluster_cart, cluster_elems = assemble_cluster(
            center_mol, selected_mids, molecules, cart, cell_len, center_cog,
            elements)

        # ── 메타 정보 코멘트 줄 ────────────────────────────────────────────
        # graph isomorphism으로 확정한 중심의 고정 molecule_id + 클러스터 내
        # 분자 종(species) 구성비를 함께 기록 (예: center_id=Li_0002,
        # species={'EC': 3, 'PF6': 1}). 같은 molecule_id는 전체 프레임에서
        # 항상 같은 물리적 분자를 가리킵니다.
        species_counts = Counter(molecule_species[mid] for mid in selected_mids)
        comment = (f"{label} | frame={cfg} | {CENTER_MOLECULE}={center_local_idx} "
                   f"| mol={n_mol_count} | n_counter={n_counter}"
                   f" | center_id={molecule_ids[center_mid]}"
                   f" | species={dict(species_counts)}")

        # ── 파일 저장 ───────────────────────────────────────────────────────
        fname = f"{label}_{cfg:06d}_{center_local_idx:04d}.xyz"
        write_xyz(os.path.join(out_dir, fname),
                  cluster_cart, cluster_elems, comment)

    return labels


def write_speciation_ratio(path: str,
                           counts: Counter,
                           n_frames: int,
                           sys_label: str,
                           start_frame: int,
                           end_frame: int,
                           stride: int) -> None:
    """
    라벨별 개수와 비율을 텍스트 파일로 저장합니다. 라벨은 항상 SSIP/CIP/AGG
    (CENTER_MOLECULE 주변 COUNTER_MOLECULES 배위 개수 기준)입니다.
    counts : 라벨별 누적 개수 (전 프레임·전 중심 합산)
    """
    total = sum(counts.values())
    label_order = [l for l in ('SSIP', 'CIP', 'AGG') if l in counts] or sorted(counts)
    with open(path, 'w') as f:
        f.write("# 중심 분자 주변 배위 상태 비율\n")
        f.write(f"# system            : {sys_label}\n")
        f.write(f"# frame range       : {start_frame} - {end_frame - 1} (stride={stride})\n")
        f.write(f"# frames sampled    : {n_frames}\n")
        f.write(f"# center molecule   : {CENTER_MOLECULE}\n")
        f.write(f"# counter molecules : {sorted(COUNTER_MOLECULES)}\n")
        f.write(f"# CIP cutoff        : {CIP_CUTOFF} Å\n")
        f.write(f"# total samples     : {total}\n")
        f.write("#\n")
        f.write(f"{'species':<8}{'count':>10}{'fraction':>12}{'percent':>12}\n")
        for label in label_order:
            c = counts.get(label, 0)
            frac = c / total if total else 0.0
            f.write(f"{label:<8}{c:>10d}{frac:>12.4f}{frac*100:>11.2f}%\n")


def main():
    args = parse_args()

    global RADIUS, CENTER_MOLECULE, COUNTER_MOLECULES, CIP_CUTOFF, TRAJ_NAME
    RADIUS = args.radius
    CENTER_MOLECULE = args.center_molecule
    # 'PF6', 'TFSI' 같은 이름은 molecules/*.xyz 템플릿 이름과 그대로 비교되므로
    # 별도의 화학식 변환 없이 쉼표로만 분리합니다.
    COUNTER_MOLECULES = {s.strip() for s in args.counter_molecules.split(',') if s.strip()}
    CIP_CUTOFF = args.cip_cutoff
    TRAJ_NAME = args.traj_name

    sys_dir = os.path.join(RESULTS_DIR, args.sys_label)
    traj_path = os.path.join(sys_dir, TRAJ_NAME)
    if not os.path.isfile(traj_path):
        raise FileNotFoundError(f"{TRAJ_NAME}를 찾을 수 없습니다: {traj_path}")

    out_dir = os.path.join(sys_dir, 'cluster_radius', f"{RADIUS:.2f}A_{CENTER_MOLECULE}")
    os.makedirs(out_dir, exist_ok=True)

    traj = Trajectory(traj_path)
    n_frames_total = len(traj)

    start_frame = args.start_frame
    stride      = args.stride
    end_frame   = min(args.end_frame, n_frames_total)

    if stride <= 0:
        raise ValueError(f"stride는 양수여야 합니다: {stride}")
    if start_frame < 0 or start_frame >= n_frames_total:
        raise ValueError(
            f"start_frame({start_frame})이 유효 범위(0-{n_frames_total - 1})를 벗어났습니다.")
    if end_frame <= start_frame:
        raise ValueError(
            f"end_frame({args.end_frame})이 start_frame({start_frame})보다 커야 합니다.")

    print(f"System           : {args.sys_label}")
    print(f"Trajectory       : {traj_path} ({n_frames_total} frames)")
    print(f"Output directory : {out_dir}")
    print(f"Radius cutoff    : {RADIUS} Å")
    print(f"Center molecule  : {CENTER_MOLECULE}")
    print(f"Counter molecules: {sorted(COUNTER_MOLECULES)}")
    print(f"CIP cutoff       : {CIP_CUTOFF} Å")
    print(f"Frame range      : {start_frame} – {end_frame - 1} (stride={stride})")

    # ── 첫 프레임에서 시스템 조성 읽기 + 셀/좌표 ──────────────────────────
    atoms0 = traj[0]
    elements, natoms, idx = read_system_info(atoms0)
    cart0 = atoms0.get_positions()
    cell_len0 = get_cell_len(atoms0)
    print(f"Natoms           : {natoms}")
    print(f"Cell (Å, frame0) : {cell_len0}")

    # ── 분자 연결성 한 번만 구축 (첫 프레임 기준) ─────────────────────────
    print("Building molecule connectivity (one-time)...")
    molecules = build_molecule_list(cart0, cell_len0, elements, natoms)
    print(f"  Found {len(molecules)} molecules (Li 등 단원자 이온 포함)")

    # 원자 → 분자 id 매핑
    mol_of_atom: dict[int, int] = {}
    for mid, mol in enumerate(molecules):
        for a in mol:
            mol_of_atom[a] = mid

    # 분자 구성 요약 (디버그용)
    mol_sizes = sorted([len(m) for m in molecules])
    size_count = Counter(mol_sizes)
    print(f"  Molecule sizes : {dict(size_count)}")

    # ── 분자 종(species) 식별 + 고정 molecule_id 부여 (RDKit graph isomorphism) ──
    # molecules/*.xyz(기준 분자 템플릿)와 첫 프레임에서 구축된 각 분자(PBC로 셀
    # 경계에 걸쳐 나뉜 경우 unwrap_molecule()로 먼저 연속 좌표로 복원)를
    # build_molecule_graph()로 결합 그래프화하여 비교합니다(valence 조건 +
    # 원자간 bond 정보로 그래프를 만든 뒤 graph isomorphism으로 매칭). 분자
    # 연결성(molecules, mol_of_atom)은 전체 프레임에서 고정된다고 가정하므로,
    # 여기서 한 번 확정한 mid → molecule_id/species 매핑은 이후 모든 프레임에
    # 대해 같은 물리적 분자를 가리키는 고정 식별자로 재사용됩니다. 템플릿
    # (molecules/*.xyz)에 없는 종이 발견되면(분해 산물 등) 즉시 오류를 내고
    # 중단합니다 — 새로운 화학종은 molecules/ 아래에 템플릿 xyz를 추가해야만
    # 처리할 수 있습니다.
    print(f"Loading molecule templates from {args.molecules_dir} ...")
    templates = load_molecule_templates(args.molecules_dir)
    if not templates:
        raise ValueError(
            f"molecules-dir '{args.molecules_dir}' 에서 기준 분자 템플릿(xyz)을 "
            "하나도 찾지 못했습니다. 최소 한 개 이상의 *.xyz 템플릿이 필요합니다.")
    print(f"  Templates loaded : {sorted(templates)}")

    print("Identifying molecule species via valence/bond-graph isomorphism (RDKit)...")
    molecule_species: dict[int, str] = {}
    molecule_ids: dict[int, str] = {}
    species_running_count: Counter = Counter()
    for mid, mol in enumerate(molecules):
        # unwrap_molecule()로 PBC에 의해 셀 경계에 걸쳐 나뉜 분자를 먼저
        # 연속된 좌표로 복원한 뒤 RDKit에 넘깁니다 (PBC를 그대로 두면 결합
        # 거리가 잘못 계산되어 그래프가 끊어질 수 있음).
        mol_pos, _ = unwrap_molecule(mol, cart0, cell_len0)
        mol_elements = [elements[a] for a in mol]
        species = identify_molecule_species(mol_elements, mol_pos, templates)
        if species is None:
            raise ValueError(
                f"mid={mid} (원자 {mol}, 조성 {dict(Counter(mol_elements))})가 "
                f"molecules-dir '{args.molecules_dir}'의 기준 분자 템플릿 "
                f"{sorted(templates)} 중 어느 것과도 일치하지 않습니다. "
                "시뮬레이션 중 분해되었거나 템플릿이 누락된 새로운 화학종일 "
                "수 있습니다 — molecules/ 아래에 해당 분자의 xyz 템플릿을 "
                "추가한 뒤 다시 실행하세요.")
        molecule_species[mid] = species
        molecule_ids[mid] = f"{species}_{species_running_count[species]:04d}"
        species_running_count[species] += 1
    print(f"  Species counts   : {dict(species_running_count)}")

    # 중심 분자 목록: 분자 종(species)이 CENTER_MOLECULE과 일치하는 분자
    # (양이온/음이온/중성 용매 어느 것이든 지정 가능). species는
    # molecules/*.xyz 템플릿 파일 이름과 그대로 일치하므로(예: Li.xyz → 'Li'),
    # --center-molecule 에는 해당 템플릿 이름을 그대로 지정하면 됩니다.
    center_mids = [mid for mid, mol in enumerate(molecules)
                   if molecule_species[mid] == CENTER_MOLECULE]
    if not center_mids:
        raise ValueError(
            f"CENTER_MOLECULE '{CENTER_MOLECULE}' 종에 해당하는 분자가 없습니다. "
            f"식별된 종: {sorted(species_running_count)}")
    print(f"  Center molecules : {len(center_mids)} (species = {CENTER_MOLECULE})")

    # 카운터 분자 목록: 분자 종(species)이 COUNTER_MOLECULES에 속하는 분자
    # (CIP/SSIP/AGG 판정용). species는 molecules/*.xyz 템플릿 파일 이름과 그대로
    # 일치하므로(예: PF6.xyz → 'PF6'), --counter-molecules 에는 해당 템플릿
    # 이름을 그대로 지정하면 됩니다. PF6 + TFSI 같은 혼합 카운터 종도 정확히
    # 구분됩니다.
    counter_mids = [mid for mid, mol in enumerate(molecules)
                    if molecule_species[mid] in COUNTER_MOLECULES]
    print(f"  Counter molecules: {len(counter_mids)} (species ∈ {sorted(COUNTER_MOLECULES)})")

    # 확정된 mid ↔ molecule_id/species/구성 원자 매핑을 파일로 저장해 두어,
    # 이후 언제든 특정 molecule_id가 어떤 원자들로 구성된 어떤 종인지 추적할
    # 수 있게 합니다.
    registry_path = os.path.join(out_dir, 'molecule_registry.txt')
    with open(registry_path, 'w') as f:
        f.write("# mid    molecule_id        species      n_atoms  atom_indices\n")
        for mid, mol in enumerate(molecules):
            f.write(f"{mid:<7d}{molecule_ids[mid]:<19s}{molecule_species[mid]:<13s}"
                    f"{len(mol):<9d}{' '.join(map(str, mol))}\n")
    print(f"  Molecule registry saved to {registry_path}")

    # ── 프레임 반복 처리 ──────────────────────────────────────────────────
    species_counts: Counter = Counter()
    processed = 0
    for cfg, cart, cell_len in iter_frames(traj, start_frame, end_frame, stride):
        labels = process_frame(cfg, cart, cell_len, molecules,
                               mol_of_atom, center_mids, elements, counter_mids,
                               out_dir, molecule_ids, molecule_species)
        species_counts.update(labels)
        processed += 1
        if processed % 100 == 0:
            print(f"  Processed frame {cfg} ({processed} frames done)")

    print(f"Done. {processed} frames processed → {out_dir}")

    # ── 화학종 비율 저장 ───────────────────────────────────────────────────
    ratio_path = os.path.join(out_dir, 'speciation_ratio.txt')
    write_speciation_ratio(ratio_path, species_counts, processed,
                           args.sys_label, start_frame, end_frame, stride)
    total = sum(species_counts.values())
    print("Speciation ratio :")
    for label, c in sorted(species_counts.items()):
        pct = 100 * c / total if total else 0.0
        print(f"  {label:<8}: {c:>7d}  ({pct:5.2f}%)")
    print(f"  → saved to {ratio_path}")


if __name__ == '__main__':
    main()
