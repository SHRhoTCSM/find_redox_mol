#!/usr/bin/env python3
"""
clusters_radius 출력이 기존 예시(clusters_vasp)와 정합하는지 검증합니다.

검증 항목
  1) 파일 집합 일치      : radius가 vasp와 동일한 {TYPE}_{FRAME}_{LI} 키를 갖는가
  2) CIP/SSIP 라벨 일치  : 같은 (frame, Li)에 대해 분류가 같은가
  3) 좌표 포함 관계      : vasp의 각 원자가 radius 클러스터 안에
                           (원소 일치 + 거리 < TOL) 존재하는가 (부분집합 검사)
"""
import os
import numpy as np
from collections import defaultdict

BASE = '/home/rhosh/find_redox_mol/cluster_classification/cluster_share'
VASP = os.path.join(BASE, 'clusters_vasp')
RAD  = os.path.join(BASE, 'clusters_radius')
TOL  = 0.07   # Å – 좌표 일치 허용 오차 (XDATCAR 8자리 vs OUTCAR 정밀도 차이)


def read_xyz(path):
    with open(path) as f:
        n = int(f.readline())
        comment = f.readline().strip()
        elems, coords = [], []
        for _ in range(n):
            parts = f.readline().split()
            elems.append(parts[0])
            coords.append([float(x) for x in parts[1:4]])
    return elems, np.array(coords), comment


def key_of(fname):
    """CIP_009000_0001.xyz -> ('009000', '0001')  (라벨 제외 키)"""
    stem = fname[:-4]                    # remove .xyz
    parts = stem.split('_')
    return (parts[1], parts[2])          # (frame, li)


def label_of(fname):
    return fname.split('_')[0]


def main():
    vasp_files = {f for f in os.listdir(VASP) if f.endswith('.xyz')}
    rad_files  = {f for f in os.listdir(RAD)  if f.endswith('.xyz')}

    vasp_keys = {key_of(f): f for f in vasp_files}
    rad_keys  = {key_of(f): f for f in rad_files}

    print(f"clusters_vasp   files : {len(vasp_files)}")
    print(f"clusters_radius files : {len(rad_files)}")
    print()

    # ── 1) 파일 집합(키) 일치 ────────────────────────────────────────────
    missing_in_rad  = set(vasp_keys) - set(rad_keys)
    missing_in_vasp = set(rad_keys) - set(vasp_keys)
    print("── [1] 파일 키(frame, Li) 집합 비교 ──")
    print(f"  vasp에만 존재  : {len(missing_in_rad)}")
    print(f"  radius에만 존재: {len(missing_in_vasp)}")
    if missing_in_rad:
        print("   예:", list(missing_in_rad)[:5])
    if missing_in_vasp:
        print("   예:", list(missing_in_vasp)[:5])
    print()

    common_keys = set(vasp_keys) & set(rad_keys)

    # ── 2) CIP/SSIP 라벨 일치 ────────────────────────────────────────────
    label_mismatch = []
    for k in common_keys:
        if label_of(vasp_keys[k]) != label_of(rad_keys[k]):
            label_mismatch.append(k)
    print("── [2] CIP/SSIP 라벨 비교 ──")
    print(f"  공통 키           : {len(common_keys)}")
    print(f"  라벨 불일치       : {len(label_mismatch)}")
    if label_mismatch:
        for k in label_mismatch[:10]:
            print(f"    {k}: vasp={label_of(vasp_keys[k])} "
                  f"radius={label_of(rad_keys[k])}")
    print()

    # ── 3) 좌표 부분집합 검사 ────────────────────────────────────────────
    # vasp의 모든 원자가 radius 클러스터에 (원소+좌표) 존재하는지 확인
    print("── [3] 좌표 포함 관계 (vasp ⊆ radius) ──")
    n_check       = 0
    n_full_subset = 0
    total_unmatched_atoms = 0
    worst = []  # (unmatched_count, key)

    for k in sorted(common_keys):
        ve, vc, _ = read_xyz(os.path.join(VASP, vasp_keys[k]))
        re, rc, _ = read_xyz(os.path.join(RAD,  rad_keys[k]))
        n_check += 1

        # radius 원자를 원소별로 그룹화
        rad_by_elem = defaultdict(list)
        for e, c in zip(re, rc):
            rad_by_elem[e].append(c)
        rad_by_elem = {e: np.array(v) for e, v in rad_by_elem.items()}

        unmatched = 0
        for e, c in zip(ve, vc):
            cand = rad_by_elem.get(e)
            if cand is None or len(cand) == 0:
                unmatched += 1
                continue
            d = np.sqrt(((cand - c) ** 2).sum(axis=1))
            if d.min() > TOL:
                unmatched += 1

        if unmatched == 0:
            n_full_subset += 1
        else:
            total_unmatched_atoms += unmatched
            worst.append((unmatched, k))

    print(f"  검사한 클러스터        : {n_check}")
    print(f"  완전 부분집합 (일치)   : {n_full_subset}")
    print(f"  불일치 클러스터        : {n_check - n_full_subset}")
    print(f"  총 불일치 원자 수      : {total_unmatched_atoms}")
    if worst:
        worst.sort(reverse=True)
        print("  불일치 상위 예시 (unmatched_atoms, key):")
        for cnt, k in worst[:10]:
            print(f"    {cnt:3d}  {k}  vasp={vasp_keys[k]} rad={rad_keys[k]}")
    print()

    # ── 종합 결과 ────────────────────────────────────────────────────────
    ok = (not missing_in_rad and not label_mismatch
          and n_full_subset == n_check)
    print("=" * 50)
    print("검증 결과:", "✅ 통과 (기존 예시와 정합)" if ok
          else "⚠️ 차이 발견 (위 항목 확인)")


if __name__ == '__main__':
    main()
