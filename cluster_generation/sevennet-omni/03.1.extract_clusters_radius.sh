#!/usr/bin/env bash
# ============================================================================
# 00.3.extract_clusters_radius.sh
# ----------------------------------------------------------------------------
# extract_clusters_radius.py 실행 예제 스크립트 (README 대용 상세 주석 포함).
#
# ── 1. 이 스크립트/파이썬 스크립트가 하는 일 ────────────────────────────────
#   ASE NPT 궤적(results/{SYS_LABEL}/npt.traj, --traj-name으로 다른 파일 선택
#   가능)에서 지정한 프레임 구간을 순회하며, "중심 분자"(기본값: Li 양이온)
#   주변 RADIUS(Å) 이내의 모든 분자를 모아 하나의 클러스터로 잘라내고, xyz
#   파일로 저장합니다. 결과는 results/{SYS_LABEL}/cluster_radius/ 아래에
#   생성됩니다.
#
# ── 2. CLI 사용법 ────────────────────────────────────────────────────────────
#   python extract_clusters_radius.py SYS_LABEL START_FRAME STRIDE END_FRAME \
#       [--radius RADIUS] [--center-element ELEMENT] \
#       [--anion-molecules SPECIES1,SPECIES2,...] [--cip-cutoff CUTOFF] \
#       [--traj-name TRAJ_FILE] [--molecules-dir DIR]
#
#     SYS_LABEL         : results/ 아래 시스템 디렉토리 이름 (예: run_pure_EC)
#     START_FRAME       : 추출 시작 프레임 번호 (0-indexed, inclusive)
#     STRIDE            : 프레임 추출 간격 (예: 5 → 5프레임마다 하나씩 추출)
#     END_FRAME         : 추출 종료 프레임 번호 (exclusive)
#     --radius          : 클러스터 선택 반경 (Å, 기본값 4.5)
#     --center-element  : 클러스터 중심 원소 기호 (기본값 'Li')
#     --anion-molecules : 음이온으로 취급할 분자 종(species) 이름 목록 (쉼표
#                         구분, molecules/*.xyz 템플릿 파일 이름과 정확히
#                         일치해야 함, 기본값 'PF6')
#     --cip-cutoff      : CIP/SSIP/AGG 판정 반경 (Å, 기본값 2.22)
#     --traj-name       : results/{SYS_LABEL}/ 안에서 읽을 궤적 파일 이름
#                         (기본값 'npt.traj'). Nose-Hoover(MTK) NPT로 생산한
#                         궤적을 쓰려면 'npt_nose_hoover.traj'로 지정.
#     --molecules-dir   : 분자 종(species) 식별에 쓸 기준 분자(템플릿) xyz
#                         파일들이 들어있는 디렉토리 (기본값 'molecules/').
#                         자세한 내용은 아래 6번 섹션 참고.
#
#   예시)
#     # run_pure_EC 시스템, 0~1999 프레임에서 10프레임마다 추출 (기본값 사용)
#     python extract_clusters_radius.py run_pure_EC 0 10 2000
#
#     # run_mix_EC_DMC_1to1 시스템, 100~199 프레임을 stride=1로, 반경 5.0Å
#     python extract_clusters_radius.py run_mix_EC_DMC_1to1 100 1 200 --radius 5.0
#
#     # PF6 대신 TFSI가 들어간 시스템: 중심은 그대로 Li, 음이온만 교체
#     python extract_clusters_radius.py run_pure_EC 0 10 2000 \
#         --anion-molecules TFSI --cip-cutoff 2.6
#
#     # PF6 이온 자체를 중심으로 잡아 용매화 클러스터 추출 (종(species)이 TYPE이 됨)
#     python extract_clusters_radius.py run_pure_EC 0 10 2000 --center-element P
#
#     # Nose-Hoover(MTK) NPT 적분기로 생산한 궤적을 사용
#     python extract_clusters_radius.py run_pure_EC 0 10 2000 \
#         --traj-name npt_nose_hoover.traj
#
# ── 3. 출력 파일 규칙 ────────────────────────────────────────────────────────
#   results/{SYS_LABEL}/cluster_radius/{TYPE}_{FRAME:06d}_{CENTER_IDX:04d}.xyz
#
#     TYPE       : CENTER_ELEMENT='Li'(기본값)일 때는 Li-음이온 배위 상태에
#                  따라 SSIP/CIP/AGG 중 하나로 분류됩니다.
#                    SSIP : 배위하는 음이온 없음 (Solvent-Separated Ion Pair)
#                    CIP  : 음이온 1개가 CIP_CUTOFF Å 이내로 배위 (Contact Ion Pair)
#                    AGG  : 음이온 2개 이상이 동시에 배위 (Aggregate)
#                  CENTER_ELEMENT가 'Li'가 아니면(음이온·용매를 중심으로 잡을
#                  때) 위 분류 대신 중심 분자의 종(species, 예: "PF6", "EC")이
#                  TYPE으로 사용됩니다.
#     FRAME      : npt.traj 안에서의 0-indexed 프레임 번호
#     CENTER_IDX : 같은 프레임에서 CENTER_ELEMENT를 포함하는 분자들 중 몇
#                  번째 분자인지 (0-indexed)
#
#   각 xyz 파일의 코멘트(두 번째) 줄에는 라벨/프레임/중심 인덱스/분자
#   개수/음이온 개수 외에, 아래 6번 섹션에서 설명하는 center_id(중심 분자의
#   고정 molecule_id)와 species(클러스터 내 분자 종 구성 개수)도 함께
#   기록됩니다.
#
#   추가로 results/{SYS_LABEL}/cluster_radius/speciation_ratio.txt 에
#   프레임·중심 전체에 대한 라벨별 개수/비율 요약이,
#   results/{SYS_LABEL}/cluster_radius/molecule_registry.txt 에 모든 분자의
#   mid ↔ molecule_id ↔ species ↔ 구성 원자 인덱스 매핑이 저장됩니다
#   (6번 섹션 참고).
#
# ── 4. CLI로 조정 가능한 주요 파라미터 (--help 참고) ────────────────────────
#     --radius          : 클러스터에 포함할 반경 (Å). 중심 분자를 이루는 모든
#                          원자를 기준으로, 그중 하나라도 이 반경 이내에 원자가
#                          있는 다른 분자는 전부 클러스터에 포함됩니다 (중심의
#                          무게중심 한 점이 아니라 전체 원자 기준이므로 PF6처럼
#                          크고 비대칭적인 분자를 중심으로 잡아도 형태에 맞게
#                          이웃을 찾습니다).
#     --center-element  : 클러스터 중심으로 삼을 분자를 식별하는 원소 기호.
#                          이 원소를 포함하는 모든 분자가 각각 하나의 중심이
#                          됩니다. 예) 'Li' → Li 양이온 중심 (기본값),
#                          'P' → PF6 음이온 중심, 'C' 또는 'O' → 용매 분자 중심.
#     --anion-molecules : "음이온"으로 취급할 분자 종(species) 이름 목록.
#                          CENTER_ELEMENT='Li'일 때만 SSIP/CIP/AGG 판정에
#                          사용됩니다. 각 이름은 --molecules-dir 안의
#                          NAME.xyz 템플릿 파일 이름과 정확히 일치해야 하며,
#                          RDKit graph isomorphism으로 식별한 분자 종을 그대로
#                          비교하므로 원소 하나로 식별하기 어려운 경우나 PF6 +
#                          TFSI 같은 혼합 음이온계도 정확히 구분합니다. 여러
#                          종류는 쉼표로 구분 (예: 'PF6,TFSI', 단 TFSI.xyz
#                          템플릿이 molecules-dir에 있어야 함).
#     --cip-cutoff      : 중심(Li) 분자의 모든 원자로부터 이 반경(Å) 이내에
#                          있는 원자를 bond 기준으로 온전한 분자까지 완성한 뒤,
#                          그 분자가 --anion-molecules 목록에 속하면 "배위
#                          음이온"으로 카운트합니다.
#     --traj-name       : results/{SYS_LABEL}/ 안에서 읽을 ASE Trajectory 파일
#                          이름. 'npt.traj'(기본값, Berendsen NPT)와
#                          'npt_nose_hoover.traj'(Nose-Hoover/MTK NPT,
#                          run_sevennet_md_nosehoover_added.py로 생산) 중
#                          선택할 수 있습니다.
#     --molecules-dir   : 분자 종(species) 식별용 기준 분자(템플릿) xyz 파일
#                          디렉토리 (기본값 molecules/, DEC/DMC/EC/EMC/Li/PF6
#                          .xyz 포함). 자세한 동작 방식은 6번 섹션 참고.
#
# ── 5. 참고 사항 ─────────────────────────────────────────────────────────────
#   - 분자 연결성(원자→분자 묶음)은 첫 프레임에서 한 번만 구축하고 이후
#     프레임에서는 그대로 재사용합니다 (시뮬레이션 동안 공유결합이 끊어지지
#     않는다고 가정).
#   - NPT 궤적은 프레임마다 셀 크기가 변하므로(등방 Berendsen barostat),
#     최소 이미지(PBC) 계산에는 매 프레임의 셀을 그대로 사용합니다.
#   - 현재는 등방(isotropic) 직교 셀만 지원합니다.
#
# ── 6. extract_clusters_radius.py가 "분자"와 분자 종(species)을 식별하는 방법 ──
#   각 분자에는 두 단계로 정보가 부여됩니다: 먼저 원자 사이 결합 거리만으로
#   "어떤 원자들이 한 분자를 이루는지(연결성)"를 정하고, 그 다음 RDKit/
#   networkx의 그래프 동형(isomorphism) 매칭으로 "그 분자가 정확히 어떤
#   화학종(species, 예: EC/DMC/PF6)인지"를 식별합니다. 조성(원소 개수)만 보는
#   방식과 달리 결합 구조(topology)까지 비교하므로 같은 화학식이라도 결합
#   구조가 다른 이성질체를 구분할 수 있고, 시뮬레이션 전체에서 같은 '개별'
#   분자 하나를 계속 추적하는 데도 사용됩니다.
#
#   (1) 분자 연결성 구축 (build_molecule_list, 첫 프레임에서 1회만 수행)
#       - 원자 쌍 사이 거리를 BOND_CUT 표(예: C-C 1.8Å, C-O 1.7Å, C-H 1.3Å,
#         H-O 1.1Å, F-P 2.0Å)의 임계값과 비교해 결합 여부를 판정하고,
#         결합으로 이어진 원자들을 BFS로 묶어 하나의 "분자"로 취급합니다.
#       - Li 같은 단원자 이온은 결합 상대가 없으므로 원자 1개짜리 분자가 됩니다.
#       - 이렇게 구축된 분자 목록(molecules)과 원자→분자 매핑(mol_of_atom)은
#         이후 모든 프레임에서 재사용됩니다(공유결합이 시뮬레이션 동안 끊어지지
#         않는다고 가정하기 때문).
#   (2) 중심 분자 선택 (CENTER_ELEMENT 기준)
#       - CENTER_ELEMENT 원소를 포함하는 모든 분자가 각각 하나의 "중심"이 됩니다.
#   (3) 기준 분자(템플릿) 그래프 준비 (load_molecule_templates)
#       - molecules/ 디렉토리(옵션 --molecules-dir로 변경 가능) 안의 각
#         NAME.xyz 파일을 하나의 '기준 분자'로 읽어, 원자 좌표로부터 결합
#         그래프를 만듭니다. 파일 이름(확장자 제외)이 그대로 종 이름이
#         됩니다 (예: PF6.xyz → 'PF6', EC.xyz → 'EC'). 현재 DEC/DMC/EC/EMC/
#         Li/PF6 총 6종의 템플릿이 준비되어 있습니다.
#       - 결합 그래프는 RDKit의 rdDetermineBonds.DetermineConnectivity()로
#         만듭니다. 이 함수는 원자간 거리와 각 원소의 일반적인 원자가(valence,
#         예: C는 보통 4개, O는 2개, H는 1개까지 결합)를 함께 고려해 '연결
#         여부(topology)'만 판정하고, bond order(단일/이중 결합)나 형식전하는
#         계산하지 않습니다. 그래서 PF6의 인(P)처럼 흔한 유기화학 원자가
#         규칙으로는 설명하기 어려운 초원자가(hypervalent, 6개 결합) 원자가
#         있어도 문제없이 동작합니다 (bond order까지 확정하려는 DetermineBonds
#         함수는 P-F 6개 결합을 표준 원자가 모델에서 허용하지 않아 PF6에
#         대해서는 실패합니다. 이런 이유로 DetermineConnectivity를 사용).
#   (4) 트라젝토리 분자의 결합 그래프 생성 (build_molecule_graph)
#       - (1)에서 이미 원자 단위로 묶어 둔 각 분자(molecules 리스트, BOND_CUT
#         거리 임계값 기반 BFS 결과)에 대해서도 동일하게
#         DetermineConnectivity로 결합 그래프를 만듭니다. PBC로 인해 셀
#         경계에 걸쳐 나뉜 분자는 unwrap_molecule()로 먼저 연속된 좌표로
#         복원한 뒤 그래프를 만듭니다 (그렇지 않으면 결합 거리가 잘못
#         계산되어 그래프가 끊어질 수 있음). 단원자 이온(Li 등)은 원자가
#         1개뿐이므로 그래프 생성 없이 조성 일치만으로 종을 확정합니다.
#   (5) graph isomorphism 매칭 (identify_molecule_species)
#       - 트라젝토리 분자의 원소 조성(Counter)이 완전히 같은 템플릿만 먼저
#         후보로 추린 뒤(빠른 사전 필터), networkx의
#         GraphMatcher(node_match=원소 기호 일치)로 두 결합 그래프가 서로
#         동형(isomorphic)인지 검사합니다.
#       - 어떤 템플릿과도 일치하지 않으면(예: 시뮬레이션 중 분해되어 생긴
#         부산물이거나 템플릿이 누락된 새로운 화학종) main()이 어떤 원자로
#         구성된 분자가 어느 템플릿과도 맞지 않는지 알려주는 메시지와 함께
#         ValueError를 내고 즉시 실행을 중단합니다. 이 경우 molecules/
#         아래에 해당 분자의 xyz 템플릿을 추가한 뒤 다시 실행해야 합니다
#         (예전처럼 'UNK-화학식' 이름으로 넘어가지 않습니다).
#   (6) 음이온 판정 (ANION_MOLECULES 기준, CENTER_ELEMENT='Li'일 때만 사용)
#       - (5)에서 확정한 분자 종(species)이 ANION_MOLECULES 목록(이름 그대로,
#         예: 'PF6')에 속하면 그 분자를 음이온으로 판정합니다. species는
#         molecules/*.xyz 템플릿 이름과 정확히 일치하는 문자열이므로, PF6 +
#         TFSI처럼 음이온이 여러 종류 섞여 있어도 정확히 구분됩니다.
#   (7) 고정 molecule_id 부여 (main() 안에서 1회만 수행)
#       - 분자 연결성(원자→분자 묶음, molecules/mol_of_atom)이 첫 프레임에서
#         한 번만 구축되고 이후 모든 프레임에서 그대로 재사용되는 것과 마찬가지로,
#         종(species)과 molecule_id 역시 첫 프레임에서 한 번만 계산되어
#         트라젝토리 전체에서 같은 물리적 분자를 가리키는 고정 식별자로
#         재사용됩니다 (공유결합이 시뮬레이션 동안 끊어지지 않는다는 동일한
#         가정에 근거).
#       - molecule_id 형식은 '{species}_{같은 종 내에서의 등장 순번:04d}'
#         입니다 (예: 세 번째로 발견된 EC 분자는 'EC_0002').
#       - results/{SYS_LABEL}/cluster_radius/molecule_registry.txt 에 모든
#         분자의 mid(내부 번호) ↔ molecule_id ↔ species ↔ 구성 원자 인덱스
#         매핑이 저장되어, 특정 molecule_id가 정확히 어떤 원자들로 구성된
#         어떤 종인지 언제든 확인할 수 있습니다.
#       - 각 클러스터 xyz 파일의 코멘트 줄에도 중심 분자의 center_id(예:
#         'Li_0002')와 클러스터 내 종 구성 개수(species={'EC': 3, 'PF6': 1}
#         형태)가 함께 기록되므로, 특정 Li 이온(또는 다른 중심 분자) 하나의
#         용매화 환경이 프레임에 따라 어떻게 바뀌는지 molecule_id 기준으로
#         추적할 수 있습니다.
#   (8) 필요 패키지
#       - RDKit과 networkx가 sevennet-omni conda 환경에 설치되어 있어야 합니다:
#           conda install -n sevennet-omni -c conda-forge rdkit networkx
#         (이미 설치되어 있다면 별도 조치 불필요)
# ============================================================================

set -euo pipefail

# ── CLI로 넘길 파라미터 (필요시 아래 값만 바꿔서 사용) ──────────────────────
RADIUS=3 # 4.5
CENTER_TEMPERATURE=423      # 결과를 저장할 생산 온도 (K)
CENTER_MOLECULE="Li"        # Li 양이온 중심: "Li" (기본값), PF6 음이온 중심: "P", 용매 중심: "C" 또는 "O"
COUNTER_MOLECULES="PF6"     # 분자 종(species) 이름으로 지정 (여러 종류: "PF6,TFSI")
                          # → molecules/*.xyz 템플릿 파일 이름과 정확히 일치해야
                          #   하며, 별도의 화학식 변환 없이 그대로 사용됩니다.
CIP_CUTOFF=2.22
START_FRAME=0
STRIDE=10
END_FRAME=200
TRAJ_NAME="npt_nose_hoover.traj"      # 다른 궤적을 쓰려면 "npt_nose_hoover.traj"로 변경


# List of composition JSON files to pack
FILES=(
	mix_all_near_equal
    mix_DMC_DEC_1to1
	mix_DMC_EMC_1to1
	mix_EC_DEC_1to1
    mix_EC_DMC_1to1
	mix_EC_EMC_1to1
	mix_EMC_DEC_1to1
   	pure_DEC
	pure_DMC
    pure_EC
	pure_EMC
)


for f in "${FILES[@]}"; do
	echo "Extracting ${f}"

    # --anion-molecules 에는 ANION_MOLECULES(예: "PF6", "PF6,TFSI")를 분자 종
    # (species) 이름 그대로 넘깁니다. 각 이름은 molecules/*.xyz 템플릿 파일
    # 이름과 정확히 일치해야 합니다.
    python extract_clusters_radius.py run_${f%}/prod/${CENTER_TEMPERATURE}K $START_FRAME $STRIDE $END_FRAME \
        --radius $RADIUS --center-molecule $CENTER_MOLECULE \
        --counter-molecules $COUNTER_MOLECULES --cip-cutoff $CIP_CUTOFF \
        --traj-name $TRAJ_NAME

done
