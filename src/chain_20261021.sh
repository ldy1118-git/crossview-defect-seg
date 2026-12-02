#!/bin/bash
# 2026-10-21 회의 결정에 맞춰 남은 추가 실험의 순서를 다시 잡는다. 계획: docs/추가실험계획_2026-10-21.md
# chain_20261020.sh (10-20 17:12 일시 중지) 를 대신한다. 결과 폴더는 같다 — driver 가 끝난 실행은 건너뛰고 끊긴 실행은 다시 돌린다.
#   0. 시험: 논문 조건 7 (c3_baug) Wood-impurities 회차 1 의 6번 → 확인 (src/check_smoke_20261021.py). 이상하면 멈춘다
#   1. 비교 가능한 6쌍 × 기존과 같은 회차의 c2b_aug · c3_aug(논문 8) · c3_baug(논문 7)  — 원고 그림 3 · 표 1 에 들어가는 범위부터
#      (Cable-break_C-A · Cable-break_D-A · Cable-thunderbolt_rev 는 회차 1~6, 나머지 3쌍은 1~3. 그림3_값_1021.csv 의 회차수와 같게. 2026-10-23)
#   2. 나머지 묶음의 같은 세 조건
#   3. c2a_aug (회의에서 요청하지 않음)
#   4. 학습 횟수 3,000회 (회의에서 요청하지 않음)
# GPU 는 아래 G 에 적은 것만 쓴다. **띄우기 전에 nvidia-smi 로 비었는지 보고, GPU점유.md 에 적고, 승인을 받는다.**
# 창(Claude 세션)과 떨어져 돌도록 setsid 로 띄운다. 기록은 results/chain_20261021.log
#     setsid -f nohup bash src/chain_20261021.sh > /dev/null 2>&1
cd /data/project/2026summer/defect-seg-benchmark/04_experiments/pose_transfer
G=0,1,2,3,4,5,6,7     # 2026-10-23 인훈 씨가 서버를 빌려줌, 8장 사용 (임대윤 승인). 원래는 0~3
A=results/aug_all_20261020
L=results/long3000_20261020
LOG=results/chain_20261021.log
SIX=""
for p in Cable-thunderbolt Wood-impurities Wood-impurities_rev; do
    for k in 1 2 3; do SIX="$SIX,${p}__R$k"; done
done
for p in Cable-thunderbolt_rev Cable-break_D-A Cable-break_C-A; do
    for k in 1 2 3 4 5 6; do SIX="$SIX,${p}__R$k"; done
done
SIX=${SIX#,}
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $LOG; }

say "시작 (GPU $G)"
python3 src/driver.py --gpus $G --root $A --conds c3_baug --only Wood-impurities__R1 >> $A/driver_smoke_1021.out 2>&1
say "시험 끝 — 확인"
if ! python3 src/check_smoke_20261021.py >> $LOG 2>&1; then
    say "시험 비정상 — 본 실행을 시작하지 않는다"
    exit 1
fi

say "1. 6쌍 기존과 같은 회차 — c2b_aug · c3_aug · c3_baug"
python3 src/driver.py --gpus $G --root $A --conds c2b_aug,c3_aug,c3_baug --only $SIX --by-round >> $A/driver_main.out 2>&1
say "1. 끝 (driver 종료 코드 $?)"

say "2. 나머지 묶음 — c2b_aug · c3_aug · c3_baug"
python3 src/driver.py --gpus $G --root $A --conds c2b_aug,c3_aug,c3_baug --by-round >> $A/driver_main.out 2>&1
say "2. 끝 (driver 종료 코드 $?)"

say "3. c2a_aug"
python3 src/driver.py --gpus $G --root $A --conds c2a_aug --by-round >> $A/driver_main.out 2>&1
say "3. 끝 (driver 종료 코드 $?)"

say "4. 3,000회 학습"
python3 src/driver.py --gpus $G --root $L --conds c1,c4,c5,c6 --by-round >> $L/driver_main.out 2>&1
say "4. 끝 (driver 종료 코드 $?)"
