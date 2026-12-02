#!/bin/bash
# 추가 실험 두 개를 시험 → 확인 → 본 실행 순으로 잇는다. 2026-10-20 임대윤 승인 ("시험부터 본 실행까지 진행해줘", GPU 0~3번).
# 계획: docs/추가실험계획_2026-10-20.md
#   1. 시험: 1순위(aug_all) Wood-impurities 회차 1 의 세 조건 18번 (GPU 0,1) · 2순위(long3000) Wood-impurities 회차 1 의 c1 6번 (GPU 2,3)
#   2. 확인 (src/check_smoke_20261020.py). 이상하면 여기서 멈춘다
#   3. 1순위 본 실행 972번 → 끝나면 2순위 본 실행 432번 (GPU 0,1,2,3)
# 창(Claude 세션)과 떨어져 돌도록 setsid 로 띄운다. 기록은 results/chain_20261020.log
# 끊겼으면 같은 명령으로 다시 띄우면 된다 (driver 가 끝난 실행은 건너뛰고 끊긴 실행은 다시 돌린다)
#     setsid -f nohup bash src/chain_20261020.sh > /dev/null 2>&1
cd /data/project/2026summer/defect-seg-benchmark/04_experiments/pose_transfer
A=results/aug_all_20261020
L=results/long3000_20261020
LOG=results/chain_20261020.log
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $LOG; }

say "시작"
python3 src/driver.py --gpus 0,1 --root $A --conds c2b_aug,c2a_aug,c3_aug --only Wood-impurities__R1 >> $A/driver_smoke.out 2>&1 &
P1=$!
python3 src/driver.py --gpus 2,3 --root $L --conds c1 --only Wood-impurities__R1 >> $L/driver_smoke.out 2>&1 &
P2=$!
wait $P1 $P2
say "시험 끝 — 확인"

if ! python3 src/check_smoke_20261020.py >> $LOG 2>&1; then
    say "시험 비정상 — 본 실행을 시작하지 않는다"
    exit 1
fi

say "1순위 본 실행 시작 (aug_all, GPU 0,1,2,3)"
python3 src/driver.py --gpus 0,1,2,3 --root $A --conds c2b_aug,c2a_aug,c3_aug --by-round >> $A/driver_main.out 2>&1
say "1순위 본 실행 끝 (driver 종료 코드 $?)"

say "2순위 본 실행 시작 (long3000, GPU 0,1,2,3)"
python3 src/driver.py --gpus 0,1,2,3 --root $L --conds c1,c4,c5,c6 --by-round >> $L/driver_main.out 2>&1
say "2순위 본 실행 끝 (driver 종료 코드 $?)"
