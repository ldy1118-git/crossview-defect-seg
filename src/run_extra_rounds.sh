#!/bin/bash
# 회차 4~6 추가 (비교 가능한 6쌍). 끊겼다가 다시 치면 끝난 것은 건너뛰고, 끊긴 실행은 폴더 이름을 바꿔 둔 뒤 다시 돌린다.
# 실행 하나가 끝날 때마다 results/extra_rounds_20261012/runs/<묶음>/<모델>/<시도>/result.json 에 저장된다.
#     bash src/run_extra_rounds.sh 6,7
cd /data/project/2026summer/defect-seg-benchmark/04_experiments/pose_transfer
R=results/extra_rounds_20261012
nohup setsid python3 src/driver.py --gpus "${1:-6,7}" --root $R --by-round --requeue-interrupted >> $R/driver_main.out 2>&1 &
echo "시작함 — 진행은 $R/driver_main.out"
