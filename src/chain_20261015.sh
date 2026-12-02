#!/bin/bash
# 2026-10-15 임대윤 승인: GPU 0~3 에서 조건 4·5 (540번) 를 돌리고, 끝나면 회차 4~6 나머지 (299번) 를 이어서 돌린다.
# GPU 마다 한 번에 하나. 끊긴 실행은 driver.py 가 찾아 처음부터 다시 돌린다.
cd /data/project/2026summer/defect-seg-benchmark/04_experiments/pose_transfer
python3 src/driver.py --gpus 0,1,2,3 --root results/union_aug_20261015 --conds c4,c5 \
  >> results/union_aug_20261015/driver_main.out 2>&1
python3 src/driver.py --gpus 0,1,2,3 --root results/extra_rounds_20261012 \
  >> results/extra_rounds_20261012/driver_main.out 2>&1
echo "$(date '+%F %T') 체인 끝" >> results/union_aug_20261015/driver_main.out
