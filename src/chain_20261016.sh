#!/bin/bash
# 2026-10-16 00:5x 임대윤 승인: GPU 0~7 전부 사용. chain_20261015b/c 와 같은 순서를 8장으로 돌린다.
# 조건 4·5(세 쌍 제외) -> 회차 4~6(세 쌍 제외) -> 세 쌍 · Cable-break_A-C R2 새 분할 6조건. 끊긴 실행은 driver.py 가 다시 돌린다.
cd /data/project/2026summer/defect-seg-benchmark/04_experiments/pose_transfer
G=0,1,2,3,4,5,6,7
SK="Cable-break_C-A__,Cable-break_D-A__,Cable-thunderbolt_rev__"
while pgrep -f "run_(mmdet|yolo)\.py" > /dev/null; do sleep 15; done
python3 src/driver.py --gpus $G --root results/union_aug_20261015 --conds c4,c5 --skip $SK >> results/union_aug_20261015/driver_main.out 2>&1
python3 src/driver.py --gpus $G --root results/extra_rounds_20261012 --skip $SK >> results/extra_rounds_20261012/driver_main.out 2>&1
python3 src/driver.py --gpus $G --root results/resplit_20261015 --conds c2b,c1,c2a,c3,c4,c5 >> results/resplit_20261015/driver_main.out 2>&1
echo "$(date '+%F %T') 체인 20261016 끝" >> results/union_aug_20261015/driver_main.out
