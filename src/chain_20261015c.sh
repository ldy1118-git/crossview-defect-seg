#!/bin/bash
# chain_20261015b.sh 가 끝에서 부른다: 세 쌍(Cable-break C-A · D-A · thunderbolt 반대)을 새 분할로 6회차 × 6조건 돌린다.
cd /data/project/2026summer/defect-seg-benchmark/04_experiments/pose_transfer
python3 src/driver.py --gpus 0,1,2,3 --root results/resplit_20261015 --conds c2b,c1,c2a,c3,c4,c5 \
  >> results/resplit_20261015/driver_main.out 2>&1
