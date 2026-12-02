#!/bin/bash
# 2026-10-15 저녁 임대윤 결정: 같은 장면 사진이 학습 · 평가로 갈린 세 쌍(Cable-break C-A · D-A · thunderbolt 반대)은
# 분할을 다시 만들어 돌린다. 그 전에 나머지 쌍부터 돌린다. (앞의 chain_20261015.sh 를 대신한다)
# 앞 체인이 띄운 실행이 끝날 때까지 기다린 뒤 시작한다 (GPU 하나에 하나를 지키려고).
cd /data/project/2026summer/defect-seg-benchmark/04_experiments/pose_transfer
SK="Cable-break_C-A__,Cable-break_D-A__,Cable-thunderbolt_rev__"
while pgrep -f "run_(mmdet|yolo)\.py" > /dev/null; do sleep 15; done
python3 src/driver.py --gpus 0,1,2,3 --root results/union_aug_20261015 --conds c4,c5 --skip $SK \
  >> results/union_aug_20261015/driver_main.out 2>&1
python3 src/driver.py --gpus 0,1,2,3 --root results/extra_rounds_20261012 --skip $SK \
  >> results/extra_rounds_20261012/driver_main.out 2>&1
# 세 쌍의 새 분할로 돌리는 것은 묶음을 만든 뒤 이 아래에 이어 붙인다
[ -x src/chain_20261015c.sh ] && src/chain_20261015c.sh
echo "$(date '+%F %T') 체인 b 끝" >> results/union_aug_20261015/driver_main.out
