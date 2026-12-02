#!/bin/bash
# 2026-10-16 임대윤 승인: chain_20261016.sh 가 끝나면 정방향 Lens-Tear 의 Mask2Former 12건(조건 1 · 2-가 · 2-나 · 3 × 3회차)을 시도 03 으로 다시 돌린다.
# 02 는 2026-10-08 에 같은 GPU 를 다른 프로세스가 2.66GiB 차지해 평가 중 메모리 부족으로 실패했다. 02 기록은 지우지 않는다.
cd /data/project/2026summer/defect-seg-benchmark/04_experiments/pose_transfer
while pgrep -f "chain_20261016\.sh" > /dev/null; do sleep 30; done
python3 src/driver.py --gpus 0,1,2,3,4,5,6,7 --root results/main_1333_20261007 --models mask2former --only Lens-Tear__ --force-attempt 03 \
  >> results/main_1333_20261007/driver_m2f_lens_rerun.out 2>&1
