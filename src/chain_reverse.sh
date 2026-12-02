#!/bin/bash
# 정방향 본 실험(driver_main.out)이 끝나면 반대 방향을 이어서 돌린다 (2026-10-07 임대윤 승인).
# 쓰는 GPU 는 정방향과 같은 0~7. GPU 마다 한 번에 하나.
cd /data/project/2026summer/defect-seg-benchmark/04_experiments/pose_transfer
F=results/main_1333_20261007/driver_main.out
until grep -q "모두 끝" "$F"; do sleep 120; done
python3 src/driver.py --gpus 0,1,2,3,4,5,6,7 --root results/main_1333_reverse_20261007 \
  --models mask2former,mask_rcnn,cascade_mask_rcnn,yolact,solov2,yolo11_seg \
  > results/main_1333_reverse_20261007/driver_main.out 2>&1
