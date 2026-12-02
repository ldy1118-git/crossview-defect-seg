#!/usr/bin/env python3
"""추가 실험 시험 실행 확인 (2026-10-20, chain_20261020.sh 가 부른다). 정상이면 종료 코드 0.

1순위 (results/aug_all_20261020, Wood-impurities 회차 1)
  · 18번 모두 passed, 모두 augment=true
  · c3_aug 의 init_from 이 같은 모델 c2b_aug 의 체크포인트 (MMDetection 은 iter_1000.pth, YOLO 는 last.pt)
2순위 (results/long3000_20261020, Wood-impurities 회차 1 의 c1)
  · 6번 모두 passed, augment 꺼짐, 평가 시점 100 · 300 · 1,000 · 2,000 · 3,000
  · 1,000회 값을 기존 1,000회 학습(main_1333_20261007)과 나란히 적는다 (참고용. deterministic=False 라 같지 않아도 멈추지 않는다)
"""
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
MODELS = ["mask_rcnn", "cascade_mask_rcnn", "yolact", "solov2", "mask2former", "yolo11_seg"]
ATT = {"mask2former": "02"}
bad = []


def res(root, bundle, m):
    f = EXP / "results" / root / "runs" / bundle / m / ATT.get(m, "01") / "result.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def ap(r):
    return {c.get("target_updates", c["updates"]): round(c["mask_AP"] * 100, 2) for c in r.get("checkpoints", [])}


print("[1순위 aug_all]")
for c in ("c2b_aug", "c2a_aug", "c3_aug"):
    for m in MODELS:
        r = res("aug_all_20261020", f"Wood-impurities__R1__{c}", m)
        line = f"  {c:8s} {m:18s} {r.get('status')} augment={r.get('augment')} {ap(r)}"
        if r.get("status") != "passed" or r.get("augment") is not True:
            bad.append(f"{c} {m}")
        if c == "c3_aug":
            init = str(r.get("init_from", ""))
            want = "Wood-impurities__R1__c2b_aug"
            line += f" init={init[-60:]}"
            if want not in init or not Path(init).exists():
                bad.append(f"{c} {m} 출발점")
        print(line)

print("[2순위 long3000]")
for m in MODELS:
    r = res("long3000_20261020", "Wood-impurities__R1__c1", m)
    a = ap(r)
    old = ap(res("main_1333_20261007", "Wood-impurities__R1__c1", m))
    print(f"  c1 {m:18s} {r.get('status')} augment={r.get('augment')} {a}  | 기존 1,000회 학습: {old}")
    if r.get("status") != "passed" or r.get("augment") or sorted(a) != [100, 300, 1000, 2000, 3000]:
        bad.append(f"long c1 {m}")

print("비정상:", bad if bad else "없음")
sys.exit(1 if bad else 0)
