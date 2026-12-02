#!/usr/bin/env python3
"""논문 조건 7 (c3_baug) 시험 실행 확인 (2026-10-21, chain_20261021.sh 가 부른다). 정상이면 종료 코드 0.

results/aug_all_20261020 의 Wood-impurities 회차 1 c3_baug 6번
  · 모두 passed, 모두 augment=true
  · init_from 이 manifest 의 init_from_runs 와 같고, 원래 c3 (main_1333_20261007) 의 init_from 과도 같은 파일
  · 값을 원래 c3 (증강 없음, 같은 출발점) · c3_aug (사전 학습도 증강) 와 나란히 적는다 (참고용. 크기로 멈추지 않는다)
"""
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
MODELS = ["mask_rcnn", "cascade_mask_rcnn", "yolact", "solov2", "mask2former", "yolo11_seg"]
ATT = {"mask2former": "02"}
G = "Wood-impurities__R1"
bad = []


def res(root, bundle, m):
    f = EXP / "results" / root / "runs" / bundle / m / ATT.get(m, "01") / "result.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def ap(r):
    return {c.get("target_updates", c["updates"]): round(c["mask_AP"] * 100, 2) for c in r.get("checkpoints", [])}


mf = json.loads((EXP / "results/aug_all_20261020/data" / f"{G}__c3_baug/manifest.json").read_text(encoding="utf-8"))
for m in MODELS:
    r = res("aug_all_20261020", f"{G}__c3_baug", m)
    c3 = res("main_1333_20261007", f"{G}__c3", m)
    init = str(r.get("init_from", ""))
    print(f"  c3_baug {m:18s} {r.get('status')} augment={r.get('augment')} {ap(r)} init={init[-55:]}")
    print(f"     원래 c3 {ap(c3)} | c3_aug {ap(res('aug_all_20261020', f'{G}__c3_aug', m))}")
    if r.get("status") != "passed" or r.get("augment") is not True:
        bad.append(m)
    if init != mf["init_from_runs"][m] or init != str(c3.get("init_from")) or not Path(init).exists():
        bad.append(f"{m} 출발점")

print("비정상:", bad if bad else "없음")
sys.exit(1 if bad else 0)
