"""회차 간 퍼짐으로 본 효과 크기의 흔들림 — 2026-10-20. 검정이 아니라 "효과가 흔들림보다 큰가"를 보는 참고값.

회차마다 학습 사진(B 5장 · A 5장)을 새로 뽑았고 GPU 연산도 실행마다 달라서(deterministic=False), 같은 쌍 안에서
회차별 차(모델 6개 평균)가 흩어진다. 이 퍼짐에는 사진 선택과 GPU 비결정성이 함께 들어 있다.
  · 쌍마다 회차별 차의 평균과 표준오차(sd / √회차 수)
  · 6쌍 동일가중 평균의 흔들림: 쌍 안에서 회차를 복원 추출(부트스트랩 10,000번)해 평균을 다시 낸 2.5~97.5% 구간
이 구간은 "같은 6쌍에서 회차를 다시 뽑으면 평균이 얼마나 움직이나"만 반영한다. 6쌍이 3개 묶음이라 다른 쌍으로의 일반화는 반영하지 않는다.
모델 거르기는 group_effects.py 와 같다 (조건 4~6 이 들어간 비교는 일곱 조건이 다 있는 모델 · 회차만).

    /opt/anaconda3/bin/python scripts/analysis/round_spread.py results/결과표_20261020.csv results/회차퍼짐_20261020.csv
"""
import collections
import csv
import sys

import numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
BASE = ("c1", "c2a", "c2b", "c3")
ALL7 = BASE + ("c4", "c5", "c6")
COMPARE = [("c1", "c2a", BASE), ("c1", "c2b", BASE), ("c3", "c1", BASE), ("c4", "c1", ALL7), ("c5", "c1", ALL7),
           ("c5", "c4", ALL7), ("c6", "c1", ALL7), ("c6", "c4", ALL7), ("c6", "c5", ALL7)]
OK = ["Cable-thunderbolt", "Cable-thunderbolt_rev", "Wood-impurities", "Wood-impurities_rev", "Cable-break_C-A", "Cable-break_D-A"]
rng = np.random.default_rng(20261020)

rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
score = {(r["쌍"], r["회차"], r["모델"], r["조건"]): float(r["판정점수"]) for r in rows}

out = [["비교", "6쌍 평균", "부트스트랩 2.5%", "부트스트랩 97.5%", "쌍별 (평균 ± 표준오차, 회차 수)"]]
for a, b, need in COMPARE:
    per = {}
    for p in OK:
        acc = collections.defaultdict(list)
        for (pp, r, m, c), v in score.items():
            if pp == p and c == a and all((p, r, m, x) in score for x in need):
                acc[r].append(v - score[(p, r, m, b)])
        per[p] = np.array([np.mean(v) for _, v in sorted(acc.items())])
    mean = np.mean([d.mean() for d in per.values()])
    boot = [np.mean([rng.choice(d, len(d)).mean() for d in per.values()]) for _ in range(10000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    detail = "; ".join(f"{p} {d.mean():+.2f}±{d.std(ddof=1) / np.sqrt(len(d)):.2f} (n={len(d)})" for p, d in per.items())
    out.append([f"{a} − {b}", f"{mean:.4f}", f"{lo:.4f}", f"{hi:.4f}", detail])

with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    csv.writer(f).writerows(out)
for r in out:
    print(" | ".join(r[:4]))
print("->", OUT)
