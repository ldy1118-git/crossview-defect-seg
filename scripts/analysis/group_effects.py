"""조건 간 효과 크기 — 쌍마다 같은 무게로 평균하고, 3개 단위 묶음별 값을 낸다. 검정은 하지 않는다. 2026-10-16.

paired_stats.py 의 '평균 차' 는 (쌍 × 회차) 를 그대로 평균한다. 조건 4·5 는 쌍마다 회차 수가 달라
(Cable-break C-A · D-A · Cable-thunderbolt_rev 만 6회, 나머지 3회) 6회 돌린 쌍이 두 배 무게를 받는다.
여기서는 (쌍, 회차) 마다 모델 평균 차 → 쌍마다 회차 평균 → 쌍 평균 순으로, 쌍마다 같은 무게를 준다.

비교 가능한 6개 쌍은 사실상 3개 단위 묶음에서 나왔다 (서로 독립이 아님).
  Cable-thunderbolt : 정 · 역방향 (같은 두 단위)
  Wood-impurities   : 정 · 역방향 (같은 두 단위)
  Cable-break       : C→A · D→A (대상 단위 A · 평가 사진이 같음)
묶음이 3개면 부호 뒤집기 검정의 가장 작은 p 가 0.25 라 검정은 하지 않고 효과 크기와 방향만 낸다.

모델 거르기는 paired_stats.py 와 같다 (조건 4·5 가 들어간 비교는 여섯 조건이 다 있는 모델 · 회차만).

    /opt/anaconda3/bin/python scripts/analysis/group_effects.py results/결과표_20261016.csv results/효과크기_20261016.csv

2026-10-20: 결과표에 조건 6(통합 + 증강)이 있으면 c6 − c1 · c6 − c4(통합에서 증강 효과) · c6 − c5(증강에서 A 추가 효과)를 더 낸다.
c6 가 들어간 비교는 일곱 조건이 다 있는 모델 · 회차만 쓴다. 기존 여섯 비교는 그대로라 2026-10-16 표가 똑같이 나온다 (대조함).
    /opt/anaconda3/bin/python scripts/analysis/group_effects.py results/결과표_20261020.csv results/효과크기_20261020.csv

2026-10-23: 결과표에 논문 조건 7(c3_baug) · 8(c3_aug)이 있으면 docs/추가실험계획_2026-10-21.md 4절에서 미리 정한 비교
c3_baug − c5 (7 − 6, 주된 비교) · c3_baug − c3 (7 − 5) · c3_aug − c3_baug (8 − 7) · c3_aug − c5 (8 − 6)와 기준 대비 c3_baug − c1 · c3_aug − c1 을 더 낸다.
이 비교는 c1~c5 · c3_baug · c3_aug 가 다 있는 모델 · 회차만 쓴다 (c6 는 원고에 넣지 않으므로 요구하지 않는다). 기존 비교는 그대로다.
7 · 8 을 6쌍에만 돌렸으면 "15쌍 양 · 음" · "8단위쌍" 칸도 그 6쌍(3단위쌍)만 센 값이다.
    /opt/anaconda3/bin/python scripts/analysis/group_effects.py results/결과표_20261023.csv results/효과크기_20261023.csv
"""
import collections
import csv
import sys

import numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
BASE = ("c1", "c2a", "c2b", "c3")
ALL6 = BASE + ("c4", "c5")
COMPARE = [("c1", "c2a", BASE), ("c1", "c2b", BASE), ("c3", "c1", BASE), ("c4", "c1", ALL6), ("c5", "c1", ALL6), ("c5", "c4", ALL6)]
GROUPS = {"Cable-thunderbolt": ("Cable-thunderbolt", "Cable-thunderbolt_rev"),
          "Wood-impurities": ("Wood-impurities", "Wood-impurities_rev"),
          "Cable-break": ("Cable-break_C-A", "Cable-break_D-A")}
FLOOR = 5.0

rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
if any(r["조건"] == "c6" for r in rows):
    ALL7 = ALL6 + ("c6",)
    COMPARE += [("c6", "c1", ALL7), ("c6", "c4", ALL7), ("c6", "c5", ALL7)]
if any(r["조건"] == "c3_baug" for r in rows):
    ALL8 = ALL6 + ("c3_baug", "c3_aug")
    COMPARE += [("c3_baug", "c5", ALL8), ("c3_baug", "c3", ALL8), ("c3_aug", "c3_baug", ALL8), ("c3_aug", "c5", ALL8),
                ("c3_baug", "c1", ALL8), ("c3_aug", "c1", ALL8)]


def table(metric):
    return {(r["방향"], r["쌍"], r["회차"], r["모델"], r["조건"]): float(r[metric]) for r in rows}


def pair_diffs(score, a, b, need, by_model=False):
    """쌍(또는 쌍 × 모델)마다 값 하나: 회차별 (모델 평균) 차를 회차에 대해 평균."""
    acc = collections.defaultdict(list)
    for (d, p, r, m, c), v in score.items():
        if c != a or not all((d, p, r, m, x) in score for x in need):
            continue
        acc[(d, p, r) + ((m,) if by_model else ())].append(v - score[(d, p, r, m, b)])
    per = collections.defaultdict(list)
    for k, v in acc.items():
        per[(k[0], k[1]) + ((k[3],) if by_model else ())].append(np.mean(v))
    return {k: float(np.mean(v)) for k, v in per.items()}


score = table("판정점수")
pairs = sorted({(r["방향"], r["쌍"]) for r in rows})
c1mean = {p: np.mean([v for k, v in score.items() if k[:2] == p and k[4] == "c1"]) for p in pairs}
ok = [p for p in pairs if c1mean[p] >= FLOOR]
assert sorted(q for _, q in ok) == sorted(q for g in GROUPS.values() for q in g)

out = [["지표", "비교", "6쌍 평균 차(쌍 동일가중)", "6쌍 양", "6쌍 음"] + [f"묶음 {g}" for g in GROUPS]
       + ["15쌍 양", "15쌍 음", "8단위쌍 양", "8단위쌍 음", "모델별 최소", "모델별 최대", "쌍별 값"]]


def unit_pair(p):  # 정 · 역방향을 한 단위 쌍으로
    p = p.replace("_rev", "")
    return {"Cable-break_C-A": "break A·C", "Cable-break_A-C": "break A·C",
            "Cable-break_D-A": "break A·D", "Cable-break_A-D": "break A·D"}.get(p, p)


for metric in ("판정점수", "AP100", "AP300", "AP1000", "AP50_1000"):
    sc = table(metric)
    for a, b, need in COMPARE:
        v = pair_diffs(sc, a, b, need)
        v6 = {k: x for k, x in v.items() if k in ok}
        grp = {g: np.mean([x for (d, p), x in v6.items() if p in mem]) for g, mem in GROUPS.items()}
        up = collections.defaultdict(list)
        for (d, p), x in v.items():
            up[unit_pair(p)].append(x)
        up = {k: np.mean(x) for k, x in up.items()}
        vm = pair_diffs(sc, a, b, need, by_model=True)
        model = collections.defaultdict(list)
        for (d, p, m), x in vm.items():
            if (d, p) in ok:
                model[m].append(x)
        model = {m: np.mean(x) for m, x in model.items()}
        out.append([metric, f"{a} − {b}", f"{np.mean(list(v6.values())):.4f}", sum(x > 0 for x in v6.values()),
                    sum(x < 0 for x in v6.values())] + [f"{grp[g]:.4f}" for g in GROUPS]
                   + [sum(x > 0 for x in v.values()), sum(x < 0 for x in v.values()),
                      sum(x > 0 for x in up.values()), sum(x < 0 for x in up.values()),
                      f"{min(model.values()):.4f}", f"{max(model.values()):.4f}",
                      "; ".join(f"{d} {p}={x:+.2f}" for (d, p), x in sorted(v6.items()))])
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    csv.writer(f).writerows(out)
for r in out:
    print(" | ".join(str(c) for c in r[:-1]))
print("->", OUT)
