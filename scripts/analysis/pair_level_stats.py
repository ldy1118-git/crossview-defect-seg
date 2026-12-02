"""조건 사이의 짝 비교 — 쌍(구도 쌍) 단위로 검정하고, '비교 가능한 쌍' 기준을 바꿔 본다. 2026-10-16.

paired_stats.py 는 (쌍 × 회차) 묶음을 표본으로 쓴다. 그런데 같은 쌍의 회차들은 학습 5장만 다시 뽑았을 뿐
같은 구도 쌍 · 같은 평가 사진 집합에서 나오므로 서로 독립이 아니다 (논문 초안 검토 의견, 2026-10-16). 여기서는
  1) paired_stats.py 와 같은 방법으로 (쌍, 회차) 마다 모델 평균 차를 구하고,
  2) 쌍마다 회차를 평균해 쌍 하나에 값 하나를 만든 뒤,
  3) 그 값들에 부호 뒤집기 순열 검정(양쪽, 전부 셈)과 부호 검정(이항, 양쪽)을 쓴다.
'비교 가능한 쌍' 기준(조건 1 평균 ≥ 5)은 결과를 본 뒤에 정했으므로 0 · 3 · 5 · 10 으로 바꿔 본다.
Cable-break_C-A 와 _D-A 는 목표 단위와 분할이 같아 독립이 아니므로, 둘을 한 단위로 합친 줄도 낸다.

    /opt/anaconda3/bin/python scripts/analysis/pair_level_stats.py results/결과표_20261016.csv results/쌍단위통계_20261016.csv

쌍이 n 개면 순열 검정의 가장 작은 p 는 2 / 2^n 이다 (6개 0.031, 5개 0.0625, 4개 0.125).
"""
import collections
import csv
import itertools
import sys
from math import comb

import numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
BASE = ("c1", "c2a", "c2b", "c3")
ALL6 = BASE + ("c4", "c5")
# paired_stats.py 와 같은 비교 · 같은 모델 거르기 (기존 넷은 BASE 가 다 있는 모델, 조건 4·5 가 들어간 비교는 여섯 조건이 다 있는 모델)
COMPARE = [("c1", "c2a", BASE), ("c1", "c2b", BASE), ("c2b", "c2a", BASE), ("c3", "c1", BASE),
           ("c4", "c1", ALL6), ("c4", "c3", ALL6), ("c5", "c1", ALL6), ("c4", "c5", ALL6)]
FLOORS = [0, 3, 5, 10]

rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
score = {(r["방향"], r["쌍"], r["회차"], r["모델"], r["조건"]): float(r["판정점수"]) for r in rows}
pairs = sorted({(r["방향"], r["쌍"]) for r in rows})
c1mean = {p: np.mean([v for k, v in score.items() if k[:2] == p and k[4] == "c1"]) for p in pairs}


def pair_values(a, b, which, need, merge_break=False):
    """쌍마다 값 하나: (쌍, 회차) 별 모델 평균 차를 회차에 대해 평균."""
    acc = collections.defaultdict(list)
    for (d, p, r, m, c), v in score.items():
        if c != a or (d, p) not in which:
            continue
        if all((d, p, r, m, x) in score for x in need):
            acc[(d, p, r)].append(v - score[(d, p, r, m, b)])
    by_pair = collections.defaultdict(list)
    for (d, p, r), v in acc.items():
        by_pair[(d, p)].append(np.mean(v))
    vals = {k: float(np.mean(v)) for k, v in by_pair.items()}
    if merge_break:  # C-A · D-A 를 한 단위로
        group = collections.defaultdict(list)
        for (d, p), v in vals.items():
            group["Cable-break → A" if p in ("Cable-break_C-A", "Cable-break_D-A") else f"{d} {p}"].append(v)
        vals = {k: float(np.mean(v)) for k, v in group.items()}
    return vals


def perm_p(x):
    x = np.asarray(x, float)
    signs = np.array(list(itertools.product([1, -1], repeat=len(x))))
    return float((np.abs((signs * x).mean(1)) >= abs(x.mean()) - 1e-12).mean())


def sign_p(k, n):
    m = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)


out = [["기준", "비교", "단위 수", "단위 평균 차", "양", "음", "순열검정 p", "부호검정 p", "단위별 값"]]
scopes = [(f"조건1 ≥ {f}", [p for p in pairs if c1mean[p] >= f], False) for f in FLOORS]
scopes.append(("조건1 ≥ 5, Cable-break C-A·D-A 합침", [p for p in pairs if c1mean[p] >= 5], True))
for name, which, merge in scopes:
    for a, b, need in COMPARE:
        vals = pair_values(a, b, which, need, merge)
        x = list(vals.values())
        k, l = sum(v > 0 for v in x), sum(v < 0 for v in x)
        out.append([name, f"{a} − {b}", len(x), f"{np.mean(x):.2f}", k, l, f"{perm_p(x):.4f}", f"{sign_p(k, k + l):.4f}",
                    "; ".join(f"{p if isinstance(p, str) else p[0] + ' ' + p[1]}={v:+.2f}" for p, v in vals.items())])
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    csv.writer(f).writerows(out)
for r in out:
    print(" | ".join(str(c) for c in r[:8]))
print("->", OUT)
