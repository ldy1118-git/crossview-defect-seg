"""조건 사이의 짝 비교 — 묶음(쌍 × 회차) 단위로 검정한다.

같은 쌍 · 같은 회차에서는 여섯 모델이 같은 학습 5장 · 같은 평가 사진을 쓴다. 그래서 모델별 실행을 따로 세면
독립이 아닌 것을 독립처럼 세게 된다. 여기서는
  1) 쌍 · 회차마다 여섯 모델의 점수 차를 평균해 값 하나로 만들고 (묶음),
  2) 그 묶음 값들에 부호 뒤집기 순열 검정(양쪽)과 부트스트랩 95% 구간을 쓴다.
점수는 결과표의 '판정점수' (100 · 300 · 1,000 업데이트 시점 mask AP 의 평균, AP×100) 이다.

    /opt/anaconda3/bin/python scripts/analysis/paired_stats.py results/결과표_20261012.csv

주의
  · Cable-break_C-A 와 Cable-break_D-A 는 목표 단위와 분할이 같아 조건 1 이 같다. 두 쌍의 묶음은 서로 독립이 아니다.
  · '비교 가능한 쌍' 은 조건 1 의 평균이 5점 이상인 쌍이다. 결과를 본 뒤에 정한 기준이다.
  · 다중 비교 보정은 하지 않았다.

2026-10-15: 조건 4(통합) · 5(증강) 비교를 더했다. 결과표에 c4 · c5 가 있을 때만 계산한다.
  기존 네 비교는 예전처럼 "c1 · c2a · c2b · c3 이 다 있는 모델"만 쓰고 (2026-10-12 통계표와 같은 값이 나온다),
  새 비교는 여섯 조건이 다 있는 모델만 쓴다. 출력 파일을 둘째 인자로 줄 수 있다.
"""
import csv, sys, collections
import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/결과표_20261012.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else SRC.replace("결과표", "통계")
BASE = ("c1", "c2a", "c2b", "c3")
ALL6 = BASE + ("c4", "c5")
COMPARE = [("c1", "c2a", "구도 차이 (같은 5장)", BASE), ("c2b", "c2a", "다른 구도 사진을 늘림", BASE),
           ("c3", "c1", "다른 구도로 먼저 학습", BASE), ("c1", "c2b", "새 구도 5장 대 다른 구도 전부", BASE),
           ("c4", "c1", "다른 구도 사진을 합침 (통합)", ALL6), ("c4", "c3", "통합 대 먼저 학습", ALL6),
           ("c5", "c1", "새 구도 5장을 증강", ALL6), ("c4", "c5", "통합 대 증강", ALL6)]
FLOOR = 5.0
rng = np.random.default_rng(20261012)

rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
if not {"c4", "c5"} <= {r["조건"] for r in rows}:
    COMPARE = [c for c in COMPARE if c[3] == BASE]
score = {(r["방향"], r["쌍"], r["회차"], r["모델"], r["조건"]): float(r["판정점수"]) for r in rows}
pairs = sorted({(r["방향"], r["쌍"]) for r in rows})
c1mean = {p: np.mean([v for k, v in score.items() if k[:2] == p and k[4] == "c1"]) for p in pairs}
measurable = [p for p in pairs if c1mean[p] >= FLOOR]


def clusters(a, b, which, need):
    """(쌍, 회차) 마다 모델 평균 차이. need 의 조건이 다 있는 모델만 쓴다."""
    acc = collections.defaultdict(list)
    for (d, p, r, m, c), v in score.items():
        if c != a or (d, p) not in which:
            continue
        if all((d, p, r, m, x) in score for x in need):
            acc[(d, p, r)].append(v - score[(d, p, r, m, b)])
    return {k: float(np.mean(v)) for k, v in acc.items()}, sum(len(v) for v in acc.values())


def test(x):
    x = np.asarray(x, float)
    n = len(x)
    if n <= 16:  # 전부 센다
        signs = np.array([[1 if (i >> j) & 1 else -1 for j in range(n)] for i in range(2 ** n)])
    else:
        signs = rng.choice([-1, 1], size=(200000, n))
    perm = np.abs((signs * x).mean(1))
    p = float((perm >= abs(x.mean()) - 1e-12).mean())
    boot = x[rng.integers(0, n, size=(20000, n))].mean(1)
    return x.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), p


out = [["범위", "비교", "무엇을 보나", "쌍 수", "묶음 수(쌍×회차)", "실행 짝 수", "평균 차", "95% 구간 아래", "95% 구간 위", "순열검정 p", "묶음 승", "묶음 패"]]
scopes = [("전체", pairs), (f"비교 가능 (조건1 ≥ {FLOOR:g})", measurable)] + [(f"{d} {p}", [(d, p)]) for d, p in measurable]
for name, which in scopes:
    for a, b, what, need in COMPARE:
        cl, n_runs = clusters(a, b, which, need)
        x = list(cl.values())
        m, lo, hi, p = test(x)
        out.append([name, f"{a} − {b}", what, len(which), len(x), n_runs, f"{m:.2f}", f"{lo:.2f}", f"{hi:.2f}", f"{p:.4f}",
                    sum(v > 0 for v in x), sum(v < 0 for v in x)])
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    csv.writer(f).writerows(out)
print("비교 가능한 쌍:", ", ".join(f"{d} {p} ({c1mean[(d, p)]:.1f})" for d, p in measurable))
for r in out:
    print(" | ".join(str(c) for c in r))
print("->", OUT)
