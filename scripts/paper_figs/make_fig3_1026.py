# 논문 그림 3(쌍별 실험 점수) — 2026-10-26 판. make_fig3_1024.py 에서 범례만 바꿨다 (수치 같음). 교수님 v4 수정 코멘트 60차:
#   · 범례 "1: A 5장" -> "실험 1: A 5장" ("조건"을 "실험"으로). 글이 길어져 범례를 2열로 놓는다
#   python make_fig3_1026.py <그림 폴더> <결과표.csv>      (결과표는 results/결과표_20261023_1단계.csv)
# 아래는 1024 판의 설명이다.
# 논문 그림 3(쌍별 조건 점수) — 2026-10-24 판. make_fig3_1023.py 에서 가로축 제목 "구도 쌍 (기존 구도, 새 구도)" 을 빼고
# 그 자리만큼 그림 영역을 키웠다 (그림 전체 크기 8.99 × 6.6 cm 는 그대로). 순서 설명은 캡션으로 옮긴다 (임대윤 제안).
# 아래는 1023 판의 설명이다.
#   python make_fig3_1023.py <그림 폴더> <결과표.csv>      (결과표는 results/결과표_20261023_1단계.csv)
#   · 7 = c3_baug (A 전체 사전 학습 → B 5장 + 증강), 8 = c3_aug (A 전체 + 증강 사전 학습 → B 5장 + 증강). docs/추가실험계획_2026-10-21.md 1절
#   · 여덟 조건이 모두 있는 (쌍, 회차)만 쓴다. 7 · 8 은 1단계에서 6쌍 × 기존과 같은 회차를 모두 돌렸으므로 회차 수는 1021 판과 같아야 한다 (아래 assert)
#   · 1~6 의 색 · 순서는 1021 판 그대로. 7 은 붉은색, 8 은 진한 보라 (6 의 보라와 같은 계열: 증강을 둘 다 함)
#     7 · 8 · 6 세 색은 색각 이상 시뮬레이션에서 서로 구분된다 (dataviz validate_palette.js, 인접 ΔE ≥ 20)
#   · c6 · c2b_aug 는 원고에 없으므로 쓰지 않는다
import os
import sys

import matplotlib
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

OUT, R = sys.argv[1], sys.argv[2]
FONT = [f.fname for f in fm.fontManager.ttflist if 'Noto Sans CJK' in f.name][0]
fm.fontManager.addfont(FONT)
plt.rcParams['font.family'] = fm.FontProperties(fname=FONT).get_name()

names = {'Cable-thunderbolt_rev': 'T1, T2', 'Cable-thunderbolt': 'T2, T1', 'Wood-impurities': 'W1, W2',
         'Wood-impurities_rev': 'W2, W1', 'Cable-break_D-A': 'C3, C1', 'Cable-break_C-A': 'C2, C1'}
ROUNDS = {'Cable-thunderbolt_rev': 6, 'Cable-thunderbolt': 3, 'Wood-impurities': 3,
          'Wood-impurities_rev': 3, 'Cable-break_D-A': 6, 'Cable-break_C-A': 6}   # 그림3_값_1021.csv 의 회차수
parts = [('thunderbolt', 0, 1), ('Wood', 2, 3), ('Cable-break', 4, 5)]
GAP = 0.35  # 부품 묶음 사이 간격
X = [i + GAP * (i // 2) for i in range(len(names))]
conds = [('c2a', '실험 1: A 5장', '#d9d9d9'), ('c2b', '실험 2: A 전체', '#9e9e9e'), ('c1', '실험 3: B 5장', '#1f4e79'),
         ('c4', '실험 4: 통합 학습', '#4c9a2a'), ('c3', '실험 5: 사전 학습', '#e07b39'), ('c5', '실험 6: 증강', '#8e44ad'),
         ('c3_baug', '실험 7: 사전 학습 + 증강', '#c0392b'), ('c3_aug', '실험 8: 사전 학습도 증강', '#4a235a')]

t = pd.read_csv(R, encoding='utf-8-sig')
t = t[t['조건'].isin([c for c, _, _ in conds])]
r = t[t['쌍'].isin(names)].groupby(['쌍', '회차', '조건'])['판정점수'].mean().unstack()
r = r.dropna()[[c for c, _, _ in conds]]  # 여덟 조건을 모두 돌린 회차만
mean = r.groupby('쌍').mean().loc[list(names)]
lo = r.groupby('쌍').min().loc[list(names)]
hi = r.groupby('쌍').max().loc[list(names)]
cnt = r.groupby('쌍').count().loc[list(names)]
assert all(cnt.loc[p].eq(n).all() for p, n in ROUNDS.items()), cnt
csv = f'{OUT}/그림3_값_1026.csv'
png = f'{OUT}/그림3_쌍별실험점수_1026.png'
for f in (csv, png):
    assert not os.path.exists(f), f'이미 있다 (덮어쓰지 않는다): {f}'
v = pd.concat({'평균': mean.round(2), '회차수': cnt}, axis=1)
v.loc['6쌍 평균(쌍 동일가중)', '평균'] = mean.mean().round(2).values
v.to_csv(csv, encoding='utf-8-sig')

CM = 1 / 2.54
n = len(conds)
wd = 0.105
fg, ax = plt.subplots(figsize=(8.99 * CM, 6.6 * CM), dpi=600)
for k, (c, lab, col) in enumerate(conds):
    xs = [x + (k - (n - 1) / 2) * wd for x in X]
    ax.bar(xs, mean[c], wd, label=lab, color=col)
    ax.errorbar(xs, mean[c], yerr=[mean[c] - lo[c], hi[c] - mean[c]], fmt='none', ecolor='black', elinewidth=0.4, capsize=0.6)
ax.set_xticks(X)
ax.set_xticklabels(list(names.values()), fontsize=8)
for name, a, b in parts:
    ax.annotate(name, xy=((X[a] + X[b]) / 2, 0), xycoords=('data', 'axes fraction'), xytext=(0, -12.5),
                textcoords='offset points', ha='center', va='top', fontsize=8)
ax.set_xlim(X[0] - 0.55, X[-1] + 0.55)
ax.set_ylabel('mask AP (×100)', fontsize=8)
ax.tick_params(axis='y', labelsize=8, width=0.5, length=2)
ax.tick_params(axis='x', width=0.5, length=0, pad=2)
ax.legend(fontsize=8, frameon=False, ncol=2, loc='upper right', handlelength=0.9, handletextpad=0.3,
          columnspacing=0.7, borderaxespad=0.1, labelspacing=0.2)
ax.spines[['top', 'right']].set_visible(False)
ax.spines[['left', 'bottom']].set_linewidth(0.5)
ax.set_ylim(0, 85)
fg.tight_layout(pad=0.2)
fg.savefig(png)
print(mean.round(1))
print('6쌍 평균', mean.mean().round(2).to_dict())
print(cnt)
