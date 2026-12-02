# 논문 그림 2(조건 도식) — 2026-10-26 판. make_fig2_1024.py (single, 임대윤 선택판)에서 글자만 바꿨다. 교수님 v4 수정 코멘트 60차:
#   · 왼쪽 열 머리 "조건" -> "실험", 평가 상자 "(모든 조건 공통)" -> "(모든 실험 공통)"
#   python make_fig2_1026.py <그림 폴더>     -> <그림 폴더>/그림2_조건도식_1026.png  (화살표는 single 고정)
# 아래는 1024 판의 설명이다.
# 논문 그림 2(조건 도식) — 2026-10-24 임대윤 요청 판. make_fig2_1021.py 에서 바꾼 것:
#   · 사전 학습 칸의 블록 길이를 같게: "A 전체" 와 "A 전체 + 증강" 이 같은 가로 길이 (PRE_W)
#     본 학습 칸도 같은 규칙으로 맞췄다: 한 덩어리 블록은 UNIT, 두 덩어리(+ B 5장 · + 증강)는 2 × UNIT
#   · 칸을 셋으로: 사전 학습 | 본 학습 | 평가. 평가 칸은 여덟 조건을 덮는 점선 네모 하나에, 교수님 v2 그림 2(r_4_fig2_conditions.png)의 평가 상자 글을 옮겼다
#     ("6개 모델을 각각 학습한 뒤 B 평가용 이미지로 mask AP 측정 (모든 조건 공통)"). v2 처럼 줄마다 본 학습 블록 끝에서 평가 상자로 점선 화살표
#     (교수님 규칙은 화살표 '기호를 글자처럼' 쓰지 말라는 것. 도식의 연결 화살표는 교수님 v2 그림에도 있다)
#   · 칸 제목(사전 학습 · 본 학습 · 평가)은 각 칸의 가운데에 놓는다
#   · 그림 아래의 "평가: 모든 조건에서 같은 B 평가용 이미지 …" 줄은 뺐다 (평가 칸이 대신한다)
#   python make_fig2_1024.py <그림 폴더> [each|aligned|single]     -> <그림 폴더>/그림2_조건도식_1024[_aligned|_single].png
#   화살표 방식 (2026-10-24 비교용): each = 줄마다 블록 끝에서 · aligned = 줄마다 같은 세로 위치에서 · single = 큰 화살표 하나 (임대윤 선택)
# 색은 1021 판과 같다: A 남색 · B 주황 · 증강 보라. 화살표 없음. 글자 8 pt 이상.
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1]
MODE = 'single'                       # 1026: 임대윤이 고른 큰 화살표 판으로 고정
assert MODE in ('each', 'aligned', 'single')
FONT = [f.fname for f in fm.fontManager.ttflist if 'Noto Sans CJK' in f.name][0]
fm.fontManager.addfont(FONT)
plt.rcParams['font.family'] = fm.FontProperties(fname=FONT).get_name()

A, B, G = '#1f4e79', '#c55a11', '#7030a0'
PRE_W, UNIT = 2.25, 1.15               # 사전 학습 블록 전체 길이 · 본 학습 블록 한 덩어리 길이 (cm)
# 조건: (사전 학습 블록들, 본 학습 블록들). 블록 = (글자, 색). 길이는 위 규칙으로 정한다
ROWS = [
    ([], [('A 5장', A)]),
    ([], [('A 전체', A)]),
    ([], [('B 5장', B)]),
    ([], [('A 전체', A), ('+ B 5장', B)]),
    ([('A 전체', A)], [('B 5장', B)]),
    ([], [('B 5장', B), ('+ 증강', G)]),
    ([('A 전체', A)], [('B 5장', B), ('+ 증강', G)]),
    ([('A 전체', A), ('+ 증강', G)], [('B 5장', B), ('+ 증강', G)]),
]
NOTE = {}                             # 1021 판의 4번 '통합' 글자는 뺐다: 평가 상자까지 화살표가 들어갈 자리가 없어서 (블록 'A 전체 + B 5장' 이 통합을 보여 준다)
NOTE_W = 0.62                         # '통합' 8 pt 글자 폭 (cm), 화살표 시작점을 그 뒤로
W, RH, BH = 8.9, 0.56, 0.42
X_NUM, X_PRE, X_MAIN, X_EVAL = 0.3, 0.75, 3.3, 6.55
EVAL_W = 2.25
TOP, BOT = 0.55, 0.08
H = TOP + len(ROWS) * RH + BOT
CM = 1 / 2.54
fg = plt.figure(figsize=(W * CM, H * CM), dpi=600)
ax = fg.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis('off')
fs = 8.5
ax.text(X_NUM, TOP / 2, '실험', ha='center', va='center', fontsize=fs)
for x, t in ((X_PRE + PRE_W / 2, '사전 학습'), (X_MAIN + UNIT, '본 학습'), (X_EVAL + EVAL_W / 2, '평가')):
    ax.text(x, TOP / 2, t, ha='center', va='center', fontsize=fs)
ax.plot([0.05, W - 0.05], [TOP, TOP], color='#999999', lw=0.6)
for x in (X_MAIN - 0.17,):
    ax.plot([x] * 2, [TOP + 0.05, TOP + len(ROWS) * RH - 0.05], color='#bbbbbb', lw=0.6, ls=(0, (2, 2)))


def block(x, yc, w, txt, fc, tc='white'):
    ax.add_patch(FancyBboxPatch((x, yc - BH / 2), w, BH, boxstyle='round,pad=0,rounding_size=0.06', fc=fc, ec='white', lw=0.8))
    ax.text(x + w / 2, yc, txt, ha='center', va='center', fontsize=fs, color=tc)


for i, (pre, main) in enumerate(ROWS):
    yc = TOP + (i + 0.5) * RH
    ax.text(X_NUM, yc, str(i + 1), ha='center', va='center', fontsize=fs)
    if not pre:
        ax.text(X_PRE + 0.05, yc, '없음', ha='left', va='center', fontsize=8, color='#999999')
    x = X_PRE
    for txt, col in pre:
        w = PRE_W / len(pre)
        block(x, yc, w, txt, col)
        x += w
    x = X_MAIN
    for txt, col in main:
        block(x, yc, UNIT, txt, col)
        x += UNIT
    if (i + 1) in NOTE:
        ax.text(x + 0.1, yc, NOTE[i + 1], ha='left', va='center', fontsize=8, color='#555555')
        x += 0.1 + NOTE_W
    if MODE != 'single':
        x0 = x + 0.1 if MODE == 'each' else X_MAIN + 2 * UNIT + 0.1
        ax.annotate('', xy=(X_EVAL - 0.04, yc), xytext=(x0, yc),
                    arrowprops=dict(arrowstyle='-|>', color='#777777', lw=0.6, ls=(0, (1, 1.5)), mutation_scale=5, shrinkA=0, shrinkB=0))
y0, y1 = TOP + (RH - BH) / 2, TOP + len(ROWS) * RH - (RH - BH) / 2   # 첫 줄 블록 위 ~ 마지막 줄 블록 아래
ax.add_patch(FancyBboxPatch((X_EVAL, y0), EVAL_W, y1 - y0, boxstyle='round,pad=0,rounding_size=0.08', fc='white', ec='#666666',
                            lw=0.8, ls=(0, (3, 2))))
ax.text(X_EVAL + EVAL_W / 2, (y0 + y1) / 2, '6개 모델을\n각각 학습한 뒤\n\nB 평가용\n이미지로\nmask AP 측정\n\n(모든 실험\n공통)',
        ha='center', va='center', fontsize=8, color='black', linespacing=1.25)
if MODE == 'single':                 # 평가 상자 가운데 높이로 큰 화살표 하나 (2026-10-24: 묶음 괄호는 빼고 막대만 굵게, 머리 크기는 그대로)
    xb, ym, xe = X_MAIN + 2 * UNIT + 0.25, (y0 + y1) / 2, X_EVAL - 0.04
    ax.plot([xb, xe - 0.12], [ym, ym], color='#777777', lw=1.8, solid_capstyle='butt')
    ax.annotate('', xy=(xe, ym), xytext=(xe - 0.2, ym),
                arrowprops=dict(arrowstyle='-|>', color='#777777', lw=0.9, mutation_scale=8, shrinkA=0, shrinkB=0))
ax.plot([0.05, W - 0.05], [TOP + len(ROWS) * RH] * 2, color='#999999', lw=0.6)
out = f'{OUT}/그림2_조건도식_1026.png'
assert not os.path.exists(out), f'이미 있다 (덮어쓰지 않는다): {out}'
fg.savefig(out)
print(f'{W:.2f} x {H:.2f} cm ->', out)
