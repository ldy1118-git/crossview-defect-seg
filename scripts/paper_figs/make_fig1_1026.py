# 논문 그림 1(구도 쌍 예시) — 2026-10-26 판. make_fig1_1021.py 에서 글자만 바꿨다 (사진 · 배치 · 크기는 같다). 교수님 v4 수정 코멘트:
#   · 가운뎃점 금지: "W1 · 위에서 촬영 (55장)" -> "W1 (위에서 촬영, 55장)"
#   · 머리 띠: "기존 구도" -> "기존 구도(A)", "새 구도" -> "새 구도(B)" (그림 2 가 A, B 를 쓰므로)
#   python make_fig1_1026.py <그림 폴더>     -> <그림 폴더>/그림1_구도쌍예시_1026.png
# 아래는 1021 판의 설명이다.
# 논문 그림 1(구도 쌍 예시) — 2026-10-21 회의 판. 세 쌍, 쌍마다 한 줄.
#   python make_fig1_1021.py <그림 폴더>     -> <그림 폴더>/그림1_구도쌍예시_1021.png
# make_fig1_1017.py(2개 쌍, 쌍마다 한 열에 A 위 · B 아래)와 다른 점 — 교수님 지시 (회의록 11:09~11:43)
#   · 세 쌍을 다 넣는다: Wood-impurities · Cable-thunderbolt · Lens-Tear
#   · 사진이 가로로 길어서 한 쌍을 한 줄로 놓는다: 왼쪽 "기존 구도", 오른쪽 "새 구도". 쌍 이름은 줄 왼쪽에 세로로
#   · 단 폭(8.9 cm) 인쇄 크기로 그린다(600 dpi). 글자는 모두 8 pt 이상
#   · 구도 단위 이름은 그림 3 과 맞췄다 (Wood 위 = W1 · 비스듬 = W2, thunderbolt 단위 A = T1 · 단위 B = T2). Lens 는 그림 3 에 없어 기호를 붙이지 않는다
#     그림 3 가로축의 기호를 정의하는 자리라서 남긴다 (2026-10-21 한 번 뺐다가 임대윤 결정으로 되돌림)
#   · 기존 · 새 방향은 configs/pairs.csv 의 정방향 쌍이다 (Wood: W1 → W2, thunderbolt: T2 → T1, Lens: 트레이 안 → 검은 배경). 실험은 세 쌍 모두 반대 방향도 돌렸다
# Cable-thunderbolt 단위 A(T1) 는 쓸 수 있는 10장 모두 화면 녹화 워터마크(www.BANDICAM.com)가 찍혀 있다. 자르지 않는다는 규칙대로 그대로 쓴다.
# 사진은 make_fig1_1016b.py · 1017.py 와 같은 것. 이미지는 자르지 않고, 결함 라벨은 붉은색으로 겹친다.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from matplotlib import font_manager as fm
from overlay import overlay
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]
FONT = [f.fname for f in fm.fontManager.ttflist if 'Noto Sans CJK' in f.name and 'Bold' not in f.fname][0]
D = '/data/project/2026summer/defect-seg-benchmark/03_data/pose_transfer'
EX = '/data/project/2026summer/defect-seg-benchmark/04_experiments/pose_transfer/configs/excluded_images.csv'
excluded = pd.read_csv(EX, encoding='utf-8-sig')


def n_used(unit):
    a = json.load(open(f'{D}/{unit}/annotations.json'))
    return len(a['images']) - (excluded['단위'] == unit).sum()


# (쌍, [(단위, 기호, 사진 아래 설명, 사진 번호) 기존, 새])
PICK = [('Wood-impurities', [('Wood-impurities-A', 'W1', '위에서 촬영', 2), ('Wood-impurities-B', 'W2', '비스듬히 촬영', 2)]),
        ('Cable-thunderbolt', [('Cable-thunderbolt-B', 'T2', '대각선 상면', 0), ('Cable-thunderbolt-A', 'T1', '가로 접사', 3)]),
        ('Lens-Tear', [('Lens-Tear-A', '', '트레이 안', 3), ('Lens-Tear-B', '', '검은 배경 단독', 4)])]
DPI = 600
PT = DPI / 72                       # 1 pt 의 화소 수
W = round(8.9 / 2.54 * DPI)         # 단 폭 8.9 cm
SIDE, GAP = round(12 * PT), round(4 * PT)          # 왼쪽 쌍 이름 칸 · 사진 사이
CW = (W - SIDE - 2 * GAP) // 2
CH = round(CW * 0.75)
HEAD, LAB = round(13 * PT), round(12 * PT)
FRAME = (235, 235, 235)             # 2026-10-21 임대윤 확정 (틀통일안): 사진을 자르거나 늘리지 않고 칸만 통일
f_head = ImageFont.truetype(FONT, round(8.5 * PT))
f_lab = ImageFont.truetype(FONT, round(8 * PT))
ROW = CH + LAB + GAP                # 쌍 사이에 GAP 을 둔다 (사진 아래 이름이 다음 줄 사진에 붙지 않게)
H = HEAD + len(PICK) * ROW
fig = Image.new('RGB', (W, H), 'white')
d = ImageDraw.Draw(fig)
for k, (title, col) in enumerate([('기존 구도(A)', (31, 78, 121)), ('새 구도(B)', (197, 90, 17))]):
    x = SIDE + GAP + k * (CW + GAP)
    d.rectangle([x, round(1 * PT), x + CW, HEAD - round(2 * PT)], fill=col)
    d.text((x + CW / 2, (HEAD - round(1 * PT)) / 2), title, font=f_head, fill='white', anchor='mm')   # 1026: 괄호가 띠 아래로 붙지 않게 0.5 pt 올림
used = []
for r, (pair, poses) in enumerate(PICK):
    y = HEAD + r * ROW
    t = Image.new('RGB', (CH, SIDE), 'white')          # 쌍 이름을 세로로
    ImageDraw.Draw(t).text((CH / 2, SIDE / 2), pair, font=f_lab, fill='black', anchor='mm')
    fig.paste(t.rotate(90, expand=True), (0, y))
    for k, (unit, code, desc, idx) in enumerate(poses):
        a = json.load(open(f'{D}/{unit}/annotations.json'))
        fn = os.path.basename(a['images'][idx]['file_name'])
        assert not ((excluded['단위'] == unit) & (excluded['파일'] == fn)).any(), f'제외한 사진: {unit} {fn}'
        used.append((unit, fn))
        im = overlay(unit, fn, 2000)
        im.thumbnail((CW, CH), Image.LANCZOS)
        x = SIDE + GAP + k * (CW + GAP)
        d.rectangle([x, y, x + CW - 1, y + CH - 1], fill=FRAME)   # 칸을 같은 크기 회색 틀로 (사진 비율이 달라도 칸이 같아 보이게)
        fig.paste(im, (x + (CW - im.width) // 2, y + (CH - im.height) // 2))
        label = f'{code} ({desc}, {n_used(unit)}장)' if code else f'{desc} ({n_used(unit)}장)'   # 가운뎃점 없이
        d.text((x + CW / 2, y + CH + LAB / 2), label, font=f_lab, fill='black', anchor='mm')
out = f'{OUT}/그림1_구도쌍예시_1026.png'
assert not os.path.exists(out), f'이미 있다 (덮어쓰지 않는다): {out}'
fig.save(out, dpi=(DPI, DPI))
print(used, fig.size, f'{W / DPI * 2.54:.2f} x {H / DPI * 2.54:.2f} cm', '->', out)
