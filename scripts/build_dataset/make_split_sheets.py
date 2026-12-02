"""분할을 눈으로 확인하기 위한 시트를 만든다 (읽기 전용) -> docs/split_review/sheets/

목표 쪽 단위(학습과 평가로 나뉘는 쪽)마다 사진 전부를 한 장에 모으고, 라벨을 겹치고,
사진마다 회차별로 학습(학)인지 평가(평)인지 적는다. 사진은 자르지 않고 통째로 줄인다.
학습과 평가에 같은 결함을 찍은 사진이 갈려 들어갔는지 사람이 보기 위한 것이다.

    /opt/anaconda3/bin/python 04_experiments/pose_transfer/scripts/build_dataset/make_split_sheets.py
"""
import csv, json, pathlib

from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).resolve().parent
EXP = HERE.parents[1]
DATA = HERE.parents[3] / "03_data/pose_transfer"
OUT = EXP / "docs/split_review/sheets"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
TW, TH, CAP, COLS = 480, 360, 46, 4


def main():
    f_cap, f_head = ImageFont.truetype(FONT, 16), ImageFont.truetype(FONT, 24)
    idx = [r for r in csv.DictReader(open(DATA / "Split_Index.csv", encoding="utf-8-sig")) if r["쪽"] == "목표"]
    for pair in sorted({r["쌍"] for r in idx}):
        rows = sorted((r for r in idx if r["쌍"] == pair), key=lambda r: r["파일"])
        unit = rows[0]["단위"]
        j = json.load(open(DATA / unit / "annotations.json"))
        ims = {im["file_name"]: im for im in j["images"]}
        anns = {}
        for a in j["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        nrow = -(-len(rows) // COLS)
        sheet = Image.new("RGB", (COLS * TW, 70 + nrow * (TH + CAP)), "white")
        d = ImageDraw.Draw(sheet)
        d.text((10, 6), f"{pair} · 목표 쪽 {unit} ({len(rows)}장)", font=f_head, fill="black")
        d.text((10, 40), "빨강 = 결함 라벨 · 아래 글자는 회차별 역할 (학 = 학습 5장, 평 = 평가)", font=f_cap, fill=(90, 90, 90))
        for i, r in enumerate(rows):
            ox, oy = (i % COLS) * TW, 70 + (i // COLS) * (TH + CAP)
            im = Image.open(DATA / unit / "images" / r["파일"]).convert("RGB")
            s = min(TW / im.width, TH / im.height)  # 비율을 지켜 통째로 줄인다
            w, h = int(im.width * s), int(im.height * s)
            px, py = ox + (TW - w) // 2, oy + (TH - h) // 2
            d.rectangle([ox, oy, ox + TW - 1, oy + TH - 1], fill=(30, 30, 30))
            sheet.paste(im.resize((w, h)), (px, py))
            for a in anns.get(ims[r["파일"]]["id"], []):
                for poly in a["segmentation"]:
                    if len(poly) >= 6:
                        d.polygon([(px + x * s, py + y * s) for x, y in zip(poly[0::2], poly[1::2])], outline=(255, 40, 40))
                x, y, bw, bh = a["bbox"]
                d.rectangle([px + x * s - 4, py + y * s - 4, px + (x + bw) * s + 4, py + (y + bh) * s + 4], outline=(255, 40, 40), width=2)
            role = " · ".join(f"R{k} {'학' if r[f'Round{k}'] == '학습' else '평'}" for k in (1, 2, 3))
            d.rectangle([ox, oy + TH, ox + TW - 1, oy + TH + CAP - 1], fill=(245, 245, 245))
            d.text((ox + 6, oy + TH + 2), f"{r['파일'][:-4]}   결함 {r['개체수']}개", font=f_cap, fill="black")
            d.text((ox + 6, oy + TH + 23), role, font=f_cap, fill=(0, 110, 60))
            d.rectangle([ox, oy, ox + TW - 1, oy + TH + CAP - 1], outline=(200, 200, 200))
        OUT.mkdir(parents=True, exist_ok=True)
        sheet.save(OUT / f"{pair}__{unit}.jpg", quality=88)
        print(f"{pair}__{unit}.jpg", len(rows))


if __name__ == "__main__":
    main()
