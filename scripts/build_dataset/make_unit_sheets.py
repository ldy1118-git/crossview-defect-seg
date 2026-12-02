"""단위 하나의 사진 전부를 라벨과 함께 한 장에 모은다 (읽기 전용) -> docs/split_review/sheets/unit__<단위>.jpg

같은 물건을 반복해 찍은 사진이 섞여 있는지 사람이 보기 위한 것이다. 사진은 자르지 않고 통째로 줄인다.

    /opt/anaconda3/bin/python 04_experiments/pose_transfer/scripts/build_dataset/make_unit_sheets.py <단위> [<단위> ...]
"""
import json, pathlib, sys

from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parents[3] / "03_data/pose_transfer"
OUT = HERE.parents[1] / "docs/split_review/sheets"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
TW, TH, CAP, COLS = 330, 250, 24, 6


def main(units):
    f_cap, f_head = ImageFont.truetype(FONT, 15), ImageFont.truetype(FONT, 24)
    for unit in units:
        j = json.load(open(DATA / unit / "annotations.json"))
        anns = {}
        for a in j["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        ims = sorted(j["images"], key=lambda x: x["file_name"])
        nrow = -(-len(ims) // COLS)
        sheet = Image.new("RGB", (COLS * TW, 44 + nrow * (TH + CAP)), "white")
        d = ImageDraw.Draw(sheet)
        d.text((10, 6), f"{unit} ({len(ims)}장) · 빨강 = 결함 라벨", font=f_head, fill="black")
        for i, m in enumerate(ims):
            ox, oy = (i % COLS) * TW, 44 + (i // COLS) * (TH + CAP)
            im = Image.open(DATA / unit / "images" / m["file_name"]).convert("RGB")
            s = min(TW / im.width, TH / im.height)
            w, h = int(im.width * s), int(im.height * s)
            px, py = ox + (TW - w) // 2, oy + (TH - h) // 2
            d.rectangle([ox, oy, ox + TW - 1, oy + TH - 1], fill=(30, 30, 30))
            sheet.paste(im.resize((w, h)), (px, py))
            for a in anns.get(m["id"], []):
                x, y, bw, bh = a["bbox"]
                d.rectangle([px + x * s - 3, py + y * s - 3, px + (x + bw) * s + 3, py + (y + bh) * s + 3], outline=(255, 40, 40), width=2)
            d.rectangle([ox, oy + TH, ox + TW - 1, oy + TH + CAP - 1], fill=(245, 245, 245))
            d.text((ox + 6, oy + TH + 2), f"{m['file_name'][:-4]} · {m['original_split']} · 결함 {len(anns.get(m['id'], []))}", font=f_cap, fill="black")
            d.rectangle([ox, oy, ox + TW - 1, oy + TH + CAP - 1], outline=(200, 200, 200))
        OUT.mkdir(parents=True, exist_ok=True)
        sheet.save(OUT / f"unit__{unit}.jpg", quality=85)
        print(f"unit__{unit}.jpg", len(ims))


if __name__ == "__main__":
    main(sys.argv[1:])
