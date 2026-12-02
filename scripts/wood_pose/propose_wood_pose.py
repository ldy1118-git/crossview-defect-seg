"""Wood 구도 재분할을 위한 근거 자료를 만든다 (읽기 전용 · 제안일 뿐 확정이 아니다).

2026-10-06 미팅에서 Wood 를 놓인 위치로 다시 나누기로 했다 (회의록 24:48~25:29).
이 스크립트는 사진마다 "목재 판의 세로 끝선이 화면 어디에 보이는가"를 밝기로 재서 구도를 제안하고,
제안별로 라벨을 겹친 확인용 시트를 만든다. **구도의 최종 판정은 사람이 시트를 보고 한다.**

재는 방법: 세로 가운데 띠(높이 40~60%)를 가로 방향으로 훑어, 밝기가 가장 크게 바뀌는 자리(끝선)와 그 크기(step)를 구한다.
  - step 이 작으면 끝선이 없다 -> 판이 화면 좌우를 가득 채운다 (가로전체)
  - 어두움->밝음 으로 바뀌는 끝선이 화면 왼쪽 1/4 쯤에 있다 -> 판이 오른쪽에 놓였다 (오른쪽)
  - 밝음->어두움 으로 바뀌는 끝선이 화면 오른쪽 6/10 쯤에 있다 -> 판이 왼쪽에 놓였다 (왼쪽)
카메라가 다른 두 부류는 따로 뺀다: 왼쪽 가장자리가 아주 어두운 비스듬한 사진, 위쪽이 뿌옇게 밝은 근접 사진.
어느 규칙에도 안 맞으면 "확인필요"로 둔다. 문턱값(STEP_MIN 등)은 102장의 분포에서 빈 구간을 보고 정한 값이다
(step 은 8 이하와 19 이상으로 갈렸다). 이미지는 자르지 않고 통째로 줄여서 시트에 넣는다.

사람이 확정한 구도는 `docs/wood_pose/wood_pose_confirmed.csv` 에 손으로 적는다 (이 스크립트는 그 파일을 고치지 않는다).
스크립트는 그 값을 읽어 `wood_pose_proposal.csv` 의 `확정구도` 칸에 옮겨 적기만 한다.

    /opt/anaconda3/bin/python 04_experiments/pose_transfer/scripts/wood_pose/propose_wood_pose.py
"""
import collections, csv, json, pathlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RAW = ROOT / "03_data/VISION_원본/Wood"
OUT = HERE.parents[1] / "docs/wood_pose"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
STEP_MIN = 12     # 끝선으로 볼 최소 밝기 차 (분포: <=8 과 >=19 사이가 비어 있었다)
HAZE_TOP = 100    # 위쪽 띠 밝기가 이 이상이면 근접 사진 (분포: 4장이 118 이상, 나머지는 81 이하)
DARK_LEFT = 15    # 왼쪽 가장자리 밝기가 이 미만이면 비스듬한 사진 (6장이 7~8, 나머지는 24 이상)
COLOR = {"impurities": (230, 50, 50), "pits": (40, 110, 230)}
TW, TH, CAP, COLS, ROWS = 400, 298, 44, 5, 4  # 1292x964 을 통째로 줄인 크기


def img_path(split, fn):
    for p in (RAW / split / fn, RAW / split / "images" / fn):
        if p.exists():
            return p
    raise SystemExit(f"사진 없음: {split}/{fn}")


def propose(a):
    h, w = a.shape
    band = a[int(h * 0.40):int(h * 0.60)]
    L = band[:, :int(w * 0.03)].mean()
    R = band[:, -int(w * 0.03):].mean()
    C = band[:, int(w * 0.45):int(w * 0.55)].mean()
    T = a[:int(h * 0.06), int(w * 0.3):int(w * 0.7)].mean()
    cs = np.concatenate([[0], np.cumsum(band.mean(axis=0))])
    step, pos = 0.0, 0.0
    for x in range(40, w - 40, 4):
        d = (cs[x + 40] - cs[x + 8]) / 32 - (cs[x - 8] - cs[x - 40]) / 32
        if abs(d) > abs(step):
            step, pos = d, x / w
    if T >= HAZE_TOP:
        name = "근접(위쪽이 뿌옇다)"
    elif abs(step) < STEP_MIN:
        name = "가로전체(좌우가 화면 밖)"
    elif step > 0 and L < DARK_LEFT:
        name = "비스듬(배경이 어둡다)"
    elif step > 0 and 0.20 <= pos <= 0.30:
        name = "오른쪽(왼쪽 끝이 보임)"
    elif step < 0 and 0.55 <= pos <= 0.62:
        name = "왼쪽(오른쪽 끝이 보임)"
    else:
        name = "확인필요"
    return name, dict(L=round(L), R=round(R), C=round(C), T=round(T), step=round(step), pos=round(pos, 2))


def load_confirmed():
    f = OUT / "wood_pose_confirmed.csv"
    if not f.exists():
        return {}
    return {(r["split"], r["file_name"]): r["확정구도"] for r in csv.DictReader(open(f, encoding="utf-8-sig"))}


def main():
    confirmed = load_confirmed()
    recs = []
    for split in ("train", "val"):
        j = json.load(open(RAW / split / "_annotations.coco.json"))
        cat = {c["id"]: c["name"] for c in j["categories"]}
        anns = collections.defaultdict(list)
        for a in j["annotations"]:
            anns[a["image_id"]].append(a)
        for im in sorted(j["images"], key=lambda x: x["file_name"]):
            A = [a for a in anns[im["id"]] if cat[a["category_id"]] in COLOR]
            if not A:
                continue
            arr = np.asarray(Image.open(img_path(split, im["file_name"])).convert("L"), dtype=float)
            pose, m = propose(arr)
            cnt = collections.Counter(cat[a["category_id"]] for a in A)
            recs.append(dict(split=split, file_name=im["file_name"], impurities=cnt["impurities"], pits=cnt["pits"],
                             **m, 제안구도=pose,
                             확정구도=confirmed.get((split, im["file_name"]), ""), anns=A, cat=cat))

    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["split", "file_name", "impurities", "pits", "step", "pos", "L", "R", "C", "T", "제안구도", "확정구도"]
    with open(OUT / "wood_pose_proposal.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)

    # 제안 구도 x 결함 종류별 장수 (한 사진에 두 종류가 있으면 양쪽에 다 센다)
    poses = sorted({r["제안구도"] for r in recs})
    with open(OUT / "wood_pose_tally.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["제안구도", "사진", "impurities 있는 사진", "pits 있는 사진", "두 종류 다 있는 사진"])
        for p in poses + ["합계"]:
            rs = [r for r in recs if p == "합계" or r["제안구도"] == p]
            w.writerow([p, len(rs), sum(r["impurities"] > 0 for r in rs), sum(r["pits"] > 0 for r in rs),
                        sum(r["impurities"] > 0 and r["pits"] > 0 for r in rs)])
    print(open(OUT / "wood_pose_tally.csv", encoding="utf-8-sig").read())
    missing = set(confirmed) - {(r["split"], r["file_name"]) for r in recs}
    if missing:
        raise SystemExit(f"확정 파일에만 있는 사진: {sorted(missing)}")
    done = collections.Counter(r["확정구도"] for r in recs if r["확정구도"])
    print("확정된 구도:", dict(done), "| 아직 비어 있음:", sum(not r["확정구도"] for r in recs))

    f_cap, f_head = ImageFont.truetype(FONT, 15), ImageFont.truetype(FONT, 24)
    (OUT / "sheets").mkdir(exist_ok=True)
    for old in (OUT / "sheets").glob("Wood_*.jpg"):
        old.unlink()  # 이 스크립트가 만든 시트만 다시 만든다
    for p in poses:
        rs = [r for r in recs if r["제안구도"] == p]
        per = COLS * ROWS
        for k in range(0, len(rs), per):
            page = rs[k:k + per]
            W, H = COLS * TW, 64 + ROWS * (TH + CAP)
            sheet = Image.new("RGB", (W, H), "white")
            d = ImageDraw.Draw(sheet)
            d.text((10, 6), f"Wood · 제안 구도: {p}  ({k // per + 1}/{-(-len(rs) // per)}쪽 · {len(rs)}장)", font=f_head, fill="black")
            d.text((10, 38), "빨강 = impurities · 파랑 = pits · step@pos = 끝선의 밝기 차와 가로 위치 · C = 판 밝기 · 이 분류는 제안이다", font=f_cap, fill=(90, 90, 90))
            for i, r in enumerate(page):
                ox, oy = (i % COLS) * TW, 64 + (i // COLS) * (TH + CAP)
                im = Image.open(img_path(r["split"], r["file_name"])).convert("RGB")
                sx, sy = TW / im.width, TH / im.height
                sheet.paste(im.resize((TW, TH)), (ox, oy))
                for a in r["anns"]:
                    col = COLOR[r["cat"][a["category_id"]]]
                    for poly in a["segmentation"]:
                        if len(poly) >= 6:
                            d.polygon([(ox + x * sx, oy + y * sy) for x, y in zip(poly[0::2], poly[1::2])], outline=col)
                    x, y, bw, bh = a["bbox"]
                    d.rectangle([ox + x * sx - 3, oy + y * sy - 3, ox + (x + bw) * sx + 3, oy + (y + bh) * sy + 3], outline=col, width=2)
                d.rectangle([ox, oy + TH, ox + TW - 1, oy + TH + CAP - 1], fill=(245, 245, 245))
                cls = " ".join(f"{c}×{r[c]}" for c in ("impurities", "pits") if r[c])
                d.text((ox + 6, oy + TH + 2), f"{r['split']}/{r['file_name'][:-4]}  {cls}", font=f_cap, fill="black")
                d.text((ox + 6, oy + TH + 22), f"step {r['step']} @ {r['pos']} · C {r['C']}", font=f_cap, fill=(110, 110, 110))
                d.rectangle([ox, oy, ox + TW - 1, oy + TH + CAP - 1], outline=(210, 210, 210))
            name = f"Wood_{p.split('(')[0]}_{k // per + 1:02d}.jpg"
            sheet.save(OUT / "sheets" / name, quality=88)
            print(name, len(page))


if __name__ == "__main__":
    main()
