#!/usr/bin/env python3
"""실행 묶음을 만든다 — 쌍 8 × 회차 3 × 조건 4 = 96 묶음.

`03_data/pose_transfer/splits/` 를 읽어 조건마다 train/val 을 만든다. 사진은 심볼릭 링크다.

  results/main_1333_20261007/data/<쌍>__R<k>__<조건>/train.json · val.json · train/ · val/ · manifest.json

조건 (B = 목표 구도, A = 사전학습 쪽)
  c1   학습 = B 학습 5장                평가 = B 평가
  c2a  학습 = A 5장                     평가 = B 평가
  c2b  학습 = A 전부                    평가 = B 평가
  c3   학습 = B 학습 5장 (c2b 의 체크포인트에서 시작)   평가 = B 평가
c1 과 c3 는 사진이 같고 시작 가중치만 다르다. 네 조건의 val 은 같은 회차에서 모두 같다.

2026-10-15 에 두 조건을 더했다 (교수님 지시: 증강 추가 · 구도가 다른 데이터셋 통합. --conds c4,c5 로 만든다)
  c4   학습 = A 전부 + B 학습 5장을 한데 섞음 (통합)   평가 = B 평가
  c5   학습 = B 학습 5장 + 증강 (manifest 의 "augment": true. 증강은 run_mmdet.py · run_yolo.py 가 켠다)   평가 = B 평가
c4 의 사진 이름은 "<단위>__<파일>" 로 바꿔 링크한다 (두 단위의 파일 이름이 겹친다).
c4 는 두 단위의 결함 종류 이름이 같아야 하고, 종류 번호는 목표(B) 쪽 번호로 맞춘다.

2026-10-20 에 조건 6 을 더했다 (임대윤 결정. c4 와 c5 는 A 추가 여부와 증강 여부가 함께 달라 둘을 가를 수 없어서,
A 추가 × 증강 2×2 를 채운다. --conds c6 로 만든다)
  c6   학습 = c4 와 같은 사진(A 전부 + B 학습 5장) + 증강   평가 = B 평가
       증강은 c5 와 같은 것(configs/augment.json)을 A · B 사진 전부에 건다 (임대윤 결정: B 에만 걸지 않는다)

2026-10-20 에 증강 판 세 조건을 더했다 (임대윤 결정: 현장에서는 데이터가 적으면 증강을 기본으로 켜므로, 모든 방법에 증강 판을 둔다.
계획은 docs/추가실험계획_2026-10-20.md. --conds c2a_aug,c2b_aug,c3_aug 로 만든다)
  c2a_aug  c2a 와 같은 사진 + 증강
  c2b_aug  c2b 와 같은 사진 + 증강 (c3_aug 의 출발점이라 체크포인트를 남긴다)
  c3_aug   c3 과 같은 사진 + 증강, c2b_aug 의 마지막 체크포인트에서 시작 (사전 학습 · 미세조정 두 단계 모두 증강)

    python3 04_experiments/pose_transfer/src/prep_runs.py
    python3 04_experiments/pose_transfer/src/prep_runs.py --pairs pairs_reverse.csv --splits splits_reverse --root results/main_1333_reverse_20261007
"""
import argparse, csv, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP.parents[1] / "03_data/pose_transfer"
OUT = EXP / "results/main_1333_20261007/data"
ROUNDS = (1, 2, 3)


def lines(p):
    return [l for l in Path(p).read_text().split("\n") if l]


def subset(unit, names):
    coco = json.loads((DATA / unit / "annotations.json").read_text())
    want = set(names)
    images = [im for im in coco["images"] if im["file_name"] in want]
    assert len(images) == len(want), (unit, len(images), len(want))
    ids = {im["id"] for im in images}
    anns = [a for a in coco["annotations"] if a["image_id"] in ids]
    return dict(info=coco.get("info", {}), licenses=[], images=images, annotations=anns, categories=coco["categories"])


def write(out, split, unit, names):
    coco = subset(unit, names)
    (out / f"{split}.json").write_text(json.dumps(coco))
    d = out / split
    d.mkdir(exist_ok=True)
    for im in coco["images"]:
        link = d / im["file_name"]
        if not link.exists():
            link.symlink_to(DATA / unit / "images" / im["file_name"])
    return len(coco["images"]), len(coco["annotations"]), [(c["id"], c["name"]) for c in coco["categories"]]


def write_union(out, parts, tgt):
    """parts = [(단위, 사진 이름들), ...] 를 한 train.json 으로 합친다. 종류 번호는 tgt 단위 기준."""
    cats = json.loads((DATA / tgt / "annotations.json").read_text())["categories"]
    by_name = {c["name"]: c["id"] for c in cats}
    images, anns = [], []
    d = out / "train"
    d.mkdir(exist_ok=True)
    for unit, names in parts:
        coco = subset(unit, names)
        cmap = {c["id"]: by_name[c["name"]] for c in coco["categories"]}  # 이름이 없으면 KeyError — 결함 종류가 다르다
        imap = {}
        for im in coco["images"]:
            imap[im["id"]] = len(images) + 1
            fn = f"{unit}__{im['file_name']}"
            images.append({**im, "id": imap[im["id"]], "file_name": fn})
            link = d / fn
            if not link.exists():
                link.symlink_to(DATA / unit / "images" / im["file_name"])
        for a in coco["annotations"]:
            anns.append({**a, "id": len(anns) + 1, "image_id": imap[a["image_id"]], "category_id": cmap[a["category_id"]]})
    (out / "train.json").write_text(json.dumps(dict(info={}, licenses=[], images=images, annotations=anns, categories=cats)))
    return len(images), len(anns), [(c["id"], c["name"]) for c in cats]


def main():
    os.umask(0o002)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--root", default="")
    ap.add_argument("--rounds", default="", help="예: 4,5,6 (기본은 1,2,3)")
    ap.add_argument("--conds", default="c1,c2a,c2b,c3", help="만들 조건. 조건 4 · 5 는 c4,c5 · 조건 6 은 c6 · 증강 판은 c2a_aug,c2b_aug,c3_aug")
    args = ap.parse_args()
    global OUT, ROUNDS
    if args.rounds:
        ROUNDS = tuple(int(x) for x in args.rounds.split(","))
    if args.root:
        OUT = EXP / args.root / "data"
    pairs = list(csv.DictReader(open(EXP / "configs" / args.pairs, encoding="utf-8-sig")))
    n = 0
    for p in pairs:
        sp = DATA / args.splits / p["쌍"]
        src, tgt = p["사전학습 단위"], p["목표 단위"]
        for k in ROUNDS:
            test = lines(sp / f"round{k}_target_test.txt")
            train = {"c1": (tgt, lines(sp / f"round{k}_target_train.txt")),
                     "c2a": (src, lines(sp / f"round{k}_source5.txt")),
                     "c2b": (src, lines(sp / "source_all.txt")),
                     "c3": (tgt, lines(sp / f"round{k}_target_train.txt"))}
            train["c4"] = (None, None)          # 아래에서 따로 만든다
            train["c6"] = (None, None)          # c4 와 같은 사진. 아래에서 따로 만든다
            train["c5"] = (tgt, lines(sp / f"round{k}_target_train.txt"))
            for base in ("c2a", "c2b", "c3"):     # 증강 판은 사진이 원래 조건과 같다
                train[base + "_aug"] = train[base]
            for cond, (unit, names) in train.items():
                if cond not in args.conds.split(","):
                    continue
                out = OUT / f"{p['쌍']}__R{k}__{cond}"
                if (out / "manifest.json").exists():
                    continue  # 이미 만든 묶음은 건드리지 않는다
                out.mkdir(parents=True, exist_ok=True)
                if cond in ("c4", "c6"):
                    a_all, b5 = lines(sp / "source_all.txt"), lines(sp / f"round{k}_target_train.txt")
                    tr = write_union(out, [(src, a_all), (tgt, b5)], tgt)
                    unit, names = f"{src}+{tgt}", [f"{src}__{x}" for x in a_all] + [f"{tgt}__{x}" for x in b5]
                else:
                    tr = write(out, "train", unit, names)
                va = write(out, "val", tgt, test)
                assert tr[2] == va[2], f"{p['쌍']}: 학습과 평가의 결함 종류가 다르다 {tr[2]} {va[2]}"
                (out / "manifest.json").write_text(json.dumps(dict(
                    pair=p["쌍"], round=k, condition=cond, train_unit=unit, train=sorted(names),
                    train_images=tr[0], train_annotations=tr[1], val_unit=tgt, val_images=va[0],
                    val_annotations=va[1], categories=tr[2], augment=(cond in ("c5", "c6") or cond.endswith("_aug")),
                    init={"c3": "c2b 의 마지막 체크포인트", "c3_aug": "c2b_aug 의 마지막 체크포인트"}.get(cond, "COCO")), indent=2, ensure_ascii=False))
                n += 1
        print(f"{p['쌍']:20s} {src} -> {tgt}")
    print("새로 만든 묶음", n)


if __name__ == "__main__":
    main()
