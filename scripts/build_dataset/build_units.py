"""구도 전이 실험의 구도 단위 데이터셋을 만든다 -> 03_data/pose_transfer/

무엇을 하나
  - 논문 ① 의 27단위(03_data/instance/Experiment_Dataset) 가운데 쌍에 쓰이는 13개를 **읽어서 복사**한다.
  - Wood-impurities 는 27단위의 06 번(65장)을 `docs/wood_pose/wood_pose_confirmed.csv` 의 판정대로 둘로 나눈다.
    A = 위에서 찍은 사진, B = 측면시점.
  - 복사한 사진이 VISION 원본과 바이트 단위로 같은지 확인한다 (자르거나 바꾼 사진이 섞이지 않게).

무엇을 하지 않나
  - 학습/평가 분할(splits)은 만들지 않는다. 전이 방향과 분할 규칙이 정해지지 않았다.
  - Cable-break-A 를 반으로 나누지 않는다 (2026-10-06 미팅 31:45 의 결정이지만 나누는 기준이 미정).
  - 이미 있는 단위 폴더는 덮어쓰지 않고 멈춘다.
  - 03_data/instance 와 VISION 원본은 읽기만 한다.

    python3 04_experiments/pose_transfer/scripts/build_dataset/build_units.py
"""
import csv, hashlib, json, pathlib, shutil

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SRC = ROOT / "03_data/instance/Experiment_Dataset"
RAW = ROOT / "03_data/VISION_원본"
OUT = ROOT / "03_data/pose_transfer"
WOOD = HERE.parents[1] / "docs/wood_pose/wood_pose_confirmed.csv"

# (새 단위 이름, 27단위 폴더, 쌍 묶음)
COPY = [
    ("Casting-Inclusoes-A", "01_Casting-Inclusoes-A", "Casting-Inclusoes"),
    ("Casting-Inclusoes-C-1", "02_Casting-Inclusoes-C-1", "Casting-Inclusoes"),
    ("Cable-break-A", "13_Cable-break-A", "Cable-break"),
    ("Cable-break-C", "14_Cable-break-C", "Cable-break"),
    ("Cable-break-D", "15_Cable-break-D", "Cable-break"),
    ("Cable-thunderbolt-A", "17_Cable-thunderbolt-A", "Cable-thunderbolt"),
    ("Cable-thunderbolt-B", "18_Cable-thunderbolt-B", "Cable-thunderbolt"),
    ("Console-Scratch-A", "21_Console-Scratch-A", "Console-Scratch"),
    ("Console-Scratch-B", "22_Console-Scratch-B", "Console-Scratch"),
    ("Electronics-damage-A", "24_Electronics-damage-A", "Electronics-damage"),
    ("Electronics-damage-B", "25_Electronics-damage-B", "Electronics-damage"),
    ("Lens-Tear-A", "26_Lens-Tear-A", "Lens-Tear"),
    ("Lens-Tear-B", "27_Lens-Tear-B", "Lens-Tear"),
]
WOOD_SRC = "06_Wood-impurities"
WOOD_SIDE = "측면시점"
PAIRS = [  # (쌍 이름, 구도 X, 구도 Y, 비고)
    ("Casting-Inclusoes", "Casting-Inclusoes-A", "Casting-Inclusoes-C-1", ""),
    ("Cable-break_A-C", "Cable-break-A", "Cable-break-C", "미팅 31:45 — A 를 반으로 나눠 A-C 와 A-D 에 쓴다. 나누는 기준 미정"),
    ("Cable-break_A-D", "Cable-break-A", "Cable-break-D", "위와 같음"),
    ("Cable-thunderbolt", "Cable-thunderbolt-A", "Cable-thunderbolt-B", "G 는 미팅에서 제외 (35:16)"),
    ("Console-Scratch", "Console-Scratch-A", "Console-Scratch-B", ""),
    ("Electronics-damage", "Electronics-damage-A", "Electronics-damage-B", ""),
    ("Lens-Tear", "Lens-Tear-A", "Lens-Tear-B", ""),
    ("Wood-impurities", "Wood-impurities-A", "Wood-impurities-B", "06 번 65장을 나눔. B = 측면시점 10장 (2026-10-07 임대윤 판정)"),
]


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def raw_path(part, split, fn):
    for p in (RAW / part / split / fn, RAW / part / split / "images" / fn):
        if p.exists():
            return p
    raise SystemExit(f"원본에 없음: {part}/{split}/{fn}")


def write_unit(name, src_dir, keep, desc, source):
    """src_dir 의 annotations.json 에서 keep(파일명 집합, None 이면 전부)만 골라 새 단위를 만든다."""
    dst = OUT / name
    if dst.exists():
        raise SystemExit(f"이미 있음 — 덮어쓰지 않는다: {dst}")
    j = json.load(open(src_dir / "annotations.json"))
    part = j["categories"][0]["supercategory"]
    images = [im for im in j["images"] if keep is None or im["file_name"] in keep]
    if keep is not None and len(images) != len(keep):
        raise SystemExit(f"{name}: 고른 {len(keep)}장 중 {len(images)}장만 찾음")
    ids = {im["id"] for im in images}
    anns = [a for a in j["annotations"] if a["image_id"] in ids]
    (dst / "images").mkdir(parents=True)
    for im in images:
        s = src_dir / "images" / im["file_name"]
        if md5(s) != md5(raw_path(part, im["original_split"], im["file_name"])):
            raise SystemExit(f"{name}: 원본과 다른 사진 {im['file_name']}")
        shutil.copy2(s, dst / "images" / im["file_name"])
    info = dict(j.get("info", {}))
    info["pose_transfer"] = f"{source} 에서 만든 단위. build_units.py"
    json.dump({"info": info, "images": images, "annotations": anns, "categories": j["categories"]},
              open(dst / "annotations.json", "w", encoding="utf-8"), ensure_ascii=False)
    cat = j["categories"][0]
    return dict(단위=name, 부품=part, 결함=cat["name"], 형태=desc, 장수=len(images), 어노테이션수=len(anns), 출처=source)


def main():
    summ = {r["데이터셋"]: r for r in csv.DictReader(open(SRC / "Dataset_Summary.csv", encoding="utf-8-sig"))}
    units = []
    for name, folder, _ in COPY:
        units.append(write_unit(name, SRC / folder, None, summ[folder.split("_", 1)[1]]["형태"], f"27단위 {folder}"))

    side = {r["file_name"] for r in csv.DictReader(open(WOOD, encoding="utf-8-sig")) if r["확정구도"] == WOOD_SIDE}
    all65 = {im["file_name"] for im in json.load(open(SRC / WOOD_SRC / "annotations.json"))["images"]}
    if not side <= all65:
        raise SystemExit(f"측면시점 판정에 06 번에 없는 사진이 있음: {sorted(side - all65)}")
    units.append(write_unit("Wood-impurities-A", SRC / WOOD_SRC, all65 - side, "목재 표면 · 위에서 찍음",
                            f"27단위 {WOOD_SRC} 중 측면시점이 아닌 것"))
    units.append(write_unit("Wood-impurities-B", SRC / WOOD_SRC, side, "목재 표면 · 측면시점 (비스듬히 찍음)",
                            f"27단위 {WOOD_SRC} 중 측면시점 (wood_pose_confirmed.csv)"))

    keys = ["단위", "부품", "결함", "형태", "장수", "어노테이션수", "출처"]
    with open(OUT / "Units.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(units)
    n = {u["단위"]: u["장수"] for u in units}
    with open(OUT / "Pairs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["쌍", "구도 X", "X 장수", "구도 Y", "Y 장수", "사전학습 쪽", "목표 쪽", "비고"])
        for pair, x, y, note in PAIRS:
            w.writerow([pair, x, n[x], y, n[y], "미정", "미정", note])
    for u in units:
        print(f"{u['단위']:26s} {u['장수']:3d}장 {u['어노테이션수']:3d}개  <- {u['출처']}")
    print("단위", len(units), "| 사진", sum(u["장수"] for u in units), "| 쌍", len(PAIRS))


if __name__ == "__main__":
    main()
