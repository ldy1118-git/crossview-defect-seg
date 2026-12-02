#!/usr/bin/env python3
"""논문 조건 7 (A 전부로 사전 학습 → B 5장 + 증강으로 본 학습) 의 묶음을 만든다. 2026-10-21 회의 결정.
내부 이름은 c3_baug (c3 의 본 학습 단계에만 증강. 사전 학습은 증강 없는 c2b 그대로).

  python3 src/prep_c3baug_20261021.py            # results/aug_all_20261020/data/<쌍>__R<k>__c3_baug 를 만든다
  python3 src/prep_c3baug_20261021.py --check    # 만들지 않고 대조만

만드는 방법 — 새로 뽑지 않고 이미 검증한 묶음을 그대로 따른다
  · 사진 · train.json · val.json 은 같은 폴더의 c3_aug 묶음과 같다 (c3_aug 는 2026-10-20 에 원래 c3 묶음과 대조를 마쳤다)
  · 출발 체크포인트는 원래 c3 가 시작한 바로 그 c2b 체크포인트다. 원래 c3 묶음(train.json · val.json 이 같은 것)을
    resplit_20261015 · main_1333_20261007 · main_1333_reverse_20261007 에서 찾아, 모델마다 passed 인 c3 실행의
    result.json "init_from" 을 manifest 의 "init_from_runs" 에 적는다. driver.py 가 이 경로로 --init-from 을 준다
  → c3 (논문 5) 와 c3_baug (논문 7) 는 사진 · 출발점이 같고 본 학습의 증강만 다르다
  → c3_aug (논문 8) 와는 사전 학습의 증강만 다르다
"""
import argparse, glob, json, os
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
R = EXP / "results"
OUT = R / "aug_all_20261020/data"
ROOTS = ["resplit_20261015", "main_1333_20261007", "main_1333_reverse_20261007"]
MODELS = ["mask_rcnn", "cascade_mask_rcnn", "yolact", "solov2", "mask2former", "yolo11_seg"]


def source_c3(g, ta, va):
    """train.json · val.json 이 같은 원래 c3 묶음의 결과 폴더. 정확히 하나여야 한다."""
    hit = [r for r in ROOTS if (R / r / "data" / f"{g}__c3" / "train.json").exists()
           and (R / r / "data" / f"{g}__c3" / "train.json").read_bytes() == ta
           and (R / r / "data" / f"{g}__c3" / "val.json").read_bytes() == va]
    assert len(hit) == 1, (g, hit)
    return hit[0]


def init_paths(root, g):
    out = {}
    for m in MODELS:
        rs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in glob.glob(str(R / root / "runs" / f"{g}__c3" / m / "*" / "result.json"))]
        ps = [x for x in rs if x.get("status") == "passed"]
        assert len(ps) == 1, (root, g, m, [x.get("status") for x in rs])
        p = ps[0]["init_from"]
        assert f"{g}__c2b/" in p and Path(p).exists(), (root, g, m, p)
        out[m] = p
    return out


def main():
    os.umask(0o002)
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    groups = sorted(p.name.rsplit("__", 1)[0] for p in OUT.iterdir() if p.name.endswith("__c3_aug"))
    n, roots = 0, {}
    for g in groups:
        src = OUT / f"{g}__c3_aug"
        ta, va = (src / "train.json").read_bytes(), (src / "val.json").read_bytes()
        root = source_c3(g, ta, va)
        roots[root] = roots.get(root, 0) + 1
        init = init_paths(root, g)
        out = OUT / f"{g}__c3_baug"
        if a.check or (out / "manifest.json").exists():
            continue  # 이미 만든 묶음은 건드리지 않는다
        out.mkdir()
        for name in ("train.json", "val.json"):
            (out / name).write_bytes((src / name).read_bytes())
        for split in ("train", "val"):
            (out / split).mkdir()
            for link in sorted((src / split).iterdir()):
                (out / split / link.name).symlink_to(os.readlink(link))
        mf = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
        mf.update(condition="c3_baug", augment=True, init="c2b(증강 없음) 의 마지막 체크포인트 — 원래 c3 가 시작한 것과 같은 파일",
                  init_source=f"results/{root}/runs/{g}__c3", init_from_runs=init)
        (out / "manifest.json").write_text(json.dumps(mf, indent=2, ensure_ascii=False))
        n += 1
    print(f"묶음 {len(groups)} · 출발점 폴더 {roots} · 새로 만든 묶음 {n}")


if __name__ == "__main__":
    main()
