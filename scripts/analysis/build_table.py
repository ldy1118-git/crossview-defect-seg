"""결과 폴더들의 result.json 을 모아 결과표(실행 하나가 한 줄)를 만든다.

    /opt/anaconda3/bin/python scripts/analysis/build_table.py <출력.csv> <결과 폴더> [<결과 폴더> ...]

예 (2026-10-12 결과표를 다시 만든다)
    ... build_table.py /tmp/x.csv results/main_1333_20261007 results/main_1333_reverse_20261007

규칙 (2026-10-12 결과표를 만든 방식을 그대로 옮겼다. 2026-10-15 에 스크립트로 만들고 같은 결과가 나오는지 대조함)
  · status 가 passed 인 실행만 넣는다. 실패 · 미완료는 넣지 않는다 (지우지는 않는다)
  · 시도 번호: Mask2Former 는 02, 나머지는 01 (src/driver.py 의 ATTEMPT_OVERRIDE 와 같다)
    단, 03 이 있고 passed 면 03 을 쓴다 (2026-10-16: 정방향 Lens-Tear 의 Mask2Former 12건을 03 으로 다시 돌림.
    02 는 같은 GPU 에 다른 프로세스가 2.66GiB 를 잡고 있어 평가 중 메모리 부족으로 실패했다. 02 기록은 지우지 않는다)
  · AP100 · AP300 · AP1000 = 세 평가 시점의 mask AP × 100. YOLO 는 에폭 끝에서 평가해 실제 시점이 조금 다르다 (target_updates 기준으로 넣는다)
  · 판정점수 = 세 시점의 평균 (실험개요 7절에서 미리 정한 값). AP50_1000 = 마지막 시점의 mask AP50 × 100
  · 방향은 쌍 이름으로 정한다 (configs/pairs.csv 에 있으면 정방향, pairs_reverse.csv 에 있으면 반대)
  · --override <결과 폴더> (2026-10-16): 그 폴더에 있는 (쌍, 회차)는 다른 폴더의 같은 (쌍, 회차) 실행을 모두 버리고
    그 폴더의 것만 쓴다. 재분할(results/resplit_20261015)이 같은 장면 사진을 한쪽에 몰아 다시 나눈 회차를 바꿔 넣을 때 쓴다.
    버린 실행의 기록은 지우지 않는다.
    2026-10-20: 바꾸는 단위를 (쌍, 회차)에서 (쌍, 회차, 조건)으로 좁혔다. 조건 6 을 다른 폴더에서 돌려서, (쌍, 회차)로 바꾸면
    재분할 폴더에 없는 c6 까지 버려지기 때문이다. 재분할 폴더는 바꾼 (쌍, 회차)마다 c1~c5 를 모두 갖고 있어
    2026-10-16 결과표는 그대로 나온다 (다시 만들어 대조함).

예 (2026-10-16 결과표)
    ... build_table.py results/결과표_20261016.csv results/main_1333_20261007 results/main_1333_reverse_20261007 \
        results/extra_rounds_20261012 results/union_aug_20261015 --override results/resplit_20261015
"""
import csv, json, sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
ATTEMPT = {"mask2former": "02"}
MODELS = ["cascade_mask_rcnn", "mask2former", "mask_rcnn", "solov2", "yolact", "yolo11_seg"]


def pair_dir():
    d = {}
    for f, name in (("pairs.csv", "정방향"), ("pairs_reverse.csv", "반대")):
        for r in csv.DictReader(open(EXP / "configs" / f, encoding="utf-8-sig")):
            d[r["쌍"]] = name
    return d


def main():
    args = sys.argv[1:]
    overrides = [args[i + 1] for i, a in enumerate(args) if a == "--override"]
    args = [a for i, a in enumerate(args) if a != "--override" and (i == 0 or args[i - 1] != "--override")]
    out, roots = args[0], args[1:]
    replaced = {tuple(b.name.split("__")) for o in overrides for b in (EXP / o / "runs").iterdir()}
    direction = pair_dir()
    rows, skipped, dropped = [], 0, 0
    for root in roots + overrides:
        for b in sorted((EXP / root / "runs").iterdir()):
            pair, rnd, cond = b.name.split("__")
            if root not in overrides and (pair, rnd, cond) in replaced:
                dropped += 1
                continue
            for m in MODELS:
                f = b / m / ATTEMPT.get(m, "01") / "result.json"
                f3 = b / m / "03" / "result.json"
                if f3.exists() and json.loads(f3.read_text(encoding="utf-8")).get("status") == "passed":
                    f = f3
                if not f.exists():
                    continue
                r = json.loads(f.read_text(encoding="utf-8"))
                if r.get("status") != "passed":
                    skipped += 1
                    continue
                ap = {c.get("target_updates", c["updates"]): c for c in r["checkpoints"]}
                v = [ap[u]["mask_AP"] * 100 for u in (100, 300, 1000)]
                rows.append([direction[pair], pair, rnd, cond, m, *(round(x, 2) for x in v),
                             round(sum(v) / 3, 2), round(ap[1000]["mask_AP50"] * 100, 2)])
    rows.sort(key=lambda x: (x[0] != "반대", x[1], x[4], x[2], x[3]))
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["방향", "쌍", "회차", "조건", "모델", "AP100", "AP300", "AP1000", "판정점수", "AP50_1000"])
        w.writerows(rows)
    print(f"{out}: {len(rows)}줄 · passed 아님 {skipped}건 제외"
          + (f" · 재분할로 바꾼 묶음 {dropped}개(쌍×회차×조건)를 다른 폴더에서 뺌" if overrides else ""))


if __name__ == "__main__":
    main()
