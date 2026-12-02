"""구도 전이 실험의 분할을 만든다 -> 03_data/pose_transfer/splits/<쌍>/

실험 조건 (B = 목표 구도, A = 다른 구도. 2026-10-06 미팅 29:29~30:22 의 세 조건 + 2026-10-07 에 더한 2-가)
  1     B 학습 5장                         -> B 평가
  2-가  A 5장                              -> B 평가   (장수를 1 과 맞춰 구도 차이만 본다)
  2-나  A 전부                             -> B 평가
  3     A 전부 -> B 학습 5장으로 미세조정   -> B 평가

쌍마다 만드는 파일 (한 줄에 사진 파일 이름 하나)
  source_all.txt             사전학습 쪽 전부                 조건 2-나 · 3
  roundN_source5.txt         사전학습 쪽에서 뽑은 5장         조건 2-가
  roundN_target_train.txt    목표 쪽 학습 5장                 조건 1 · 3
  roundN_target_test.txt     목표 쪽 평가 (학습 5장을 뺀 전부)  **모든 조건이 이 사진으로 평가한다**

규칙
  - 방향은 `configs/pairs.csv` 에 적힌 대로 (장수가 많은 구도 = 사전학습 쪽, 적은 구도 = 목표 쪽).
  - 회차는 ROUNDS 번. 회차마다 목표 쪽 학습 5장과 사전학습 쪽 5장을 다시 뽑는다. 같은 조합이 두 번 나오지 않게 한다.
  - 뽑기는 SEED 와 쌍 이름 · 회차로 정해지는 난수를 쓴다. 다시 돌려도 같은 결과가 나온다.
  - Cable-break-A 는 무작위로 반을 갈라 절반1 은 A-C, 절반2 는 A-D 의 사전학습 쪽으로 쓴다 (평가에 쓰지 않으므로 유사 이미지가 갈려도 누수가 아니다).
  - `configs/excluded_images.csv` 의 사진은 어디에도 넣지 않는다 (완전히 겹치는 사진. 논문 ① 의 2026-09-27 판정을 그대로 따름).
  - `configs/strata.csv` 에 모습이 적힌 단위는 학습 5장에 모습별 비율대로 들어가게 뽑는다
    (Wood-impurities-B 근접 4 · 비스듬 6 -> 2 · 3, Console-Scratch-A 5 · 5 -> 2 · 3 또는 3 · 2).
  - `configs/keep_together.csv` 의 사진 묶음은 학습과 평가로 갈리지 않게 한다.
  - 이미 `splits/` 가 있으면 덮어쓰지 않고 멈춘다.
  - `Pairs.csv` 는 방향을 채워 다시 쓴다 (build_units.py 가 "미정"으로 써 둔 파일).

    python3 04_experiments/pose_transfer/scripts/build_dataset/make_splits.py
    python3 04_experiments/pose_transfer/scripts/build_dataset/make_splits.py --pairs pairs_reverse.csv --tag reverse

--first-round 4 --last-round 6 처럼 주면 그 회차만 파일로 쓴다 (2026-10-12 회차 추가). 1회차부터 다시 뽑아 보고
앞 회차와 같은 조합을 피하므로, 앞 회차의 분할은 기존 `splits/` 와 같고 새 회차는 그것과 겹치지 않는다.

--keep configs/<파일> 로 같은 쪽에 둘 사진 묶음 파일을 바꿀 수 있다 (기본 keep_together.csv · 2026-10-15 추가).

--tag 를 주면 `splits_<tag>/` · `Split_Index_<tag>.csv` · `Split_Summary_<tag>.csv` · `Pairs_<tag>.csv` 에 쓴다 (2026-10-07 반대 방향 추가).
목표 단위의 학습 5장은 단위 이름과 회차로만 정해지므로, 같은 단위가 목표인 쌍끼리는 분할이 같다.
"""
import argparse, collections, csv, hashlib, json, pathlib, random

HERE = pathlib.Path(__file__).resolve().parent
EXP = HERE.parents[1]
DATA = HERE.parents[3] / "03_data/pose_transfer"
OUT = DATA / "splits"
SEED = 20261007
ROUNDS = 3
N_TRAIN = 5


def rng(*parts):
    h = hashlib.md5("|".join(str(p) for p in (SEED,) + parts).encode()).hexdigest()
    return random.Random(int(h, 16))


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


EXCLUDED = collections.defaultdict(set)
for _x in rd(EXP / "configs/excluded_images.csv"):
    EXCLUDED[_x["단위"]].add(_x["파일"])
STRATA = collections.defaultdict(dict)
for _x in rd(EXP / "configs/strata.csv"):
    STRATA[_x["단위"]][_x["파일"]] = _x["모습"]


def load_unit(name):
    j = json.load(open(DATA / name / "annotations.json"))
    n_inst = collections.Counter(a["image_id"] for a in j["annotations"])
    return {im["file_name"]: n_inst[im["id"]] for im in j["images"] if im["file_name"] not in EXCLUDED[name]}  # 파일 이름 -> 개체 수


def draw_target_train(unit, files, groups, r, used):
    """학습 5장을 뽑는다. groups 의 묶음은 통째로 들어가거나 통째로 빠진다."""
    strata = None
    if unit in STRATA:
        strata = collections.defaultdict(list)
        for f in sorted(files):
            strata[STRATA[unit][f]].append(f)
    for attempt in range(1000):
        g = rng(unit, "target", r, attempt)
        if strata:
            names = sorted(strata)
            quota = {k: len(strata[k]) * N_TRAIN // len(files) for k in names}
            for k in g.sample(names, len(names)):  # 나머지는 모습을 무작위 순서로 돌며 한 장씩
                if sum(quota.values()) < N_TRAIN and quota[k] < len(strata[k]):
                    quota[k] += 1
            pick = sorted(sum((g.sample(strata[k], quota[k]) for k in names), []))
        else:
            pick = sorted(g.sample(sorted(files), N_TRAIN))
        s = set(pick)
        if any(0 < len(s & grp) < len(grp) for grp in groups):
            continue  # 묶음이 갈렸다
        if tuple(pick) in used:
            continue  # 앞 회차와 같은 조합
        used.add(tuple(pick))
        return pick
    raise SystemExit(f"{unit}: 조건에 맞는 학습 5장을 뽑지 못함")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--tag", default="")
    ap.add_argument("--keep", default="keep_together.csv")
    ap.add_argument("--first-round", type=int, default=1)
    ap.add_argument("--last-round", type=int, default=ROUNDS)
    args = ap.parse_args()
    global OUT
    first, last = args.first_round, args.last_round
    sfx = f"_{args.tag}" if args.tag else ""
    OUT = DATA / f"splits{sfx}"
    if OUT.exists():
        raise SystemExit(f"이미 있음 — 덮어쓰지 않는다: {OUT}")
    pairs = rd(EXP / "configs" / args.pairs)
    keep = collections.defaultdict(list)
    for x in rd(EXP / "configs" / args.keep):
        keep[x["단위"]].append(set(x["사진 묶음(;로 구분)"].split(";")))

    # Cable-break-A 처럼 반으로 나눠 쓰는 사전학습 단위
    halves = {}
    for u in sorted({p["사전학습 단위"] for p in pairs if p["사전학습 범위"].startswith("절반")}):
        fs = sorted(load_unit(u))
        rng(u, "half").shuffle(fs)
        k = (len(fs) + 1) // 2
        halves[u] = {"절반1": sorted(fs[:k]), "절반2": sorted(fs[k:])}

    index, summary = [], []
    for p in pairs:
        src, tgt = load_unit(p["사전학습 단위"]), load_unit(p["목표 단위"])
        s_all = sorted(src) if p["사전학습 범위"] == "전부" else halves[p["사전학습 단위"]][p["사전학습 범위"]]
        d = OUT / p["쌍"]
        d.mkdir(parents=True)
        (d / "source_all.txt").write_text("\n".join(s_all) + "\n")
        used_t, used_s, role = set(), set(), collections.defaultdict(dict)
        for r in range(1, last + 1):
            tr = draw_target_train(p["목표 단위"], set(tgt), keep[p["목표 단위"]], r, used_t)
            te = sorted(set(tgt) - set(tr))
            for attempt in range(1000):
                s5 = tuple(sorted(rng(p["쌍"], "source5", r, attempt).sample(s_all, N_TRAIN)))
                if s5 not in used_s:
                    used_s.add(s5)
                    break
            if r < first:
                continue  # 앞 회차는 조합이 겹치지 않게 하려고 다시 뽑아 보기만 한다
            for name, fs in (("source5", s5), ("target_train", tr), ("target_test", te)):
                (d / f"round{r}_{name}.txt").write_text("\n".join(fs) + "\n")
            for f in s_all:
                role[("사전학습", f)][r] = "5장" if f in s5 else "전부에만"
            for f in tgt:
                role[("목표", f)][r] = "학습" if f in tr else "평가"
            summary.append([p["쌍"], r, len(s_all), sum(src[f] for f in s_all), len(s5), sum(src[f] for f in s5),
                            len(tr), sum(tgt[f] for f in tr), len(te), sum(tgt[f] for f in te)])
        for (side, f), rr in sorted(role.items()):
            unit = p["사전학습 단위"] if side == "사전학습" else p["목표 단위"]
            index.append([p["쌍"], side, unit, f, (src if side == "사전학습" else tgt)[f]] + [rr[r] for r in range(first, last + 1)])

    with open(DATA / f"Split_Index{sfx}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["쌍", "쪽", "단위", "파일", "개체수"] + [f"Round{r}" for r in range(first, last + 1)])
        w.writerows(index)
    with open(DATA / f"Split_Summary{sfx}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["쌍", "Round", "사전학습 전부 사진", "개체", "사전학습 5장 사진", "개체", "목표 학습 사진", "개체", "목표 평가 사진", "개체"])
        w.writerows(summary)
    n = {u: len(load_unit(u)) for p in pairs for u in (p["사전학습 단위"], p["목표 단위"])}
    with open(DATA / f"Pairs{sfx}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["쌍", "사전학습 쪽", "단위 장수", "실제 쓰는 장수", "목표 쪽", "목표 장수", "목표 학습/평가", "비고"])
        for p in pairs:
            used_n = n[p["사전학습 단위"]] if p["사전학습 범위"] == "전부" else len(halves[p["사전학습 단위"]][p["사전학습 범위"]])
            w.writerow([p["쌍"], p["사전학습 단위"], n[p["사전학습 단위"]], f"{used_n} ({p['사전학습 범위']})", p["목표 단위"],
                        n[p["목표 단위"]], f"{N_TRAIN}/{n[p['목표 단위']] - N_TRAIN}", p["비고"]])
    print(open(DATA / f"Split_Summary{sfx}.csv", encoding="utf-8-sig").read())


if __name__ == "__main__":
    main()
