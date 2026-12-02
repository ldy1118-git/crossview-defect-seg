#!/usr/bin/env python3
"""구도 전이 본 실험 관리 — 모델 × 쌍 8 × 회차 3 × 조건 4.

    python3 src/driver.py --gpus 1,2 --dry-run                      # 무엇을 돌릴지만 본다
    python3 src/driver.py --gpus 1,2 --models mask_rcnn             # 돌린다
    python3 src/driver.py --gpus 1 --models mask_rcnn --only Wood-impurities__R1   # 일부만

조건은 전 모델 공통이다 (docs/실험개요_2026-10-07.md 7절). 명령줄로 바꿀 수 없게 했다.
  · 1,000 업데이트 · batch 1 · 긴 변 상한 1,333(키우지 않음) · lr 1e-4 고정 · 100/300/1,000 시점 평가 · 점수 문턱 0.001 · 시드 하나
  · c3 는 같은 쌍·회차의 c2b 가 끝난 뒤, 그 마지막 체크포인트에서 시작한다
2026-10-15: --conds 로 돌릴 조건을 고른다 (기본은 기존 네 조건). 조건 4 · 5 는 --conds c4,c5.
  조건 5 의 증강은 묶음의 manifest.json 을 보고 run_mmdet.py · run_yolo.py 가 켠다. 이 스크립트에서 바꾸는 것은 없다.
  data/ 에 없는 묶음은 작업 목록에 넣지 않는다.
2026-10-20: 조건 6(통합 + 증강, c4 의 사진에 c5 의 증강)을 더했다. --conds c6.
  --by-round 가 --conds 를 무시하고 기본 네 조건을 쓰던 것을 고쳤다 (없는 묶음도 넣지 않는다). 지금까지 --by-round 는
  기본 조건으로만 썼으므로(run_extra_rounds.sh) 예전 실행에는 영향이 없다.
2026-10-20: 증강 판 c2a_aug · c2b_aug · c3_aug 를 더했다. c3_aug 는 c2b_aug 가 끝난 뒤 그 체크포인트에서 시작한다 (c3 · c2b 와 같은 방식).
2026-10-21: 논문 조건 7 (c3_baug: 증강 없는 c2b 체크포인트 → B 5장 + 증강) 을 더했다 (회의 결정). 출발점은 다른 결과 폴더의
  원래 c3 가 시작한 체크포인트라서, 묶음 manifest 의 "init_from_runs" (모델별 경로, src/prep_c3baug_20261021.py 가 적음) 를 그대로
  --init-from 으로 준다. 기다릴 앞 조건이 없다.
2026-10-20: 결과 폴더에 run_config.json 이 있으면 그 안의 updates · eval_at 을 쓴다 (학습 횟수를 늘린 실험,
  results/long3000_20261020). 폴더에 고정해 두어 묶음과 설정이 어긋나지 않게 했다. 파일이 없으면 예전과 같다 (1,000 · "100,300").
2026-10-15: 끊긴 실행을 다시 돌린다. 서버가 재부팅되거나 프로세스가 죽으면 result.json 이 "running" 으로 남는다.
  시작할 때 그런 실행을 찾아 (그 실행을 돌리는 프로세스가 없거나, 시작 시각이 이번 부팅보다 앞선 것)
  폴더를 `<시도>_끊김_<시각>` 으로 옮겨 기록으로 남기고, 같은 시도 번호로 처음부터 다시 돌린다.
  중간부터 이어 돌리지 않는다 (실행 하나가 3~5분이라 얻는 것이 적고, 무작위 순서가 달라져 재현성이 흐려진다).
GPU 하나에 한 번에 하나만 돌린다. 끝난 작업은 건너뛰므로 같은 명령을 다시 치면 이어서 간다.
실패한 작업은 다시 돌리지 않는다 (기록을 남기고 넘어간다. 다시 돌리려면 --attempt 를 바꾼다).
**GPU 는 팀이 같이 쓴다. 돌리기 전에 GPU점유.md 에 적고 승인을 받는다.**
"""
import argparse, json, subprocess, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "results/main_1333_20261007"
ENV = Path("/data/project/2026summer/defect-seg-benchmark/env")
# 실행 환경. MMDetection 은 공용 env/pilot_legacy (논문 ① 팀이 만든 것).
# YOLO 는 2026-10-15 부터 우리 실험 폴더의 env/yolo 를 쓴다. 공용 env/pilot_modern 이 서버 재설치로 깨져서,
# 같은 버전의 패키지를 그대로 복사해 따로 만들었다 (env/구축기록.md). 10/7~12 의 YOLO 실행은 env/pilot_modern 이다.
PYTHON = {"mmdet": ENV / "pilot_legacy/bin/python", "yolo": HERE.parent / "env/yolo/bin/python"}
UPDATES, EVAL_AT, SEED = 1000, "100,300", 20261007
MMDET = ["mask_rcnn", "cascade_mask_rcnn", "yolact", "solov2", "mask2former"]
YOLO = ["yolo11_seg"]
# 시도 번호를 모델별로 다르게 쓸 때. Mask2Former 는 01 이 시험 실행에서 전부 실패해(1,024 틀 문제) 고친 뒤 02 로 돌린다. 01 기록은 지우지 않는다.
ATTEMPT_OVERRIDE = {"mask2former": "02"}
CONDS = ["c2b", "c1", "c2a", "c3"]
AUG = ["c2b_aug", "c2a_aug", "c3_aug", "c3_baug"]
DEP = {"c3": "c2b", "c3_aug": "c2b_aug"}       # 미세조정 조건 → 출발점 조건 (체크포인트를 남긴다)
TIMEOUT = 12 * 3600


def run_dir(model, bundle, attempt):
    return ROOT / "runs" / bundle / model / attempt


def boot_time():
    for line in open("/proc/stat"):
        if line.startswith("btime"):
            return float(line.split()[1])
    return 0.0


def alive(model, bundle):
    """이 모델 · 묶음을 돌리는 프로세스가 있는가 (run_mmdet.py / run_yolo.py 의 명령줄로 찾는다)."""
    r = subprocess.run(["pgrep", "-f", f"run_(mmdet|yolo)\\.py {model} {bundle} "], capture_output=True, text=True)
    return bool(r.stdout.strip())


def interrupted(model, bundle, attempt):
    """running 으로 남았는데 실제로는 돌고 있지 않은 실행인가."""
    try:
        r = json.loads((run_dir(model, bundle, attempt) / "result.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    if r.get("status") != "running":
        return False
    return r.get("started", 0) < boot_time() or not alive(model, bundle)


def state(model, bundle, attempt):
    try:
        return json.loads((run_dir(model, bundle, attempt) / "result.json").read_text(encoding="utf-8")).get("status")
    except Exception:
        return None


def fixed_init(bundle, model):
    """manifest 에 모델별 출발 체크포인트가 적혀 있으면 그 경로 (c3_baug). 없으면 None."""
    mf = ROOT / "data" / bundle / "manifest.json"
    return json.loads(mf.read_text(encoding="utf-8")).get("init_from_runs", {}).get(model) if mf.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--models", default=",".join(MMDET + YOLO))
    ap.add_argument("--only", default="", help="묶음 이름에 이 글자가 든 것만. 쉼표로 여러 개 (예: Wood-impurities__R1,Lens-Tear__R2)")
    ap.add_argument("--skip", default="", help="묶음 이름에 이 글자가 든 것은 뺀다. 쉼표로 여러 개 (2026-10-15)")
    ap.add_argument("--attempt", default="01")
    ap.add_argument("--force-attempt", default="", help="모든 모델에 이 시도 번호를 쓴다 (ATTEMPT_OVERRIDE 무시). 실패한 실행을 기록을 지우지 않고 다시 돌릴 때 (2026-10-16)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default="", help="결과 폴더 (기본은 스크립트에 적힌 ROOT). 반대 방향은 results/main_1333_reverse_20261007")
    ap.add_argument("--by-round", action="store_true",
                    help="회차 → 쌍 → 모델 순으로 돌린다. 중간에 끊겨도 끝난 회차는 여섯 모델이 다 있게 된다 (기본은 모델 → 쌍 → 회차)")
    ap.add_argument("--requeue-interrupted", action="store_true",
                    help="'running' 으로 남은(끊긴) 실행의 폴더를 <시도>_끊김_<시각> 으로 이름을 바꿔 두고 다시 돌린다. "
                         "기록은 지우지 않는다. **같은 결과 폴더에 다른 driver 가 돌고 있지 않을 때만 쓴다**")
    ap.add_argument("--conds", default=",".join(CONDS), help="돌릴 조건 (기본 c2b,c1,c2a,c3). 조건 4 · 5 는 c4,c5 · 조건 6 은 c6")
    ap.add_argument("--reverse", action="store_true", help="모델 순서를 뒤에서부터 (두 번째로 띄울 때 겹침을 줄인다)")
    a = ap.parse_args()
    global ROOT, UPDATES, EVAL_AT
    if a.root:
        ROOT = HERE.parent / a.root
    rc = ROOT / "run_config.json"
    if rc.exists():
        c = json.loads(rc.read_text(encoding="utf-8"))
        UPDATES, EVAL_AT = int(c["updates"]), c["eval_at"]
        print(f"run_config.json: updates {UPDATES} · eval_at {EVAL_AT}")
    models = a.models.split(",")
    att = (lambda m: a.force_attempt) if a.force_attempt else (lambda m: ATTEMPT_OVERRIDE.get(m, a.attempt))
    if a.reverse:
        models = models[::-1]
    assert set(models) <= set(MMDET + YOLO), f"지원 모델: {MMDET + YOLO}"
    only = [x for x in a.only.split(",") if x] or [""]
    skip = [x for x in a.skip.split(",") if x]
    groups = sorted({p.name.rsplit("__", 1)[0] for p in (ROOT / "data").iterdir()
                     if any(x in p.name for x in only) and not any(x in p.name for x in skip)})
    conds = a.conds.split(",")
    assert set(conds) <= set(CONDS + ["c4", "c5", "c6"] + list(AUG)), conds
    jobs = [(m, f"{g}__{c}") for m in models for g in groups for c in conds if (ROOT / "data" / f"{g}__{c}").exists()]
    if a.by_round:
        jobs = [(m, f"{g}__{c}") for g in sorted(groups, key=lambda g: (g.rsplit("__", 1)[1], g)) for m in models for c in conds
                if (ROOT / "data" / f"{g}__{c}").exists()]
    if a.requeue_interrupted and not a.dry_run:
        for m, b in jobs:
            if state(m, b, att(m)) == "running":
                d = run_dir(m, b, att(m))
                d.rename(d.with_name(d.name + "_끊김_" + time.strftime("%Y%m%d_%H%M%S")))
                print("끊긴 실행을 옮겨 둠:", d)
    stale = [j for j in jobs if interrupted(*j, att(j[0]))]
    if stale:
        print(f"끊긴 실행 {len(stale)}건 — 기록을 옮기고 처음부터 다시 돌린다" + (" (dry-run: 옮기지 않음)" if a.dry_run else ""))
        for m, b in stale:
            d = run_dir(m, b, att(m))
            print("   ", m, b)
            if not a.dry_run:
                d.rename(d.with_name(f"{d.name}_끊김_{time.strftime('%Y%m%d_%H%M%S')}"))
    todo = [j for j in jobs if (j in stale and a.dry_run) or state(*j, att(j[0])) not in ("passed", "failed", "running")]
    print(f"전체 {len(jobs)} · 남은 것 {len(todo)} · 끝난 것 {len(jobs) - len(todo)}")
    if a.dry_run:
        for j in todo[:12]:
            print("  ", *j)
        return
    lock, log = threading.Lock(), open(ROOT / "driver.log", "a", encoding="utf-8")

    def say(msg):
        with lock:
            line = time.strftime("%m-%d %H:%M:%S ") + msg
            print(line, flush=True)
            log.write(line + "\n"); log.flush()

    def take():
        with lock:
            for i, (m, b) in enumerate(todo):
                g, c = b.rsplit("__", 1)
                if c in DEP:
                    st = state(m, f"{g}__{DEP[c]}", att(m))
                    if st == "failed":
                        todo.pop(i)
                        return ("skip", m, b)
                    if st != "passed":
                        continue
                return ("run",) + todo.pop(i)
            return ("wait",) if todo else None

    def worker(gpu):
        while True:
            t = take()
            if t is None:
                return
            if t[0] == "wait":
                time.sleep(20); continue
            _, m, b = t
            if t[0] == "skip":
                say(f"건너뜀 {m} {b} — 출발점 조건이 실패해서 시작할 체크포인트가 없다"); continue
            yolo = m in YOLO
            cmd = ["nice", "-n", "10", "timeout", str(TIMEOUT),
                   str(PYTHON["yolo" if yolo else "mmdet"]),
                   str(HERE / ("run_yolo.py" if yolo else "run_mmdet.py")),
                   m, b, "--updates", str(UPDATES), "--eval-at", EVAL_AT, "--seed", str(SEED), "--attempt", att(m)]
            if yolo:
                cmd.append("--yolo-merge")
            elif b.rsplit("__", 1)[1] in DEP.values():
                cmd.append("--save-ckpt")
            g, c = b.rsplit("__", 1)
            if c in DEP:
                prev = run_dir(m, f"{g}__{DEP[c]}", att(m))
                cmd += ["--init-from", str(prev / "train/weights/last.pt" if yolo else prev / f"iter_{UPDATES}.pth")]
            elif fixed_init(b, m):
                init = fixed_init(b, m)
                if not Path(init).exists():
                    say(f"건너뜀 {m} {b} — manifest 의 출발 체크포인트가 없다: {init}"); continue
                cmd += ["--init-from", init]
            (ROOT / "logs").mkdir(exist_ok=True)
            t0 = time.time()
            say(f"시작 gpu{gpu} {m} {b}")
            with open(ROOT / "logs" / f"{m}__{b}__{att(m)}.log", "w") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE),
                               env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": gpu, "EXP_ROOT": str(ROOT)})
            say(f"끝 gpu{gpu} {m} {b} → {state(m, b, att(m))} ({time.time() - t0:.0f}초)")

    ths = [threading.Thread(target=worker, args=(g,)) for g in a.gpus.split(",")]
    [t.start() for t in ths]; [t.join() for t in ths]
    say("모두 끝")


if __name__ == "__main__":
    main()
