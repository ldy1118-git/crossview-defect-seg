"""c2b 체크포인트에서 옵티마이저 상태를 빼고 다시 저장한다 (2026-10-15 임대윤 승인).

조건 3 은 load_from 으로 가중치(state_dict)만 읽으므로 옵티마이저 상태는 쓰지 않는다. 이것이 파일의 2/3 였다.
파일마다: 읽기 -> optimizer 를 뺀 사본을 같은 폴더에 임시 이름으로 저장 -> 사본을 다시 읽어 state_dict 의 모든 텐서가
원본과 같은지 확인 -> 같을 때만 원본 자리에 바꿔 넣는다. 다르면 원본을 그대로 두고 기록한다.

    env/pilot_legacy/bin/python scripts/maintenance/strip_optimizer.py <결과 폴더> [...]
"""
import os, sys, time
from pathlib import Path
import torch

done = skipped = bad = 0
saved = 0
for root in sys.argv[1:]:
    for f in sorted(Path(root).rglob("iter_*.pth")):
        c = torch.load(f, map_location="cpu")
        if "optimizer" not in c:
            skipped += 1
            continue
        before = f.stat().st_size
        new = {k: v for k, v in c.items() if k != "optimizer"}
        tmp = f.with_name(f.name + ".tmp")
        torch.save(new, tmp)
        back = torch.load(tmp, map_location="cpu")
        a, b = c["state_dict"], back["state_dict"]
        same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
        if not same:
            bad += 1
            print("다름 — 원본 유지:", f, flush=True)
            continue
        os.replace(tmp, f)
        done += 1
        saved += before - f.stat().st_size
        print(time.strftime("%H:%M:%S"), f"{before/2**20:.0f} -> {f.stat().st_size/2**20:.0f} MiB", f, flush=True)
print(f"줄임 {done} · 이미 없음 {skipped} · 다름(원본 유지) {bad} · 줄어든 용량 {saved/2**30:.1f} GiB", flush=True)
