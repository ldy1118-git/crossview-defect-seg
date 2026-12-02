"""조건 5 의 증강(MMDetection 쪽 PoseAug)이 사진과 라벨을 함께 옮기는지 눈으로 확인하는 시트를 만든다 (CPU).

    env/pilot_legacy/bin/python scripts/augment_check.py <묶음 폴더> <출력 jpg>

묶음의 학습 사진마다 원본 1장 + 증강 4장을 그리고, 라벨 마스크를 노란 테두리 · 빨강 채움으로, 상자를 초록으로 겹친다.
"""
import random, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pose_aug
from mmdet.registry import TRANSFORMS
from mmdet.datasets import CocoDataset
from mmdet.datasets.transforms import Resize
from mmdet.utils import register_all_modules
register_all_modules()


@TRANSFORMS.register_module(force=True)
class CapResize(Resize):          # run_mmdet.py 의 CapResize 와 같다
    def __init__(self, cap=1333, **kw):
        super().__init__(scale=(cap, cap), keep_ratio=True, **kw); self.cap = cap
    def transform(self, results):
        h, w = results["img"].shape[:2]; s = min(1.0, self.cap / max(h, w))
        self.scale = (max(1, round(w * s)), max(1, round(h * s)))
        return super().transform(results)


pose_aug.register_mmdet()
data, out = Path(sys.argv[1]), Path(sys.argv[2])
random.seed(0); np.random.seed(0)
import json
names = tuple(c["name"] for c in json.loads((data / "train.json").read_text())["categories"])  # run_mmdet.py 와 같이 종류 이름을 준다
base = [dict(type="LoadImageFromFile"), dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
        dict(type="CapResize", cap=1333)]
ds0 = CocoDataset(data_root=str(data), ann_file="train.json", data_prefix=dict(img="train/"), pipeline=base, metainfo=dict(classes=names),
                  filter_cfg=dict(filter_empty_gt=False))
ds1 = CocoDataset(data_root=str(data), ann_file="train.json", data_prefix=dict(img="train/"),
                  pipeline=base + [dict(type="PoseAug", **pose_aug.load_cfg())], metainfo=dict(classes=names), filter_cfg=dict(filter_empty_gt=False))


def draw(r, T=480):
    """줄인 뒤에 그린다 (2026-10-15 장준원 지적: 원본 크기에서 그리고 줄이면 선이 사라지고, 어두운 사진에서 마스크가 안 보였다).
    마스크는 노란 테두리(두께 2) + 옅은 빨강 채움, 상자는 초록(두께 1)."""
    img = r["img"]; h, w = img.shape[:2]; s = T / max(h, w)
    t = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    for m in (r["gt_masks"].masks if len(r["gt_masks"]) else []):
        mm = cv2.resize(m.astype(np.uint8), (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST)
        if not mm.any():  # 줄이다 사라진 아주 작은 결함은 한 점이라도 남긴다
            ys, xs = np.nonzero(m); mm[int(ys.mean() * s), int(xs.mean() * s)] = 1
        t[mm > 0] = (0.5 * t[mm > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(t, cs, -1, (0, 255, 255), 2)
    for bx in r["gt_bboxes"].numpy() * s:
        x1, y1 = int(bx[0]), int(bx[1]); x2, y2 = min(int(bx[2]), t.shape[1] - 1), min(int(bx[3]), t.shape[0] - 1)
        cv2.rectangle(t, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 0), 1)
    c = np.full((T + 30, T, 3), 255, np.uint8); c[:t.shape[0], :t.shape[1]] = t
    cv2.putText(c, f"n={len(r['gt_masks'])}", (5, T + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    return c


rows = []
for i in range(len(ds0)):
    rows.append(np.hstack([draw(ds0[i])] + [draw(ds1[i]) for _ in range(4)]))
cv2.imwrite(str(out), np.vstack(rows))
print("sheet", out, "rows", len(rows))
