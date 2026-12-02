"""조건 5 의 증강 (회전 · 크기 · 밝기) — MMDetection 쪽 구현.

설정은 `configs/augment.json` 에 있다. YOLO 는 Ultralytics 의 증강 인자(degrees · scale · hsv_v)로 같은 증강을 켠다.
여기서는 Ultralytics 8.4 의 RandomPerspective(회전·크기 부분) · RandomHSV · box_candidates 와 같은 식을 쓴다.

Ultralytics 와 다른 점 (2026-10-15 에 적음)
  · Ultralytics 는 사진을 정사각 틀(imgsz)에 넣은 뒤 변환한다. 여기서는 CapResize 뒤의 사진 그대로 변환한다.
  · Ultralytics 는 폴리곤 꼭짓점을 옮긴다. 여기서는 마스크 그림을 같은 행렬로 옮긴다(최근접 보간).
  · 결함이 모두 빠지는 변환이 나오면 다시 뽑는다(최대 10번). 그래도 안 되면 그 사진은 이번에 증강하지 않는다.
    결함이 하나도 없는 사진으로 학습하면 일부 모델이 멈추기 때문이다. Ultralytics 는 다시 뽑지 않는다.
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np

CFG_PATH = Path(__file__).resolve().parents[1] / "configs/augment.json"
KEYS = ("degrees", "scale", "hsv_v", "border_value")


def load_cfg():
    c = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    return {k: c[k] for k in KEYS}


def affine_matrix(w, h, degrees, scale):
    """사진 가운데를 중심으로 회전·크기 변환. Ultralytics 의 T @ R @ C (평행 이동 0) 와 같다."""
    a = random.uniform(-degrees, degrees)
    s = random.uniform(1 - scale, 1 + scale)
    return cv2.getRotationMatrix2D(center=(w / 2, h / 2), angle=a, scale=s), s


def adjust_value(img, vgain):
    """BGR 사진의 밝기(V)만 바꾼다. Ultralytics RandomHSV 에서 hgain = sgain = 0 인 경우와 같다."""
    if not vgain:
        return img
    r = np.random.uniform(-1, 1, 3) * [0, 0, vgain]
    x = np.arange(0, 256, dtype=r.dtype)
    lut_val = np.clip(x * (r[2] + 1), 0, 255).astype(img.dtype)
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    return cv2.cvtColor(cv2.merge((hue, sat, cv2.LUT(val, lut_val))), cv2.COLOR_HSV2BGR)


def mask_boxes(masks):
    """마스크마다 꼭 맞는 상자 (x1, y1, x2, y2). 빈 마스크는 0 상자."""
    out = np.zeros((len(masks), 4), dtype=np.float32)
    for i, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        if len(xs):
            out[i] = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    return out


def box_candidates(box1, box2, wh_thr=2, ar_thr=100, area_thr=0.01, eps=1e-16):
    """Ultralytics 의 box_candidates 와 같다 (폴리곤이 있을 때의 area_thr = 0.01). 상자는 (N, 4)."""
    w1, h1 = box1[:, 2] - box1[:, 0], box1[:, 3] - box1[:, 1]
    w2, h2 = box2[:, 2] - box2[:, 0], box2[:, 3] - box2[:, 1]
    ar = np.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
    return (w2 > wh_thr) & (h2 > wh_thr) & (w2 * h2 / (w1 * h1 + eps) > area_thr) & (ar < ar_thr)


def augment(img, masks, boxes, degrees, scale, hsv_v, border_value=114, max_tries=10):
    """img: BGR (H, W, 3) · masks: (N, H, W) uint8 · boxes: (N, 4) xyxy.
    돌려주는 것: 새 사진, 새 마스크, 새 상자, 남긴 개체 표시(N,), 증강했는지."""
    h, w = img.shape[:2]
    for _ in range(max_tries):
        M, s = affine_matrix(w, h, degrees, scale)
        nm = np.stack([cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) for m in masks]) \
            if len(masks) else masks
        nb = mask_boxes(nm)
        keep = box_candidates(boxes * s, nb)
        if keep.any() or not len(masks):
            out = cv2.warpAffine(img, M, (w, h), borderValue=(border_value,) * 3)
            return adjust_value(out, hsv_v), nm[keep], nb[keep], keep, True
    return img, masks, boxes, np.ones(len(masks), bool), False


def register_mmdet():
    """MMDetection 의 학습 파이프라인에 넣을 변환 PoseAug 를 등록한다. CapResize 바로 뒤에 둔다."""
    from mmcv.transforms import BaseTransform
    from mmdet.registry import TRANSFORMS
    from mmdet.structures.bbox import HorizontalBoxes
    from mmdet.structures.mask import BitmapMasks

    @TRANSFORMS.register_module(force=True)
    class PoseAug(BaseTransform):
        def __init__(self, degrees, scale, hsv_v, border_value=114):
            self.p = dict(degrees=degrees, scale=scale, hsv_v=hsv_v, border_value=border_value)

        def transform(self, results):
            img = results["img"]
            h, w = img.shape[:2]
            gm = results["gt_masks"]
            assert isinstance(gm, BitmapMasks), "PoseAug 는 BitmapMasks 를 가정한다 (LoadAnnotations poly2mask=True)"
            old = results["gt_bboxes"].numpy() if hasattr(results["gt_bboxes"], "numpy") else np.asarray(results["gt_bboxes"])
            new_img, nm, nb, keep, done = augment(img, gm.masks, old.reshape(-1, 4), **self.p)
            if not done:
                return results
            results["img"] = new_img
            results["gt_masks"] = BitmapMasks(nm, h, w)
            results["gt_bboxes"] = HorizontalBoxes(nb, dtype=results["gt_bboxes"].tensor.dtype)
            for k in ("gt_bboxes_labels", "gt_ignore_flags"):
                if k in results:
                    results[k] = results[k][keep]
            return results

    return PoseAug
