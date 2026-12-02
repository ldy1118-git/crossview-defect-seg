#!/usr/bin/env python3
"""MMDetection 모델 하나를 실행 묶음 하나에서 돌린다 (구도 전이 실험용).

출처: work/yang_jinwoo/선별실험_20260927/run_mmdet.py 를 2026-10-07 에 복사해 고쳤다 (임대윤 승인).
학습 조건(batch 1 · 긴 변 640 · AdamW lr 1e-4 고정 · 스케줄러 없음 · COCO 체크포인트)은 원본 그대로다.
고친 것은 세 가지뿐이다.
  · 데이터·결과 폴더의 뿌리를 results/main_1333_20261007 로 (EXP_ROOT 로 바꿀 수 있다)
  · --init-from : COCO 체크포인트 대신 지정한 체크포인트에서 시작 (조건 3 의 미세조정)
  · --save-ckpt : 마지막 체크포인트를 남긴다 (조건 2-나 만. 안 주면 남기지 않는다)
2026-10-07 밤에 두 가지를 더 고쳤다 (임대윤 결정. 점수를 올리려는 것이 아니라 네 조건의 차이를 잴 수 있게 하려는 것).
  · 사진 크기: "긴 변을 640 에 맞춤" -> "긴 변이 1,333 을 넘는 사진만 1,333 으로 줄이고 작은 사진은 그대로" (CapResize).
    640 에서는 Casting · Console · Lens · Wood 의 결함 1/3 이상이 8픽셀 미만이었다
  · 예측을 버리는 점수 문턱을 모든 모델에서 0.001 로 (모델마다 0.05 · 0.1 · 없음으로 달랐다)
2026-10-15 에 조건 4 · 5 를 위해 하나를 더했다 (교수님 지시: 증강 추가 · 다른 구도 데이터 통합).
  · 묶음의 manifest.json 에 "augment": true 가 있으면 (조건 5) 학습 파이프라인의 CapResize 뒤에 PoseAug 를 넣는다.
    증강 설정은 configs/augment.json, 구현은 pose_aug.py. 명령줄로 켜고 끌 수 없게 해서 묶음과 어긋나지 않게 했다.
    조건 4(통합)는 학습 사진만 다르고 이 스크립트에서 바뀌는 것이 없다.
아래는 원본의 설명이다.


`pilot20_20260922/run_mmdet.py` 를 일반화했다.
  · 데이터: 정제 데이터셋 (`prep.py` 가 만든 `data/<단위>/`)
  · 클래스 수를 단위마다 맞춘다 (04_Hemisphere 는 3클래스)
  · 업데이트 수를 인자로 받는다
  · 평가는 test **전부** (5장이 아니라)

실패해도 `result.json` 에 사유를 남긴다. 실패도 결과다.
"""
import argparse
import json
import os
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
# 데이터·결과 폴더의 뿌리. 기본은 이 폴더(선별 실험). 본 실험은 EXP_ROOT 로 다른 폴더를 가리킨다.
ROOT = Path(os.environ.get("EXP_ROOT", HERE.parent / "results/main_1333_20261007"))
MAX_SIDE = 1333      # 긴 변 상한. 이보다 작은 사진은 키우지 않는다
SCORE_THR = 0.001    # 예측을 버리는 점수 문턱 (전 모델 공통)
REPOS = Path("/data/project/2026summer/defect-seg-benchmark/work/yang_jinwoo/pilot20_20260922/repos")

CONFIGS = {
    "mask_rcnn": "mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py",
    "cascade_mask_rcnn": "cascade_rcnn/cascade-mask-rcnn_r50_fpn_1x_coco.py",
    "htc": "htc/htc_r50_fpn_1x_coco.py",
    "ms_rcnn": "ms_rcnn/ms-rcnn_r50-caffe_fpn_1x_coco.py",
    "pointrend": "point_rend/point-rend_r50-caffe_fpn_ms-1x_coco.py",
    "yolact": "yolact/yolact_r50_1xb8-55e_coco.py",
    "solov2": "solov2/solov2_r50_fpn_1x_coco.py",
    "condinst": "condinst/condinst_r50_fpn_ms-poly-90k_coco_instance.py",
    "rtmdet_ins": "rtmdet/rtmdet-ins_tiny_8xb32-300e_coco.py",
    "queryinst": "queryinst/queryinst_r50_fpn_1x_coco.py",
    "mask2former": "mask2former/mask2former_r50_8xb2-lsj-50e_coco.py",
}


def set_classes(value, n):
    if isinstance(value, dict):
        for k, v in value.items():
            if k in ("num_classes", "num_things_classes"):
                value[k] = n
            elif k == "num_stuff_classes":
                value[k] = 0
            else:
                set_classes(v, n)
    elif isinstance(value, (list, tuple)):
        for v in value:
            set_classes(v, n)


def set_score_thr(value, log):
    """test_cfg 안의 score_thr · filter_thr 를 SCORE_THR 로 맞춘다. 바꾼 것을 log 에 적는다."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k in ("score_thr", "filter_thr"):
                log.append((k, v))
                value[k] = SCORE_THR
            else:
                set_score_thr(v, log)
    elif isinstance(value, (list, tuple)):
        for v in value:
            set_score_thr(v, log)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=CONFIGS)
    p.add_argument("unit")
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--attempt", default="01")
    # 학습 예산 실험용 (2026-10-03). 안 주면 기존과 같다: 시드 20260927, 마지막에 한 번 평가.
    p.add_argument("--seed", type=int, default=20260927)
    p.add_argument("--eval-at", default="", help="예: 100,300,1000 (마지막 업데이트는 항상 평가)")
    p.add_argument("--init-from", default="", help="이 체크포인트에서 시작한다 (조건 3)")
    p.add_argument("--save-ckpt", action="store_true", help="마지막 체크포인트를 남긴다 (조건 2-나)")
    args = p.parse_args()

    data = ROOT / "data" / args.unit
    out = ROOT / "runs" / args.unit / args.model / args.attempt
    out.mkdir(parents=True, exist_ok=True)
    # 관리 스크립트를 둘 이상 띄워도 같은 작업을 겹쳐 돌리지 않게 한다 (2026-10-07).
    # 결과 파일이 이미 있거나 다른 프로세스가 먼저 잡았으면 아무것도 하지 않고 나간다.
    # 죽은 작업을 다시 돌리려면 --attempt 를 바꾼다 (기록을 지우지 않는다).
    if (out / "result.json").exists():
        print(f"{args.unit} {args.model}: 이미 기록이 있어 건너뜀")
        return
    try:
        os.close(os.open(str(out / "claim.lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        print(f"{args.unit} {args.model}: 다른 프로세스가 먼저 잡아 건너뜀")
        return
    result = dict(model=args.model, unit=args.unit, status="running", stage="import",
                  updates_target=args.updates, started=time.time())

    def save():
        # encoding 을 꼭 지정한다. 지정하지 않으면 계정의 로캘을 따르는데, ASCII 로캘(LANG=C)인 계정에서는
        # 한글(경로·오류 메시지)이 든 결과를 못 써서 **원래 오류가 가려진다** (2026-10-05 남승민 계정에서 발생).
        (out / "result.json").write_text(json.dumps(result, ensure_ascii=False,
                                                    indent=2, default=str), encoding="utf-8")
    save()
    try:
        import numpy as np
        import torch
        import yaml
        from mmengine.config import Config
        from mmengine.runner import Runner
        from mmdet.apis import inference_detector
        from pycocotools import mask as mask_util

        from mmdet.registry import TRANSFORMS
        from mmdet.datasets.transforms import Resize as _Resize

        @TRANSFORMS.register_module(force=True)
        class CapResize(_Resize):
            """긴 변이 cap 을 넘는 사진만 cap 으로 줄인다. 작은 사진은 크기를 바꾸지 않는다."""

            def __init__(self, cap=MAX_SIDE, **kw):
                super().__init__(scale=(cap, cap), keep_ratio=True, **kw)
                self.cap = cap

            def transform(self, results):
                h, w = results["img"].shape[:2]
                s = min(1.0, self.cap / max(h, w))
                self.scale = (max(1, round(w * s)), max(1, round(h * s)))
                return super().transform(results)

        torch.set_num_threads(4)
        assert torch.cuda.is_available(), "CUDA unavailable"
        mf = data / "manifest.json"
        aug = json.loads(mf.read_text(encoding="utf-8")).get("augment", False) if mf.exists() else False
        aug_cfg = None
        if aug:
            import pose_aug
            pose_aug.register_mmdet()
            aug_cfg = pose_aug.load_cfg()
        result.update(augment=bool(aug), augment_params=aug_cfg)
        cats = json.loads((data / "train.json").read_text())["categories"]
        names = tuple(c["name"] for c in cats)
        catid = [c["id"] for c in cats]
        result.update(stage="configure", classes=list(names))
        save()

        path = REPOS / "mmdetection/configs" / CONFIGS[args.model]
        cfg = Config.fromfile(str(path))
        set_classes(cfg.model, len(names))
        if args.model == "htc":
            # 우리 데이터에는 stuff(semantic) 라벨이 없다. semantic 분기를 뗀다.
            # without-semantic 설정은 공개 체크포인트가 없어서, 표준 설정 + 분기 제거로 간다.
            cfg.model.roi_head.pop("semantic_head", None)
            cfg.model.roi_head.pop("semantic_roi_extractor", None)
            cfg.model.roi_head.pop("semantic_fusion", None)
        if args.model == "mask2former":
            cfg.model.panoptic_head.loss_cls.class_weight = [1.0] * len(names) + [0.1]
            # 기본 설정은 사진을 1,024×1,024 틀에 채워 넣는다 (BatchFixedSizePad). 긴 변이 1,024 를 넘는 사진이 들어오면
            # 사진은 그대로 두고 마스크만 1,024 틀에 맞추려다 터진다 (2026-10-07 시험 실행에서 6회 모두 실패).
            # 이 틀을 빼고, 다른 모델처럼 32의 배수로만 채운다 (pad_size_divisor=32 는 기본 설정에 이미 있다).
            cfg.model.data_preprocessor.batch_augments = None
        thr_log = []
        set_score_thr(cfg.model.get("test_cfg", {}), thr_log)
        result.update(score_thr=SCORE_THR, score_thr_replaced=thr_log, max_side_cap=MAX_SIDE)

        # RTMDet-Ins 는 특징 맵이 32의 배수여야 한다. keep_ratio 로 줄이면 31 같은
        # 크기가 나와 neck 에서 터진다 (13_Cable-break-A 에서 확인, 2026-09-27).
        # **이 모델에만** 패딩을 넣는다. 정규 실험에서는 전 모델에 통일해서 넣을 것.
        pad = [dict(type="Pad", size_divisor=32)] if args.model == "rtmdet_ins" else []
        train_pipe = [dict(type="LoadImageFromFile"),
                      dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
                      dict(type="CapResize", cap=MAX_SIDE),
                      *([dict(type="PoseAug", **aug_cfg)] if aug else []),
                      *pad, dict(type="PackDetInputs")]
        # rtmdet_ins 는 입력이 32의 배수여야 해서 평가 쪽도 맞춰야 한다.
        # 마스크가 먼저 로드돼야 Resize·Pad 가 함께 적용된다.
        if args.model == "rtmdet_ins":
            val_pipe = [dict(type="LoadImageFromFile"),
                        dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
                        dict(type="CapResize", cap=MAX_SIDE),
                        *pad,
                        dict(type="PackDetInputs",
                             meta_keys=("img_id", "img_path", "ori_shape", "img_shape",
                                        "scale_factor"))]
        else:
            val_pipe = [dict(type="LoadImageFromFile"),
                    dict(type="CapResize", cap=MAX_SIDE),
                    dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
                    # 평가 파이프라인은 Resize 뒤에 LoadAnnotations 가 와서 마스크가
                    # 원본 크기다. 여기에 Pad 를 넣으면 이미지와 크기가 어긋나 터진다
                    # (04_Hemisphere 에서 확인, 2026-09-27). 패딩은 학습에만 넣는다.
                    dict(type="PackDetInputs",
                         meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"))]

        def loader(split, train):
            return dict(batch_size=1, num_workers=0, persistent_workers=False,
                        sampler=dict(type="InfiniteSampler" if train else "DefaultSampler",
                                     shuffle=train),
                        dataset=dict(type="CocoDataset", data_root=str(data),
                                     ann_file=f"{split}.json", metainfo=dict(classes=names),
                                     data_prefix=dict(img=f"{split}/"),
                                     filter_cfg=dict(filter_empty_gt=False, min_size=0),
                                     test_mode=not train,
                                     pipeline=train_pipe if train else val_pipe))

        cfg.train_dataloader = loader("train", True)
        cfg.val_dataloader = cfg.test_dataloader = loader("val", False)
        cfg.train_cfg = dict(type="IterBasedTrainLoop", max_iters=args.updates,
                             val_interval=args.updates + 1)
        cfg.val_cfg = dict(type="ValLoop")
        cfg.test_cfg = dict(type="TestLoop")
        cfg.val_evaluator = cfg.test_evaluator = dict(
            type="CocoMetric", ann_file=str(data / "val.json"), metric="segm", format_only=False)
        cfg.param_scheduler = []
        cfg.optim_wrapper = dict(type="OptimWrapper",
                                 optimizer=dict(type="AdamW", lr=1e-4, weight_decay=1e-4),
                                 clip_grad=dict(max_norm=1.0, norm_type=2))
        cfg.default_hooks = dict(
            timer=dict(type="IterTimerHook"),
            logger=dict(type="LoggerHook", interval=50),
            param_scheduler=dict(type="ParamSchedulerHook"),
            # save_last 를 꼭 꺼야 한다. mmengine 의 기본값(True)은 interval 과 상관없이 학습 끝에 체크포인트를 남긴다.
            # 2026-10-07~12 실행은 이걸 몰라 모든 실행이 iter_1000.pth (약 0.6GB) 를 남겼다 (2026-10-15 발견).
            # save_optimizer=False: 조건 3 은 load_from 으로 가중치만 읽으므로 옵티마이저 상태는 필요 없다.
            # 이것이 체크포인트의 2/3 를 차지했다 (Cascade Mask R-CNN 881MiB 중 586MiB, 2026-10-15 확인).
            checkpoint=dict(type="CheckpointHook", by_epoch=False, save_last=args.save_ckpt, save_optimizer=False,
                            interval=args.updates if args.save_ckpt else args.updates + 1,
                            max_keep_ckpts=1))
        cfg.custom_hooks = []
        cfg.visualizer = None
        cfg.auto_scale_lr = dict(enable=False)
        cfg.work_dir = str(out)
        cfg.randomness = dict(seed=args.seed, deterministic=False)
        cfg.env_cfg = dict(cudnn_benchmark=False,
                           mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
                           dist_cfg=dict(backend="nccl"))
        cfg.log_processor = dict(type="LogProcessor", window_size=50, by_epoch=False)

        # 공식 COCO 체크포인트를 그대로 쓴다. 클래스 수가 다른 예측 층만 새로 초기화된다.
        meta = yaml.safe_load((path.parent / "metafile.yml").read_text())
        m = [x for x in meta.get("Models", []) if x.get("Config", "").endswith(CONFIGS[args.model])]
        assert m and m[0].get("Weights"), f"체크포인트 없음: {path.name}"
        cfg.load_from = args.init_from or m[0]["Weights"]
        result.update(coco_checkpoint=m[0]["Weights"], init_from=args.init_from or "COCO")
        result.update(config=str(path), checkpoint=cfg.load_from,
                      optimizer="AdamW lr=1e-4", batch_size=1, max_side=f"cap {MAX_SIDE} (no upscale)", stage="build")
        cfg.dump(str(out / "config.py"))
        save()

        from mmengine.hooks import Hook
        from common_eval import parse_eval_at, coco_segm
        eval_at = parse_eval_at(args.eval_at, args.updates)
        result.update(seed=args.seed, eval_at=eval_at, checkpoints=[])
        images = json.loads((data / "val.json").read_text())["images"]
        last = {}

        def predict_all(model):
            model.eval()
            preds = []
            t1 = time.time()
            with torch.no_grad():
                for im in images:
                    n = os.path.basename(im["file_name"])
                    r = inference_detector(model, str(data / "val" / n)).pred_instances.cpu()
                    for mask, score, label in zip(r.masks, r.scores, r.labels):
                        rle = mask_util.encode(np.asfortranarray(mask.numpy().astype("uint8")))
                        rle["counts"] = rle["counts"].decode()
                        preds.append(dict(image_id=im["id"], category_id=catid[int(label)],
                                          segmentation=rle, score=float(score)))
            torch.cuda.synchronize()
            model.train()
            return preds, time.time() - t1

        clock = dict(t0=None, train=0.0)

        class EvalAt(Hook):
            """eval_at 에 든 업데이트 수를 막 마쳤을 때 val 전부를 평가한다.
            IterBasedTrainLoop 는 after_train_iter 를 부른 뒤에 iter 를 올리므로 batch_idx+1 이 완료 수다."""
            priority = "LOWEST"

            def before_train(self, runner):
                clock["t0"] = time.time()

            def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
                done = batch_idx + 1
                if done not in eval_at:
                    return
                torch.cuda.synchronize()
                clock["train"] += time.time() - clock["t0"]
                result.update(updates_completed=done, train_seconds=clock["train"],
                              stage=f"evaluate@{done}")
                save()
                preds, inf_sec = predict_all(runner.model)
                met = coco_segm(preds, data / "val.json")
                result["checkpoints"].append(dict(updates=done, train_seconds=clock["train"],
                                                  inference_seconds=inf_sec,
                                                  predictions=len(preds), **met))
                last["preds"] = preds
                result["stage"] = "train"
                save()
                clock["t0"] = time.time()

        runner = Runner.from_cfg(cfg)
        runner.model.cfg = cfg                  # inference_detector 가 평가 파이프라인을 읽는다
        runner.register_hook(EvalAt())
        result["stage"] = "train"
        save()
        runner.train()
        (out / "predictions.json").write_text(json.dumps(last.get("preds", [])))
        cp = result["checkpoints"][-1]
        assert cp["updates"] == args.updates, f"마지막 평가가 {cp['updates']} 에서 멈췄다"
        result.update(inference_seconds=cp["inference_seconds"], evaluated_images=len(images),
                      predictions=cp["predictions"], mask_AP=cp["mask_AP"],
                      mask_AP50=cp["mask_AP50"], mask_AP75=cp["mask_AP75"],
                      status="passed", stage="complete")
    except Exception as e:
        result.update(status="failed", error=repr(e), traceback=traceback.format_exc())
    finally:
        try:
            import torch
            result["peak_gpu_memory_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
            result["torch"] = torch.__version__
            result["cuda"] = torch.version.cuda
        except Exception:
            pass
        result["elapsed_seconds"] = time.time() - result["started"]
        save()
    print(f"{args.unit} {args.model}: {result['status']} "
          f"AP={result.get('mask_AP')} {result['elapsed_seconds']:.0f}s")


if __name__ == "__main__":
    main()
