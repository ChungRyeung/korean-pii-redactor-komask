"""RTX 4070 Super (12GB VRAM, TF32) D-FINE-N 4-Class Visual PII Trainer.

Fine-tunes ustc-community/dfine-nano-coco (Apache-2.0, HGNetv2-N, 3.8M params) on
datasets/vision_v1 (STAMP, SIGNATURE, ID_CARD, LICENSE_PLATE) with:
- Differential learning rates (backbone 3e-5, encoder/decoder 3e-4)
- On-the-fly multi-scale padding/zoom-out + photometric jitter (preserving upright Hangul)
- EMA (decay=0.998) for sharper box regression
- Exact IoU@0.50 Per-Class AP, Recall, Precision, and Hard-Negative FP evaluation
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DFineForObjectDetection, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLASSES = ["STAMP", "SIGNATURE", "ID_CARD", "LICENSE_PLATE"]
ID2LABEL = {i: c for i, c in enumerate(CLASSES)}
LABEL2ID = {c: i for i, c in enumerate(CLASSES)}


class VisionPIICocoDataset(Dataset):
    def __init__(
        self,
        split_dir: Path,
        *,
        img_size: int = 640,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.img_dir = split_dir / "images"
        coco = json.loads((split_dir / "annotations.json").read_text(encoding="utf-8"))
        self.images = coco["images"]
        self.img_size = int(img_size)
        self.augment = augment
        self.rng = random.Random(seed)

        self.anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for ann in coco["annotations"]:
            self.anns_by_img[int(ann["image_id"])].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        meta = self.images[idx]
        img_path = self.img_dir / meta["file_name"]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        anns = self.anns_by_img.get(int(meta["id"]), [])
        boxes_xywh = [list(a["bbox"]) for a in anns]
        cls_ids = [int(a["category_id"]) for a in anns]

        if self.augment:
            # 1. Multi-scale zoom-out padding (teaches small-scale stamp/signature/distant plate)
            if self.rng.random() < 0.35:
                scale_pad = self.rng.uniform(1.08, 1.48)
                nw, nh = int(w * scale_pad), int(h * scale_pad)
                fill_v = self.rng.randint(30, 240)
                canvas = np.full((nh, nw, 3), fill_v, dtype=np.uint8)
                ox = self.rng.randint(0, max(0, nw - w))
                oy = self.rng.randint(0, max(0, nh - h))
                canvas[oy: oy + h, ox: ox + w] = rgb
                rgb = canvas
                boxes_xywh = [[b[0] + ox, b[1] + oy, b[2], b[3]] for b in boxes_xywh]
                h, w = nh, nw

            # 2. Brightness / contrast / saturation jitter
            if self.rng.random() < 0.45:
                alpha = self.rng.uniform(0.80, 1.22)
                beta = self.rng.uniform(-18.0, 18.0)
                rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            # 3. Slight Gaussian blur
            if self.rng.random() < 0.15:
                rgb = cv2.GaussianBlur(rgb, (3, 3), self.rng.uniform(0.3, 0.8))

        # Direct resize to 640x640 + [0, 1] scale (matching RTDetrImageProcessor do_normalize=False)
        resized = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        pixel_values = torch.from_numpy(resized.transpose(2, 0, 1).copy()).float().div_(255.0)

        norm_boxes = []
        valid_cls = []
        for (bx, by, bw, bh), cid in zip(boxes_xywh, cls_ids):
            x1 = max(0.0, min(float(w), float(bx)))
            y1 = max(0.0, min(float(h), float(by)))
            x2 = max(0.0, min(float(w), float(bx + bw)))
            y2 = max(0.0, min(float(h), float(by + bh)))
            nw_b = (x2 - x1) / max(1.0, float(w))
            nh_b = (y2 - y1) / max(1.0, float(h))
            if nw_b < 0.005 or nh_b < 0.005:
                continue
            cx = (x1 + x2) * 0.5 / max(1.0, float(w))
            cy = (y1 + y2) * 0.5 / max(1.0, float(h))
            norm_boxes.append([cx, cy, nw_b, nh_b])
            valid_cls.append(cid)

        if norm_boxes:
            t_boxes = torch.tensor(norm_boxes, dtype=torch.float32)
            t_cls = torch.tensor(valid_cls, dtype=torch.long)
        else:
            t_boxes = torch.zeros((0, 4), dtype=torch.float32)
            t_cls = torch.zeros((0,), dtype=torch.long)

        return {
            "pixel_values": pixel_values,
            "labels": {"class_labels": t_cls, "boxes": t_boxes},
            "orig_size": (h, w),
            "image_id": int(meta["id"]),
            "is_negative": len(valid_cls) == 0,
        }


def collate_fn(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch], dim=0),
        "labels": [b["labels"] for b in batch],
        "orig_sizes": [b["orig_size"] for b in batch],
        "image_ids": [b["image_id"] for b in batch],
        "is_negatives": [b["is_negative"] for b in batch],
    }


def _box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, aa + ab - inter)


def _cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - 0.5 * boxes[:, 2]
    out[:, 1] = boxes[:, 1] - 0.5 * boxes[:, 3]
    out[:, 2] = boxes[:, 0] + 0.5 * boxes[:, 2]
    out[:, 3] = boxes[:, 1] + 0.5 * boxes[:, 3]
    return np.clip(out, 0.0, 1.0)


def _compute_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def evaluate_detector(
    model: DFineForObjectDetection,
    loader: DataLoader,
    device: torch.device,
    *,
    score_thresh: float = 0.45,
    iou_thresh: float = 0.50,
) -> dict:
    model.eval()
    gt_by_cls_img: dict[int, dict[int, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    gt_counts: dict[int, int] = defaultdict(int)
    preds_by_cls: dict[int, list[tuple[float, int, np.ndarray]]] = defaultdict(list)

    neg_total = 0
    neg_fp_imgs = 0

    for batch in loader:
        pv = batch["pixel_values"].to(device, non_blocking=True)
        out = model(pixel_values=pv)
        probs = torch.sigmoid(out.logits).cpu().numpy()       # (B, Q, C)
        boxes = out.pred_boxes.cpu().numpy()                  # (B, Q, 4) normalized cxcywh

        for b_i in range(len(batch["image_ids"])):
            img_id = batch["image_ids"][b_i]
            lbl = batch["labels"][b_i]
            gt_c = lbl["class_labels"].numpy()
            gt_b = _cxcywh_to_xyxy(lbl["boxes"].numpy())
            for cid, gb in zip(gt_c, gt_b):
                gt_by_cls_img[int(cid)][img_id].append(gb)
                gt_counts[int(cid)] += 1

            p_mat = probs[b_i]  # (Q, C)
            b_xyxy = _cxcywh_to_xyxy(boxes[b_i])
            flat = p_mat.reshape(-1)
            keep = np.where(flat >= 0.05)[0]
            if len(keep) > 300:
                keep = keep[np.argsort(flat[keep])[::-1][:300]]

            has_fp_above_thr = False
            for idx in keep:
                sc = float(flat[idx])
                cid = int(idx % len(CLASSES))
                qid = int(idx // len(CLASSES))
                preds_by_cls[cid].append((sc, img_id, b_xyxy[qid]))
                if sc >= score_thresh:
                    has_fp_above_thr = True

            if batch["is_negatives"][b_i]:
                neg_total += 1
                if has_fp_above_thr:
                    neg_fp_imgs += 1

    per_class = {}
    aps = []
    recalls = []
    precisions = []
    for cid, cname in ID2LABEL.items():
        n_gt = gt_counts[cid]
        plist = sorted(preds_by_cls[cid], key=lambda x: x[0], reverse=True)
        matched: dict[int, set[int]] = defaultdict(set)
        tp_arr = np.zeros(len(plist), dtype=np.float32)
        fp_arr = np.zeros(len(plist), dtype=np.float32)

        tp_thr = fp_thr = 0
        for pi, (sc, img_id, pb) in enumerate(plist):
            gts = gt_by_cls_img[cid].get(img_id, [])
            best_iou = 0.0
            best_gi = -1
            for gi, gb in enumerate(gts):
                if gi in matched[img_id]:
                    continue
                iou = _box_iou_xyxy(pb, gb)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_iou >= iou_thresh and best_gi >= 0:
                matched[img_id].add(best_gi)
                tp_arr[pi] = 1.0
                if sc >= score_thresh:
                    tp_thr += 1
            else:
                fp_arr[pi] = 1.0
                if sc >= score_thresh:
                    fp_thr += 1

        cum_tp = np.cumsum(tp_arr)
        cum_fp = np.cumsum(fp_arr)
        rec_curve = cum_tp / max(1, n_gt)
        prec_curve = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
        ap50 = _compute_ap(rec_curve, prec_curve) * 100.0
        rec_t = (tp_thr / max(1, n_gt)) * 100.0
        prec_t = (tp_thr / max(1, tp_thr + fp_thr)) * 100.0
        aps.append(ap50)
        recalls.append(rec_t)
        precisions.append(prec_t)
        per_class[cname] = {
            "ap50_pct": round(ap50, 2),
            "recall_pct": round(rec_t, 2),
            "precision_pct": round(prec_t, 2),
            "tp": tp_thr,
            "fp": fp_thr,
            "fn": max(0, n_gt - tp_thr),
            "gt_boxes": n_gt,
        }

    return {
        "mAP50_pct": round(float(np.mean(aps)), 2),
        "macro_recall_pct": round(float(np.mean(recalls)), 2),
        "macro_precision_pct": round(float(np.mean(precisions)), 2),
        "min_class_recall_pct": round(float(min(recalls)), 2),
        "hard_neg_fp_images": f"{neg_fp_imgs}/{neg_total}",
        "hard_neg_fp_rate_pct": round((neg_fp_imgs / max(1, neg_total)) * 100.0, 2),
        "per_class": per_class,
    }


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.998) -> None:
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema_model.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(decay).add_(msd[k], alpha=1.0 - decay)
            else:
                v.copy_(msd[k])


def main() -> int:
    parser = argparse.ArgumentParser(description="Train D-FINE-N 4-Class Visual PII Detector")
    parser.add_argument("--model-id", default=str(ROOT / "training" / "base_models" / "dfine-nano-coco"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "vision_v1")
    parser.add_argument("--ood-dir", type=Path, default=ROOT / "datasets" / "vision_eval_ood")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "training" / "checkpoints" / "dfine_n_pii")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--lr-backbone", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DFINE-TRAIN] Device={device} | GPU={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    train_ds = VisionPIICocoDataset(args.data_dir / "train", img_size=640, augment=True, seed=args.seed)
    val_ds = VisionPIICocoDataset(args.data_dir / "val", img_size=640, augment=False, seed=args.seed + 1)
    ood_ds = VisionPIICocoDataset(args.ood_dir, img_size=640, augment=False, seed=args.seed + 2)
    print(f"[DATA] Train={len(train_ds)} | Val={len(val_ds)} | OOD_Test={len(ood_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    ood_loader = DataLoader(ood_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)

    model = DFineForObjectDetection.from_pretrained(
        args.model_id,
        num_labels=len(CLASSES),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
        use_kernels=False,
    ).to(device)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    backbone_params = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 1e-4},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 1e-4},
        ]
    )
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.06), total_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    history = []
    t_start = time.perf_counter()
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        ep_t0 = time.perf_counter()

        for batch in train_loader:
            pv = batch["pixel_values"].to(device, non_blocking=True)
            labels = [
                {
                    "class_labels": l["class_labels"].to(device, non_blocking=True),
                    "boxes": l["boxes"].to(device, non_blocking=True),
                }
                for l in batch["labels"]
            ]
            optimizer.zero_grad(set_to_none=True)
            out = model(pixel_values=pv, labels=labels)
            loss = out.loss
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            scheduler.step()
            global_step += 1
            ema_decay = min(0.998, (1.0 + global_step) / (10.0 + global_step))
            _update_ema(ema_model, model, decay=ema_decay)

            running_loss += float(loss.item())
            n_batches += 1

        ep_sec = time.perf_counter() - ep_t0
        avg_loss = running_loss / max(1, n_batches)
        vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0

        # Evaluate every 2 epochs and on the last 3 epochs
        if epoch % 2 == 0 or epoch >= args.epochs - 2 or epoch == 1:
            eval_mod = ema_model if epoch >= 4 else model
            val_m = evaluate_detector(eval_mod, val_loader, device, score_thresh=0.45)
            sel = 0.45 * val_m["mAP50_pct"] + 0.35 * val_m["macro_recall_pct"] + 0.20 * val_m["min_class_recall_pct"] - 0.15 * val_m["hard_neg_fp_rate_pct"]
            print(
                f"[Epoch {epoch:02d}/{args.epochs}] loss={avg_loss:.3f} | "
                f"val_mAP50={val_m['mAP50_pct']:.2f}% R={val_m['macro_recall_pct']:.2f}% "
                f"P={val_m['macro_precision_pct']:.2f}% minR={val_m['min_class_recall_pct']:.2f}% "
                f"HN_FP={val_m['hard_neg_fp_images']} ({ep_sec:.1f}s, VRAM={vram_gb:.2f}GB)"
            )
            history.append({"epoch": epoch, "loss": round(avg_loss, 4), "val": val_m, "sec": round(ep_sec, 1)})
            if sel > best_score:
                best_score = sel
                eval_mod.save_pretrained(str(args.output_dir))
                (args.output_dir / "label_map.json").write_text(
                    json.dumps({str(k): v for k, v in ID2LABEL.items()}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        else:
            print(f"[Epoch {epoch:02d}/{args.epochs}] loss={avg_loss:.3f} ({ep_sec:.1f}s, VRAM={vram_gb:.2f}GB)")

    # Final evaluation of best checkpoint on strictly unseen OOD benchmark
    best_model = DFineForObjectDetection.from_pretrained(str(args.output_dir), use_kernels=False).to(device)
    ood_m = evaluate_detector(best_model, ood_loader, device, score_thresh=0.45)
    total_sec = time.perf_counter() - t_start

    summary = {
        "model_id": args.model_id,
        "total_train_sec": round(total_sec, 1),
        "best_val_score": round(best_score, 3),
        "ood_eval_metrics": ood_m,
        "history": history,
    }
    (args.output_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== STRICT OOD 400-IMAGE VISUAL PII BENCHMARK (PyTorch Best Checkpoint) ===")
    print(json.dumps(ood_m, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
