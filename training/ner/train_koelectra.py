"""RTX 4070 Super (12GB VRAM, bf16) KoELECTRA 39-BIO NER Trainer & KL Distiller.

Supports:
1. Direct fine-tuning of monologg/koelectra-small-v3-discriminator (14M, Apache-2.0)
2. Teacher fine-tuning of monologg/koelectra-base-v3-discriminator (110M, Apache-2.0)
3. Identical-tokenizer token-level KL-Divergence distillation (--teacher-dir)
Computes exact seqeval entity-level Precision, Recall, F1, and per-entity Floor (AI-007).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detectors.ner.labels import ID2LABEL, LABEL2ID, LABEL_LIST, TIER1_SET


class PIINERDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_length: int = 256) -> None:
        self.samples: list[dict] = []
        raw_rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]

        texts = [r["text"] for r in raw_rows]
        encs = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
            padding=False,
        )

        for row, input_ids, attn_mask, offsets in zip(
            raw_rows, encs["input_ids"], encs["attention_mask"], encs["offset_mapping"]
        ):
            spans = row["spans"]
            labels = [-100] * len(input_ids)
            started_spans: set[int] = set()

            for tok_i, (ts, te) in enumerate(offsets):
                if ts == 0 and te == 0:
                    labels[tok_i] = -100  # [CLS], [SEP], [PAD]
                    continue
                assigned = LABEL2ID["O"]
                tok_len = max(1, te - ts)
                for sp_idx, sp in enumerate(spans):
                    ov = min(te, sp["end"]) - max(ts, sp["start"])
                    if ov > 0 and (ov == tok_len or (ov / tok_len) >= 0.5):
                        et = sp["label"]
                        if sp_idx not in started_spans:
                            assigned = LABEL2ID[f"B-{et}"]
                            started_spans.add(sp_idx)
                        else:
                            assigned = LABEL2ID[f"I-{et}"]
                        break
                labels[tok_i] = assigned

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "labels": labels,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def collate_fn(batch: list[dict], pad_id: int = 0) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, item in enumerate(batch):
        L = len(item["input_ids"])
        input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[i, :L] = torch.tensor(item["attention_mask"], dtype=torch.long)
        labels[i, :L] = torch.tensor(item["labels"], dtype=torch.long)

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def build_class_weights(device: torch.device) -> torch.Tensor:
    weights = torch.ones(len(LABEL_LIST), dtype=torch.float32)
    weights[LABEL2ID["O"]] = 0.80
    boosted = {"PERSON", "ADDRESS", "ORG", "TITLE"} | set(TIER1_SET)
    for et in boosted:
        weights[LABEL2ID[f"B-{et}"]] = 1.25
        weights[LABEL2ID[f"I-{et}"]] = 1.15
    return weights.to(device)


@torch.no_grad()
def evaluate_model(model, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_true: list[list[str]] = []
    all_pred: list[list[str]] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].numpy()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        preds = torch.argmax(logits, dim=-1).cpu().numpy()

        for p_seq, l_seq in zip(preds, labels):
            t_tags, p_tags = [], []
            for p_id, l_id in zip(p_seq, l_seq):
                if l_id == -100:
                    continue
                t_tags.append(ID2LABEL[int(l_id)])
                p_tags.append(ID2LABEL[int(p_id)])
            all_true.append(t_tags)
            all_pred.append(p_tags)

    rep_dict = classification_report(all_true, all_pred, output_dict=True, zero_division=0)
    per_ent = {}
    t1_recalls, t2_recalls = [], []
    for k, v in rep_dict.items():
        if k in ("micro avg", "macro avg", "weighted avg"):
            continue
        rec = float(v["recall"]) * 100.0
        prec = float(v["precision"]) * 100.0
        per_ent[k] = {"recall_pct": round(rec, 2), "precision_pct": round(prec, 2), "support": int(v["support"])}
        if int(v["support"]) > 0:
            if k in TIER1_SET:
                t1_recalls.append(rec)
            else:
                t2_recalls.append(rec)

    return {
        "micro_precision_pct": round(float(precision_score(all_true, all_pred, zero_division=0)) * 100.0, 2),
        "micro_recall_pct": round(float(recall_score(all_true, all_pred, zero_division=0)) * 100.0, 2),
        "micro_f1_pct": round(float(f1_score(all_true, all_pred, zero_division=0)) * 100.0, 2),
        "tier1_floor_recall_pct": round(min(t1_recalls), 2) if t1_recalls else 0.0,
        "tier2_floor_recall_pct": round(min(t2_recalls), 2) if t2_recalls else 0.0,
        "per_entity": dict(sorted(per_ent.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train KoELECTRA Korean PII NER on RTX 4070 Super")
    parser.add_argument("--model-id", default="monologg/koelectra-small-v3-discriminator")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "ner_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "training" / "checkpoints" / "koelectra_small_ner")
    parser.add_argument("--teacher-dir", type=Path, default=None, help="Optional KoELECTRA-base teacher dir for KL distillation")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--kd-alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Device={device} | GPU={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    print(f"[TRAIN] Model={args.model_id} | KD Teacher={args.teacher_dir}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    train_ds = PIINERDataset(args.data_dir / "train.jsonl", tokenizer, max_length=args.max_length)
    val_ds = PIINERDataset(args.data_dir / "val.jsonl", tokenizer, max_length=args.max_length)
    test_ds = PIINERDataset(args.data_dir / "test.jsonl", tokenizer, max_length=args.max_length)
    print(f"[DATA] Train={len(train_ds)} | Val={len(val_ds)} | Test={len(test_ds)}")

    pad_id = tokenizer.pad_token_id or 0
    cf = lambda b: collate_fn(b, pad_id=pad_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=cf, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=cf, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=cf, num_workers=0)

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_id,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        use_kernels=False,
    ).to(device)

    teacher = None
    if args.teacher_dir is not None and args.teacher_dir.is_dir():
        teacher = AutoModelForTokenClassification.from_pretrained(
            str(args.teacher_dir), use_kernels=False
        ).to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        print(f"[KD] Loaded identical-tokenizer teacher from {args.teacher_dir}")

    class_weights = build_class_weights(device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100, label_smoothing=0.01)

    no_decay = ("bias", "LayerNorm.weight")
    grouped_params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=args.lr)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.10), total_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    history: list[dict] = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0
        ep_t0 = time.perf_counter()

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                ce = ce_loss_fn(s_logits.view(-1, len(LABEL_LIST)), labels.view(-1))
                loss = ce

                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(input_ids=input_ids, attention_mask=attention_mask).logits
                    valid_mask = (labels != -100)
                    if valid_mask.any():
                        T = args.kd_temp
                        s_log_p = F.log_softmax(s_logits[valid_mask] / T, dim=-1)
                        t_p = F.softmax(t_logits[valid_mask] / T, dim=-1)
                        kl = F.kl_div(s_log_p, t_p, reduction="batchmean") * (T * T)
                        loss = args.kd_alpha * ce + (1.0 - args.kd_alpha) * kl

                loss = loss / args.grad_accum

            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum
            n_batches += 1

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_metrics = evaluate_model(model, val_loader, device)
        ep_sec = time.perf_counter() - ep_t0
        avg_loss = running_loss / max(1, n_batches)
        vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0

        # Prioritize Recall + F1 + Floor balance
        sel_score = 0.5 * val_metrics["micro_f1_pct"] + 0.35 * val_metrics["micro_recall_pct"] + 0.15 * val_metrics["tier2_floor_recall_pct"]
        print(
            f"[Epoch {epoch}/{args.epochs}] loss={avg_loss:.4f} "
            f"val_P={val_metrics['micro_precision_pct']:.2f}% "
            f"val_R={val_metrics['micro_recall_pct']:.2f}% "
            f"val_F1={val_metrics['micro_f1_pct']:.2f}% "
            f"T2_floor={val_metrics['tier2_floor_recall_pct']:.2f}% "
            f"({ep_sec:.1f}s, peak_VRAM={vram_gb:.2f}GB)"
        )
        history.append({"epoch": epoch, "loss": round(avg_loss, 4), "val": val_metrics, "sec": round(ep_sec, 1)})

        if sel_score > best_score:
            best_score = sel_score
            model.save_pretrained(str(args.output_dir))
            tokenizer.save_pretrained(str(args.output_dir))
            (args.output_dir / "label_map.json").write_text(
                json.dumps({str(k): v for k, v in ID2LABEL.items()}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    # Load best checkpoint and evaluate on unseen Group-Split Test Set
    best_model = AutoModelForTokenClassification.from_pretrained(
        str(args.output_dir), use_kernels=False
    ).to(device)
    test_metrics = evaluate_model(best_model, test_loader, device)
    total_sec = time.perf_counter() - t_start

    summary = {
        "model_id": args.model_id,
        "teacher_dir": str(args.teacher_dir) if args.teacher_dir else None,
        "total_train_sec": round(total_sec, 1),
        "best_val_score": round(best_score, 3),
        "test_metrics": test_metrics,
        "history": history,
    }
    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== HELD-OUT GROUP-SPLIT TEST METRICS ===")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
