#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train one visual student stage from a pre-computed batch cache."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from teacher_common import MODEL_DIR, load_teacher, visual_model
from train_visual_segments import (
    feature_loss,
    relative_l2_error,
    save_checkpoint,
    seed_all,
)
from visual_students import build_segment, merger_for


class CachedBatchDataset(Dataset):
    def __init__(self, files):
        self.files = list(files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return torch.load(self.files[idx], map_location="cpu", weights_only=False)


def collate_one(batch):
    return batch[0]


def move_batch(batch, device):
    return (
        batch["x"].to(device=device, dtype=torch.float16),
        batch["cu"].to(device=device),
        (batch["pos"][0].to(device=device), batch["pos"][1].to(device=device)),
        batch["raw_t"].to(device=device, dtype=torch.float16),
        batch["merged_t"].to(device=device, dtype=torch.float16),
    )


def train_step(current, merger, batch, device, raw_weight, scale_weight, scaler):
    x, cu, pos, raw_t, merged_t = move_batch(batch, device)
    x = x.detach()
    raw_t = raw_t.detach()
    merged_t = merged_t.detach()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        raw_student = current(x, cu, pos)
        merged_student = merger(raw_student.to(dtype=next(merger.parameters()).dtype))
    raw_total, raw_cos, raw_norm = feature_loss(raw_student, raw_t, scale_weight)
    merged_total, merged_cos, merged_norm = feature_loss(merged_student, merged_t, scale_weight)
    raw_rel_l2 = relative_l2_error(raw_student, raw_t)
    merged_rel_l2 = relative_l2_error(merged_student, merged_t)
    loss = raw_weight * raw_total + merged_total
    scaler.scale(loss).backward()
    return {
        "loss": float(loss.detach()),
        "raw_total": float(raw_total.detach()),
        "raw_cos_loss": float(raw_cos.detach()),
        "raw_norm_loss": float(raw_norm.detach()),
        "merged_total": float(merged_total.detach()),
        "merged_cos_loss": float(merged_cos.detach()),
        "merged_norm_loss": float(merged_norm.detach()),
        "raw_rel_l2": float(raw_rel_l2.detach()),
        "merged_rel_l2": float(merged_rel_l2.detach()),
        "merged_tokens": int(merged_t.shape[0]),
    }


@torch.no_grad()
def evaluate(current, merger, loader, device, raw_weight, scale_weight,
             merger_train: bool = False):
    current.eval()
    merger.eval()
    sum_w = 0.0
    acc = {k: 0.0 for k in (
        "loss", "raw_cos", "raw_norm", "merged_cos", "merged_norm",
        "raw_rel_l2", "merged_rel_l2",
    )}
    for batch in loader:
        x, cu, pos, raw_t, merged_t = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            raw_s = current(x.detach(), cu, pos)
            merged_s = merger(raw_s.to(dtype=next(merger.parameters()).dtype))
        raw_total, raw_cos, raw_norm = feature_loss(raw_s, raw_t, scale_weight)
        merged_total, merged_cos, merged_norm = feature_loss(merged_s, merged_t, scale_weight)
        raw_rel_l2 = relative_l2_error(raw_s, raw_t)
        merged_rel_l2 = relative_l2_error(merged_s, merged_t)
        total = raw_weight * raw_total + merged_total
        n = int(merged_t.shape[0])
        sum_w += n
        acc["loss"] += float(total) * n
        acc["raw_cos"] += float(raw_cos) * n
        acc["raw_norm"] += float(raw_norm) * n
        acc["merged_cos"] += float(merged_cos) * n
        acc["merged_norm"] += float(merged_norm) * n
        acc["raw_rel_l2"] += float(raw_rel_l2) * n
        acc["merged_rel_l2"] += float(merged_rel_l2) * n
    current.train()
    if merger_train:
        merger.train()
    else:
        merger.eval()
    denom = max(sum_w, 1e-9)
    return {k: v / denom for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--ks", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--raw-weight", type=float, default=0.5)
    ap.add_argument("--scale-weight", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--init-mode", default="first", choices=["first", "last", "spread"])
    ap.add_argument("--train-merger", action="store_true")
    ap.add_argument("--select-metric", default="merged_rel_l2",
                    choices=["loss", "merged_rel_l2", "raw_rel_l2"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    seed_all(args.seed)
    device = torch.device(args.device)
    ks = [int(x) for x in args.ks.split(",")]
    cache_root = Path(args.cache_dir) / f"stage{args.stage}"
    train_files = sorted((cache_root / "train").glob("*.pt"))
    val_files = sorted((cache_root / "val").glob("*.pt"))
    if not train_files or not val_files:
        raise RuntimeError(f"empty cache under {cache_root}")
    out_dir = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("stage", args.stage, "cache train", len(train_files), "val", len(val_files),
          "ks", ks, "epochs", args.epochs, "workers", args.num_workers, flush=True)

    teacher = load_teacher(MODEL_DIR, device=device)
    teacher.requires_grad_(False)
    teacher.eval()
    visual = visual_model(teacher)
    current, init_idxs = build_segment(
        visual, visual.config, args.stage, ks[args.stage - 1], args.init_mode
    )
    current.to(device)
    print("init blocks", init_idxs, flush=True)
    merger = merger_for(visual, args.stage)
    if args.train_merger:
        merger = copy.deepcopy(merger).to(device=device, dtype=torch.float32)
        for p in merger.parameters():
            p.requires_grad_(True)
    else:
        for p in merger.parameters():
            p.requires_grad_(False)

    train_loader = DataLoader(
        CachedBatchDataset(train_files), batch_size=1, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_one,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
        pin_memory=True,
    )
    val_loader = DataLoader(
        CachedBatchDataset(val_files), batch_size=1, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_one,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
        pin_memory=True,
    )

    train_manifest = json.loads((cache_root / "train" / "manifest.json").read_text())
    (out_dir / f"stage{args.stage}_config.json").write_text(json.dumps(
        {
            "args": vars(args),
            "init_idxs": init_idxs,
            "train_records": train_manifest["records"],
            "train_batches": len(train_files),
            "val_batches": len(val_files),
            "cache_dir": str(cache_root),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    trainable_params = list(current.parameters())
    if args.train_merger:
        trainable_params += list(merger.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = max(1, int(args.warmup_frac * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return max(1e-8, step / warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.cuda.amp.GradScaler()
    start_epoch = 1
    best_val = float("inf")
    last_path = out_dir / f"stage{args.stage}_last.pt"
    metric_path = out_dir / f"stage{args.stage}_metrics.jsonl"
    start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        current.train()
        if args.train_merger:
            merger.train()
        else:
            merger.eval()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_w = 0
        epoch_start = time.time()
        for opt_step, batch in enumerate(train_loader, 1):
            metrics = train_step(
                current, merger, batch, device, args.raw_weight, args.scale_weight, scaler
            )
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step_loss += metrics["loss"]
            step_w += 1
            if opt_step % 100 == 0:
                print(
                    f"stage{args.stage} epoch{epoch} step{opt_step}/{len(train_loader)} "
                    f"loss={metrics['loss']:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"elapsed={time.time()-epoch_start:.0f}s", flush=True,
                )
        train_loss = step_loss / max(step_w, 1)
        val_metrics = evaluate(
            current, merger, val_loader, device, args.raw_weight, args.scale_weight,
            args.train_merger,
        )
        select_value = float(val_metrics[args.select_metric])
        epoch_time = time.time() - epoch_start
        print(
            f"stage{args.stage} epoch{epoch} train_loss={train_loss:.4f} "
            f"val_merged_rel_l2={val_metrics['merged_rel_l2']:.4f} "
            f"time={epoch_time:.0f}s", flush=True,
        )
        log_row = {
            "stage": args.stage,
            "epoch": epoch,
            "train_loss": train_loss,
            "val": val_metrics,
            "select_metric": args.select_metric,
            "select_value": select_value,
            "time": epoch_time,
            "lr": scheduler.get_last_lr()[0],
            "elapsed": round(time.time() - start, 1),
        }
        with metric_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(log_row, ensure_ascii=False) + "\n")
        save_checkpoint(
            last_path, current, args.stage, ks, init_idxs, epoch, log_row,
            optimizer, scheduler, best_val,
            merger=merger if args.train_merger else None,
        )
        if select_value < best_val:
            best_val = select_value
            save_checkpoint(
                out_dir / f"stage{args.stage}_best.pt", current, args.stage, ks,
                init_idxs, epoch, log_row, optimizer, scheduler, best_val,
                merger=merger if args.train_merger else None,
            )
            print("saved best", args.select_metric, best_val, flush=True)
    print("DONE stage", args.stage, "best_val", best_val, flush=True)


if __name__ == "__main__":
    main()
