#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train independent visual student segments G1-G4 against frozen Qwen3-VL-2B.

Stage 1: G1 on teacher pre-block input, target teacher block 6 raw/merged taps.
Stage 2: G2 input from trained G1, target teacher block 12.
Stage 3: G3 input from G1+G2, target teacher block 18.
Stage 4: G4 input from G1+G2+G3, target teacher block 24.

No LLM distillation, no teacher self-bootstrap text, no external data.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from teacher_common import (
    DATA_DIR,
    MODEL_DIR,
    extract_visual_taps,
    load_processor,
    load_teacher,
    prepare_vision_base,
    read_jsonl,
    visual_model,
)
from visual_students import build_segment, load_segment, merger_for


def seed_all(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ImageDataset(Dataset):
    def __init__(self, records, data_dir: Path):
        self.records = records
        self.data_dir = data_dir

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        return Image.open(self.data_dir / rec["image"]).convert("RGB")


def collate_images(batch):
    return batch


def load_ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("image_ids", raw.get("ids", []))
    return {str(x) for x in raw}


def load_records(split: str, manifest: str | None, exclude_families: set[str]):
    recs = [r for r in read_jsonl(DATA_DIR / "images.jsonl") if r["split"] == split]
    if exclude_families:
        recs = [r for r in recs if r["family"] not in exclude_families]
    ids = load_ids(manifest)
    if ids is not None:
        recs = [r for r in recs if r["id"] in ids]
    recs.sort(key=lambda r: (r["batch"], r["id"]))
    if not recs:
        raise RuntimeError(f"no records for split={split} manifest={manifest}")
    return recs


def feature_loss(student: torch.Tensor, target: torch.Tensor, scale_weight: float):
    s = student.float()
    t = target.float()
    cos = F.cosine_similarity(s, t, dim=-1, eps=1e-6)
    cos_loss = (1.0 - cos).mean()
    s_norm = s.norm(dim=-1)
    t_norm = t.norm(dim=-1)
    norm_loss = ((s_norm - t_norm) / (t_norm + 1e-6)).pow(2).mean()
    total = cos_loss + scale_weight * norm_loss
    return total, cos_loss, norm_loss


def relative_l2_error(student: torch.Tensor, target: torch.Tensor):
    s = student.float()
    t = target.float()
    rel = (s - t).norm(dim=-1) / (t.norm(dim=-1) + 1e-6)
    return rel.mean()


def process_images(processor, images, device):
    img = processor.image_processor(images=images, return_tensors="pt")
    pixel_values = img["pixel_values"].to(device=device, dtype=torch.float16)
    grid_thw = img["image_grid_thw"].to(device=device)
    return pixel_values, grid_thw


def target_and_input(teacher_visual, processor, images, device, stage: int, prev_segments):
    pixel_values, grid_thw = process_images(processor, images, device)
    with torch.no_grad():
        base, cu_seqlens, position_embeddings = prepare_vision_base(teacher_visual, pixel_values, grid_thw)
        raw_targets, merged_targets = extract_visual_taps(teacher_visual, pixel_values, grid_thw)
        x = base
        if prev_segments:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                for prev in prev_segments:
                    x = prev(x, cu_seqlens, position_embeddings)
    return (
        x,
        cu_seqlens,
        position_embeddings,
        raw_targets[stage - 1],
        merged_targets[stage - 1],
    )


def train_step(teacher_visual, processor, segments, current, merger, images, stage, device,
               raw_weight: float, scale_weight: float, scaler):
    x, cu, pos, raw_t, merged_t = target_and_input(
        teacher_visual, processor, images, device, stage, segments
    )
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
def evaluate(teacher_visual, processor, segments, current, merger, loader, stage, device,
             raw_weight: float, scale_weight: float):
    current.eval()
    for p in segments:
        p.eval()
    sum_w = 0.0
    acc = {k: 0.0 for k in (
        "loss", "raw_cos", "raw_norm", "merged_cos", "merged_norm",
        "raw_rel_l2", "merged_rel_l2",
    )}
    for images in loader:
        x, cu, pos, raw_t, merged_t = target_and_input(
            teacher_visual, processor, images, device, stage, segments
        )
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
    for p in segments:
        p.eval()
    denom = max(sum_w, 1e-9)
    return {k: v / denom for k, v in acc.items()}


def save_checkpoint(path: Path, segment, stage: int, ks: list[int], init_idxs: list[int],
                    epoch: int, metrics: dict, optimizer, scheduler, best_val: float,
                    merger=None):
    payload = {
        "state_dict": segment.state_dict(),
        "stage": stage,
        "ks": ks,
        "init_idxs": init_idxs,
        "epoch": epoch,
        "metrics": metrics,
        "best_val": best_val,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    if merger is not None:
        payload["merger_state_dict"] = merger.state_dict()
    torch.save(payload, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--raw-weight", type=float, default=0.5)
    ap.add_argument("--scale-weight", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--ks", default="4,4,4,4")
    ap.add_argument("--init-mode", default="first", choices=["first", "last", "spread"])
    ap.add_argument("--train-manifest", default=None)
    ap.add_argument("--val-manifest", default=None)
    ap.add_argument("--exclude-families", default="noise")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument(
        "--select-metric",
        default="merged_rel_l2",
        choices=["loss", "merged_rel_l2", "raw_rel_l2"],
        help="Lower-is-better validation metric used to keep *_best.pt",
    )
    ap.add_argument("--checkpoint-dir", default="results/k16_8ep_32k")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    seed_all(args.seed)
    device = torch.device(args.device)
    ks = [int(x) for x in args.ks.split(",")]
    if len(ks) != 4:
        raise ValueError("--ks must have four comma-separated values")
    exclude = {x for x in args.exclude_families.split(",") if x}
    train_recs = load_records(args.train_split, args.train_manifest, exclude)
    val_recs = load_records(args.val_split, args.val_manifest, exclude)
    if args.train_limit:
        train_recs = train_recs[: args.train_limit]
    if args.val_limit:
        val_recs = val_recs[: args.val_limit]
    print("stage", args.stage, "train", len(train_recs), "val", len(val_recs),
          "ks", ks, "init", args.init_mode, flush=True)

    processor = load_processor(MODEL_DIR)
    teacher = load_teacher(MODEL_DIR, device=device)
    teacher.requires_grad_(False)
    teacher.eval()
    visual = visual_model(teacher)
    for p in visual.parameters():
        p.requires_grad_(False)

    train_ds = ImageDataset(train_recs, DATA_DIR)
    val_ds = ImageDataset(val_recs, DATA_DIR)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=collate_images, persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        collate_fn=collate_images, persistent_workers=args.num_workers > 0,
    )

    out_dir = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    current, init_idxs = build_segment(visual, visual.config, args.stage, ks[args.stage - 1], args.init_mode)
    current.to(device)
    current.train()
    print("init blocks", init_idxs, flush=True)
    (out_dir / f"stage{args.stage}_config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "init_idxs": init_idxs,
                "train_records": len(train_recs),
                "val_records": len(val_recs),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    segments = []
    for prev_stage in range(1, args.stage):
        ckpt_path = out_dir / f"stage{prev_stage}_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"missing previous checkpoint {ckpt_path}")
        seg, _, _ = load_segment(
            ckpt_path, visual, visual.config, prev_stage, ks[prev_stage - 1],
            device, args.init_mode,
        )
        segments.append(seg)
    print("previous segments", len(segments), flush=True)

    merger = merger_for(visual, args.stage)
    for p in merger.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        current.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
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
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        current.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val = float(ckpt.get("best_val", best_val))
        print("resumed from epoch", start_epoch - 1, "best_val", best_val, flush=True)

    metric_path = out_dir / f"stage{args.stage}_metrics.jsonl"
    start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        current.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_w = 0
        epoch_start = time.time()
        for opt_step, images in enumerate(train_loader, 1):
            metrics = train_step(
                visual, processor, segments, current, merger, images, args.stage, device,
                args.raw_weight, args.scale_weight, scaler,
            )
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(current.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step_loss += metrics["loss"]
            step_w += 1
            if opt_step % 25 == 0:
                print(f"stage{args.stage} epoch{epoch} step{opt_step}/{len(train_loader)} "
                      f"loss={metrics['loss']:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                      f"elapsed={time.time()-epoch_start:.0f}s", flush=True)
        train_loss = step_loss / max(step_w, 1)
        val_metrics = evaluate(
            visual, processor, segments, current, merger, val_loader, args.stage, device,
            args.raw_weight, args.scale_weight,
        )
        val_loss = val_metrics["loss"]
        select_value = float(val_metrics[args.select_metric])
        epoch_time = time.time() - epoch_start
        print(f"stage{args.stage} epoch{epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
               f"val_raw_cos={val_metrics['raw_cos']:.4f} val_merged_cos={val_metrics['merged_cos']:.4f} "
               f"val_merged_rel_l2={val_metrics['merged_rel_l2']:.4f} "
               f"time={epoch_time:.0f}s", flush=True)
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
        )
        if select_value < best_val:
            best_val = select_value
            save_checkpoint(
                out_dir / f"stage{args.stage}_best.pt", current, args.stage, ks, init_idxs,
                epoch, log_row, optimizer, scheduler, best_val,
            )
            print("saved best", args.select_metric, best_val, flush=True)
    print("DONE stage", args.stage, "best_val", best_val, flush=True)


if __name__ == "__main__":
    main()
