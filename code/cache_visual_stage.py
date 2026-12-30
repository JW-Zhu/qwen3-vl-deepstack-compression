#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pre-compute teacher/previous-stage features for one visual training stage.

For every training batch we cache the input to the current student segment,
the teacher targets, and the positional inputs.  This removes repeated teacher
and previous-stage forwards from the 8-epoch student training loop.  The cache
is built with micro-batches so a single 4K image cannot force an OOM.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from teacher_common import (
    DATA_DIR,
    MODEL_DIR,
    load_processor,
    load_teacher,
    visual_model,
)
from train_visual_segments import (
    ImageDataset,
    collate_images,
    load_records,
    target_and_input,
)
from visual_students import load_segment


def seed_all(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def balanced_train_batches(records, batch_size: int, seed: int):
    high = [r for r in records if r.get("meta", {}).get("highres")]
    normal = [r for r in records if not r.get("meta", {}).get("highres")]
    rng = random.Random(seed)
    rng.shuffle(high)
    rng.shuffle(normal)
    n = len(records)
    if not n:
        raise ValueError("no training records")
    nb = (n + batch_size - 1) // batch_size
    if len(high) > nb:
        raise ValueError(f"too many highres records ({len(high)}) for {nb} batches")
    positions = []
    used = set()
    for j in range(len(high)):
        p = int((j + 0.5) * nb / max(1, len(high)))
        while p in used:
            p = (p + 1) % nb
        used.add(p)
        positions.append(p)
    positions.sort()
    high_i = 0
    normal_i = 0
    batches = []
    pos_set = set(positions)
    for b in range(nb):
        batch = []
        if b in pos_set and high_i < len(high):
            batch.append(high[high_i])
            high_i += 1
        target = min(batch_size, n - b * batch_size)
        while len(batch) < target:
            if normal_i >= len(normal):
                raise RuntimeError("ran out of normal records while building batches")
            batch.append(normal[normal_i])
            normal_i += 1
        batches.append(batch)
    if high_i != len(high) or normal_i != len(normal):
        raise RuntimeError(
            f"batch construction mismatch high={high_i}/{len(high)} normal={normal_i}/{len(normal)}"
        )
    return batches


def contiguous_batches(records, batch_size: int):
    if len(records) % batch_size != 0:
        raise ValueError(f"val records {len(records)} not divisible by batch size {batch_size}")
    return [records[i:i + batch_size] for i in range(0, len(records), batch_size)]


def combine_outputs(outs):
    xs, cus, cos, sin, raws, mergeds = [], [], [], [], [], []
    offset = 0
    for x, cu, pos, raw_t, merged_t in outs:
        xs.append(x)
        cus.append(cu[1:] + offset)
        cos.append(pos[0])
        sin.append(pos[1])
        raws.append(raw_t)
        mergeds.append(merged_t)
        offset += int(x.shape[0])
    cu = torch.cat([torch.zeros(1, dtype=torch.int32, device=cus[0].device)] + cus)
    return (
        torch.cat(xs, dim=0),
        cu,
        (torch.cat(cos, dim=0), torch.cat(sin, dim=0)),
        torch.cat(raws, dim=0),
        torch.cat(mergeds, dim=0),
    )


@torch.no_grad()
def build_split_cache(name, records, cache_dir: Path, teacher, visual, processor, segments,
                      stage, batch_size, micro_batch, num_workers, max_batches, device):
    batches = balanced_train_batches(records, batch_size, seed=20261228) \
        if name == "train" else contiguous_batches(records, batch_size)
    if max_batches:
        batches = batches[:max_batches]
    ds = ImageDataset([rec for batch in batches for rec in batch], DATA_DIR)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=collate_images, persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    out_dir = cache_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for b, images in enumerate(loader):
        outs = []
        for j in range(0, len(images), micro_batch):
            outs.append(target_and_input(
                visual, processor, images[j:j + micro_batch], device, stage, segments
            ))
        x, cu, pos, raw_t, merged_t = combine_outputs(outs)
        rec = {
            "stage": stage,
            "split": name,
            "batch": b,
            "x": x.cpu(),
            "cu": cu.cpu(),
            "pos": (pos[0].cpu(), pos[1].cpu()),
            "raw_t": raw_t.cpu(),
            "merged_t": merged_t.cpu(),
        }
        torch.save(rec, out_dir / f"{b:06d}.pt")
        if (b + 1) % 25 == 0 or b == 0:
            print(f"cache stage{stage} {name} batch {b + 1}/{len(loader)} "
                  f"elapsed={time.time() - start:.0f}s", flush=True)
        del outs, x, cu, pos, raw_t, merged_t, rec
    manifest = {
        "stage": stage,
        "split": name,
        "records": len(records),
        "batches": len(loader),
        "batch_size": batch_size,
        "micro_batch": micro_batch,
        "highres_records": sum(1 for r in records if r.get("meta", {}).get("highres")),
        "elapsed_seconds": time.time() - start,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("cache done", name, manifest, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--ks", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--exclude-families", default="noise")
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--max-train-batches", type=int, default=0)
    ap.add_argument("--max-val-batches", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    seed_all(args.seed)
    device = torch.device(args.device)
    ks = [int(x) for x in args.ks.split(",")]
    exclude = {x for x in args.exclude_families.split(",") if x}
    train_recs = load_records(args.train_split, None, exclude)
    val_recs = load_records(args.val_split, None, exclude)
    if args.train_limit:
        train_recs = train_recs[:args.train_limit]
    if args.val_limit:
        val_recs = val_recs[:args.val_limit]
    print("cache stage", args.stage, "train", len(train_recs), "val", len(val_recs),
          "ks", ks, "batch", args.batch_size, "micro", args.micro_batch, flush=True)

    teacher = load_teacher(MODEL_DIR, device=device)
    teacher.requires_grad_(False)
    teacher.eval()
    visual = visual_model(teacher)
    for p in visual.parameters():
        p.requires_grad_(False)
    processor = load_processor(MODEL_DIR)

    segments = []
    for prev_stage in range(1, args.stage):
        ckpt_path = Path(args.checkpoint_dir) / f"stage{prev_stage}_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"missing previous checkpoint {ckpt_path}")
        seg, _, _ = load_segment(
            ckpt_path, visual, visual.config, prev_stage, ks[prev_stage - 1],
            device, "first",
        )
        segments.append(seg)
    print("previous segments", len(segments), flush=True)

    cache_dir = Path(args.cache_dir) / f"stage{args.stage}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    build_split_cache(
        "train", train_recs, cache_dir, teacher, visual, processor, segments,
        args.stage, args.batch_size, args.micro_batch, args.num_workers,
        args.max_train_batches, device,
    )
    build_split_cache(
        "val", val_recs, cache_dir, teacher, visual, processor, segments,
        args.stage, args.batch_size, args.micro_batch, args.num_workers,
        args.max_val_batches, device,
    )
    print("CACHE_DONE stage", args.stage, flush=True)


if __name__ == "__main__":
    main()
