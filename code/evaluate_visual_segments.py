#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate trained visual segments G1-G4 on the v2 val split."""
from __future__ import annotations

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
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
from visual_students import load_segment, merger_for


class ValDataset(Dataset):
    def __init__(self, records, shifted=False):
        self.records = records
        self.shifted = shifted

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rec = self.records[index]
        image = Image.open(DATA_DIR / rec["image"]).convert("RGB")
        if self.shifted:
            image = shift_image(image)
        return image


def shift_image(image: Image.Image) -> Image.Image:
    """Deterministic synthetic OOD shift: downsample/upscale + blur + JPEG."""
    w, h = image.size
    small = image.resize(
        (max(32, int(w * 0.65)), max(32, int(h * 0.65))),
        Image.Resampling.BICUBIC,
    )
    image = small.resize((w, h), Image.Resampling.BICUBIC)
    image = image.filter(ImageFilter.GaussianBlur(0.8))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=45)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def collate_images(batch):
    return batch


def process_images(processor, images, device):
    img = processor.image_processor(images=images, return_tensors="pt")
    return img["pixel_values"].to(device=device, dtype=torch.float16), img["image_grid_thw"].to(device=device)


def pair_metrics(student, target):
    s = student.float()
    t = target.float()
    cos = F.cosine_similarity(s, t, dim=-1, eps=1e-6)
    rel = (s - t).norm(dim=-1) / (t.norm(dim=-1) + 1e-6)
    s_norm = s.norm(dim=-1)
    t_norm = t.norm(dim=-1)
    rel_norm = (s_norm - t_norm) / (t_norm + 1e-6)
    return cos, rel, rel_norm


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", default="results/k16_8ep_32k")
    ap.add_argument("--ks", default="4,4,4,4")
    ap.add_argument("--init-mode", default="first")
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--out-dir", default="results/k16_8ep_32k")
    ap.add_argument("--out-name", default="visual_segments_eval.json")
    ap.add_argument("--shift", action="store_true",
                    help="Evaluate on deterministic downsample/blur/JPEG-shifted val images")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device)
    ks = [int(x) for x in args.ks.split(",")]
    records = [r for r in read_jsonl(DATA_DIR / "images.jsonl")
               if r["split"] == "val" and r["family"] != "noise"]
    records.sort(key=lambda r: (r["batch"], r["id"]))
    if args.val_limit:
        records = records[: args.val_limit]
    print("val images", len(records), flush=True)

    processor = load_processor(MODEL_DIR)
    teacher = load_teacher(MODEL_DIR, device=device)
    teacher.eval()
    teacher.requires_grad_(False)
    visual = visual_model(teacher)
    segments = []
    for stage in range(1, 5):
        ckpt = Path(args.checkpoint_dir) / f"stage{stage}_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        seg, _, _ = load_segment(ckpt, visual, visual.config, stage, ks[stage - 1], device, args.init_mode)
        segments.append(seg)

    loader = DataLoader(
        ValDataset(records, args.shift), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_images,
        persistent_workers=args.num_workers > 0,
    )
    sums = {g: defaultdict(float) for g in range(1, 5)}
    tf_sums = {g: defaultdict(float) for g in range(1, 5)}
    weights = {g: 0 for g in range(1, 5)}
    merged_rel_values = {g: [] for g in range(1, 5)}
    merged_cos_values = {g: [] for g in range(1, 5)}
    for images in loader:
        pixel_values, grid_thw = process_images(processor, images, device)
        with torch.no_grad():
            base, cu, pos = prepare_vision_base(visual, pixel_values, grid_thw)
            raw_targets, merged_targets = extract_visual_taps(visual, pixel_values, grid_thw)
        x = base
        for g in range(1, 5):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                x = segments[g - 1](x, cu, pos)
                merged = merger_for(visual, g)(x.to(dtype=next(merger_for(visual, g).parameters()).dtype))
            raw_metrics = pair_metrics(x, raw_targets[g - 1])
            merged_metrics = pair_metrics(merged, merged_targets[g - 1])
            n = int(merged_targets[g - 1].shape[0])
            weights[g] += n
            sums[g]["raw_cos"] += float(raw_metrics[0].mean()) * n
            sums[g]["raw_rel_l2"] += float(raw_metrics[1].mean()) * n
            sums[g]["raw_rel_norm"] += float(raw_metrics[2].mean()) * n
            sums[g]["merged_cos"] += float(merged_metrics[0].mean()) * n
            sums[g]["merged_rel_l2"] += float(merged_metrics[1].mean()) * n
            sums[g]["merged_rel_norm"] += float(merged_metrics[2].mean()) * n
            merged_rel_values[g].append(merged_metrics[1].detach().cpu())
            merged_cos_values[g].append(merged_metrics[0].detach().cpu())

            # Teacher-forced input for this segment: isolate segment capacity
            # from error carried by the preceding student segments.
            tf_input = base if g == 1 else raw_targets[g - 2]
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                tf_raw = segments[g - 1](tf_input, cu, pos)
                tf_merged = merger_for(visual, g)(
                    tf_raw.to(dtype=next(merger_for(visual, g).parameters()).dtype)
                )
            tf_raw_metrics = pair_metrics(tf_raw, raw_targets[g - 1])
            tf_merged_metrics = pair_metrics(tf_merged, merged_targets[g - 1])
            tf_sums[g]["raw_cos"] += float(tf_raw_metrics[0].mean()) * n
            tf_sums[g]["raw_rel_l2"] += float(tf_raw_metrics[1].mean()) * n
            tf_sums[g]["merged_cos"] += float(tf_merged_metrics[0].mean()) * n
            tf_sums[g]["merged_rel_l2"] += float(tf_merged_metrics[1].mean()) * n
    results = {}
    for g in range(1, 5):
        w = max(weights[g], 1)
        results[f"G{g}"] = {k: v / w for k, v in sums[g].items()}
        results[f"G{g}"]["merged_tokens"] = weights[g]
        if merged_rel_values[g]:
            rel = torch.cat(merged_rel_values[g]).float()
            cos = torch.cat(merged_cos_values[g]).float()
            results[f"G{g}"]["merged_rel_l2_p95"] = float(torch.quantile(rel, 0.95))
            results[f"G{g}"]["merged_rel_l2_max"] = float(rel.max())
            results[f"G{g}"]["merged_cos_p05"] = float(torch.quantile(cos, 0.05))
        results[f"G{g}"]["teacher_forced"] = {k: v / w for k, v in tf_sums[g].items()}
    print(json.dumps(results, ensure_ascii=False, indent=2))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / args.out_name).write_text(
        json.dumps({"val_images": len(records), "ks": ks, "shifted": bool(args.shift),
                    "results": results},
                   ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
