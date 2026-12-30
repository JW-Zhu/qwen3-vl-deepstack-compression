#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controlled inference-efficiency benchmark for Qwen3-VL teacher vs compressed tower.

Measures, at several fixed image resolutions:
  * image preprocessing time (CPU + transfer)
  * full visual-tower forward time (CUDA events)
  * time to first generated token / TTFT (prefill + first decode step)
  * generation latency and token throughput at a fixed generated length
  * CUDA allocated/reserved memory peaks

Run each mode in a separate process so that weight-memory readings are clean:
  python code/benchmark_efficiency.py --mode teacher --out ...
  python code/benchmark_efficiency.py --mode compressed --checkpoint-dir ... --out ...
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from compressed_visual import build_compressed_visual
from teacher_common import (
    MODEL_DIR,
    build_prompt_inputs,
    load_processor,
    load_teacher,
    visual_model,
)


PROMPT = (
    "Describe this image in detail. List the main objects, their positions, "
    "any visible text, and the overall visual layout."
)


def make_image(width: int, height: int, seed: int = 20261230) -> Image.Image:
    """Make a deterministic, visually complex RGB image at the requested size."""
    rng = np.random.default_rng(seed)
    small_w = min(width, 512)
    small_h = min(height, 512)
    base = rng.integers(0, 256, size=(small_h, small_w, 3), dtype=np.uint8)
    image = Image.fromarray(base, mode="RGB").resize(
        (width, height), Image.Resampling.BICUBIC
    )
    draw = ImageDraw.Draw(image)
    # Deterministic geometric structure, including dense text-like marks.
    for i in range(12):
        x0 = int(rng.integers(0, max(1, width // 2)))
        y0 = int(rng.integers(0, max(1, height // 2)))
        x1 = min(width - 1, x0 + int(rng.integers(width // 8, width // 2)))
        y1 = min(height - 1, y0 + int(rng.integers(height // 8, height // 2)))
        color = tuple(int(c) for c in rng.integers(0, 256, size=3))
        if i % 3 == 0:
            draw.rectangle((x0, y0, x1, y1), outline=color, width=max(2, width // 400))
        elif i % 3 == 1:
            draw.ellipse((x0, y0, x1, y1), outline=color, width=max(2, width // 400))
        else:
            draw.line((x0, y0, x1, y1), fill=color, width=max(2, width // 400))
    draw.rectangle((0, 0, min(width - 1, 800), min(height - 1, 120)), fill=(245, 245, 245))
    draw.text(
        (12, 12),
        "EFFICIENCY BENCHMARK 2026 - DeepStack visual compression",
        fill=(10, 10, 10),
    )
    return image


def median(values):
    return float(statistics.median(values))


def sync():
    torch.cuda.synchronize()


def measure_ms(fn, repeats: int, warmup: int):
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - start) * 1000.0)
    return times


@torch.inference_mode()
def benchmark(args):
    torch.cuda.set_device(torch.device(args.device))
    load_start = time.perf_counter()
    processor = load_processor(MODEL_DIR)
    model = load_teacher(MODEL_DIR, device=args.device)
    if args.mode == "compressed":
        ks = [int(x) for x in args.ks.split(",")]
        tower = build_compressed_visual(
            visual_model(model), args.checkpoint_dir, ks, "first", args.device
        )
        tower.half()
        if hasattr(model, "visual"):
            model.visual = tower
        model.model.visual = tower
        visual = tower
    else:
        ks = None
        visual = visual_model(model)
    model.eval()
    visual.eval()
    load_seconds = time.perf_counter() - load_start
    sync()
    torch.cuda.empty_cache()

    weight_alloc_mb = torch.cuda.memory_allocated() / 1024**2
    weight_reserved_mb = torch.cuda.memory_reserved() / 1024**2
    total_gpu_mb = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1024**2

    sizes = []
    for piece in args.sizes.split(","):
        w, h = piece.lower().split("x")
        sizes.append((int(w), int(h)))

    result = {
        "mode": args.mode,
        "model_dir": str(MODEL_DIR),
        "checkpoint_dir": args.checkpoint_dir if args.mode == "compressed" else None,
        "ks": ks,
        "device": args.device,
        "dtype": "float16",
        "attn_implementation": "sdpa",
        "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
        "gpu_total_mb": total_gpu_mb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "load_seconds": load_seconds,
        "weights_allocated_mb": weight_alloc_mb,
        "weights_reserved_mb": weight_reserved_mb,
        "prompt": PROMPT,
        "vit_repeats": args.vit_repeats,
        "ttft_repeats": args.ttft_repeats,
        "gen_repeats": args.gen_repeats,
        "gen_tokens": args.gen_tokens,
        "warmup": args.warmup,
        "sizes": [],
    }

    for width, height in sizes:
        item = {"width": width, "height": height}
        try:
            image = make_image(width, height)
            # Measure preprocessing separately (including tensor transfer to GPU).
            pre_times = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                inputs = build_prompt_inputs(processor, image, PROMPT, args.device)
                torch.cuda.synchronize()
                pre_times.append((time.perf_counter() - t0) * 1000.0)
            inputs = build_prompt_inputs(processor, image, PROMPT, args.device)
            sync()
            item["preprocess_ms"] = median(pre_times)
            item["input_tokens"] = int(inputs["input_ids"].shape[1])
            item["image_grid_thw"] = inputs["image_grid_thw"].detach().cpu().tolist()

            pixel_values = inputs["pixel_values"]
            grid_thw = inputs["image_grid_thw"]

            # 1) Full visual tower, including patch embedding and all mergers.
            def run_vision():
                visual(pixel_values, grid_thw=grid_thw)

            for _ in range(args.warmup):
                run_vision()
            sync()
            for _ in range(2):
                run_vision()
            sync()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            vit_times = []
            for _ in range(args.vit_repeats):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                run_vision()
                e1.record()
                sync()
                vit_times.append(e0.elapsed_time(e1))
            sync()
            item["vit_ms_median"] = median(vit_times)
            item["vit_ms_mean"] = float(statistics.mean(vit_times))
            item["vit_ms_min"] = float(min(vit_times))
            item["vit_ms_max"] = float(max(vit_times))
            item["vit_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 1024**2
            item["vit_peak_activation_mb"] = (
                torch.cuda.max_memory_allocated() / 1024**2 - weight_alloc_mb
            )

            # 2) TTFT: prefill plus generation of the first token.
            def run_first_token():
                model.generate(
                    **inputs,
                    max_new_tokens=1,
                    min_new_tokens=1,
                    do_sample=False,
                    use_cache=True,
                )

            for _ in range(args.warmup):
                run_first_token()
            sync()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ttft_times = []
            for _ in range(args.ttft_repeats):
                t0 = time.perf_counter()
                run_first_token()
                sync()
                ttft_times.append((time.perf_counter() - t0) * 1000.0)
            ttft_ms = median(ttft_times)
            item["ttft_model_ms"] = ttft_ms
            item["ttft_e2e_ms"] = ttft_ms + item["preprocess_ms"]
            item["ttft_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 1024**2
            item["ttft_peak_activation_mb"] = (
                torch.cuda.max_memory_allocated() / 1024**2 - weight_alloc_mb
            )

            # 3) Fixed-length generation: generation latency and throughput.
            def run_generate():
                return model.generate(
                    **inputs,
                    max_new_tokens=args.gen_tokens,
                    min_new_tokens=args.gen_tokens,
                    do_sample=False,
                    use_cache=True,
                )

            for _ in range(max(1, args.warmup - 1)):
                run_generate()
            sync()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            gen_times = []
            generated_tokens = []
            prompt_len = int(inputs["input_ids"].shape[1])
            for _ in range(args.gen_repeats):
                t0 = time.perf_counter()
                out = run_generate()
                sync()
                gen_times.append((time.perf_counter() - t0) * 1000.0)
                generated_tokens.append(int(out.shape[1] - prompt_len))
                del out
            gen_ms = median(gen_times)
            item["generation_tokens_actual"] = median(generated_tokens)
            item["generation_e2e_ms"] = gen_ms
            item["generation_e2e_tokens_per_s"] = (
                item["generation_tokens_actual"] / (gen_ms / 1000.0)
                if gen_ms > 0
                else None
            )
            if gen_ms > ttft_ms and item["generation_tokens_actual"] > 1:
                item["decode_tokens_per_s_est"] = (
                    (item["generation_tokens_actual"] - 1)
                    / ((gen_ms - ttft_ms) / 1000.0)
                )
            else:
                item["decode_tokens_per_s_est"] = None
            item["generation_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 1024**2
            item["generation_peak_activation_mb"] = (
                torch.cuda.max_memory_allocated() / 1024**2 - weight_alloc_mb
            )
            item["status"] = "ok"
        except Exception as exc:  # keep smaller sizes usable if a large size fails
            item["status"] = "error"
            item["error"] = f"{type(exc).__name__}: {exc}"
            torch.cuda.empty_cache()
        result["sizes"].append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", out_path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["teacher", "compressed"], required=True)
    ap.add_argument("--checkpoint-dir", default="results/k16_8ep_32k")
    ap.add_argument("--ks", default="4,4,4,4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--sizes",
        default="448x448,1024x1024,2048x1152,3840x2160",
        help="Comma-separated WIDTHxHEIGHT list.",
    )
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--vit-repeats", type=int, default=10)
    ap.add_argument("--ttft-repeats", type=int, default=5)
    ap.add_argument("--gen-repeats", type=int, default=3)
    ap.add_argument("--gen-tokens", type=int, default=64)
    args = ap.parse_args()
    benchmark(args)


if __name__ == "__main__":
    main()
