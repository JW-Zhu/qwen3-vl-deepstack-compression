#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared helpers for frozen Qwen3-VL-2B teacher experiments."""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    Qwen2VLImageProcessor,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
)
from transformers.utils.dummy_torchvision_objects import (
    BaseVideoProcessor as _DummyBaseVideoProcessor,
)

from config import DATA_DIR, MODEL_DIR

VISION_RAW_STOPS = (5, 11, 17, 23)   # after blocks 6, 12, 18, 24
VISION_TAP_NAMES = ("l6", "l12", "l18", "l24")


class ImageOnlyVideoProcessor(_DummyBaseVideoProcessor):
    """Placeholder for the missing torchvision video processor.

    The shared venv has no torchvision.  Qwen3VLProcessor type-checks a
    video_processor argument even for image-only use, so this image-only
    placeholder satisfies the check and is never called when videos=None.
    """

    def __init__(self, *args, **kwargs):
        pass


def load_processor(model_dir: Path = MODEL_DIR) -> Qwen3VLProcessor:
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    image_kwargs = {}
    if os.environ.get("VLM_IMAGE_MAX_PIXELS"):
        image_kwargs["max_pixels"] = int(os.environ["VLM_IMAGE_MAX_PIXELS"])
    if os.environ.get("VLM_IMAGE_MIN_PIXELS"):
        image_kwargs["min_pixels"] = int(os.environ["VLM_IMAGE_MIN_PIXELS"])
    image_processor = Qwen2VLImageProcessor.from_pretrained(
        str(model_dir), local_files_only=True, **image_kwargs
    )
    return Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=ImageOnlyVideoProcessor(),
        chat_template=tokenizer.chat_template,
    )


def load_teacher(model_dir: Path = MODEL_DIR, device: str | torch.device = "cuda:0"):
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_dir),
        dtype=torch.float16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    model.to(device)
    model.eval()
    # The checkpoint's default generation config carries sampling flags;
    # health calibration uses greedy decoding.
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return model


def visual_model(model):
    visual = getattr(model, "visual", None)
    if visual is None:
        visual = model.model.visual
    return visual


def extract_visual_taps(visual, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor):
    """Run the frozen vision tower, returning raw block outputs and merged taps.

    Returns:
      raw:    [l6, l12, l18, l24], each (N_raw, 1024)
      merged: [l6, l12, l18, l24], each (N_merged, 2048)
    """
    raw: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(stop: int):
        def hook(module, inputs, output):
            if isinstance(output, (tuple, list)):
                output = output[0]
            raw[stop] = output.detach()
        return hook

    for stop in VISION_RAW_STOPS:
        handles.append(visual.blocks[stop].register_forward_hook(make_hook(stop)))
    try:
        final_merged, deepstack = visual(pixel_values, grid_thw=image_grid_thw)
    finally:
        for h in handles:
            h.remove()
    if not isinstance(deepstack, (list, tuple)):
        deepstack = [deepstack]
    raw_list = [raw[i] for i in VISION_RAW_STOPS]
    merged_list = [deepstack[0], deepstack[1], deepstack[2], final_merged]
    return raw_list, merged_list


def prepare_vision_base(visual, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor):
    """Reproduce Qwen3VLVisionModel's pre-block input and positional inputs."""
    hidden_states = visual.patch_embed(pixel_values)
    hidden_states = hidden_states + visual.fast_pos_embed_interpolate(image_grid_thw)
    seq_len, _ = hidden_states.size()
    rotary_pos_emb = visual.rot_pos_emb(image_grid_thw).reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())
    cu_seqlens = torch.repeat_interleave(
        image_grid_thw[:, 1] * image_grid_thw[:, 2], image_grid_thw[:, 0]
    ).cumsum(dim=0, dtype=torch.int32)
    cu_seqlens = torch.nn.functional.pad(cu_seqlens, (1, 0), value=0)
    return hidden_states, cu_seqlens, position_embeddings


def clean_answer(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" \n\t.,:;!?\"'`")
    return s


def parse_mcq_letter(s: str) -> str | None:
    m = re.match(r"^\s*([ABCD])\b", clean_answer(s), flags=re.IGNORECASE)
    return m.group(1).upper() if m else None


def program_match(format_name: str, generated: str, expected: str, aliases: list[str]) -> bool:
    if format_name == "mcq":
        return parse_mcq_letter(generated) == clean_answer(expected).upper()
    gen = clean_answer(generated).lower()
    return gen in {clean_answer(a).lower() for a in aliases}


def build_prompt_inputs(processor, image, prompt: str, device) -> dict[str, torch.Tensor]:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    for k, v in list(inputs.items()):
        if torch.is_tensor(v):
            inputs[k] = v.to(device)
    inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.float16)
    return inputs


def feature_stats(x: torch.Tensor, sample_tokens: int = 256) -> dict[str, Any]:
    """Norm and pairwise-cosine health statistics for one visual tap."""
    x = x.detach().float()
    n = int(x.shape[0])
    norms = x.norm(dim=-1)
    xn = x / norms.clamp_min(1e-6).unsqueeze(-1)

    # Exact mean signed pairwise cosine over all tokens.
    if n >= 2:
        sum_vec = xn.sum(0)
        mean_pair_cos = float((sum_vec.pow(2).sum() - n) / (n * (n - 1)))
    else:
        mean_pair_cos = None

    if n > sample_tokens:
        idx = torch.linspace(0, n - 1, sample_tokens, device=x.device).long()
        xs = xn[idx]
    else:
        xs = xn
    if xs.shape[0] >= 2:
        sim = xs @ xs.T
        mask = torch.triu(torch.ones(sim.shape, dtype=torch.bool, device=sim.device), diagonal=1)
        vals = sim[mask]
        max_pair_cos = float(vals.max())
        p95_pair_cos = float(torch.quantile(vals, 0.95))
        frac_gt_09 = float((vals > 0.9).float().mean())
    else:
        max_pair_cos = p95_pair_cos = frac_gt_09 = None

    return {
        "shape": [int(d) for d in x.shape],
        "token_count": n,
        "mean_norm": float(norms.mean()),
        "max_norm": float(norms.max()),
        "p95_norm": float(torch.quantile(norms, 0.95)),
        "mean_pair_cos": mean_pair_cos,
        "max_pair_cos": max_pair_cos,
        "p95_pair_cos": p95_pair_cos,
        "frac_pair_cos_gt_0_9": frac_gt_09,
        "pair_sample_tokens": int(xs.shape[0]),
    }


def generation_metrics(token_ids: list[int], scores, tokenizer, max_new_tokens: int) -> dict[str, Any]:
    """Entropy and mechanical-repetition diagnostics for a greedy generation."""
    n = len(token_ids)
    eos = tokenizer.eos_token_id
    # Ignore a trailing EOS for repetition statistics, but keep it for length.
    content_ids = [int(t) for t in token_ids if int(t) != eos]
    entropies: list[float] = []
    for score in (scores or []):
        if score is None:
            continue
        p = torch.softmax(score.float(), dim=-1)
        entropies.append(float(-(p * torch.log(p.clamp_min(1e-12))).sum(dim=-1).mean()))

    if len(content_ids) >= 2:
        max_token_fraction = max(Counter(content_ids).values()) / len(content_ids)
    else:
        max_token_fraction = 1.0 if content_ids else 0.0
    if len(content_ids) >= 3:
        trigrams = list(zip(content_ids, content_ids[1:], content_ids[2:]))
        trigram_repeat_frac = 1.0 - len(set(trigrams)) / len(trigrams)
    else:
        trigram_repeat_frac = 0.0

    return {
        "generated_tokens": n,
        "content_tokens": len(content_ids),
        "truncated": n >= max_new_tokens,
        "entropy_mean": float(sum(entropies) / len(entropies)) if entropies else None,
        "entropy_max": float(max(entropies)) if entropies else None,
        "max_token_fraction": float(max_token_fraction),
        "trigram_repeat_frac": float(trigram_repeat_frac),
    }


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
