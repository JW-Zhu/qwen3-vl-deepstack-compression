#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent visual student segments G1-G4 for Qwen3-VL."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionBlock

# Original teacher block ranges for the four 6-block segments.
SEGMENT_RANGES = ((0, 6), (6, 12), (12, 18), (18, 24))


class VisualStudentSegment(nn.Module):
    def __init__(self, config, teacher_blocks: list[nn.Module], attn_implementation: str = "sdpa"):
        super().__init__()
        self.blocks = nn.ModuleList()
        for source in teacher_blocks:
            block = Qwen3VLVisionBlock(config, attn_implementation=attn_implementation)
            block.load_state_dict(source.state_dict())
            block.to(dtype=torch.float32)
            self.blocks.append(block)

    def forward(self, hidden_states, cu_seqlens, position_embeddings):
        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
            )
        return hidden_states


def init_block_indices(stage: int, k: int, mode: str = "first") -> list[int]:
    start, end = SEGMENT_RANGES[stage - 1]
    if k < 1 or k > (end - start):
        raise ValueError(f"k={k} invalid for segment {stage} range {start}..{end}")
    if mode == "first":
        return list(range(start, start + k))
    if mode == "last":
        return list(range(end - k, end))
    if mode == "spread":
        # k evenly spaced indices including the segment's first and last block.
        if k == 1:
            return [start]
        return [round(start + i * (end - 1 - start) / (k - 1)) for i in range(k)]
    raise ValueError(f"unknown init mode {mode!r}")


def build_segment(teacher_visual, config, stage: int, k: int, mode: str = "first"):
    idxs = init_block_indices(stage, k, mode)
    teacher_blocks = [teacher_visual.blocks[i] for i in idxs]
    seg = VisualStudentSegment(config, teacher_blocks)
    return seg, idxs


def merger_for(teacher_visual, stage: int):
    if stage < 4:
        return teacher_visual.deepstack_merger_list[stage - 1]
    return teacher_visual.merger


def load_segment(checkpoint_path: Path, teacher_visual, config, stage: int, k: int,
                 device, mode: str = "first"):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_ks = ckpt.get("ks")
    if ckpt_ks is not None and int(ckpt_ks[stage - 1]) != int(k):
        raise ValueError(
            f"{checkpoint_path}: checkpoint ks={ckpt_ks} does not match requested "
            f"stage-{stage} k={k}"
        )
    ckpt_init = ckpt.get("init_idxs")
    if ckpt.get("allow_custom_init_idxs", False):
        # Used by training-free pruning baselines whose retained teacher blocks are
        # not the contiguous "first/last/spread" subsets used for student init.
        if ckpt_init is None or len(ckpt_init) != int(k):
            raise ValueError(
                f"{checkpoint_path}: custom init_idxs={ckpt_init} do not match k={k}"
            )
        idxs = [int(i) for i in ckpt_init]
        if len(set(idxs)) != len(idxs) or any(
            i < 0 or i >= len(teacher_visual.blocks) for i in idxs
        ):
            raise ValueError(f"{checkpoint_path}: invalid custom init_idxs={idxs}")
        seg = VisualStudentSegment(
            config, [teacher_visual.blocks[i] for i in idxs]
        )
    else:
        seg, idxs = build_segment(teacher_visual, config, stage, k, mode)
        if ckpt_init is not None and list(ckpt_init) != list(idxs):
            raise ValueError(
                f"{checkpoint_path}: checkpoint init_idxs={ckpt_init} does not match "
                f"requested init_idxs={idxs} (mode={mode})"
            )
    seg.load_state_dict(ckpt["state_dict"])
    seg.to(device)
    seg.eval()
    seg.requires_grad_(False)
    return seg, idxs, ckpt
