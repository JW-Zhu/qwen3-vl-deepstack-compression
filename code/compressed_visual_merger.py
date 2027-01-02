#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble compressed towers whose stage mergers were trained."""
from __future__ import annotations

import copy
from pathlib import Path

from torch import nn

from compressed_visual import CompressedVisionTower
from visual_students import load_segment, merger_for


def build_compressed_visual(
    teacher_visual, checkpoint_dir, ks, init_mode="first", device="cuda:0"
):
    segments = []
    mergers = []
    for stage in range(1, 5):
        ckpt = Path(checkpoint_dir) / f"stage{stage}_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        segment, _, payload = load_segment(
            ckpt,
            teacher_visual,
            teacher_visual.config,
            stage,
            ks[stage - 1],
            device,
            init_mode,
        )
        segments.append(segment)
        merger = copy.deepcopy(merger_for(teacher_visual, stage))
        if "merger_state_dict" in payload:
            merger.load_state_dict(payload["merger_state_dict"])
        merger.to(device)
        merger.eval()
        merger.requires_grad_(False)
        mergers.append(merger)
    tower = CompressedVisionTower(teacher_visual, segments, ks)
    tower.deepstack_merger_list = nn.ModuleList(mergers[:3])
    tower.merger = mergers[3]
    tower.to(device)
    tower.eval()
    return tower
