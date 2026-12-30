#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build an exploratory global WRP depth-pruning selection.

Reference: Yun & Lim, "Forward-Free LLM Depth Pruning via Weight Redundancy",
arXiv:2609.09883.  The paper removes blocks from a 24/32/40-layer LLM using
only checkpoint weights.  Here the same weight-space redundancy criterion is
adapted to Qwen3-VL's 24 visual blocks.  Qwen3-VL's attention exposes a fused
qkv projection and a two-layer MLP instead of seven separate LLM projections;
we use the corresponding visual projections (q/k/v slices, attention output
proj, MLP fc1/fc2).

Interface constraint: block 0 is protected (as in WRP), and the final block of
each original 6-block DeepStack segment (5, 11, 17, 23) is protected so that
the four DeepStack merger endpoints stay at their original depths.  The
remaining 8/24 blocks are removed by WRP's clustering/allocation rule, leaving
K=16 blocks total.  No calibration data, forward pass, or training is used.

IMPORTANT: this is an exploratory global-pruning selection, not the
budget-matched B3 baseline.  It produces ks=(6,6,3,1), so it is not comparable
to the uniform K16 student (4,4,4,4).  Its metrics are archived only to keep
the research log transparent.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import SpectralClustering

from teacher_common import MODEL_DIR, load_teacher, visual_model
from visual_students import VisualStudentSegment


SEGMENT_RANGES = ((0, 6), (6, 12), (12, 18), (18, 24))
EPS = 1e-12


def _gram(weight: torch.Tensor) -> torch.Tensor:
    """Centered output-space gram matrix used by linear CKA."""
    w = weight.detach().to(torch.float32)
    w = w - w.mean(dim=0, keepdim=True)
    return w @ w.T


def _cka_from_grams(grams: list[torch.Tensor]) -> torch.Tensor:
    n = len(grams)
    flat = torch.stack([g.reshape(-1) for g in grams])
    norms = flat.norm(dim=1)
    sim = (flat @ flat.T) / (norms[:, None] * norms[None, :] + EPS)
    return sim


def weight_similarity(visual) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (S, S_proj, S_scale) for all visual blocks, using weights only."""
    blocks = list(visual.blocks)
    out_grams, down_grams, scale_rows = [], [], []
    for block in blocks:
        out_grams.append(_gram(block.attn.proj.weight))
        down_grams.append(_gram(block.mlp.linear_fc2.weight))
        qkv = block.attn.qkv.weight.detach().to(torch.float32)
        d = qkv.shape[0] // 3
        q, k, v = qkv[:d], qkv[d:2 * d], qkv[2 * d:]
        scale_rows.append(torch.stack([
            q.norm(), k.norm(), v.norm(),
            block.attn.proj.weight.float().norm(),
            block.mlp.linear_fc1.weight.float().norm(),
            block.mlp.linear_fc2.weight.float().norm(),
        ]))

    s_o = _cka_from_grams(out_grams)
    s_d = _cka_from_grams(down_grams)
    s_proj = 0.5 * (s_o + s_d)

    f = torch.stack(scale_rows)
    f = f - f.mean(dim=0, keepdim=True)
    fn = f.norm(dim=1)
    s_scale = (f @ f.T) / (fn[:, None] * fn[None, :] + EPS)

    s = 0.5 * (s_proj + s_scale)
    s = s.clamp(-1.0, 1.0)
    s.fill_diagonal_(1.0)
    return s, s_proj, s_scale


def normalized_laplacian_eigs(sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = (sim + 1.0) / 2.0
    np.fill_diagonal(a, 1.0)
    degree = a.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, EPS))
    lap = np.eye(len(a)) - (inv_sqrt[:, None] * a * inv_sqrt[None, :])
    eig = np.linalg.eigvalsh(lap)
    return lap, eig


def choose_cluster_count(s: np.ndarray) -> tuple[int, dict]:
    """WRP's spectral eigengap criterion with a distance-matched null matrix."""
    n = s.shape[0]
    _, eig = normalized_laplacian_eigs(s)
    s0 = s.copy()
    for dist in range(1, n):
        vals = [s[i, i + dist] for i in range(n - dist)]
        mean = float(np.mean(vals))
        for i in range(n - dist):
            s0[i, i + dist] = mean
            s0[i + dist, i] = mean
    np.fill_diagonal(s0, 1.0)
    _, eig0 = normalized_laplacian_eigs(s0)
    d2 = float(eig[2] - eig[1])
    d3 = float(eig[3] - eig[2])
    n2 = float(eig0[2] - eig0[1])
    n3 = float(eig0[3] - eig0[2])
    e2 = max(d2 - n2, 0.0)
    e3 = max(d3 - n3, 0.0)
    if e2 + e3 > EPS:
        rho = e2 / (e2 + e3)
    else:
        rho = 1.0
    k = 2 if rho >= 0.5 else 4
    return k, {
        "eigengap_d2": d2, "eigengap_d3": d3,
        "null_gap_n2": n2, "null_gap_n3": n3,
        "e2": e2, "e3": e3, "rho": rho, "K": k,
    }


def rank_redundancy(s: np.ndarray, labels: np.ndarray) -> list[float]:
    n = len(labels)
    ranks = [0.0] * n
    for i in range(n):
        members = [j for j in range(n) if labels[j] == labels[i] and j != i]
        if members:
            ranks[i] = float(np.mean([s[i, j] for j in members]))
        else:
            ranks[i] = -math.inf
    return ranks


def select_removed(s: np.ndarray, labels: np.ndarray, ranks: list[float],
                   protected: set[int], n_remove: int) -> tuple[list[int], list[int]]:
    """WRP / LoRP two-stage allocation, with interface endpoints protected."""
    cluster_order = sorted(
        set(int(x) for x in labels),
        key=lambda c: min(i for i in range(len(labels)) if labels[i] == c),
    )
    eligible = [i for i in range(len(labels)) if i not in protected]
    removed: list[int] = []
    history: list[dict] = []

    def pick(cluster):
        candidates = [i for i in eligible if labels[i] == cluster]
        if not candidates:
            return None
        return max(candidates, key=lambda i: (ranks[i], -i))

    # Stage 1: highest-ranked eligible block from each cluster in cluster order.
    for c in cluster_order:
        if len(removed) >= n_remove:
            break
        i = pick(c)
        if i is not None:
            removed.append(i)
            eligible.remove(i)
            history.append({"stage": 1, "cluster": int(c), "index": int(i)})

    # Stage 2: from the cluster whose remaining blocks are most mutually redundant.
    while len(removed) < n_remove:
        best = None
        best_rbar = -math.inf
        for c in cluster_order:
            members = [i for i in range(len(labels))
                       if labels[i] == c and i not in removed]
            if len(members) < 2:
                continue
            vals = [s[a, b] for ii, a in enumerate(members) for b in members[ii + 1:]]
            rbar = float(np.mean(vals)) if vals else -math.inf
            if rbar > best_rbar:
                best_rbar = rbar
                best = c
        if best is None:
            break
        i = pick(best)
        if i is None:
            # The most redundant cluster has no eligible blocks; fall back to any
            # remaining eligible block, still respecting the fixed ranking.
            candidates = eligible
            if not candidates:
                break
            i = max(candidates, key=lambda j: (ranks[j], -j))
            best = labels[i]
        removed.append(i)
        eligible.remove(i)
        history.append({"stage": 2, "cluster": int(best), "index": int(i)})

    if len(removed) != n_remove:
        raise RuntimeError(f"WRP selected {len(removed)} blocks, expected {n_remove}")
    return removed, history


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/exploratory/wrp_global_6_6_3_1")
    ap.add_argument("--n-remove", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if (out_dir / "stage1_best.pt").exists():
        raise FileExistsError(f"refusing to overwrite existing B3 run {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_teacher(MODEL_DIR, device=args.device)
    visual = visual_model(model)
    model.eval()
    visual.eval()
    s, s_proj, s_scale = weight_similarity(visual)
    s_np = s.cpu().numpy()
    k_clusters, eig_info = choose_cluster_count(s_np)
    labels = SpectralClustering(
        n_clusters=k_clusters, affinity="precomputed", assign_labels="kmeans",
        random_state=args.seed, n_init=10,
    ).fit_predict((s_np + 1.0) / 2.0)
    ranks = rank_redundancy(s_np, labels)
    protected = {0, 5, 11, 17, 23}
    removed, history = select_removed(s_np, labels, ranks, protected, args.n_remove)
    kept = [i for i in range(24) if i not in set(removed)]
    kept_by_stage = [
        [i for i in kept if lo <= i < hi] for lo, hi in SEGMENT_RANGES
    ]
    ks = [len(x) for x in kept_by_stage]
    if sum(ks) != 24 - args.n_remove or any(k == 0 for k in ks):
        raise RuntimeError(f"invalid retained layout: {kept_by_stage}")

    print("clusters", k_clusters, eig_info, flush=True)
    print("cluster labels", labels.tolist(), flush=True)
    print("ranks", {i: round(float(ranks[i]), 4) for i in range(24)}, flush=True)
    print("removed", removed, "kept_by_stage", kept_by_stage, "ks", ks, flush=True)

    for stage, idxs in enumerate(kept_by_stage, 1):
        seg = VisualStudentSegment(
            visual.config, [visual.blocks[i] for i in idxs]
        ).to(dtype=torch.float32)
        torch.save({
            "state_dict": seg.state_dict(),
            "stage": stage,
            "ks": ks,
            "init_idxs": idxs,
            "epoch": 0,
            "metrics": {"pruning": "WRP", "training": "none"},
            "best_val": None,
            "allow_custom_init_idxs": True,
            "pruning_method": "WRP-visual-blocks",
        }, out_dir / f"stage{stage}_best.pt")

    meta = {
        "method": "WRP (Forward-Free LLM Depth Pruning via Weight Redundancy), "
                  "adapted to Qwen3-VL visual blocks",
        "reference": "arXiv:2609.09883",
        "training": "none",
        "forward_passes_for_selection": 0,
        "total_blocks": 24,
        "removed_count": len(removed),
        "kept_count": len(kept),
        "protected_indices": sorted(protected),
        "protected_reason": "first block and the 6/12/18/24 DeepStack endpoints",
        "removed_indices": sorted(removed),
        "kept_by_stage": kept_by_stage,
        "ks": ks,
        "cluster_count": int(k_clusters),
        "cluster_labels": labels.tolist(),
        "cluster_eigengaps": eig_info,
        "ranks": [float(x) for x in ranks],
        "allocation_history": history,
        "weight_similarity_mean": float(s_np.mean()),
        "weight_similarity_min": float(s_np.min()),
        "weight_similarity_max": float(s_np.max()),
    }
    (out_dir / "selection.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("WROTE", out_dir, flush=True)


if __name__ == "__main__":
    main()
