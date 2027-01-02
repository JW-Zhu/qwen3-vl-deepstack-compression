#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-shot evaluation of the original or compressed Qwen3-VL model on
ChartQA, DocVQA, and OCRBench test splits.

Only the test splits downloaded under data/external_test are read.
No external training data is used.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image

from compressed_visual_merger import build_compressed_visual
from config import EXTERNAL_TEST_DIR
from teacher_common import (
    MODEL_DIR,
    build_prompt_inputs,
    clean_answer,
    load_processor,
    load_teacher,
    visual_model,
)

ROOT = EXTERNAL_TEST_DIR
SPECS = {
    "chartqa": {
        "dir": ROOT / "ChartQA" / "test",
        "columns": ["type", "question", "answer", "image"],
        "max_new_tokens": 32,
    },
    "ocrbench": {
        "dir": ROOT / "OCRBench" / "test",
        "columns": ["dataset", "question", "question_type", "answer", "image"],
        "max_new_tokens": 100,
    },
    "docvqa": {
        "dir": ROOT / "DocVQA" / "test",
        "columns": ["questionId", "question", "question_types", "image", "answers", "data_split"],
        "max_new_tokens": 32,
    },
}


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def chartqa_score(prediction: str, gold: str) -> float:
    p = clean_answer(prediction)
    g = clean_answer(gold)
    if p.lower() == g.lower():
        return 1.0

    def number(s: str):
        s = s.replace(",", "")
        if s.endswith("%"):
            s = s[:-1]
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        return float(m.group()) if m else None

    pn, gn = number(p), number(g)
    if pn is not None and gn is not None:
        if abs(gn) < 1e-8:
            return 1.0 if abs(pn - gn) <= 1e-6 else 0.0
        return 1.0 if abs(pn - gn) <= 0.05 * abs(gn) else 0.0
    return 1.0 if normalize_text(p) == normalize_text(g) else 0.0


def docvqa_anls(prediction: str, answers) -> float:
    p = normalize_text(prediction)
    best = 0.0
    for gold in answers:
        g = normalize_text(gold)
        if p == g:
            score = 1.0
        elif not p or not g:
            score = 0.0
        else:
            nls = levenshtein(p, g) / max(len(p), len(g))
            score = (1.0 - nls) if nls < 0.5 else 0.0
        best = max(best, score)
    return best


def ocrbench_score(prediction: str, answers, source_dataset: str) -> float:
    if source_dataset == "HME100k":
        p = prediction.strip().replace("\n", " ").replace(" ", "")
        for gold in answers:
            g = gold.strip().replace("\n", " ").replace(" ", "")
            if g and g in p:
                return 1.0
        return 0.0
    p = prediction.lower().strip().replace("\n", " ")
    for gold in answers:
        g = gold.lower().strip().replace("\n", " ")
        if g and g in p:
            return 1.0
    return 0.0


def make_prompt(dataset: str, question: str) -> str:
    if dataset == "ocrbench":
        return f"{question} Answer:"
    return f"{question}\nAnswer with a short answer."


def iter_rows(dataset: str):
    spec = SPECS[dataset]
    for path in sorted(spec["dir"].glob("*.parquet")):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=8, columns=spec["columns"]):
            for row in batch.to_pylist():
                yield row


def score_row(dataset: str, row: dict, prediction: str) -> tuple[float, dict]:
    if dataset == "chartqa":
        score = chartqa_score(prediction, row["answer"])
        return score, {"type": row["type"], "gold": row["answer"]}
    if dataset == "ocrbench":
        answers = row["answer"] if isinstance(row["answer"], list) else [row["answer"]]
        score = ocrbench_score(prediction, answers, row["dataset"])
        return score, {
            "dataset": row["dataset"],
            "question_type": row["question_type"],
            "gold": answers,
        }
    if dataset == "docvqa":
        answers = row["answers"] if isinstance(row["answers"], list) else [row["answers"]]
        score = docvqa_anls(prediction, answers)
        return score, {
            "question_types": row["question_types"],
            "gold": answers,
        }
    raise ValueError(dataset)


def summarize(dataset: str, rows: list[dict]) -> dict:
    by_type = defaultdict(lambda: [0.0, 0])
    overall = 0.0
    for r in rows:
        score = float(r["score"])
        overall += score
        if dataset == "chartqa":
            key = r.get("type", "unknown")
        elif dataset == "ocrbench":
            key = r.get("question_type", "unknown")
        else:
            key = "docvqa"
        by_type[key][0] += score
        by_type[key][1] += 1
    by_dataset = defaultdict(lambda: [0.0, 0])
    if dataset == "ocrbench":
        for r in rows:
            key = r.get("source_dataset", r.get("dataset", "unknown"))
            by_dataset[key][0] += float(r["score"])
            by_dataset[key][1] += 1
    return {
        "rows": len(rows),
        "score_sum": overall,
        "score": overall / len(rows) if rows else None,
        "by_type": {k: {"sum": v[0], "n": v[1], "score": v[0] / v[1]}
                    for k, v in sorted(by_type.items())},
        "by_source_dataset": {k: {"sum": v[0], "n": v[1], "score": v[0] / v[1]}
                              for k, v in sorted(by_dataset.items())},
    }


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["teacher", "compressed"], required=True)
    # DocVQA is supported as an optional side-branch tool but is not part of the
    # main-line evaluation: its public test split has no answers.
    ap.add_argument("--datasets", default="chartqa")
    ap.add_argument("--checkpoint-dir", default="results/k16_8ep_32k")
    ap.add_argument("--ks", default="4,4,4,4", help="Comma-separated student blocks per segment")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0, help="per-dataset smoke limit")
    ap.add_argument("--max-new-tokens", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]
    ks = [int(x) for x in args.ks.split(",")]
    if len(ks) != 4:
        raise ValueError("--ks must have four comma-separated values")

    processor = load_processor(MODEL_DIR)
    model = load_teacher(MODEL_DIR, device=args.device)
    if args.mode == "compressed":
        teacher_visual = visual_model(model)
        tower = build_compressed_visual(
            teacher_visual, args.checkpoint_dir, ks, "first", args.device
        )
        tower.half()
        if hasattr(model, "visual"):
            model.visual = tower
        model.model.visual = tower
        print("compressed tower attached; depth 8", flush=True)
    model.eval()

    for dataset in datasets:
        spec = SPECS[dataset]
        out_jsonl = out_dir / f"{dataset}_predictions.jsonl"
        done = set()
        if out_jsonl.exists():
            with out_jsonl.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        done.add(json.loads(line)["key"])
        fout = out_jsonl.open("a", encoding="utf-8")
        processed = 0
        start = time.time()
        max_new = args.max_new_tokens or spec["max_new_tokens"]
        try:
            for idx, row in enumerate(iter_rows(dataset)):
                if args.limit and idx >= args.limit:
                    break
                key = f"{dataset}:{idx}"
                if dataset == "docvqa":
                    key = f"docvqa:{row['questionId']}"
                if key in done:
                    continue
                image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                prompt = make_prompt(dataset, row["question"])
                inputs = build_prompt_inputs(processor, image, prompt, args.device)
                t0 = time.time()
                with torch.inference_mode():
                    gen_out = model.generate(
                        **inputs,
                        max_new_tokens=max_new,
                        do_sample=False,
                        return_dict_in_generate=True,
                        output_scores=False,
                    )
                torch.cuda.synchronize()
                prompt_len = inputs["input_ids"].shape[1]
                new_tokens = gen_out.sequences[0, prompt_len:]
                raw_answer = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
                score, meta = score_row(dataset, row, raw_answer)
                result = {
                    "key": key,
                    "dataset": dataset,
                    "prediction": clean_answer(raw_answer),
                    "raw_prediction": raw_answer,
                    "score": float(score),
                    "generated_tokens": int(new_tokens.numel()),
                    "truncated": bool(new_tokens.numel() >= max_new),
                    "seconds": round(time.time() - t0, 3),
                    **meta,
                }
                if dataset == "ocrbench":
                    result["source_dataset"] = row["dataset"]
                    result["question_type"] = row["question_type"]
                if dataset == "chartqa":
                    result["type"] = row["type"]
                if dataset == "docvqa":
                    result["question_types"] = row["question_types"]
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
                processed += 1
                if processed % 100 == 0:
                    elapsed = time.time() - start
                    print(f"{dataset} processed={processed} elapsed={elapsed:.0f}s "
                          f"rate={processed/max(elapsed,1e-9):.2f}q/s", flush=True)
        finally:
            fout.close()

        rows = []
        with out_jsonl.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if args.limit:
            rows = rows[: args.limit]
        summary = summarize(dataset, rows)
        summary.update({"mode": args.mode, "max_new_tokens": max_new,
                        "elapsed_seconds": round(time.time() - start, 2)})
        (out_dir / f"{dataset}_metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(dataset, "done", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
