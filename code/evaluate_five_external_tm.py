#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the compressed visual tower on five additional VLM benchmarks.

Prompts and answer extraction follow lmms-eval:
  - MathVision: lmms_eval/tasks/mathvision
  - AI2D: lmms_eval/tasks/ai2d
  - HallusionBench: lmms_eval/tasks/hallusion_bench
  - RealWorldQA: lmms_eval/tasks/realworldqa
  - MMStar: lmms_eval/tasks/mmstar

Only test/evaluation splits downloaded under data/external_test are read.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import string
import time
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image

from compressed_visual_merger import build_compressed_visual
from config import EXTERNAL_TEST_DIR, LMMS_EVAL_ROOT
from teacher_common import (
    MODEL_DIR,
    build_prompt_inputs,
    clean_answer,
    load_processor,
    load_teacher,
    visual_model,
)

DATA_ROOT = EXTERNAL_TEST_DIR


def _load_module(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Reuse the exact answer parsers shipped by lmms-eval.
MCQ = _load_module(
    "lmms_mcq_extract",
    LMMS_EVAL_ROOT / "lmms_eval" / "tasks" / "_task_utils" / "mcq_extract.py",
)
YORN = _load_module(
    "lmms_yes_no_extract",
    LMMS_EVAL_ROOT / "lmms_eval" / "tasks" / "_task_utils" / "yes_no_extract.py",
)
MATH_EVAL = _load_module(
    "lmms_mathvision_eval_utils",
    LMMS_EVAL_ROOT / "lmms_eval" / "tasks" / "mathvision" / "eval_utils.py",
)


def _pil_from_bytes(raw) -> Image.Image:
    return Image.open(io.BytesIO(bytes(raw))).convert("RGB")


def _iter_rows(dataset: str):
    patterns = {
        "mathvision": "MathVision/test/*.parquet",
        "ai2d": "AI2D/test/*.parquet",
        "hallusionbench": "HallusionBench/test/*.parquet",
        "realworldqa": "RealWorldQA/test/*.parquet",
        "mmstar": "MMStar/test/*.parquet",
    }
    files = sorted(DATA_ROOT.glob(patterns[dataset]))
    if not files:
        raise FileNotFoundError(patterns[dataset])
    idx = 0
    for file in files:
        pf = pq.ParquetFile(file)
        for batch in pf.iter_batches(batch_size=8):
            for row in batch.to_pylist():
                yield idx, row
                idx += 1


def _image_for(dataset: str, row: dict) -> Image.Image:
    if dataset == "mathvision":
        return _pil_from_bytes(row["decoded_image"]["bytes"])
    if dataset == "mmstar":
        return _pil_from_bytes(row["image"])
    return _pil_from_bytes(row["image"]["bytes"])


# ---------------------------------------------------------------------------
# Prompts copied from the five lmms-eval task definitions.
# ---------------------------------------------------------------------------

def make_prompt(dataset: str, row: dict):
    if dataset == "ai2d":
        choices = row["options"]
        options = [f"{chr(ord('A') + i)}. {choice}"
                   for i, choice in enumerate(choices)]
        return (f"{row['question']}\n" + "\n".join(options)
                + "\nAnswer with the option's letter from the given choices directly.")

    if dataset == "mmstar":
        question = row["question"].strip().replace(" Please answer yes or no.", "")
        return "Question: " + question + "Answer with the option letter only."

    if dataset == "realworldqa":
        return row["question"].strip()

    if dataset == "hallusionbench":
        return row["question"]

    if dataset == "mathvision":
        question = row["question"]
        choices = row.get("options") or []
        options = [chr(ord("A") + i) for i in range(len(choices))]
        choices_str = "\n".join(
            f"{option}. {choice}" for option, choice in zip(options, choices)
        )
        mc_prompt = "\nAnswer the question with the option's letter from the given choices directly."
        prompt = 'Please solve the problem step by step and put your answer in one "\\boxed{}".\n'
        if choices_str:
            prompt += f"{question}\nChoices: {choices_str}" + mc_prompt
        else:
            prompt += question
        return prompt

    raise KeyError(dataset)


# ---------------------------------------------------------------------------
# Answer extraction and scoring.  The exact extractors are from lmms-eval.
# ---------------------------------------------------------------------------

def option_texts_mmstar(doc: dict):
    """lmms-eval MMStar _option_texts, for the conservative fallback only."""
    question = doc.get("question")
    if not isinstance(question, str):
        return {}
    blocks = re.split(r"\b(?:Options|Choices|선택지|옵션):\s*", question)
    if len(blocks) > 2:
        return {}
    block = blocks[-1]
    if block.startswith("A:"):
        parts = re.split(r"(?:^|,\s*|\n)([A-Z]):", block)
    else:
        parts = re.split(r"(?:^|\n)\(([A-Z])\)", block)
    labels, texts = parts[1::2], parts[2::2]
    if "".join(labels) not in ("AB", "ABC", "ABCD") or not all(t.strip() for t in texts):
        return {}
    return dict(zip(labels, texts))


def score_ai2d(row: dict, prediction: str):
    letters = [chr(ord("A") + i) for i in range(len(row["options"]))]
    extracted = MCQ.extract_final_mcq_answer(prediction, letters)
    if not extracted:
        match = re.match(r"^\s*([A-Z])\.", prediction)
        if match and match.group(1) in letters:
            extracted = match.group(1)
    target = chr(ord("A") + int(row["answer"]))
    return extracted, target, float(extracted == target)


def score_mmstar(row: dict, prediction: str):
    letters = ["A", "B", "C", "D"]
    extracted = MCQ.extract_final_mcq_answer(prediction, letters)
    if not extracted:
        extracted = MCQ.extract_mcq_answer(
            prediction, letters, option_texts=option_texts_mmstar(row)
        )
    target = str(row["answer"]).strip().upper()
    return extracted, target, float(extracted == target)


def score_realworldqa(row: dict, prediction: str):
    target = str(row["answer"]).strip()
    if target.upper() in ("A", "B", "C", "D"):
        extracted = MCQ.extract_final_mcq_answer(prediction, ["A", "B", "C", "D"])
        if not extracted:
            extracted = MCQ.extract_mcq_answer(prediction, ["A", "B", "C", "D"])
        return extracted, target.upper(), float(extracted == target.upper())
    extracted = prediction.lower().strip().rstrip(".")
    return extracted, target.lower(), float(extracted == target.lower())


def score_hallusionbench(row: dict, prediction: str):
    stated = YORN.extract_yes_no_answer(prediction)
    if stated:
        extracted = "1" if stated == "yes" else "0"
    else:
        extracted = "1" if "yes" in prediction.lower() else "0"
    target = str(row["gt_answer"]).strip()
    return extracted, target, float(extracted == target)


def score_mathvision(row: dict, prediction: str):
    model_answer = prediction.strip()
    gt_answer = str(row["answer"])
    choices = row.get("options") or []
    gt_answer_value = ""
    if len(choices) > 0 and len(gt_answer) == 1 and "A" <= gt_answer <= "Z":
        pos = ord(gt_answer) - ord("A")
        if 0 <= pos < len(choices):
            gt_answer_value = choices[pos]

    for c in "ABCDE":
        if (model_answer.endswith(f" {c}.")
                or model_answer.endswith(f" ({c}).")
                or model_answer.startswith(f"{c}\n")
                or model_answer.startswith(f"({c})\n")
                or model_answer.startswith(f"({c}) {c}\n")):
            model_answer = c
    if MATH_EVAL.is_number(model_answer.split("is ")[-1].rstrip(".")):
        model_answer = model_answer.split("is ")[-1].rstrip(".")
    if "oxed{" not in model_answer:
        for flag in ["the final answer is", "the answer is", "the correct answer is", "the answer should be"]:
            raw_model_answer = model_answer
            model_answer = model_answer.split(flag)[-1].strip()
            if flag in raw_model_answer:
                model_answer = model_answer.split("\n")[0].split(". ")[0]
            flag = flag.replace("the", "The")
            raw_model_answer = model_answer
            model_answer = model_answer.split(flag)[-1].strip()
            if flag in raw_model_answer:
                model_answer = model_answer.split("\n")[0].split(". ")[0]
    elif model_answer.count("oxed{") > 1:
        model_answer = "\\boxed{" + model_answer.split("oxed{")[-1]

    model_answer = (
        MATH_EVAL.find_math_answer(model_answer)
        .replace("(a)", "a").replace("(b)", "b").replace("(c)", "c")
        .replace("(d)", "d").replace("(e)", "e")
        .replace("{a}", "a").replace("{b}", "b").replace("{c}", "c")
        .replace("{d}", "d").replace("{e}", "e")
        .rstrip(".").lstrip(":").strip()
    )
    correct = MATH_EVAL.is_equal(gt_answer, model_answer) or MATH_EVAL.is_equal(gt_answer_value, model_answer)
    return model_answer, gt_answer, float(correct)


SCORERS = {
    "ai2d": score_ai2d,
    "mmstar": score_mmstar,
    "realworldqa": score_realworldqa,
    "hallusionbench": score_hallusionbench,
    "mathvision": score_mathvision,
}


def _hallusion_metrics(rows: list[dict]) -> dict:
    # Matches lmms-eval's local (non-GPT) HallusionBench aggregation.
    def grouped(key_fields):
        groups = defaultdict(list)
        for r in rows:
            key = tuple(str(r.get(k, "")) for k in key_fields)
            groups[key].append(float(r["score"]))
        return sum(min(v) for v in groups.values()) / len(groups) if groups else 0.0

    a_acc = sum(float(r["score"]) for r in rows) / len(rows) if rows else 0.0
    q_acc = grouped(("category", "subcategory", "set_id", "question_id"))
    f_acc = grouped(("category", "subcategory", "set_id", "figure_id"))
    return {
        "aAcc": round(100 * a_acc, 4),
        "qAcc": round(100 * q_acc, 4),
        "fAcc": round(100 * f_acc, 4),
        "Avg": round(100 * (a_acc + q_acc + f_acc) / 3, 4),
    }


def summarize(dataset: str, rows: list[dict]) -> dict:
    if not rows:
        return {"rows": 0}
    acc = sum(float(r["score"]) for r in rows) / len(rows)
    summary = {
        "rows": len(rows),
        "score_sum": sum(float(r["score"]) for r in rows),
        "accuracy": acc,
        "accuracy_percent": round(100 * acc, 4),
        "truncated": sum(int(bool(r.get("truncated"))) for r in rows),
    }
    if dataset == "hallusionbench":
        summary.update(_hallusion_metrics(rows))
    if dataset == "mmstar":
        by_cat = defaultdict(lambda: [0.0, 0])
        for r in rows:
            by_cat[r.get("category", "unknown")][0] += float(r["score"])
            by_cat[r.get("category", "unknown")][1] += 1
        summary["by_category"] = {
            k: {"accuracy": v[0] / v[1], "n": v[1]} for k, v in sorted(by_cat.items())
        }
    if dataset == "mathvision":
        by_subject = defaultdict(lambda: [0.0, 0])
        for r in rows:
            by_subject[r.get("subject", "unknown")][0] += float(r["score"])
            by_subject[r.get("subject", "unknown")][1] += 1
        summary["by_subject"] = {
            k: {"accuracy": v[0] / v[1], "n": v[1]} for k, v in sorted(by_subject.items())
        }
    return summary


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="ai2d,hallusionbench,realworldqa,mmstar")
    ap.add_argument("--mode", choices=["compressed", "teacher"], default="compressed")
    ap.add_argument("--checkpoint-dir", default="results/k16_8ep_32k")
    ap.add_argument("--ks", default="4,4,4,4")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0, help="per-dataset smoke limit")
    ap.add_argument("--max-new-tokens", type=int, default=0)
    ap.add_argument("--mathvision-max-new-tokens", type=int, default=2048)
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
        tower = build_compressed_visual(
            visual_model(model), args.checkpoint_dir, ks, "first", args.device
        )
        tower.half()
        if hasattr(model, "visual"):
            model.visual = tower
        model.model.visual = tower
        print("compressed tower attached", flush=True)
    else:
        print("teacher mode: original visual tower, no compressed segments", flush=True)
    model.eval()

    defaults = {
        "mathvision": args.mathvision_max_new_tokens,
        "ai2d": 16,
        "hallusionbench": 128,
        "realworldqa": 16,
        "mmstar": 16,
    }
    for dataset in datasets:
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
        max_new = args.max_new_tokens or defaults[dataset]
        try:
            for idx, row in _iter_rows(dataset):
                if args.limit and idx >= args.limit:
                    break
                key = f"{dataset}:{idx}"
                if key in done:
                    continue
                image = _image_for(dataset, row)
                prompt = make_prompt(dataset, row)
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
                extracted, target, score = SCORERS[dataset](row, raw_answer)
                rec = {
                    "key": key,
                    "dataset": dataset,
                    "row_index": idx,
                    "prediction": raw_answer,
                    "prediction_clean": clean_answer(raw_answer),
                    "extracted": extracted,
                    "target": target,
                    "score": float(score),
                    "generated_tokens": int(new_tokens.numel()),
                    "truncated": bool(new_tokens.numel() >= max_new),
                    "seconds": round(time.time() - t0, 3),
                }
                if dataset == "mathvision":
                    rec.update({"id": row.get("id"), "subject": row.get("subject"),
                                "level": row.get("level")})
                elif dataset == "mmstar":
                    rec.update({"category": row.get("category"),
                                "l2_category": row.get("l2_category"),
                                "index": row.get("index")})
                elif dataset == "hallusionbench":
                    rec.update({
                        "category": row.get("category"),
                        "subcategory": row.get("subcategory"),
                        "set_id": row.get("set_id"),
                        "figure_id": row.get("figure_id"),
                        "question_id": row.get("question_id"),
                        "gt_answer_details": row.get("gt_answer_details"),
                    })
                elif dataset == "realworldqa":
                    rec.update({"image_path": row.get("image_path")})
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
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
            rows = rows[:args.limit]
        summary = summarize(dataset, rows)
        summary.update({"mode": args.mode,
                        "checkpoint_dir": args.checkpoint_dir if args.mode == "compressed" else None,
                        "ks": ks, "max_new_tokens": max_new,
                        "elapsed_seconds": round(time.time() - start, 2)})
        (out_dir / f"{dataset}_metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(dataset, "done", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
