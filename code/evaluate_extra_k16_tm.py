#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the main-set tasks HRBench4K, VStarBench, MMBench and MMMU.

Data are the VLMEvalKit TSV files; images are stored as base64 in the TSV.
POPE is supported as an optional side branch but is excluded from the main
9-benchmark protocol. Prompts and answer extraction follow lmms-eval.
"""
from __future__ import annotations

import argparse
import ast
import base64
import csv
import io
import json
import math
import re
import time
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Base64 image fields are much larger than Python's default CSV field limit.
csv.field_size_limit(10**9)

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
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MCQ = _load_module(
    "lmms_mcq_extract",
    LMMS_EVAL_ROOT / "lmms_eval" / "tasks" / "_task_utils" / "mcq_extract.py",
)
YORN = _load_module(
    "lmms_yes_no_extract",
    LMMS_EVAL_ROOT / "lmms_eval" / "tasks" / "_task_utils" / "yes_no_extract.py",
)

FILES = {
    "pope": ("POPE/POPE.tsv", 128),
    "hrbench4k": ("HRBench4K/hr_bench_4k.tsv", 16),
    "vstar": ("VStarBench/VStarBench.tsv", 16),
    "mmbench": ("MMBench/MMBench_DEV_EN_V11.tsv", 16),
    "mmmu": ("MMMU/MMMU_DEV_VAL.tsv", 64),
}


def iter_tsv(dataset: str):
    path = DATA_ROOT / FILES[dataset][0]
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for idx, row in enumerate(reader):
            yield idx, row


def build_mmbench_image_map() -> dict:
    """MMBench TSV uses short image references to earlier row indexes."""
    raw = {str(row["index"]): str(row["image"]) for _, row in iter_tsv("mmbench")}
    resolved = {}
    for key, value in raw.items():
        seen = set()
        while len(value.strip()) <= 64 and value in raw and value not in seen:
            seen.add(value)
            value = raw[value]
        resolved[key] = value
    return resolved


def _decode_image(value: str) -> Image.Image:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("empty image string")
    value = value.strip()
    if value.startswith("data:"):
        value = value.split(",", 1)[1]
    # CSV fields from VLMEvalKit can carry line breaks / missing padding.
    value = "".join(value.split())
    value += "=" * (-len(value) % 4)
    try:
        raw = base64.b64decode(value)
    except Exception:
        raw = base64.urlsafe_b64decode(value)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def images_for(dataset: str, row: dict, mmbench_map: dict | None = None) -> list[Image.Image]:
    if dataset == "mmmu":
        value = row.get("image", "")
        if not value:
            return []
        try:
            vals = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            vals = [value]
        if isinstance(vals, str):
            vals = [vals]
        vals = [v for v in vals if isinstance(v, str) and v]
        return [_decode_image(v) for v in vals]
    value = str(row["image"])
    if dataset == "mmbench" and mmbench_map is not None and len(value.strip()) <= 64:
        value = mmbench_map.get(str(row["index"]), value)
    return [_decode_image(value)]


def _nonempty(value) -> bool:
    return value is not None and str(value).strip() not in ("", "nan", "NaN", "None")


def _options_from(row: dict, letters: str = "ABCDEFGHI") -> dict[str, str]:
    out = {}
    for c in letters:
        if c in row and _nonempty(row[c]):
            out[c] = str(row[c]).strip()
    return out


def _options_text(options: dict[str, str]) -> str:
    return "\n".join(f"{k}. {v}" for k, v in options.items())


def make_prompt(dataset: str, row: dict) -> str:
    if dataset == "pope":
        return row["question"].strip() + "\nAnswer the question using a single word or phrase."

    if dataset == "hrbench4k":
        q = row["question"].strip()
        opts = _options_from(row, "ABCD")
        return f"{q}\n" + "".join(f"{c}. {opts[c]}\n" for c in opts) + "Answer the option letter directly."

    if dataset == "vstar":
        q = row["question"].strip()
        opts = _options_from(row, "ABCD")
        return (f"{q}\n" + "\n".join(f"{c}. {opts[c]}" for c in opts)
                + "\nAnswer with the option's letter from the given choices directly.")

    if dataset == "mmbench":
        opts = _options_from(row, "ABCDE")
        opts_prompt = "There are several options:\n"
        for c, v in opts.items():
            opts_prompt += f"{c}. {v}\n"
        opts_prompt = opts_prompt.rstrip("\n")
        hint = row.get("hint", "")
        if _nonempty(hint):
            q = f"{hint} {row['question']} {opts_prompt}"
        else:
            q = f"{row['question']} {opts_prompt}"
        return q + "\nAnswer with the option's letter from the given choices directly."

    if dataset == "mmmu":
        opts = _options_from(row, "ABCDEFGHI")
        opts_text = _options_text(opts)
        pre = "Question: "
        post = ("Answer with the option letter only." if row.get("question_type") == "multiple-choice"
                else "Please select the correct answer from the options above.")
        return f"{pre}{row['question']}\nOptions:\n{opts_text}\n{post}"

    raise KeyError(dataset)


def _choice_letter(prediction: str, letters: list[str]) -> str | None:
    ans = MCQ.extract_final_mcq_answer(prediction, letters)
    if not ans:
        ans = MCQ.extract_mcq_answer(prediction, letters)
    return ans if ans in letters else None


def score_pope(row: dict, pred: str):
    stated = YORN.extract_yes_no_answer(pred)
    extracted = stated if stated else pred.lower().strip()
    target = str(row["answer"]).lower().strip()
    return extracted, target, float(extracted == target)


def score_choice(row: dict, pred: str, letters: list[str], target_key: str = "answer"):
    extracted = _choice_letter(pred, letters)
    target = str(row[target_key]).strip().upper()
    return extracted, target, float(extracted == target)


def _last_spaced_letter(response: str, choice: str) -> int:
    return max((m.start() for m in re.finditer(rf"(?<![A-Za-z]){choice} ", response)), default=-1)


def parse_mmmu_mcq(response: str, all_choices: list[str], index2ans: dict[str, str]) -> str:
    final = MCQ.extract_final_mcq_answer(response, all_choices)
    if final:
        return final
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "
    candidates = []
    ans_with_brack = False
    ans_with_period = False
    for c in all_choices:
        if f"({c})" in response:
            candidates.append(c)
            ans_with_brack = True
    if not candidates:
        for c in all_choices:
            if _last_spaced_letter(response, c) != -1:
                candidates.append(c)
    if not candidates:
        for c in all_choices:
            if f"{c}." in response:
                candidates.append(c)
                ans_with_period = True
    if not candidates and len(response.split()) > 5:
        for c, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(c)
    if not candidates:
        return ""
    if len(candidates) == 1:
        return candidates[0]
    starts = []
    for c in candidates:
        if ans_with_brack:
            starts.append(response.rfind(f"({c})"))
        elif ans_with_period:
            starts.append(response.rfind(f"{c}."))
        else:
            starts.append(_last_spaced_letter(response, c))
    return candidates[int(np.argmax(starts))]


def _check_is_number(s: str) -> bool:
    try:
        float(s.replace(",", ""))
        return True
    except ValueError:
        return False


def _normalize_str(s: str) -> list:
    s = s.strip()
    if _check_is_number(s):
        return [round(float(s.replace(",", "")), 2)]
    s = s.lower()
    if len(s) == 1:
        return [" " + s, s + " "]
    return [s]


def _extract_numbers(s: str) -> list[str]:
    patterns = [
        r"-?\b\d{1,3}(?:,\d{3})+\b",
        r"-?\d+(?:\.\d+)?[eE][+-]?\d+",
        r"-?(?:\d+\.\d+|\.\d+|\d+\b)(?![eE][+-]?\d+)(?![,\d])",
    ]
    out = []
    for p in patterns:
        out.extend(re.findall(p, s))
    return out


def parse_open_response(response: str) -> list:
    response = response.strip().strip(".").lower()
    sub = re.split(r"\.\s(?=[A-Z])|\n", response)
    indicators = ["could be ", "so ", "is ", "thus ", "therefore ", "final ", "answer ", "result "]
    keys = []
    for idx, resp in enumerate(sub):
        ind = list(indicators)
        if idx == len(sub) - 1:
            ind.extend(["="])
        shortest = None
        for marker in ind:
            if marker in resp:
                cand = resp.split(marker)[-1].strip()
                if not shortest or len(cand) < len(shortest):
                    shortest = cand
        if shortest and shortest not in [":", ",", ".", "!", "?", ";", "'"]:
            keys.append(shortest)
    if not keys:
        keys = [response]
    pred = keys.copy()
    for k in keys:
        pred.extend(_extract_numbers(k))
    out = []
    for p in pred:
        out.extend(_normalize_str(str(p)))
    return list(set(out))


def score_mmmu(row: dict, pred: str):
    question_type = str(row.get("question_type", "")).strip()
    target = row.get("answer")
    if question_type == "multiple-choice":
        opts = _options_from(row, "ABCDEFGHI")
        letters = list(opts.keys())
        index2ans = opts
        extracted = parse_mmmu_mcq(pred, letters, index2ans)
        target = str(target).strip().upper()
        return extracted, target, float(extracted == target)
    # Open-ended scoring, following the MMMU official normalisation.
    if isinstance(target, str) and target.startswith("[") and target.endswith("]"):
        try:
            target = ast.literal_eval(target)
        except (ValueError, SyntaxError):
            pass
    gold_norm = []
    if isinstance(target, list):
        for a in target:
            gold_norm.extend(_normalize_str(str(a)))
    else:
        gold_norm = _normalize_str(str(target))
    parsed = parse_open_response(pred)
    total_list = [p for p in parsed] if isinstance(parsed, list) else [parsed]
    score = 0.0
    for p in total_list:
        if isinstance(p, str):
            if any(isinstance(g, str) and g in p for g in gold_norm):
                score = 1.0
        elif p in gold_norm:
            score = 1.0
        if score:
            break
    return parsed, str(target), score


SCORERS = {
    "pope": lambda r, p: score_pope(r, p),
    "hrbench4k": lambda r, p: score_choice(r, p, list("ABCD")),
    "vstar": lambda r, p: score_choice(r, p, list("ABCD"), "answer"),
    "mmbench": lambda r, p: score_choice(r, p, list("ABCDE")),
    "mmmu": lambda r, p: score_mmmu(r, p),
}


def build_prompt_inputs_multi(processor, images: list[Image.Image], prompt: str, device):
    if not images:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], padding=True, return_tensors="pt")
    else:
        messages = [{"role": "user", "content": [{"type": "image"} for _ in images]
                     + [{"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
    for k, v in list(inputs.items()):
        if torch.is_tensor(v):
            inputs[k] = v.to(device)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.float16)
    return inputs


def summarize(dataset: str, rows: list[dict]) -> dict:
    if not rows:
        return {"rows": 0}
    acc = sum(float(r["score"]) for r in rows) / len(rows)
    out = {
        "rows": len(rows),
        "score_sum": sum(float(r["score"]) for r in rows),
        "accuracy": acc,
        "accuracy_percent": round(100 * acc, 4),
        "truncated": sum(int(bool(r.get("truncated"))) for r in rows),
    }
    if dataset == "pope":
        out["yes_ratio"] = sum(1 for r in rows if r.get("extracted") == "yes") / len(rows)
        out["by_category"] = _by(rows, "category")
    elif dataset == "hrbench4k":
        out["by_cycle_category"] = _by(rows, "cycle_category")
        out["by_category"] = _by(rows, "category")
    elif dataset == "vstar":
        out["by_category"] = _by(rows, "category")
    elif dataset == "mmbench":
        out["by_category"] = _by(rows, "category")
        out["by_l2_category"] = _by(rows, "l2_category")
    elif dataset == "mmmu":
        out["by_question_type"] = _by(rows, "question_type")
        out["by_category"] = _by(rows, "category")
    return out


def _by(rows, key):
    groups = defaultdict(lambda: [0.0, 0])
    for r in rows:
        k = str(r.get(key, "unknown"))
        groups[k][0] += float(r["score"])
        groups[k][1] += 1
    return {k: {"accuracy": v[0] / v[1], "n": v[1]} for k, v in sorted(groups.items())}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hrbench4k,vstar,mmbench,mmmu")
    ap.add_argument("--mode", choices=["compressed", "teacher"], default="compressed")
    ap.add_argument("--checkpoint-dir", default="results/k16_8ep_32k")
    ap.add_argument("--ks", default="4,4,4,4")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--max-new-tokens", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]
    ks = [int(x) for x in args.ks.split(",")]
    processor = load_processor(MODEL_DIR)
    model = load_teacher(MODEL_DIR, device=args.device)
    if args.mode == "compressed":
        tower = build_compressed_visual(visual_model(model), args.checkpoint_dir, ks, "first", args.device)
        tower.half()
        if hasattr(model, "visual"):
            model.visual = tower
        model.model.visual = tower
    else:
        print("teacher mode: original visual tower, no compressed segments", flush=True)
    model.eval()
    if args.mode == "compressed":
        print("compressed v3 K=16 tower attached on", args.device, flush=True)

    for dataset in datasets:
        mmbench_map = build_mmbench_image_map() if dataset == "mmbench" else None
        out_jsonl = out_dir / f"{dataset}_predictions.jsonl"
        done = set()
        if out_jsonl.exists():
            with out_jsonl.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        done.add(json.loads(line)["key"])
        fout = out_jsonl.open("a", encoding="utf-8")
        max_new = args.max_new_tokens or FILES[dataset][1]
        processed = 0
        start = time.time()
        try:
            for idx, row in iter_tsv(dataset):
                if args.limit and idx >= args.limit:
                    break
                key = f"{dataset}:{idx}"
                if key in done:
                    continue
                images = images_for(dataset, row, mmbench_map)
                prompt = make_prompt(dataset, row)
                inputs = build_prompt_inputs_multi(processor, images, prompt, args.device)
                t0 = time.time()
                with torch.inference_mode():
                    gen = model.generate(
                        **inputs,
                        max_new_tokens=max_new,
                        do_sample=False,
                        return_dict_in_generate=True,
                        output_scores=False,
                    )
                torch.cuda.synchronize()
                plen = inputs["input_ids"].shape[1]
                new_tokens = gen.sequences[0, plen:]
                raw = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
                extracted, target, score = SCORERS[dataset](row, raw)
                rec = {
                    "key": key,
                    "dataset": dataset,
                    "row_index": idx,
                    "prediction": raw,
                    "prediction_clean": clean_answer(raw),
                    "extracted": extracted,
                    "target": target,
                    "score": float(score),
                    "generated_tokens": int(new_tokens.numel()),
                    "truncated": bool(new_tokens.numel() >= max_new),
                    "seconds": round(time.time() - t0, 3),
                }
                if dataset == "pope":
                    rec.update({"category": row.get("category"), "index": row.get("index")})
                elif dataset == "hrbench4k":
                    rec.update({"category": row.get("category"),
                                "cycle_category": row.get("cycle_category"),
                                "index": row.get("index")})
                elif dataset == "vstar":
                    rec.update({"category": row.get("category"),
                                "question_id": row.get("question_id")})
                elif dataset == "mmbench":
                    rec.update({"category": row.get("category"),
                                "l2_category": row.get("l2-category"),
                                "index": row.get("index")})
                elif dataset == "mmmu":
                    rec.update({"id": row.get("id"), "category": row.get("category"),
                                "l2_category": row.get("l2-category"),
                                "subfield": row.get("subfield"),
                                "question_type": row.get("question_type")})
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
