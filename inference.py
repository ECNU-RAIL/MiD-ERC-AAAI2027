"""MiD-ERC direct-label inference with BF16 autocast and zero-vector left padding.
The generation core is extracted from the validated IEMOCAP Stage-1 script."""

from __future__ import annotations
import argparse
import csv
import gc
import json
import os
import re
import sys
from pathlib import Path
import numpy as np
import torch
import torch.backends.cudnn as cudnn

MID_ROOT = os.path.dirname(os.path.abspath(__file__))
if MID_ROOT not in sys.path:
    sys.path.insert(0, MID_ROOT)
from myMiD.inference_utils import (
    build_feature_batch_many,
    normalize_prediction,
    replace_multimodal_tokens,
)
from myMiD.inference_loader import atomic_json, load_model_and_dataset

LABELS = []
LABEL_TOKEN_RE = re.compile(
    "(?:^|\\s)(happy|sad|neutral|angry|excited|frustrated)(?:$|\\s|[.!?,;:#])", re.I
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cfg-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--inference-dtype", choices=["float16", "bfloat16"], default="bfloat16"
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--annotation-json", default=None)
    parser.add_argument(
        "--dataset-split", choices=["train", "val", "test"], default="test"
    )
    parser.add_argument("--context-annotation-json", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20260927)
    return parser.parse_args()


def setup_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def candidate_token_info(tokenizer):
    result = {}
    for label in LABELS:
        token_ids = tokenizer(label + "###", add_special_tokens=False).input_ids
        if not token_ids:
            raise RuntimeError(f"No tokenization for label {label}")
        result[label] = {
            "token_id": int(token_ids[0]),
            "token_text": tokenizer.decode([token_ids[0]], add_special_tokens=False),
        }
    return result


def clean_generation(raw, tokenizer):
    raw = raw.split("###", 1)[0]
    for marker in ("<|im_end|>", "<|endoftext|>"):
        raw = raw.replace(marker, "")
    return raw.strip()


def parse_direct_answer(raw, labels):
    match = LABEL_TOKEN_RE.search(raw)
    if match:
        return match.group(1).lower()
    return normalize_prediction(raw, labels)


def metric(rows):
    valid = [row for row in rows if row.get("answer") in LABELS]
    golds = [row["gold"] for row in valid]
    preds = [row["answer"] for row in valid]
    accuracy = (
        sum((g == p for (g, p) in zip(golds, preds))) / len(valid) if valid else 0.0
    )
    weighted_f1 = 0.0
    for label in LABELS:
        tp = sum((g == label and p == label for (g, p) in zip(golds, preds)))
        fp = sum((g != label and p == label for (g, p) in zip(golds, preds)))
        fn = sum((g == label and p != label for (g, p) in zip(golds, preds)))
        support = sum((g == label for g in golds))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        weighted_f1 += support / len(valid) * f1 if valid else 0.0
    return {
        "count": len(rows),
        "valid_answer_count": len(valid),
        "empty_count": len(rows) - len(valid),
        "accuracy": accuracy,
        "weighted_f1": weighted_f1,
    }


def save_outputs(output_json, output_csv, metadata, rows):
    rows = sorted(rows, key=lambda row: row["index"])
    payload = dict(metadata)
    payload["completed_count"] = len(rows)
    payload["metrics"] = metric(rows)
    payload["rows"] = rows
    atomic_json(str(output_json), payload)
    fields = [
        "index",
        "sample_id",
        "gold",
        "raw_output",
        "parsed_answer",
        "answer",
        "answer_source",
        "correct",
        "top1_label",
        "top1_prob",
        "ranking",
        *[f"first_token_prob_{label}" for label in LABELS],
    ]
    temp = str(output_csv) + ".tmp"
    with open(temp, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    os.replace(temp, output_csv)


@torch.inference_mode()
def infer_batch(model, dataset, samples, device, dtype, token_info, max_new_tokens):
    feature_batch = build_feature_batch_many(dataset, samples, device)
    feature_batch["label_ids"] = torch.full(
        (len(samples),), -1, device=device, dtype=torch.long
    )
    with model.maybe_autocast(dtype=dtype):
        (text_llms, frame_llms, audio_llms, multi_llms) = (
            model.encode_precomputed_features(feature_batch)
        )
    features = {
        "text": text_llms,
        "frame": frame_llms,
        "audio": audio_llms,
        "multi": multi_llms,
        "symbol": getattr(model, "_symbol_llms", None),
        "relation": getattr(model, "_relation_llms", None),
    }
    tokenizer = model.llama_tokenizer
    embedded_prompts = []
    for index, sample in enumerate(samples):
        prompt = dataset.replace_token_for_multimodal(dataset.build_prompt(sample))
        input_ids = dataset.to_token_ids(prompt, dataset.max_length).to(device)
        sample_features = {
            key: value[index : index + 1] if isinstance(value, torch.Tensor) else value
            for (key, value) in features.items()
        }
        embedded_prompts.append(
            replace_multimodal_tokens(tokenizer, model, input_ids, sample_features)
        )
    max_prompt_length = max((item.size(0) for item in embedded_prompts))
    hidden_size = embedded_prompts[0].size(-1)
    input_embeds = embedded_prompts[0].new_zeros(
        (len(samples), max_prompt_length, hidden_size)
    )
    attention_mask = torch.zeros(
        (len(samples), max_prompt_length), device=device, dtype=torch.long
    )
    for index, embedded in enumerate(embedded_prompts):
        start = max_prompt_length - embedded.size(0)
        input_embeds[index, start:] = embedded
        attention_mask[index, start:] = 1
    with model.maybe_autocast(dtype=dtype):
        generation = model.llama_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
    first_scores = generation.scores[0].float()
    first_probs = torch.softmax(first_scores, dim=-1)
    results = []
    for index, sample in enumerate(samples):
        raw = clean_generation(
            tokenizer.decode(generation.sequences[index], add_special_tokens=False),
            tokenizer,
        )
        parsed = parse_direct_answer(raw, LABELS)
        ranking = sorted(
            [
                {
                    "label": label,
                    "prob": float(first_probs[index, info["token_id"]].item()),
                    "token_id": info["token_id"],
                    "token_text": info["token_text"],
                }
                for (label, info) in token_info.items()
            ],
            key=lambda item: item["prob"],
            reverse=True,
        )
        top1 = ranking[0]
        answer = parsed if parsed in LABELS else top1["label"]
        results.append(
            {
                "raw_output": raw,
                "parsed_answer": parsed if parsed in LABELS else "",
                "answer": answer,
                "answer_source": "parsed_generation"
                if parsed in LABELS
                else "first_token_probability",
                "top1_label": top1["label"],
                "top1_prob": top1["prob"],
                "ranking": json.dumps(ranking, ensure_ascii=False),
                **{
                    f"first_token_prob_{item['label']}": item["prob"]
                    for item in ranking
                },
            }
        )
    return results


def main():
    global LABELS, LABEL_TOKEN_RE
    args = parse_args()
    setup_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if (
        args.inference_dtype == "bfloat16"
        and device.type == "cuda"
        and (not torch.cuda.is_bf16_supported())
    ):
        raise RuntimeError("BF16 is not supported by the current GPU")
    dtype = torch.bfloat16 if args.inference_dtype == "bfloat16" else torch.float16
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = output_dir / "predictions.json"
    output_csv = output_dir / "predictions.csv"
    (model, dataset) = load_model_and_dataset(
        args.cfg_path,
        args.checkpoint,
        device,
        args.inference_dtype,
        annotation_path=args.annotation_json,
        split=args.dataset_split,
        context_annotation_path=args.context_annotation_json,
    )
    LABELS = list(dataset.label_names)
    LABEL_TOKEN_RE = re.compile(
        "(?:^|\\s)(" + "|".join(map(re.escape, LABELS)) + ")(?:$|\\s|[.!?,;:#])", re.I
    )
    token_info = candidate_token_info(model.llama_tokenizer)
    samples = dataset.annotation
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    previous = {}
    if args.resume and output_json.exists():
        with open(output_json, "r", encoding="utf-8") as handle:
            previous = {
                row["sample_id"]: row for row in json.load(handle).get("rows", [])
            }
    metadata = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "cfg_path": os.path.abspath(args.cfg_path),
        "prompt": "original InstructERC/MiD direct-label prompt",
        "inference_dtype": args.inference_dtype,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "gold_label_injection": False,
        "label_order": LABELS,
        "token_info": token_info,
        "selected_count": len(samples),
    }
    print(
        f"Stage-1 prompt test: {len(samples)} samples; already_done={len(previous)}; checkpoint={Path(args.checkpoint).name}",
        flush=True,
    )
    pending = [sample for sample in samples if sample["sample_id"] not in previous]
    rows = list(previous.values())
    try:
        for start in range(0, len(pending), max(args.batch_size, 1)):
            batch = pending[start : start + max(args.batch_size, 1)]
            results = infer_batch(
                model, dataset, batch, device, dtype, token_info, args.max_new_tokens
            )
            for offset, (sample, result) in enumerate(zip(batch, results)):
                gold = str(sample.get("target", "")).lower()
                row = {
                    "index": dataset.annotation.index(sample),
                    "sample_id": sample["sample_id"],
                    "gold": gold,
                    "correct": int(result["answer"] == gold),
                    **result,
                }
                rows.append(row)
                previous[sample["sample_id"]] = row
                save_outputs(output_json, output_csv, metadata, rows)
                print(
                    f"[{len(previous)}/{len(samples)}] {sample['sample_id']} gold={gold} answer={result['answer']} source={result['answer_source']} correct={row['correct']} top1={result['top1_label']}:{result['top1_prob']:.6f}",
                    flush=True,
                )
    finally:
        save_outputs(output_json, output_csv, metadata, rows)
        del model
        del dataset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(json.dumps(metric(rows), ensure_ascii=False, indent=2), flush=True)
    print(f"JSON: {output_json}", flush=True)
    print(f"CSV: {output_csv}", flush=True)


if __name__ == "__main__":
    main()
