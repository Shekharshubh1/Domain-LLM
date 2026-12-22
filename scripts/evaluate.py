from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from domain_llm.config import load_config, resolve_path
from domain_llm.data import load_jsonl
from domain_llm.metrics import score_pair
from domain_llm.runtime import generate_answer, load_inference_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate answer quality and generation speed.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", default="data/test.jsonl")
    parser.add_argument("--adapter-dir", help="Defaults to output_dir from the config.")
    parser.add_argument("--base-only", action="store_true", help="Evaluate the base model without an adapter.")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--report", help="Defaults to outputs/evaluation.json.")
    args = parser.parse_args()

    config, project_root = load_config(args.config)
    adapter_dir = None if args.base_only else resolve_path(args.adapter_dir or config.output_dir, project_root)
    dataset_path = resolve_path(args.data, project_root)
    examples = load_jsonl(dataset_path)
    if args.max_samples is not None:
        if args.max_samples < 1:
            parser.error("--max-samples must be positive.")
        examples = examples[: args.max_samples]
    if not examples:
        raise ValueError("No examples selected for evaluation.")

    model, tokenizer = load_inference_model(config, adapter_dir)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    timings = []
    total_new_tokens = 0
    for index, example in enumerate(examples, start=1):
        torch.cuda.synchronize()
        started = time.perf_counter()
        prediction, new_tokens = generate_answer(model, tokenizer, example, args.max_new_tokens)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        timings.append(elapsed)
        total_new_tokens += new_tokens
        rows.append(
            {
                "example": index,
                "instruction": example["instruction"],
                "reference": example["output"],
                "prediction": prediction,
                **score_pair(prediction, example["output"]),
                "latency_ms": round(elapsed * 1000, 1),
                "generated_tokens": new_tokens,
            }
        )
        print(f"Evaluated {index}/{len(examples)}", end="\r", flush=True)
    print()

    metric_names = ("exact_match", "token_f1", "rouge_l")
    report = {
        "model_name": config.model_name,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "dataset": str(dataset_path),
        "examples": len(rows),
        "metrics": {name: sum(row[name] for row in rows) / len(rows) for name in metric_names},
        "mean_latency_ms": sum(timings) / len(timings) * 1000,
        "generated_tokens_per_second": total_new_tokens / sum(timings) if sum(timings) else 0.0,
        "peak_gpu_memory_mib": torch.cuda.max_memory_reserved() / (1024**2),
        "results": rows,
    }
    report_path = (
        resolve_path(args.report, project_root)
        if args.report
        else project_root / "outputs" / ("evaluation_base.json" if args.base_only else "evaluation.json")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
