from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from domain_llm.config import load_config, resolve_path
from domain_llm.runtime import generate_answer, load_inference_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the fine-tuned FlowDesk support assistant.")
    parser.add_argument("question")
    parser.add_argument("--context", default="")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--adapter-dir", help="Defaults to output_dir from the config.")
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()

    config, project_root = load_config(args.config)
    adapter_dir = None if args.base_only else resolve_path(args.adapter_dir or config.output_dir, project_root)
    model, tokenizer = load_inference_model(config, adapter_dir)
    sample = {"instruction": args.question, "input": args.context, "output": ""}
    torch.cuda.synchronize()
    started = time.perf_counter()
    answer, count = generate_answer(model, tokenizer, sample, args.max_new_tokens)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    print(answer)
    print(f"\n{count} generated tokens in {elapsed:.2f}s ({count / elapsed:.1f} tokens/s)")


if __name__ == "__main__":
    main()
