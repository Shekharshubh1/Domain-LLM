from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from domain_llm.config import load_config
from domain_llm.training import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a domain QA model with 4-bit QLoRA.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model-name")
    parser.add_argument("--output-dir")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()

    config, project_root = load_config(args.config)
    updates = {
        key: value
        for key, value in {
            "model_name": args.model_name,
            "output_dir": args.output_dir,
            "learning_rate": args.learning_rate,
            "max_steps": args.max_steps,
        }.items()
        if value is not None
    }
    config = replace(config, **updates)
    metrics = train(config, project_root)
    print("Training complete. Validation metrics:")
    for name, value in sorted(metrics.items()):
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()
