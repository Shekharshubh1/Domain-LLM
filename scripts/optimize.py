from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from domain_llm.config import load_config, resolve_path
from domain_llm.training import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune LoRA rank and learning rate with Optuna.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--study-name", default="flowdesk-qlora")
    args = parser.parse_args()
    if args.n_trials < 1 or args.max_steps < 1:
        parser.error("--n-trials and --max-steps must be positive integers.")

    base_config, project_root = load_config(args.config)
    trials_dir = resolve_path("outputs/optuna/trials", project_root)
    trials_dir.mkdir(parents=True, exist_ok=True)

    def objective(trial: optuna.Trial) -> float:
        rank = trial.suggest_categorical("lora_r", [4, 8, 16, 32])
        learning_rate = trial.suggest_float("learning_rate", 5e-5, 5e-4, log=True)
        config = replace(
            base_config,
            lora_r=rank,
            lora_alpha=rank * 2,
            learning_rate=learning_rate,
            max_steps=args.max_steps,
            output_dir=str(trials_dir / f"trial-{trial.number:03d}"),
        )
        metrics = train(config, project_root)
        if "eval_loss" not in metrics:
            raise RuntimeError("Trainer did not return eval_loss; Optuna cannot rank this trial.")
        return metrics["eval_loss"]

    study = optuna.create_study(direction="minimize", study_name=args.study_name)
    study.optimize(objective, n_trials=args.n_trials, gc_after_trial=True)

    best_config = replace(
        base_config,
        lora_r=int(study.best_params["lora_r"]),
        lora_alpha=int(study.best_params["lora_r"]) * 2,
        learning_rate=float(study.best_params["learning_rate"]),
        max_steps=-1,
        output_dir="outputs/flowdesk-qlora-optimized",
    )
    result_dir = resolve_path("outputs/optuna", project_root)
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "best_config.json").write_text(json.dumps(asdict(best_config), indent=2), encoding="utf-8")
    trial_rows = [
        {"number": trial.number, "state": trial.state.name, "value": trial.value, "params": trial.params}
        for trial in study.trials
    ]
    (result_dir / "trials.json").write_text(json.dumps(trial_rows, indent=2), encoding="utf-8")
    print(f"Best validation loss: {study.best_value:.4f}")
    print(f"Best parameters: {study.best_params}")
    print(f"Saved best configuration: {result_dir / 'best_config.json'}")
    print("Use the values from best_config.json in configs/default.yaml, then run scripts/train.py.")


if __name__ == "__main__":
    main()
