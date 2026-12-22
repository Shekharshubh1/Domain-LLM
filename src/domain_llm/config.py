from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    train_file: str = "data/train.jsonl"
    eval_file: str = "data/validation.jsonl"
    output_dir: str = "outputs/flowdesk-qlora"
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    max_steps: int = -1
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    max_length: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    logging_steps: int = 10
    seed: int = 42


def load_config(path: str | Path) -> tuple[TrainingConfig, Path]:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw: Any = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("The YAML config must contain a mapping of setting names to values.")

    allowed = {field.name for field in fields(TrainingConfig)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown config setting(s): {', '.join(unknown)}")

    project_root = config_path.parent.parent
    return TrainingConfig(**raw), project_root


def resolve_path(value: str, project_root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()
