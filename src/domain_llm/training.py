from __future__ import annotations

import inspect
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from .config import TrainingConfig, resolve_path
from .data import load_jsonl, to_sft_rows


def _accepted_kwargs(callable_obj: Any, values: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(callable_obj).parameters
    return {key: value for key, value in values.items() if key in parameters}


def _require_cuda() -> tuple[torch.dtype, int]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA training requires an NVIDIA CUDA GPU with bitsandbytes support. "
            "Install a CUDA-enabled PyTorch build and the matching bitsandbytes package."
        )
    device_index = torch.cuda.current_device()
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return compute_dtype, device_index


def train(config: TrainingConfig, project_root: Path) -> dict[str, float]:
    compute_dtype, device_index = _require_cuda()
    train_path = resolve_path(config.train_file, project_root)
    eval_path = resolve_path(config.eval_file, project_root)
    output_path = resolve_path(config.output_dir, project_root)
    output_path.mkdir(parents=True, exist_ok=True)

    training_examples = load_jsonl(train_path)
    eval_examples = load_jsonl(eval_path)
    train_dataset = Dataset.from_list(to_sft_rows(training_examples))
    eval_dataset = Dataset.from_list(to_sft_rows(eval_examples))

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=quantization,
        torch_dtype=compute_dtype,
        device_map={"": device_index},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args_values: dict[str, Any] = {
        "output_dir": str(output_path),
        "run_name": output_path.name,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.num_train_epochs,
        "max_steps": config.max_steps,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "warmup_ratio": config.warmup_ratio,
        "weight_decay": config.weight_decay,
        "logging_steps": config.logging_steps,
        "save_strategy": "epoch",
        "eval_strategy": "epoch",
        "evaluation_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
        "bf16": compute_dtype == torch.bfloat16,
        "fp16": compute_dtype == torch.float16,
        "optim": "paged_adamw_8bit",
        "seed": config.seed,
        "max_length": config.max_length,
        "max_seq_length": config.max_length,
        "packing": False,
        "completion_only_loss": True,
    }
    args = SFTConfig(**_accepted_kwargs(SFTConfig, training_args_values))

    trainer_values: dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "peft_config": lora,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
    }
    trainer = SFTTrainer(**_accepted_kwargs(SFTTrainer.__init__, trainer_values))

    torch.cuda.reset_peak_memory_stats(device_index)
    start = time.perf_counter()
    result = trainer.train()
    training_seconds = time.perf_counter() - start
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(output_path)
    evaluation = trainer.evaluate()

    summary: dict[str, Any] = {
        "model_name": config.model_name,
        "train_examples": len(training_examples),
        "validation_examples": len(eval_examples),
        "training_seconds": round(training_seconds, 2),
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_reserved(device_index) / (1024**2), 1),
        "train_metrics": result.metrics,
        "eval_metrics": evaluation,
        "config": asdict(config),
    }
    (output_path / "training_summary.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8"
    )
    return {key: float(value) for key, value in evaluation.items() if isinstance(value, (int, float))}
