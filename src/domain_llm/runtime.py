from __future__ import annotations

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .config import TrainingConfig
from .data import SYSTEM_PROMPT, user_message


def load_inference_model(config: TrainingConfig, adapter_dir: Path | None = None):
    if not torch.cuda.is_available():
        raise RuntimeError("4-bit bitsandbytes inference requires a CUDA-enabled NVIDIA GPU.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )

    tokenizer_source = (
        str(adapter_dir)
        if adapter_dir is not None and (adapter_dir / "tokenizer_config.json").exists()
        else config.model_name
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=quantization,
        torch_dtype=dtype,
        device_map={"": torch.cuda.current_device()},
    )
    if adapter_dir is not None:
        adapter_config = adapter_dir / "adapter_config.json"
        if not adapter_config.exists():
            raise FileNotFoundError(f"LoRA adapter not found at {adapter_dir}")
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    model.eval()
    return model, tokenizer


def make_prompt(tokenizer, example: dict[str, str]) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message(example)},
    ]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return (
        f"System: {SYSTEM_PROMPT}\n\nUser: {user_message(example)}\n\nAssistant:"
    )


@torch.inference_mode()
def generate_answer(model, tokenizer, example: dict[str, str], max_new_tokens: int) -> tuple[str, int]:
    prompt = make_prompt(tokenizer, example)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    output = model.generate(
        **encoded,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = max(0, output.shape[1] - encoded["input_ids"].shape[1])
    answer = tokenizer.decode(output[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
    return answer.strip(), new_tokens
