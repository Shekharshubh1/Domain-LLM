from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = (
    "You are a careful support assistant for FlowDesk, a fictional workflow automation product. "
    "Answer using the supplied product information. If a detail is not provided, say so and direct "
    "the user to a workspace owner or FlowDesk support. Never ask for or expose passwords, API "
    "tokens, or other secrets."
)


def load_jsonl(path: str | Path) -> list[dict[str, str]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset file not found: {source}")

    examples: list[dict[str, str]] = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row: Any = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {source}:{line_number}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {source}:{line_number}.")

            instruction = row.get("instruction")
            answer = row.get("output")
            context = row.get("input", "")
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError(f"Missing non-empty 'instruction' in {source}:{line_number}.")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"Missing non-empty 'output' in {source}:{line_number}.")
            if not isinstance(context, str):
                raise ValueError(f"'input' must be a string in {source}:{line_number}.")

            examples.append(
                {"instruction": instruction.strip(), "input": context.strip(), "output": answer.strip()}
            )

    if not examples:
        raise ValueError(f"Dataset is empty: {source}")
    return examples


def user_message(example: dict[str, str]) -> str:
    question = example["instruction"].strip()
    context = example.get("input", "").strip()
    if context:
        return f"{question}\n\nContext:\n{context}"
    return question


def to_sft_rows(examples: list[dict[str, str]]) -> list[dict[str, list[dict[str, str]]]]:
    """Return conversational prompt/completion rows; TRL masks prompt tokens for SFT."""
    return [
        {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message(example)},
            ],
            "completion": [{"role": "assistant", "content": example["output"]}],
        }
        for example in examples
    ]
