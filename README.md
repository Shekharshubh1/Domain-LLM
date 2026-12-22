# Domain-Specific LLM Adaptation & Optimization

A reproducible starter project for adapting an instruction-following language model to a focused support domain. It uses supervised fine-tuning (SFT), 4-bit NF4 quantization, LoRA adapters, and Optuna to tune learning rate and adapter rank.

The example domain is **FlowDesk**, a fictional workflow automation product. The included JSONL examples are a small synthetic demonstration dataset. Replace them with domain data you have permission to use before drawing conclusions about model quality.

## What is included

- **QLoRA SFT:** Hugging Face Transformers and TRL train a PEFT LoRA adapter while the base model is loaded in 4-bit with bitsandbytes. Prompt tokens are masked so the loss is applied to the answer completion.
- **Evaluation:** exact match, token F1, ROUGE-L, mean generation latency, tokens per second, and peak GPU memory are written to a JSON report.
- **Hyperparameter search:** Optuna searches learning rate and LoRA rank against validation loss, then writes the best settings and trial history.
- **Inference:** a command-line answer script loads the quantized base model and optional adapter.
- **Interactive demo:** a Streamlit playground shows example retrieval on CPU and switches to the trained model when a LoRA adapter is present.
- **Replaceable data:** train, validation, and test splits are separate JSONL files.

## Requirements

- Python 3.10–3.13
- An NVIDIA GPU, CUDA-enabled PyTorch, and a bitsandbytes build compatible with the GPU and driver
- Hugging Face access to the selected base model (the default Qwen model is public)

Install PyTorch using the [official selector](https://pytorch.org/get-started/locally/) for your CUDA setup, then install the remaining dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`. QLoRA in this project requires CUDA; the scripts stop with a clear error if no CUDA device is available.

## Train

```bash
python scripts/train.py --config configs/default.yaml
```

The default run writes the adapter, tokenizer, checkpoints, and `training_summary.json` under `outputs/flowdesk-qlora/`. Override the model, learning rate, or output folder from the command line:

```bash
python scripts/train.py --model-name Qwen/Qwen2.5-0.5B-Instruct --learning-rate 0.0001 --output-dir outputs/experiment-a
```

The default training settings are intentionally conservative: rank 16, batch size 2, gradient accumulation 8, gradient checkpointing, NF4 double quantization, and paged 8-bit AdamW. Adjust these for the GPU and dataset size.

## Evaluate

Evaluate the held-out test split with the adapter:

```bash
python scripts/evaluate.py --config configs/default.yaml --data data/test.jsonl
```

Run the same examples against the unadapted base model to get a baseline:

```bash
python scripts/evaluate.py --config configs/default.yaml --data data/test.jsonl --base-only --report outputs/evaluation_base.json
```

Reports include aggregate scores and per-example references and predictions. Exact match and token overlap scores are useful for regression checks, but they do not measure factual correctness or semantic quality by themselves. Review generated answers and use a larger, representative held-out set for any model comparison.

## Tune hyperparameters

```bash
python scripts/optimize.py --config configs/default.yaml --n-trials 5 --max-steps 100
```

Each trial trains a fresh adapter and minimizes validation loss while sampling the learning rate and LoRA rank. Trial adapters are saved under `outputs/optuna/trials/`; the best settings and all trial results are saved under `outputs/optuna/`. Search is GPU intensive. After reviewing the best settings, copy them into `configs/default.yaml` and run a full training job.

## Generate an answer

```bash
python scripts/answer.py "How do I retry a failed workflow run?"
python scripts/answer.py "Why did my run fail?" --context "The connection test succeeds, but the workflow returns an authorization error."
```

Use `--base-only` for a response from the base model, or `--adapter-dir outputs/another-run` to use a different LoRA adapter.

## Open the interactive demo

```powershell
python -m streamlit run demo.py
```

The demo includes quick prompts, optional context, a synthetic knowledge lookup mode that runs without a GPU, and an optional fine-tuned QLoRA mode. After training and evaluation, it also displays the saved quality, speed, and memory metrics. The retrieval demo returns the closest example from the small training set, so treat it as a project showcase rather than a production support system.

## Dataset format

Each non-empty line is one JSON object. `instruction` and `output` are required; `input` is optional context.

```json
{"instruction":"How do I pause a workflow?","input":"","output":"Open the workflow and switch its Enabled control off. Run history is kept."}
```

Keep related questions in only one split to reduce train/test leakage. Remove secrets and personal data. If changing domains, update `SYSTEM_PROMPT` in `src/domain_llm/data.py`, replace the example dataset, and select a base model whose license and chat template fit your use.

## Project layout

```text
configs/default.yaml        training and model settings
data/                       synthetic train, validation, and test examples
scripts/train.py            QLoRA SFT
scripts/evaluate.py         quality and latency evaluation
scripts/optimize.py         Optuna search
scripts/answer.py           single-question inference
demo.py                     interactive Streamlit playground
src/domain_llm/             config, data, metrics, training, and inference code
```
