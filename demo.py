from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from domain_llm.config import load_config, resolve_path
from domain_llm.data import load_jsonl
from domain_llm.metrics import normalize, token_f1


st.set_page_config(page_title="FlowDesk AI Lab", page_icon="⚡", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: radial-gradient(ellipse at 15% 0%, #1a2d4a 0, #0b1020 42%, #090d18 100%); }
    [data-testid="stSidebar"] { background: #101827; }
    .hero { padding: 2rem 2.2rem; border: 1px solid #2c3e5d; border-radius: 22px;
            background: linear-gradient(120deg, rgba(25,45,72,.96), rgba(20,27,48,.92)); margin-bottom: 1.2rem; }
    .hero h1 { margin: .15rem 0; letter-spacing: -.04em; }
    .eyebrow { color: #7dd3fc; text-transform: uppercase; letter-spacing: .16em; font-size: .75rem; font-weight: 700; }
    .muted { color: #a7b5cb; }
    div[data-testid="stMetric"] { background: #111b2b; border: 1px solid #26364e; padding: 1rem; border-radius: 16px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def read_examples() -> list[dict[str, str]]:
    return load_jsonl(ROOT / "data" / "train.jsonl")


@st.cache_data
def read_optional_json(path_string: str) -> dict | None:
    path = Path(path_string)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_resource
def load_llm(config_path: str, adapter_path: str):
    import torch
    from domain_llm.runtime import load_inference_model

    config, _ = load_config(config_path)
    model, tokenizer = load_inference_model(config, Path(adapter_path))
    return model, tokenizer


def retrieve(question: str, context: str, examples: list[dict[str, str]]) -> tuple[dict[str, str], float]:
    query = normalize(f"{question} {context}")
    scored = []
    for example in examples:
        source = normalize(f"{example['instruction']} {example.get('input', '')}")
        scored.append((token_f1(query, source), example))
    return max(scored, key=lambda pair: pair[0])


examples = read_examples()
config, project_root = load_config(ROOT / "configs" / "default.yaml")
adapter_dir = resolve_path(config.output_dir, project_root)
has_adapter = (adapter_dir / "adapter_config.json").exists()
training_summary = read_optional_json(str(adapter_dir / "training_summary.json"))
eval_report = read_optional_json(str(ROOT / "outputs" / "evaluation.json"))

with st.sidebar:
    st.markdown("## ⚡ FlowDesk AI Lab")
    st.caption("Domain specific assistant playground")
    mode = st.radio("Response engine", ["Smart demo (works on CPU)", "Fine-tuned QLoRA model"], index=1 if has_adapter else 0)
    st.markdown("---")
    st.markdown("### About this build")
    st.caption("Synthetic FlowDesk support examples. Replace them with approved domain data before using this for real support.")
    if has_adapter:
        st.success("LoRA adapter detected")
    else:
        st.info("No adapter yet · showing the best matching example")

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Domain LLM · QLoRA · Evaluation</div>
      <h1>FlowDesk AI Lab <span style="color:#7dd3fc">⚡</span></h1>
      <div class="muted">Ask a product question, inspect the answer, and explore how the adaptation pipeline behaves.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns(3)
col1.metric("Knowledge examples", len(examples), help="Synthetic examples in data/train.jsonl")
col2.metric("Base model", config.model_name.split("/")[-1])
col3.metric("Evaluation", "Ready" if eval_report else "Not run", help="Run scripts/evaluate.py to populate quality and speed results")

st.markdown("### Try a question")
suggestions = ["A failed run may have sent an email already. Can I retry?", "How do I invite a teammate?", "Why was my scheduled workflow skipped?"]
selected = st.pills("Quick prompts", suggestions, selection_mode="single", default=None)
question = st.text_input("Question", value=selected or "", placeholder="Ask about workflows, connections, access, or billing...")
context = st.text_area("Extra context (optional)", placeholder="Paste a short, redacted error message or describe what happened.", height=90)

if st.button("✨ Ask FlowDesk", type="primary", disabled=not question.strip(), use_container_width=True):
    with st.spinner("Thinking through the support question..."):
        if mode == "Fine-tuned QLoRA model":
            if not has_adapter:
                st.warning("No trained adapter was found. Run `python scripts/train.py --config configs/default.yaml`, or switch to Smart demo mode.")
            else:
                try:
                    import time
                    import torch
                    from domain_llm.runtime import generate_answer

                    model, tokenizer = load_llm(str(ROOT / "configs" / "default.yaml"), str(adapter_dir))
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    answer, tokens = generate_answer(model, tokenizer, {"instruction": question, "input": context, "output": ""}, 192)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    st.success("Fine-tuned model response")
                    st.markdown(answer)
                    st.caption(f"{tokens} generated tokens · {elapsed:.2f}s · {tokens / elapsed:.1f} tokens/s")
                except Exception as exc:
                    st.error(f"Could not load the QLoRA model: {exc}")
        else:
            match, confidence = retrieve(question, context, examples)
            st.success("Best matching knowledge example · retrieval demo (no model training required)")
            st.markdown(match["output"])
            st.progress(min(confidence, 1.0), text=f"Question overlap: {confidence:.0%}")
            with st.expander("See the matched example"):
                st.markdown(f"**Knowledge question:** {match['instruction']}")
                if match.get("input"):
                    st.markdown(f"**Context:** {match['input']}")

st.markdown("---")
left, right = st.columns([1.2, 1])
with left:
    st.markdown("### 🧪 Evaluation snapshot")
    if eval_report:
        metrics = eval_report.get("metrics", {})
        a, b, c = st.columns(3)
        a.metric("Token F1", f"{metrics.get('token_f1', 0):.1%}")
        b.metric("ROUGE-L", f"{metrics.get('rouge_l', 0):.1%}")
        c.metric("Tokens / sec", f"{eval_report.get('generated_tokens_per_second', 0):.1f}")
        st.caption("Scores are lexical overlap metrics on the selected test set, not a factuality guarantee.")
    else:
        st.info("No evaluation report yet. Train an adapter, then run `python scripts/evaluate.py --config configs/default.yaml --data data/test.jsonl`.")
with right:
    st.markdown("### 🛠️ Project status")
    if training_summary:
        st.metric("Training time", f"{training_summary.get('training_seconds', 0) / 60:.1f} min")
        st.metric("Peak GPU memory", f"{training_summary.get('peak_gpu_memory_mib', 0):.0f} MiB")
    else:
        st.info("Train metrics appear here after a successful QLoRA run.")
    st.code("python -m streamlit run demo.py", language="powershell")
