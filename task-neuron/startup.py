"""
task-neuron/startup.py — Architecture verification for each model.

Checks:
1. Model loads without trust_remote_code.
2. hidden_act == "silu" (asserts; Qwen3 may use hidden_activation instead).
3. Prints layer 0 MLP repr — confirms gate_proj/up_proj/down_proj exist.
4. Registers a gate_proj recording hook, runs one forward pass, confirms shape.
5. Prints token-region mask on one example to confirm exemplar tokens are excluded.
"""

import sys
from pathlib import Path
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config, ModelSpec
from data import load_dev_records, build_teacher_forced_inputs, load_test_by_lang, get_id_records
from hooks import gate_recording_hooks, get_layers


# Model cache: set HF_HOME in your environment (default ~/.cache/huggingface).
print(f"HF_HOME: {os.environ.get('HF_HOME', '<default>')}")

_token_path = Path(__file__).resolve().parent.parent / "token"
if _token_path.exists():
    os.environ["HF_TOKEN"] = _token_path.read_text().strip()
    print(f"[generate] HF token loaded from {_token_path}")

def verify_model(spec: ModelSpec, cfg: Config, device: str = "cpu") -> None:
    print(f"\n{'='*60}")
    print(f"Startup check: {spec.hf_id}")
    print(f"{'='*60}")

    dtype = getattr(torch, spec.dtype)
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id,
        torch_dtype=dtype,
        device_map=device,
    )
    model.eval()

    # 1. Assert supported gated activation (SwiGLU / GeGLU: f(x)>0 iff x>0)
    # Qwen3.5 / Gemma-4 nest text config one level deeper (VLM wrapper)
    _tcfg = getattr(model.config, "text_config", model.config)
    hact = getattr(_tcfg, "hidden_act", None) or getattr(_tcfg, "hidden_activation", None)
    assert hact in ("silu", "gelu", "gelu_pytorch_tanh"), (
        f"{spec.hf_id}: expected hidden_act in ('silu', 'gelu', 'gelu_pytorch_tanh'), got {hact!r}. "
        "Verify this is a SwiGLU/GeGLU gated-MLP model before proceeding."
    )
    print(f"  hidden_act: {hact!r} ✓")

    # 2. Print MLP repr for visual confirmation
    mlp = get_layers(model)[0].mlp
    print(f"  Layer 0 MLP:\n{mlp}\n")
    assert hasattr(mlp, "gate_proj"), f"{spec.hf_id}: mlp has no gate_proj"
    assert hasattr(mlp, "up_proj"),   f"{spec.hf_id}: mlp has no up_proj"
    assert hasattr(mlp, "down_proj"), f"{spec.hf_id}: mlp has no down_proj"
    print("  gate_proj / up_proj / down_proj present ✓")

    # 3. Hook smoke-test: single forward pass, check captured shape
    dummy_ids = torch.zeros((1, 16), dtype=torch.long, device=device)
    store: dict[int, torch.Tensor] = {}
    with gate_recording_hooks(model, store):
        with torch.no_grad():
            model(dummy_ids)

    n_layers = len(get_layers(model))
    assert len(store) == n_layers, f"Expected {n_layers} captured layers, got {len(store)}"
    sample = store[0]
    assert sample.ndim == 3, f"Expected 3-D tensor [batch, seq, intermediate], got shape {sample.shape}"
    intermediate_size = sample.shape[-1]
    print(f"  Hook capture shape: {tuple(sample.shape)}  (intermediate_size={intermediate_size}) ✓")

    # 4. Token-region mask check on one real example
    if cfg.seen_languages:
        by_lang = load_test_by_lang(cfg)
        dev_recs = load_dev_records(cfg)
        id_recs = get_id_records(cfg, by_lang, cfg.seen_languages[:1])
        if id_recs:
            print("\n  Token-region mask check (first ID example):")
            build_teacher_forced_inputs(
                id_recs[:1], "b1", dev_recs, cfg, tokenizer, verbose_first=True
            )
    else:
        print("  (Skipping token-region mask check: seen_languages not yet set in config)")

    print(f"  {spec.short_name}: all checks passed ✓\n")


def run_startup(cfg: Config, device: str = "cpu") -> None:
    for spec in cfg.models:
        verify_model(spec, cfg, device=device)
    print("All models passed startup verification.")
