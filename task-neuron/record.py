"""
task-neuron/record.py — Stage 1: Activation recording.

For each model × task (b1=IGT, b2=MT):
  - Run teacher-forced forward passes over the seen set's identification items (items 1–25).
  - Per sample per FFN layer: build a binary neuron vector — neuron=1 if SiLU(gate_proj(x)) > 0
    at any token in the query's token_region (source/target/all), excluding exemplar tokens.
  - Sum across all samples to get integer activation-frequency vectors a_t[layer].
  - Cache to disk.

Pool across all seen languages at the frequency-vector level (don't select per-language then
union) so language-specific neurons average out and task-specific ones emerge.
"""

import sys
from pathlib import Path
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config, ModelSpec
from data import (
    load_test_by_lang, load_dev_records,
    get_id_records, build_teacher_forced_inputs, get_region_mask,
)
from hooks import gate_recording_hooks, get_layers


def record_activations(
    spec: ModelSpec,
    task: str,
    cfg: Config,
    device: str = "cuda",
    smoke_test_n: int | None = None,
    overwrite: bool = False,
) -> dict[int, torch.Tensor]:
    """Record and cache activation-frequency vectors for one model × task.

    Args:
        spec:          Model specification.
        task:          "b1" (IGT) or "b2" (MT).
        cfg:           Pipeline config.
        device:        Torch device string.
        smoke_test_n:  If set, limit to this many records (for quick smoke-testing).
        overwrite:     Re-run even if cache exists.

    Returns:
        a_t: dict {layer_idx → IntTensor [intermediate_size]} — activation frequency vectors.
    """
    cache_path = cfg.activation_cache_path(spec.short_name, task)
    if cache_path.exists() and not overwrite:
        print(f"[record] Loading cached activations from {cache_path}")
        return torch.load(cache_path, weights_only=True)

    assert cfg.seen_languages, "seen_languages must be set in config before recording"

    print(f"\n[record] {spec.short_name} | task={task} | token_region={cfg.token_region}")

    dtype = getattr(torch, spec.dtype)
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
    attn_kwargs = {"attn_implementation": "sdpa"} if cfg.use_flash_attention else {}
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, torch_dtype=dtype, device_map=device, **attn_kwargs
    )
    model.eval()

    by_lang = load_test_by_lang(cfg)
    dev_recs = load_dev_records(cfg)

    id_records = get_id_records(cfg, by_lang, cfg.seen_languages)
    if smoke_test_n:
        id_records = id_records[:smoke_test_n]
        print(f"[record] Smoke-test mode: using {smoke_test_n} records")

    inputs = build_teacher_forced_inputs(
        id_records, task, dev_recs, cfg, tokenizer,
        verbose_first=True,  # print token-region debug on first sample
    )

    n_layers = len(get_layers(model))
    a_t: dict[int, torch.Tensor | None] = {i: None for i in range(n_layers)}

    for step, inp in enumerate(inputs):
        if (step + 1) % 50 == 0 or step == 0:
            print(f"[record]   {step+1}/{len(inputs)} samples processed")

        capture: dict[int, torch.Tensor] = {}
        input_ids = inp["input_ids"].to(device)

        with gate_recording_hooks(model, capture):
            with torch.no_grad():
                model(input_ids)

        region_mask = get_region_mask(inp, cfg.token_region)

        for layer_idx, act in capture.items():
            # act: [1, seq, intermediate_size] — SiLU(gate_proj output), on CPU
            # Count the number of source tokens where each neuron fires (> 0).
            # Using .sum() rather than .any() gives per-token counts (up to
            # n_samples × n_source_tokens ≈ 500 × 35 ≈ 17,500), producing a
            # skewed distribution where task-relevant neurons stand out.
            # .any() collapses to a binary per-sample flag and, because SiLU is
            # dense, yields near-uniform counts (≈500/500) with no useful signal.
            query_act = act[0, region_mask, :]           # [n_query_tokens, intermediate_size]
            fired = (query_act > 0).sum(dim=0).int()     # [intermediate_size]

            if a_t[layer_idx] is None:
                a_t[layer_idx] = fired
            else:
                a_t[layer_idx] = a_t[layer_idx] + fired

    # Replace any None entries (layers that somehow produced no capture) with zeros
    intermediate_size = next(v for v in a_t.values() if v is not None).shape[0]
    for i in range(n_layers):
        if a_t[i] is None:
            a_t[i] = torch.zeros(intermediate_size, dtype=torch.int32)

    # Print summary statistics (counts are now per-token, not per-sample)
    for i in [0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1]:
        v = a_t[i].float()
        print(f"[record]   layer {i:3d}: mean_count={v.mean():.1f}, "
              f"max={v.max().item()}, p99={v.kthvalue(int(0.99*len(v))).values.item():.0f}, "
              f"p50={v.median().item():.0f}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(a_t, cache_path)
    print(f"[record] Saved a_t ({n_layers} layers) → {cache_path}")

    del model
    torch.cuda.empty_cache()
    return a_t


def run_record(cfg: Config, device: str = "cuda", smoke_test_n: int | None = None,
               overwrite: bool = False) -> None:
    for spec in cfg.models:
        for task in ("b1", "b2"):
            record_activations(spec, task, cfg, device=device,
                               smoke_test_n=smoke_test_n, overwrite=overwrite)
