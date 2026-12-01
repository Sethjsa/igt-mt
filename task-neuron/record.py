"""
task-neuron/record.py — Stage 1: Activation recording.

For each model × task (b1=IGT, b2=MT, eng=English control, seg=Segmentation):
  - Run teacher-forced forward passes over the seen set's identification items (items 1–25).
  - Per sample per FFN layer: count tokens in the query's token_region (source/target/all)
    where SiLU(gate_proj(x)) > 0, excluding exemplar tokens and XML/EOS wrappers.
  - Accumulate total counts, total n_tokens (for exact firing probabilities p_t = a_t / N_t),
    and per-language counts/n_tokens (for split-half language-agnosticism diagnostics).
  - During the b1 pass (target/all regions), also accumulate b1_lex (stem tokens) and
    b1_gram (UPPERCASE grammatical tag tokens) at zero extra GPU cost.
  - Cache to disk in backward-compatible dict format.
"""

import sys
from pathlib import Path

import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config, ModelSpec
from data import (
    load_test_by_lang,
    load_dev_records,
    get_id_records,
    build_teacher_forced_inputs,
    get_region_mask,
)
from hooks import gate_counting_hooks, get_layers


# ---------------------------------------------------------------------------
# Backward-compatible activation cache loader
# ---------------------------------------------------------------------------

def _is_v2_cache(path: Path) -> bool:
    """Return True iff `path` exists and contains a v2 bundle (n_tokens > 0 & per_lang_counts)."""
    if not path.exists():
        return False
    try:
        raw = torch.load(path, weights_only=True)
        return (
            isinstance(raw, dict)
            and "counts" in raw
            and int(raw.get("n_tokens", 0)) > 0
            and bool(raw.get("per_lang_counts"))
        )
    except Exception:
        return False

def load_activation_bundle(path: Path) -> dict:
    """Load an activation cache file (both legacy {layer: Tensor} and v2 bundle formats).

    Returns a normalized dict:
        counts:            dict[int, Tensor]
        n_tokens:          int  (0 if legacy cache without token count)
        per_lang_counts:   dict[str, dict[int, Tensor]]
        per_lang_n_tokens: dict[str, int]
    """
    raw = torch.load(path, weights_only=True)
    if isinstance(raw, dict) and "counts" in raw and isinstance(raw["counts"], dict):
        return {
            "counts":            {int(k): v for k, v in raw["counts"].items()},
            "n_tokens":          int(raw.get("n_tokens", 0)),
            "per_lang_counts":   {
                gc: {int(k): v for k, v in ld.items()}
                for gc, ld in raw.get("per_lang_counts", {}).items()
            },
            "per_lang_n_tokens": {gc: int(n) for gc, n in raw.get("per_lang_n_tokens", {}).items()},
        }
    # Legacy format: raw is {layer_idx: IntTensor}
    return {
        "counts":            {int(k): v for k, v in raw.items()},
        "n_tokens":          0,
        "per_lang_counts":   {},
        "per_lang_n_tokens": {},
    }


def load_activation_rates(path: Path) -> tuple[dict[int, Tensor], int]:
    """Load activation cache as true firing probabilities p_t[layer] in [0, 1].

    Falls back to dividing by max observed count across layers if loading a
    legacy cache that didn't store n_tokens (with a clear warning).
    """
    bundle = load_activation_bundle(path)
    counts = bundle["counts"]
    n_tokens = bundle["n_tokens"]
    if n_tokens <= 0:
        max_c = max(int(v.max().item()) for v in counts.values()) if counts else 1
        n_tokens = max(1, max_c)
        print(f"[record] WARN: legacy cache {path.name} missing n_tokens; "
              f"approximating N_tok≈max_count={n_tokens}")
    rates = {l: v.float() / float(n_tokens) for l, v in counts.items()}
    return rates, n_tokens


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def _init_accum(n_layers: int) -> dict:
    return {
        "counts":            {i: None for i in range(n_layers)},
        "n_tokens":          0,
        "per_lang_counts":   {},
        "per_lang_n_tokens": {},
    }


def _update_accum_fired(
    acc: dict,
    fired_by_layer: dict[int, Tensor],
    n_tok: int,
    glottocode: str,
) -> None:
    if n_tok <= 0 or not fired_by_layer:
        return
    acc["n_tokens"] += n_tok
    acc["per_lang_n_tokens"][glottocode] = acc["per_lang_n_tokens"].get(glottocode, 0) + n_tok
    lang_dict = acc["per_lang_counts"].setdefault(glottocode, {})

    for layer_idx, fired in fired_by_layer.items():
        if acc["counts"][layer_idx] is None:
            acc["counts"][layer_idx] = fired.clone()
        else:
            acc["counts"][layer_idx].add_(fired)

        if layer_idx not in lang_dict:
            lang_dict[layer_idx] = fired.clone()
        else:
            lang_dict[layer_idx].add_(fired)


def _finalize_and_save(acc: dict, n_layers: int, cache_path: Path, label: str) -> dict[int, Tensor]:
    first_valid = next((v for v in acc["counts"].values() if v is not None), None)
    if first_valid is None:
        raise RuntimeError(f"No activations recorded for {label} (n_tokens={acc['n_tokens']})")
    intermediate_size = first_valid.shape[0]
    counts: dict[int, Tensor] = {}
    for i in range(n_layers):
        counts[i] = (
            acc["counts"][i] if acc["counts"][i] is not None
            else torch.zeros(intermediate_size, dtype=torch.int32)
        )
    # Fill any missing layers in per_lang_counts
    per_lang_counts: dict[str, dict[int, Tensor]] = {}
    for gc, ld in acc["per_lang_counts"].items():
        per_lang_counts[gc] = {
            i: (ld[i] if i in ld else torch.zeros(intermediate_size, dtype=torch.int32))
            for i in range(n_layers)
        }

    n_tok = max(1, acc["n_tokens"])
    print(f"[record]   {label}: total_tokens={acc['n_tokens']:,} across {len(per_lang_counts)} langs")
    for i in [0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1]:
        p = counts[i].float() / float(n_tok)
        print(f"[record]     layer {i:3d}: mean_p={p.mean():.3f}, "
              f"max_p={p.max():.3f}, p99={p.kthvalue(int(0.99*len(p))).values.item():.3f}, "
              f"p50={p.median().item():.3f}")

    payload = {
        "counts":            counts,
        "n_tokens":          int(acc["n_tokens"]),
        "per_lang_counts":   per_lang_counts,
        "per_lang_n_tokens": dict(acc["per_lang_n_tokens"]),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    print(f"[record] Saved {label} ({n_layers} layers) → {cache_path}")
    return counts


def record_activations(
    spec: ModelSpec,
    task: str,
    cfg: Config,
    device: str = "cuda",
    smoke_test_n: int | None = None,
    overwrite: bool = False,
    model=None,
    tokenizer=None,
    by_lang: dict | None = None,
    dev_recs: list | None = None,
) -> dict[int, Tensor]:
    """Record and cache activation-frequency vectors for one model × task."""
    cache_path = cfg.activation_cache_path(spec.short_name, task)
    split_subtasks = (task == "b1" and cfg.token_region == "target")
    lex_path = cfg.activation_cache_path(spec.short_name, "b1_lex")
    gram_path = cfg.activation_cache_path(spec.short_name, "b1_gram")

    # For contrastive_eng, require v2 bundles (with n_tokens & per_lang_counts) so
    # legacy v1 .pt caches (e.g. fetched from artefact0) are never silently mixed in.
    cache_ok = _is_v2_cache(cache_path) if cfg.selection == "contrastive_eng" else cache_path.exists()
    sub_ok = (
        not split_subtasks
        or (
            (_is_v2_cache(lex_path) and _is_v2_cache(gram_path))
            if cfg.selection == "contrastive_eng"
            else (lex_path.exists() and gram_path.exists())
        )
    )
    if cache_ok and sub_ok and not overwrite:
        print(f"[record] Loading cached activations from {cache_path}")
        return load_activation_bundle(cache_path)["counts"]
    if cache_path.exists() and not cache_ok and not overwrite:
        print(f"[record] Legacy v1 cache detected at {cache_path.name}; re-recording v2 bundle for contrastive_eng")

    assert cfg.seen_languages, "seen_languages must be set in config before recording"
    print(f"\n[record] {spec.short_name} | task={task} | token_region={cfg.token_region}")

    owns_model = model is None
    if owns_model:
        dtype = getattr(torch, spec.dtype)
        tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
        attn_kwargs = {"attn_implementation": "sdpa"} if cfg.use_flash_attention else {}
        model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, torch_dtype=dtype, device_map=device, **attn_kwargs
        )
        model.eval()

    if by_lang is None:
        by_lang = load_test_by_lang(cfg)
    if dev_recs is None:
        dev_recs = load_dev_records(cfg)

    id_records = get_id_records(cfg, by_lang, cfg.seen_languages, task=task)
    if smoke_test_n:
        id_records = id_records[:smoke_test_n]
        print(f"[record] Smoke-test mode: using {smoke_test_n} records")

    inputs = build_teacher_forced_inputs(
        id_records, task, dev_recs, cfg, tokenizer,
        verbose_first=True,
    )

    n_layers = len(get_layers(model))
    acc_main = _init_accum(n_layers)
    acc_lex = _init_accum(n_layers) if split_subtasks else None
    acc_gram = _init_accum(n_layers) if split_subtasks else None

    masks_holder: dict[str, dict[str, Tensor]] = {"masks": {}}
    counts_out: dict[str, dict[int, Tensor]] = {}

    with gate_counting_hooks(model, masks_holder, counts_out), torch.inference_mode():
        for step, inp in enumerate(inputs):
            if (step + 1) % 50 == 0 or step == 0:
                print(f"[record]   {step+1}/{len(inputs)} samples processed", flush=True)

            region_mask = get_region_mask(inp, cfg.token_region)
            n_main = int(region_mask.sum().item())
            step_masks: dict[str, Tensor] = {}
            if n_main > 0:
                step_masks["main"] = region_mask.to(device, non_blocking=True)

            n_lex = n_gram = 0
            if split_subtasks:
                n_lex = int(inp["lex_mask"].sum().item())
                n_gram = int(inp["gram_mask"].sum().item())
                if n_lex > 0:
                    step_masks["lex"] = inp["lex_mask"].to(device, non_blocking=True)
                if n_gram > 0:
                    step_masks["gram"] = inp["gram_mask"].to(device, non_blocking=True)

            if not step_masks:
                continue

            masks_holder["masks"] = step_masks
            counts_out.clear()
            input_ids = inp["input_ids"].to(device, non_blocking=True)
            gc = inp["record"]["glottocode"]

            model(input_ids, use_cache=False)

            if n_main > 0:
                _update_accum_fired(acc_main, counts_out.get("main", {}), n_main, gc)
            if split_subtasks:
                if n_lex > 0:
                    _update_accum_fired(acc_lex, counts_out.get("lex", {}), n_lex, gc)
                if n_gram > 0:
                    _update_accum_fired(acc_gram, counts_out.get("gram", {}), n_gram, gc)

    counts = _finalize_and_save(acc_main, n_layers, cache_path, f"{spec.short_name}/{task}")
    if split_subtasks:
        if acc_lex["n_tokens"] > 0:
            _finalize_and_save(acc_lex, n_layers, lex_path, f"{spec.short_name}/b1_lex")
        if acc_gram["n_tokens"] > 0:
            _finalize_and_save(acc_gram, n_layers, gram_path, f"{spec.short_name}/b1_gram")

    if owns_model:
        del model
        torch.cuda.empty_cache()
    return counts


def run_record(
    cfg: Config,
    device: str = "cuda",
    smoke_test_n: int | None = None,
    overwrite: bool = False,
    tasks: tuple[str, ...] | None = None,
) -> None:
    """Record activations for all configured models × tasks (loading each model once)."""
    if tasks is None:
        tasks = ("b1", "b2", "eng", "seg") if cfg.selection == "contrastive_eng" else ("b1", "b2")

    by_lang = load_test_by_lang(cfg)
    dev_recs = load_dev_records(cfg)

    for spec in cfg.models:
        # Check whether any requested task actually needs GPU recording
        def _task_cached(t: str) -> bool:
            p = cfg.activation_cache_path(spec.short_name, t)
            ok = _is_v2_cache(p) if cfg.selection == "contrastive_eng" else p.exists()
            if not ok:
                return False
            if t == "b1" and cfg.token_region == "target":
                pl = cfg.activation_cache_path(spec.short_name, "b1_lex")
                pg = cfg.activation_cache_path(spec.short_name, "b1_gram")
                return (
                    (_is_v2_cache(pl) and _is_v2_cache(pg))
                    if cfg.selection == "contrastive_eng"
                    else (pl.exists() and pg.exists())
                )
            return True

        need_gpu = overwrite or any(not _task_cached(t) for t in tasks)
        if not need_gpu:
            print(f"[record] All caches present for {spec.short_name} ({tasks}) — skipping model load")
            continue

        dtype = getattr(torch, spec.dtype)
        tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
        attn_kwargs = {"attn_implementation": "sdpa"} if cfg.use_flash_attention else {}
        model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, torch_dtype=dtype, device_map=device, **attn_kwargs
        )
        model.eval()

        for task in tasks:
            record_activations(
                spec, task, cfg, device=device,
                smoke_test_n=smoke_test_n, overwrite=overwrite,
                model=model, tokenizer=tokenizer,
                by_lang=by_lang, dev_recs=dev_recs,
            )

        del model
        torch.cuda.empty_cache()
