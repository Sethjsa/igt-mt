"""
task-neuron/generate.py — Stage 4: Ablation generation.

Conditions (Tan selection, always):
  none               — no ablation (baseline)
  ablate-MT          — zero the full MT neuron set
  ablate-IGT         — zero the full IGT neuron set
  ablate-random      — zero a size-matched random set (avg MT/IGT count per layer,
                       disjoint from both task sets; serves as control for all conditions)
  ablate-intersection — zero MT ∩ IGT (shared neurons)
  ablate-mt-only     — zero MT \ IGT (MT-exclusive neurons)
  ablate-igt-only    — zero IGT \ MT (IGT-exclusive neurons)

Additional conditions under --selection contrastive:
  ablate-mt-pref     — zero contrastive MT-preferential neurons (size-matched to mt_only)
  ablate-igt-pref    — zero contrastive IGT-preferential neurons (size-matched to igt_only)

Positive-control gate applies to the full MT-set / IGT-set only. Distinctive-subset
conditions are not gated — a null effect there is a finding, not a failure.
"""

import json
import random
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


# Model cache: set HF_HOME in your environment (default ~/.cache/huggingface).
print(f"HF_HOME: {os.environ.get('HF_HOME', '<default>')}")

_token_path = Path(__file__).resolve().parent.parent / "token"
if _token_path.exists():
    os.environ["HF_TOKEN"] = _token_path.read_text().strip()
    print(f"[generate] HF token loaded from {_token_path}")

from config import Config, ModelSpec
from data import (
    load_test_by_lang, load_dev_records,
    get_eval_records, build_teacher_forced_inputs,
)
from hooks import ablation_hooks
from select_neurons import select_for_model_task, select_neurons_contrastive
from overlap import compute_set_differences, sets_to_tensors, print_set_size_table, activation_rate_summary

sys.path.insert(0, str(REPO_ROOT))
from polygloss_bench.conditions import (
    build_chat_inputs_for_condition, prepare_condition, COND_GLOSS_OUTPUT,
)
from polygloss_bench.metrics import chrf_score, extract_xml


# ---------------------------------------------------------------------------
# Random neuron set construction
# ---------------------------------------------------------------------------

def build_random_neuron_set(
    mt_neurons: dict[int, torch.Tensor],
    igt_neurons: dict[int, torch.Tensor],
    intermediate_size: int,
    rng: random.Random,
) -> dict[int, torch.Tensor]:
    """Per layer: draw a random set disjoint from both task sets.

    Count per layer = floor average of MT and IGT set sizes. This single random
    baseline serves as the control for all ablation conditions (full sets and
    distinctive subsets); count-matching to the larger full sets ensures the
    activity confound is visible rather than hidden by a size mismatch.
    """
    random_set: dict[int, torch.Tensor] = {}
    for layer_idx in mt_neurons:
        mt_set  = set(mt_neurons[layer_idx].tolist())
        igt_set = set(igt_neurons[layer_idx].tolist()) if layer_idx in igt_neurons else set()
        excluded = mt_set | igt_set
        available = [i for i in range(intermediate_size) if i not in excluded]
        n_needed = (len(mt_set) + len(igt_set)) // 2
        chosen = rng.sample(available, min(n_needed, len(available)))
        random_set[layer_idx] = torch.tensor(chosen, dtype=torch.long)
    return random_set


# ---------------------------------------------------------------------------
# Prompt tokenization helper
# ---------------------------------------------------------------------------

def _tokenize_prompt(msgs: list[dict], tokenizer: AutoTokenizer):
    """Tokenize one chat prompt. Returns (input_ids [1,L], attention_mask [1,L]).

    Qwen3 models are thinking models that emit <think> blocks by default.
    These consume the token budget before the actual output, so we disable
    thinking for any Qwen3 tokenizer.
    """
    kwargs = {}
    if "qwen3" in tokenizer.name_or_path.lower():
        kwargs["enable_thinking"] = False
    out = tokenizer.apply_chat_template(msgs, add_generation_prompt=True,
                                        return_tensors="pt", **kwargs)
    if hasattr(out, "keys"):
        return out["input_ids"], out["attention_mask"]
    return out, torch.ones_like(out)


# ---------------------------------------------------------------------------
# Single-task generation (batched; ablation hooks registered once per call)
# ---------------------------------------------------------------------------

def _generate_task(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    records: list[dict],
    chat_inputs: list[list[dict]],
    layer_neurons: dict[int, torch.Tensor] | None,
    device: str,
    max_new_tokens: int,
    batch_size: int = 4,
    desc: str = "",
) -> list[dict]:
    """Generate predictions for records under the given ablation (or None for baseline).

    chat_inputs must be pre-built and parallel to records.
    Ablation hooks are registered once for the entire loop (not per record).
    Generation is batched with left-padding for throughput.
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
    )

    # Tokenize all prompts upfront
    all_ids, all_masks = [], []
    for msgs in chat_inputs:
        ids, mask = _tokenize_prompt(msgs, tokenizer)
        all_ids.append(ids)    # [1, L_i]
        all_masks.append(mask) # [1, L_i]

    # Sort by descending prompt length so similar-length sequences batch together,
    # minimising padding waste when prompt lengths vary across languages.
    order = sorted(range(len(all_ids)), key=lambda i: all_ids[i].shape[1], reverse=True)
    sorted_ids   = [all_ids[i]   for i in order]
    sorted_masks = [all_masks[i] for i in order]

    n_batches = (len(sorted_ids) + batch_size - 1) // batch_size
    sorted_preds: list[str] = []

    # Register ablation hooks once for the entire batch loop
    ctx = ablation_hooks(model, layer_neurons) if layer_neurons else _no_op()
    with ctx:
        for batch_start in tqdm(range(0, len(sorted_ids), batch_size),
                                total=n_batches, desc=desc, unit="batch",
                                leave=True, dynamic_ncols=True):
            b_ids   = sorted_ids[batch_start : batch_start + batch_size]
            b_masks = sorted_masks[batch_start : batch_start + batch_size]

            # Left-pad all sequences in this batch to the same length
            max_len = max(ids.shape[1] for ids in b_ids)

            padded_ids = torch.cat([
                F.pad(ids, (max_len - ids.shape[1], 0), value=pad_id)
                for ids in b_ids
            ], dim=0).to(device)   # [B, max_len]

            padded_masks = torch.cat([
                F.pad(mask, (max_len - mask.shape[1], 0), value=0)
                for mask in b_masks
            ], dim=0).to(device)   # [B, max_len]

            with torch.no_grad():
                out_ids = model.generate(
                    padded_ids,
                    attention_mask=padded_masks,
                    generation_config=gen_cfg,
                )

            # Generated tokens start at position max_len for every sequence
            for j in range(len(b_ids)):
                new_tokens = out_ids[j, max_len:]
                sorted_preds.append(tokenizer.decode(new_tokens, skip_special_tokens=True))

    # Restore original record order
    predictions = [""] * len(order)
    for sorted_pos, orig_idx in enumerate(order):
        predictions[orig_idx] = sorted_preds[sorted_pos]

    return [{**rec, "prediction": pred} for rec, pred in zip(records, predictions)]


@contextmanager
def _no_op():
    yield


# ---------------------------------------------------------------------------
# Positive-control gate
# ---------------------------------------------------------------------------

def _quick_chrf(outputs: list[dict], task: str) -> float:
    """Compute ChrF++ from a list of output dicts (works for MT; for IGT uses gloss field)."""
    if task == "b2":
        hyps = [extract_xml("translation", r["prediction"]) for r in outputs]
        refs = [r.get("translation", "") for r in outputs]
    else:
        hyps = [extract_xml("gloss", r["prediction"]) for r in outputs]
        refs = [r.get("glosses", "") for r in outputs]
    return chrf_score(hyps, refs)


def positive_control_check(
    model, tokenizer,
    mt_neurons, igt_neurons,
    eval_seen_records: dict[str, list[dict]],
    dev_records: list[dict],
    cfg: Config,
    device: str,
    min_delta: float = 2.0,
) -> bool:
    """Return True if both positive controls pass, False (with warning) otherwise."""
    print("\n[generate] === Positive-control gate ===")

    # Use a small subset for speed
    mt_sample  = eval_seen_records["b2"][:40]
    igt_sample = eval_seen_records["b1"][:40]

    scores: dict[str, dict[str, float]] = {}
    for task, sample, task_neurons, task_label in [
        ("b2", mt_sample,  mt_neurons,  "MT"),
        ("b1", igt_sample, igt_neurons, "IGT"),
    ]:
        max_new = cfg.max_new_tokens_igt if task in COND_GLOSS_OUTPUT else cfg.max_new_tokens_mt
        # Build prompts once; run baseline and ablated with the same inputs
        chat_inputs = build_chat_inputs_for_condition(
            task, sample, dev_records,
            num_fewshot=cfg.num_fewshot, seed=cfg.seed,
        )
        baseline = _generate_task(model, tokenizer, sample, chat_inputs,
                                   None, device, max_new, cfg.gen_batch_size,
                                   desc=f"ctrl/{task_label}/baseline")
        ablated  = _generate_task(model, tokenizer, sample, chat_inputs,
                                   task_neurons, device, max_new, cfg.gen_batch_size,
                                   desc=f"ctrl/{task_label}/ablated")

        b_score = _quick_chrf(baseline, task)
        a_score = _quick_chrf(ablated,  task)
        delta   = b_score - a_score
        scores[task_label] = {"baseline": b_score, "ablated": a_score, "delta": delta}
        print(f"  {task_label}: baseline ChrF++={b_score:.2f}, ablated={a_score:.2f}, Δ={delta:.2f}")

    mt_ok  = scores["MT"]["delta"]  >= min_delta
    igt_ok = scores["IGT"]["delta"] >= min_delta
    if mt_ok and igt_ok:
        print("[generate] Positive-control gate PASSED ✓\n")
        return True
    else:
        failures = [t for t, ok in [("MT", mt_ok), ("IGT", igt_ok)] if not ok]
        print(f"\n[generate] WARNING: Positive-control gate FAILED for {failures}.")
        print("  The selected neuron sets do not appear causally important for these tasks.")
        print("  Cross-task ablation results would be uninterpretable. Halting.\n")
        return False


# ---------------------------------------------------------------------------
# Item-ID diagnostic
# ---------------------------------------------------------------------------

def _item_id_diagnostic(cfg: Config, model_short: str, seen_langs: list[str]) -> None:
    """Print item-ID match check for the first seen language (none vs ablate-MT, b2 task).

    This verifies that all conditions used the same evaluation items. Only runs if the
    output files already exist (i.e., on a rescore run, not the first generation pass).
    """
    if not seen_langs:
        return
    first_lang = seen_langs[0]
    out_dir = cfg.run_output_dir(model_short)
    none_path = out_dir / "ablation_b2_seen_none.jsonl"
    mt_path   = out_dir / "ablation_b2_seen_ablate-MT.jsonl"
    if not (none_path.exists() and mt_path.exists()):
        print(f"\n[generate] Item-ID diagnostic: skipped (output files not yet present)")
        return

    def get_items(path: Path, lang: str) -> list:
        items = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("glottocode") == lang or r.get("lang") == lang:
                    items.append(r.get("hf_index"))
        return items

    none_ids = get_items(none_path, first_lang)
    mt_ids   = get_items(mt_path,   first_lang)
    match = sorted(none_ids) == sorted(mt_ids)
    status = "OK" if match else "MISMATCH"
    print(f"\n[generate] Item-ID check for {first_lang} (b2/seen, none vs ablate-MT): "
          f"{status} — none={len(none_ids)} items, ablate-MT={len(mt_ids)} items")
    if not match:
        print(f"  WARNING: item sets differ — per-language paired tests will exclude this language")


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------

def run_generate(
    cfg: Config,
    device: str = "cuda",
    skip_positive_control: bool = False,
    skip_set_difference: bool = False,
    overwrite: bool = False,
) -> None:
    assert cfg.seen_languages and cfg.unseen_languages, \
        "seen_languages and unseen_languages must be set before generation"

    by_lang  = load_test_by_lang(cfg)
    dev_recs = load_dev_records(cfg)

    lang_sets = {"seen": cfg.seen_languages, "unseen": cfg.unseen_languages}

    for spec in cfg.models:
        print(f"\n[generate] === {spec.short_name} ===")

        dtype = getattr(torch, spec.dtype)
        tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
        attn_kwargs = {"attn_implementation": "sdpa"} if cfg.use_flash_attention else {}
        model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, torch_dtype=dtype, device_map=device, **attn_kwargs
        )
        model.eval()

        if cfg.use_compile:
            print(f"[generate] Compiling model (torch.compile mode='reduce-overhead') …")
            try:
                model = torch.compile(model, mode="reduce-overhead", dynamic=True)
                print(f"[generate] Compilation ready — first batch triggers JIT warmup")
            except Exception as e:
                print(f"[generate] torch.compile failed ({e}), continuing without compilation")

        # Load Tan neuron sets
        mt_neurons  = select_for_model_task(spec, "b2", cfg)
        igt_neurons = select_for_model_task(spec, "b1", cfg)

        # Read intermediate_size and full activation vectors from cache
        act_path_mt  = cfg.activation_cache_path(spec.short_name, "b2")
        act_path_igt = cfg.activation_cache_path(spec.short_name, "b1")
        a_mt  = torch.load(act_path_mt,  weights_only=True)
        a_igt = torch.load(act_path_igt, weights_only=True)
        intermediate_size = next(iter(a_mt.values())).shape[0]

        # Derive set-difference subsets
        intersection, mt_only, igt_only = compute_set_differences(mt_neurons, igt_neurons)

        # Startup diagnostic: set-size table + activation rate summaries
        print(f"\n[generate] Set-difference table — {spec.short_name} | "
              f"k={cfg.k} | {cfg.token_region}")
        print_set_size_table(mt_neurons, igt_neurons, intersection, mt_only, igt_only)
        print("\n[generate] Activation rate summaries (mean firing count — activity confound check):")
        activation_rate_summary({l: set(mt_neurons[l].tolist()) for l in mt_neurons}, a_mt, "MT-set")
        activation_rate_summary({l: set(igt_neurons[l].tolist()) for l in igt_neurons}, a_igt, "IGT-set")
        activation_rate_summary(intersection, a_mt, "intersection (vs a_MT)")
        activation_rate_summary(mt_only,      a_mt, "mt_only (vs a_MT)")
        activation_rate_summary(igt_only,     a_igt, "igt_only (vs a_IGT)")

        # Item-ID diagnostic: check first seen language's none vs ablate-MT files if present
        _item_id_diagnostic(cfg, spec.short_name, cfg.seen_languages)

        # Build random baseline (avg(MT,IGT) count per layer, excludes MT∪IGT).
        # Seeded from cfg.random_seed, NOT cfg.seed: cfg.seed also drives few-shot
        # sampling, so reusing it for extra draws would change the prompts and
        # break comparability with the `none` baseline. A non-default seed lands
        # in its own condition name so several draws coexist in one run dir.
        rand_cond = ("ablate-random" if cfg.random_seed == Config.random_seed
                     else f"ablate-random-s{cfg.random_seed}")
        rng = random.Random(cfg.random_seed)
        rand_neurons = build_random_neuron_set(mt_neurons, igt_neurons, intermediate_size, rng)
        print(f"[generate] random control: seed={cfg.random_seed} → condition {rand_cond!r}")

        # Assemble condition → neuron set map
        condition_neuron_map: dict[str, dict[int, torch.Tensor] | None] = {
            "none":               None,
            "ablate-MT":          mt_neurons,
            "ablate-IGT":         igt_neurons,
            rand_cond:            rand_neurons,
            "ablate-intersection": sets_to_tensors(intersection),
            "ablate-mt-only":     sets_to_tensors(mt_only),
            "ablate-igt-only":    sets_to_tensors(igt_only),
        }
        if skip_set_difference:
            del condition_neuron_map["ablate-mt-only"]
            del condition_neuron_map["ablate-igt-only"]

        if cfg.selection in ("contrastive", "both"):
            mt_only_counts  = {l: len(s) for l, s in mt_only.items()}
            igt_only_counts = {l: len(s) for l, s in igt_only.items()}
            mt_pref, igt_pref = select_neurons_contrastive(
                mt_neurons, igt_neurons, a_mt, a_igt,
                mt_only_counts, igt_only_counts,
            )
            # Cache contrastive sets for reproducibility
            for variant, tensor_dict in [("mt-pref", mt_pref), ("igt-pref", igt_pref)]:
                cp = cfg.contrastive_cache_path(spec.short_name, variant)
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_text(json.dumps({str(l): v.tolist() for l, v in tensor_dict.items()}))
            print(f"[generate] Contrastive sets cached for {spec.short_name}")
            condition_neuron_map["ablate-mt-pref"]  = mt_pref
            condition_neuron_map["ablate-igt-pref"] = igt_pref

        # Move all tensors to device
        condition_neuron_map_dev: dict[str, dict[int, torch.Tensor] | None] = {
            cond: ({l: v.to(device) for l, v in ns.items()} if ns is not None else None)
            for cond, ns in condition_neuron_map.items()
        }
        conditions = list(condition_neuron_map_dev.keys())

        # Build eval record dicts for positive-control gate (full sets only)
        seen_b2 = prepare_condition("b2", get_eval_records(cfg, by_lang, cfg.seen_languages))
        seen_b1 = prepare_condition("b1", get_eval_records(cfg, by_lang, cfg.seen_languages))
        eval_seen = {"b2": seen_b2, "b1": seen_b1}

        if not skip_positive_control:
            ok = positive_control_check(
                model, tokenizer,
                condition_neuron_map_dev["ablate-MT"],
                condition_neuron_map_dev["ablate-IGT"],
                eval_seen, dev_recs, cfg, device,
            )
            if not ok:
                del model
                torch.cuda.empty_cache()
                continue

        # Generate all combinations.
        # Loop order: task → lang_set → conditions so that chat_inputs (which
        # depend only on task + lang_set) are built once and reused across all
        # conditions, saving redundant prompt construction.
        for task in ("b2", "b1"):
            max_new = cfg.max_new_tokens_igt if task in COND_GLOSS_OUTPUT else cfg.max_new_tokens_mt
            for lang_set_name, lang_list in lang_sets.items():
                raw_eval = get_eval_records(cfg, by_lang, lang_list)
                records  = prepare_condition(task, raw_eval)

                chat_inputs = build_chat_inputs_for_condition(
                    task, records, dev_recs,
                    num_fewshot=cfg.num_fewshot, seed=cfg.seed,
                )

                for cond in conditions:
                    out_path = (cfg.run_output_dir(spec.short_name) /
                                f"ablation_{task}_{lang_set_name}_{cond}.jsonl")
                    if out_path.exists() and not overwrite:
                        print(f"[generate] Skipping (exists): {out_path.name}")
                        continue

                    print(f"[generate]   {lang_set_name} / task={task} / cond={cond} "
                          f"({len(records)} records) …")
                    out_path.parent.mkdir(parents=True, exist_ok=True)

                    preds = _generate_task(
                        model, tokenizer, records, chat_inputs,
                        condition_neuron_map_dev[cond], device, max_new, cfg.gen_batch_size,
                        desc=f"{task}/{lang_set_name}/{cond}",
                    )

                    with open(out_path, "w", encoding="utf-8") as f:
                        for p in preds:
                            row = {
                                **p,
                                "language_set": lang_set_name,
                                "condition":    cond,
                                "model":        spec.short_name,
                                "task":         task,
                            }
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f"[generate]   → {out_path}")

        del model
        torch.cuda.empty_cache()
