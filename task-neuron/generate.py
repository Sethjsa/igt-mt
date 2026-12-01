"""
task-neuron/generate.py — Stage 4: Ablation generation.

Supports:
  - Legacy Tan / contrastive / both / LAPE regimes on (b2=MT, b1=IGT).
  - New "contrastive_eng" regime: clean 4-task × 8-condition causal ablation matrix
    with Eng-subtracted equal-budget neuron sets:
      Conditions:
        none, ablate-MT, ablate-IGT, ablate-IGT-lex, ablate-IGT-gram,
        ablate-Seg, ablate-Eng, ablate-random
      Evaluation tasks:
        b2 (MT), b1 (IGT), seg (zero-English morpheme segmentation), eng (English control)

Bug fixes vs. original pipeline:
  1. Preserves model.generation_config.eos_token_id (e.g. Gemma-4 <turn|> and
     Llama-3.1 <|eot_id|>) instead of overwriting with tokenizer.eos_token_id alone.
  2. Loads v2 activation bundles cleanly and passes exact token counts to
     select_neurons_contrastive.
"""

import copy
import json
import os
import random
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

print(f"HF_HOME: {os.environ.get('HF_HOME', '<default>')}")

_token_path = Path(__file__).resolve().parent.parent / "token"
if _token_path.exists():
    os.environ["HF_TOKEN"] = _token_path.read_text().strip()
    print(f"[generate] HF token loaded from {_token_path}")

from config import Config, ModelSpec
from data import (
    TASK_XML_TAG,
    load_test_by_lang,
    load_dev_records,
    get_eval_records,
    prepare_task_records,
    build_chat_inputs_for_task,
)
from hooks import ablation_hooks
from overlap import (
    compute_set_differences,
    sets_to_tensors,
    print_set_size_table,
    activation_rate_summary,
)
from record import load_activation_bundle
from select_neurons import (
    select_for_model_task,
    select_neurons_contrastive,
    select_contrastive_eng_for_model,
)
from polygloss_bench.metrics import chrf_score, extract_xml


# ---------------------------------------------------------------------------
# Random neuron set construction
# ---------------------------------------------------------------------------

def build_random_neuron_set(
    reference_sets: list[dict[int, torch.Tensor]],
    intermediate_size: int,
    rng: random.Random,
    exclude_sets: list[dict[int, torch.Tensor]] | None = None,
) -> dict[int, torch.Tensor]:
    """Per layer: draw a random set disjoint from excluded task sets.

    Matches the mean per-layer distribution across `reference_sets` and uses
    largest-remainder rounding so the global neuron count exactly equals the
    mean total size of `reference_sets`.
    """
    layers = sorted(reference_sets[0].keys())
    excl_list = exclude_sets if exclude_sets is not None else reference_sets

    raw_means = [
        sum(len(ns[l]) if l in ns else 0 for ns in reference_sets) / max(1, len(reference_sets))
        for l in layers
    ]
    target_total = round(sum(raw_means))
    floors = [int(m) for m in raw_means]
    rem = target_total - sum(floors)
    if rem > 0:
        order = sorted(range(len(layers)), key=lambda i: raw_means[i] - floors[i], reverse=True)
        for i in order[:rem]:
            floors[i] += 1

    random_set: dict[int, torch.Tensor] = {}
    for layer_idx, n_needed in zip(layers, floors):
        excluded: set[int] = set()
        for ns in excl_list:
            if layer_idx in ns:
                excluded.update(ns[layer_idx].tolist())
        available = [i for i in range(intermediate_size) if i not in excluded]
        if n_needed > len(available):
            available = list(range(intermediate_size))
        chosen = rng.sample(available, min(n_needed, len(available)))
        random_set[layer_idx] = torch.tensor(sorted(chosen), dtype=torch.long)
    return random_set


def build_freq_matched_random_set(
    reference_set: dict[int, torch.Tensor],
    firing_rates: dict[int, torch.Tensor],
    rng: random.Random,
    exclude_sets: list[dict[int, torch.Tensor]],
) -> dict[int, torch.Tensor]:
    """Per layer: draw disjoint neurons matched 1-to-1 in firing rate to `reference_set`.

    Controls for overall neuron activity (matching both neuron count AND
    activation frequency per layer) by pairing each neuron in `reference_set`
    with a nearby-rate neuron from the disjoint pool in the same layer.
    """
    layers = sorted(reference_set.keys())
    matched: dict[int, torch.Tensor] = {}
    for layer_idx in layers:
        ref_idx = reference_set[layer_idx]
        n_needed = len(ref_idx)
        if n_needed == 0 or layer_idx not in firing_rates:
            matched[layer_idx] = torch.empty(0, dtype=torch.long)
            continue
        rates = firing_rates[layer_idx].float()
        d = rates.shape[0]
        excluded: set[int] = set()
        for ns in exclude_sets:
            if layer_idx in ns:
                excluded.update(ns[layer_idx].tolist())
        avail = [i for i in range(d) if i not in excluded]
        if len(avail) < n_needed:
            avail = list(range(d))
        # Sort available neurons by firing rate; randomize ties via tiny jitter
        avail_pairs = sorted((float(rates[i].item()), rng.random(), i) for i in avail)
        avail_rates = [x[0] for x in avail_pairs]
        avail_ids = [x[2] for x in avail_pairs]

        import bisect
        used = [False] * len(avail_ids)
        chosen: list[int] = []
        # Match target rates in randomized order so greedy nearest-neighbor has no directional bias
        target_rates = [float(rates[int(i)].item()) for i in ref_idx.tolist()]
        rng.shuffle(target_rates)
        n_av = len(avail_ids)
        for tr in target_rates:
            pos = bisect.bisect_left(avail_rates, tr)
            lo, hi = pos - 1, pos
            best = -1
            while lo >= 0 or hi < n_av:
                while lo >= 0 and used[lo]:
                    lo -= 1
                while hi < n_av and used[hi]:
                    hi += 1
                if lo < 0 and hi >= n_av:
                    break
                if lo < 0:
                    best = hi
                    break
                if hi >= n_av:
                    best = lo
                    break
                if abs(avail_rates[lo] - tr) <= abs(avail_rates[hi] - tr):
                    best = lo
                else:
                    best = hi
                break
            if best >= 0:
                used[best] = True
                chosen.append(avail_ids[best])
        matched[layer_idx] = torch.tensor(sorted(chosen), dtype=torch.long)
    return matched


# ---------------------------------------------------------------------------
# Prompt tokenization & EOS resolution
# ---------------------------------------------------------------------------

def _tokenize_prompt(msgs: list[dict], tokenizer: AutoTokenizer):
    """Tokenize one chat prompt. Returns (input_ids [1,L], attention_mask [1,L])."""
    kwargs = {}
    if "qwen3" in (getattr(tokenizer, "name_or_path", "") or "").lower():
        kwargs["enable_thinking"] = False
    out = tokenizer.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt", **kwargs,
    )
    if hasattr(out, "keys"):
        return out["input_ids"], out["attention_mask"]
    return out, torch.ones_like(out)


def _resolve_eos_token_id(model, tokenizer):
    """Preserve all model stop tokens (e.g. Gemma-4 <turn|>, Llama-3.1 <|eot_id|>)."""
    ids: list[int] = []
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        ids.append(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        ids.extend(int(x) for x in gen_eos if x is not None)
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int) and tok_eos not in ids:
        ids.append(tok_eos)
    elif isinstance(tok_eos, (list, tuple)):
        for x in tok_eos:
            if x is not None and int(x) not in ids:
                ids.append(int(x))
    if not ids:
        return None
    return ids[0] if len(ids) == 1 else ids


def _max_new_for_task(cfg: Config, task: str) -> int:
    return {
        "b1":  cfg.max_new_tokens_igt,
        "b2":  cfg.max_new_tokens_mt,
        "seg": cfg.max_new_tokens_seg,
        "eng": cfg.max_new_tokens_eng,
    }.get(task, cfg.max_new_tokens_mt)


# ---------------------------------------------------------------------------
# Fast pre-tokenization & XML close-tag early stopping
# ---------------------------------------------------------------------------

def _gt_token_ids(tokenizer: AutoTokenizer) -> set[int]:
    """Return token IDs whose string form contains '>' (for cheap XML-tag stop check)."""
    try:
        vocab = tokenizer.get_vocab()
        return {int(tid) for tok_str, tid in vocab.items() if ">" in tok_str}
    except Exception:
        return set()


class _ClosingTagStoppingCriteria(StoppingCriteria):
    """Stop a batch once every sequence has emitted EOS or its closing XML tag.

    Avoids burning decode steps up to `max_new_tokens` on trailing text after
    `</translation>`, `</gloss>`, or `</output>` (score.py extracts only the
    first `<tag>...</tag>` span via `extract_xml`). Only decodes a tiny tail
    when a sequence actually generates a token containing '>'.
    """

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        closing_tag: str,
        prompt_len: int,
        eos_id: int | list[int] | None,
        gt_ids: set[int],
        batch_size: int,
    ):
        self.tokenizer = tokenizer
        self.closing_tag = closing_tag
        self.prompt_len = prompt_len
        if eos_id is None:
            self.eos_set: set[int] = set()
        elif isinstance(eos_id, int):
            self.eos_set = {eos_id}
        else:
            self.eos_set = {int(x) for x in eos_id}
        self.gt_ids = gt_ids
        self.done = [False] * batch_size

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        seq_len = input_ids.shape[1]
        if seq_len <= self.prompt_len:
            return False
        last_toks = input_ids[:, -1].tolist()
        tail_start = max(self.prompt_len, seq_len - 10)
        for i, tok in enumerate(last_toks):
            if self.done[i]:
                continue
            if tok in self.eos_set:
                self.done[i] = True
            elif tok in self.gt_ids:
                tail = self.tokenizer.decode(
                    input_ids[i, tail_start:], skip_special_tokens=True,
                )
                if self.closing_tag in tail:
                    self.done[i] = True
        return all(self.done)


def _pretokenize(
    chat_inputs: list[list[dict]],
    tokenizer: AutoTokenizer,
) -> tuple[list[int], list[torch.Tensor], list[torch.Tensor]]:
    """Tokenize and length-sort prompts once so all conditions/k values reuse them."""
    all_ids, all_masks = [], []
    for msgs in chat_inputs:
        ids, mask = _tokenize_prompt(msgs, tokenizer)
        all_ids.append(ids)
        all_masks.append(mask)
    order = sorted(range(len(all_ids)), key=lambda i: all_ids[i].shape[1], reverse=True)
    sorted_ids   = [all_ids[i]   for i in order]
    sorted_masks = [all_masks[i] for i in order]
    return order, sorted_ids, sorted_masks


# ---------------------------------------------------------------------------
# Single-task generation (batched; exact weight-column ablation via hooks.py)
# ---------------------------------------------------------------------------

def _build_token_budget_batches(
    sorted_ids: list[torch.Tensor],
    max_batch_size: int,
    max_prompt_tokens: int,
) -> list[tuple[int, int]]:
    """Group length-sorted prompts into [start, end) slices bounded by token budget & batch cap.

    Because prompts are sorted descending by length, the longest sequences run
    at smaller batch sizes (preventing 48GB A6000 OOM on Gemma-4 / Qwen3.5)
    while shorter sequences run at full `max_batch_size`.
    """
    batches: list[tuple[int, int]] = []
    n = len(sorted_ids)
    i = 0
    while i < n:
        first_len = int(sorted_ids[i].shape[1])
        budget_bs = max(1, max_prompt_tokens // max(1, first_len)) if max_prompt_tokens > 0 else max_batch_size
        bs = min(max_batch_size, budget_bs)
        j = min(n, i + bs)
        batches.append((i, j))
        i = j
    return batches


def _run_batch_with_oom_backoff(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    b_ids: list[torch.Tensor],
    b_masks: list[torch.Tensor],
    pad_id: int,
    eos_id,
    gen_cfg: GenerationConfig,
    device: str,
    use_tag_stop: bool,
    closing_tag: str | None,
    gt_ids: set[int] | None,
) -> list[str]:
    """Generate one batch, automatically halving and retrying on CUDA OOM."""
    max_len = max(ids.shape[1] for ids in b_ids)
    padded_ids = torch.cat([
        F.pad(ids, (max_len - ids.shape[1], 0), value=pad_id)
        for ids in b_ids
    ], dim=0).to(device, non_blocking=True)
    padded_masks = torch.cat([
        F.pad(mask, (max_len - mask.shape[1], 0), value=0)
        for mask in b_masks
    ], dim=0).to(device, non_blocking=True)

    stop_kwargs = {}
    if use_tag_stop and closing_tag and gt_ids:
        stop_kwargs["stopping_criteria"] = StoppingCriteriaList([
            _ClosingTagStoppingCriteria(
                tokenizer, closing_tag, max_len, eos_id, gt_ids, len(b_ids),
            )
        ])

    try:
        out_ids = model.generate(
            padded_ids,
            attention_mask=padded_masks,
            generation_config=gen_cfg,
            **stop_kwargs,
        )
        new_tokens = out_ids[:, max_len:]
        return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    except torch.cuda.OutOfMemoryError:
        del padded_ids, padded_masks
        torch.cuda.empty_cache()
        if len(b_ids) <= 1:
            raise
        mid = len(b_ids) // 2
        print(f"[generate] CUDA OOM at batch={len(b_ids)} (max_len={max_len}); "
              f"splitting into {mid}+{len(b_ids)-mid}", flush=True)
        left = _run_batch_with_oom_backoff(
            model, tokenizer, b_ids[:mid], b_masks[:mid],
            pad_id, eos_id, gen_cfg, device, use_tag_stop, closing_tag, gt_ids,
        )
        right = _run_batch_with_oom_backoff(
            model, tokenizer, b_ids[mid:], b_masks[mid:],
            pad_id, eos_id, gen_cfg, device, use_tag_stop, closing_tag, gt_ids,
        )
        return left + right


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
    pretokenized: tuple[list[int], list[torch.Tensor], list[torch.Tensor]] | None = None,
    closing_tag: str | None = None,
    gt_ids: set[int] | None = None,
    max_prompt_tokens: int = 24576,
) -> list[dict]:
    """Generate predictions for records under the given ablation (or None for baseline)."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = _resolve_eos_token_id(model, tokenizer)
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
    )

    if pretokenized is None:
        order, sorted_ids, sorted_masks = _pretokenize(chat_inputs, tokenizer)
    else:
        order, sorted_ids, sorted_masks = pretokenized

    batch_ranges = _build_token_budget_batches(sorted_ids, batch_size, max_prompt_tokens)
    sorted_preds: list[str] = []

    use_tag_stop = bool(closing_tag and gt_ids)
    ctx = ablation_hooks(model, layer_neurons) if layer_neurons else _no_op()
    with ctx, torch.inference_mode():
        for b_start, b_end in tqdm(
            batch_ranges,
            total=len(batch_ranges), desc=desc, unit="batch",
            leave=True, dynamic_ncols=True,
        ):
            b_ids   = sorted_ids[b_start:b_end]
            b_masks = sorted_masks[b_start:b_end]
            sorted_preds.extend(
                _run_batch_with_oom_backoff(
                    model, tokenizer, b_ids, b_masks,
                    pad_id, eos_id, gen_cfg, device,
                    use_tag_stop, closing_tag, gt_ids,
                )
            )

    predictions = [""] * len(order)
    for sorted_pos, orig_idx in enumerate(order):
        predictions[orig_idx] = sorted_preds[sorted_pos]

    return [{**rec, "prediction": pred} for rec, pred in zip(records, predictions)]


def _build_english_ppl_chunks(
    records: list[dict],
    tokenizer: AutoTokenizer,
    chunk_len: int = 512,
    max_chunks: int = 32,
) -> list[torch.Tensor]:
    """Pack held-out English target sentences into fixed-length chunks for pure-English LM NLL."""
    texts = [
        (r.get("translation") or "").strip()
        for r in records
        if (r.get("translation") or "").strip()
    ]
    if not texts:
        return []
    joined = "\n".join(texts)
    ids = tokenizer(joined, add_special_tokens=False)["input_ids"]
    chunks: list[torch.Tensor] = []
    for start in range(0, len(ids) - chunk_len + 1, chunk_len):
        chunks.append(torch.tensor(ids[start : start + chunk_len], dtype=torch.long))
        if len(chunks) >= max_chunks:
            break
    if not chunks and len(ids) >= 16:
        chunks.append(torch.tensor(ids[:chunk_len], dtype=torch.long))
    return chunks


def _eval_english_ppl(
    model: AutoModelForCausalLM,
    chunks: list[torch.Tensor],
    layer_neurons: dict[int, torch.Tensor] | None,
    device: str,
    batch_size: int = 4,
) -> dict[str, float]:
    """Compute teacher-forced NLL & perplexity on held-out plain English text (~1–2s/condition)."""
    import math
    if not chunks:
        return {"nll": float("nan"), "ppl": float("nan"), "n_tokens": 0}

    total_nll = 0.0
    total_toks = 0
    ctx = ablation_hooks(model, layer_neurons) if layer_neurons else _no_op()
    with ctx, torch.inference_mode():
        for i in range(0, len(chunks), batch_size):
            batch = torch.stack(chunks[i : i + batch_size], dim=0).to(device, non_blocking=True)
            out = model(input_ids=batch, labels=batch, use_cache=False)
            n_pred = int(batch.shape[0] * (batch.shape[1] - 1))
            total_nll += float(out.loss.item()) * n_pred
            total_toks += n_pred

    mean_nll = total_nll / max(1, total_toks)
    ppl = math.exp(min(mean_nll, 50.0))
    return {"nll": round(mean_nll, 5), "ppl": round(ppl, 4), "n_tokens": total_toks}


@contextmanager
def _no_op():
    yield


# ---------------------------------------------------------------------------
# Positive-control gate
# ---------------------------------------------------------------------------

def _quick_chrf(outputs: list[dict], task: str) -> float:
    tag = TASK_XML_TAG[task]
    hyps = [extract_xml(tag, r["prediction"]) for r in outputs]
    if task in ("b2", "eng"):
        refs = [r.get("translation", "") for r in outputs]
    elif task == "b1":
        refs = [r.get("glosses", "") for r in outputs]
    elif task == "seg":
        refs = [r.get("segmentation", "") for r in outputs]
    else:
        raise ValueError(f"Unknown task: {task!r}")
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
    mt_sample  = eval_seen_records["b2"][:40]
    igt_sample = eval_seen_records["b1"][:40]

    scores: dict[str, dict[str, float]] = {}
    for task, sample, task_neurons, task_label in [
        ("b2", mt_sample,  mt_neurons,  "MT"),
        ("b1", igt_sample, igt_neurons, "IGT"),
    ]:
        max_new = _max_new_for_task(cfg, task)
        chat_inputs = build_chat_inputs_for_task(
            task, sample, dev_records, num_fewshot=cfg.num_fewshot, seed=cfg.seed,
        )
        baseline = _generate_task(
            model, tokenizer, sample, chat_inputs, None, device, max_new,
            cfg.gen_batch_size, desc=f"ctrl/{task_label}/baseline",
        )
        ablated = _generate_task(
            model, tokenizer, sample, chat_inputs, task_neurons, device, max_new,
            cfg.gen_batch_size, desc=f"ctrl/{task_label}/ablated",
        )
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
    failures = [t for t, ok in [("MT", mt_ok), ("IGT", igt_ok)] if not ok]
    print(f"\n[generate] WARNING: Positive-control gate FAILED for {failures}.")
    return False


# ---------------------------------------------------------------------------
# Item-ID diagnostic
# ---------------------------------------------------------------------------

def _item_id_diagnostic(cfg: Config, model_short: str, seen_langs: list[str]) -> None:
    if not seen_langs:
        return
    first_lang = seen_langs[0]
    out_dir = cfg.run_output_dir(model_short)
    none_path = out_dir / "ablation_b2_seen_none.jsonl"
    mt_path   = out_dir / "ablation_b2_seen_ablate-MT.jsonl"
    if not (none_path.exists() and mt_path.exists()):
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
    status = "OK" if sorted(none_ids) == sorted(mt_ids) else "MISMATCH"
    print(f"[generate] Item-ID check ({first_lang}, b2/seen): {status} "
          f"(none={len(none_ids)}, ablate-MT={len(mt_ids)})")


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------

def _random_cond_name(seed: int) -> str:
    return "ablate-random" if seed == Config.random_seed else f"ablate-random-s{seed}"


def _assemble_conditions(
    spec: ModelSpec,
    cfg: Config,
    skip_set_difference: bool,
) -> dict[str, dict[int, torch.Tensor] | None]:
    """Assemble {condition_name → neuron_dict_or_None} for the chosen selection regime."""
    rand_cond = _random_cond_name(cfg.random_seed)
    rng = random.Random(cfg.random_seed)

    b_mt = load_activation_bundle(cfg.activation_cache_path(spec.short_name, "b2"))
    intermediate_size = next(iter(b_mt["counts"].values())).shape[0]

    if cfg.selection == "contrastive_eng":
        sets = select_contrastive_eng_for_model(spec, cfg)
        mt_neurons  = sets["b2"]
        igt_neurons = sets["b1"]
        cmap: dict[str, dict[int, torch.Tensor] | None] = {
            "none":       None,
            "ablate-MT":  mt_neurons,
            "ablate-IGT": igt_neurons,
        }
        if "b1_lex" in sets:
            cmap["ablate-IGT-lex"] = sets["b1_lex"]
        if "b1_gram" in sets:
            cmap["ablate-IGT-gram"] = sets["b1_gram"]
        if "seg" in sets:
            cmap["ablate-Seg"] = sets["seg"]
        if "eng" in sets:
            cmap["ablate-Eng"] = sets["eng"]

        seeds = cfg.random_seeds if cfg.random_seeds else (cfg.random_seed,)
        for rseed in seeds:
            cname = _random_cond_name(rseed)
            cmap[cname] = build_random_neuron_set(
                reference_sets=list(sets.values()),
                intermediate_size=intermediate_size,
                rng=random.Random(rseed),
                exclude_sets=list(sets.values()),
            )

        if cfg.include_freq_random:
            from record import load_activation_rates
            rate_dicts = []
            for t_key in ("b2", "b1", "seg", "eng"):
                rp = cfg.activation_cache_path(spec.short_name, t_key)
                if rp.exists():
                    r_t, _ = load_activation_rates(rp)
                    rate_dicts.append(r_t)
            if rate_dicts:
                mean_rates = {
                    l: sum(rd[l] for rd in rate_dicts) / float(len(rate_dicts))
                    for l in sorted(mt_neurons.keys())
                }
                cmap["ablate-random-freq"] = build_freq_matched_random_set(
                    reference_set=mt_neurons,
                    firing_rates=mean_rates,
                    rng=random.Random(cfg.random_seed),
                    exclude_sets=list(sets.values()),
                )

        print(f"[generate] contrastive_eng conditions ({len(cmap)}): {list(cmap.keys())}")
        for cname, ns in cmap.items():
            if ns is not None:
                print(f"    {cname:18s}: {sum(len(v) for v in ns.values()):,} neurons")
        return cmap

    # Legacy Tan / contrastive / both / LAPE modes
    mt_neurons  = select_for_model_task(spec, "b2", cfg)
    igt_neurons = select_for_model_task(spec, "b1", cfg)
    b_igt = load_activation_bundle(cfg.activation_cache_path(spec.short_name, "b1"))
    a_mt, a_igt = b_mt["counts"], b_igt["counts"]

    intersection, mt_only, igt_only = compute_set_differences(mt_neurons, igt_neurons)
    print(f"\n[generate] Set-difference table — {spec.short_name} | k={cfg.k} | {cfg.token_region}")
    print_set_size_table(mt_neurons, igt_neurons, intersection, mt_only, igt_only)
    activation_rate_summary({l: set(mt_neurons[l].tolist()) for l in mt_neurons}, a_mt, "MT-set")
    activation_rate_summary({l: set(igt_neurons[l].tolist()) for l in igt_neurons}, a_igt, "IGT-set")

    rand_neurons = build_random_neuron_set(
        [mt_neurons, igt_neurons], intermediate_size, rng,
    )
    cmap = {
        "none":                None,
        "ablate-MT":           mt_neurons,
        "ablate-IGT":          igt_neurons,
        rand_cond:             rand_neurons,
        "ablate-intersection": sets_to_tensors(intersection),
        "ablate-mt-only":      sets_to_tensors(mt_only),
        "ablate-igt-only":     sets_to_tensors(igt_only),
    }
    if skip_set_difference:
        del cmap["ablate-mt-only"]
        del cmap["ablate-igt-only"]

    if cfg.selection in ("contrastive", "both"):
        mt_only_counts  = {l: len(s) for l, s in mt_only.items()}
        igt_only_counts = {l: len(s) for l, s in igt_only.items()}
        mt_pref, igt_pref = select_neurons_contrastive(
            mt_neurons, igt_neurons, a_mt, a_igt,
            mt_only_counts, igt_only_counts,
            n_tok_mt=b_mt["n_tokens"], n_tok_igt=b_igt["n_tokens"],
        )
        for variant, tensor_dict in [("mt-pref", mt_pref), ("igt-pref", igt_pref)]:
            cp = cfg.contrastive_cache_path(spec.short_name, variant)
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps({str(l): v.tolist() for l, v in tensor_dict.items()}))
        cmap["ablate-mt-pref"]  = mt_pref
        cmap["ablate-igt-pref"] = igt_pref

    return cmap


def run_generate(
    cfg: Config,
    device: str = "cuda",
    skip_positive_control: bool = False,
    skip_set_difference: bool = False,
    overwrite: bool = False,
    tasks: tuple[str, ...] | None = None,
    k_values: list[float] | None = None,
) -> None:
    assert cfg.seen_languages and cfg.unseen_languages, \
        "seen_languages and unseen_languages must be set before generation"

    if tasks is None:
        tasks = ("b2", "b1", "seg", "eng") if cfg.selection == "contrastive_eng" else ("b2", "b1")

    k_list = list(k_values) if k_values else [cfg.k]

    by_lang  = load_test_by_lang(cfg)
    dev_recs = load_dev_records(cfg)
    lang_sets = {"seen": cfg.seen_languages, "unseen": cfg.unseen_languages}

    for spec in cfg.models:
        print(f"\n[generate] === {spec.short_name} (selection={cfg.selection}, k={k_list}) ===")

        dtype = getattr(torch, spec.dtype)
        tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
        attn_kwargs = {"attn_implementation": "sdpa"} if cfg.use_flash_attention else {}
        model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, torch_dtype=dtype, device_map=device, **attn_kwargs
        )
        model.eval()
        print(f"[generate] Resolved eos_token_id={_resolve_eos_token_id(model, tokenizer)}")

        if cfg.use_compile:
            print("[generate] Compiling model (torch.compile mode='reduce-overhead') …")
            try:
                model = torch.compile(model, mode="reduce-overhead", dynamic=True)
            except Exception as e:
                print(f"[generate] torch.compile failed ({e}), continuing without compilation")

        gt_ids = _gt_token_ids(tokenizer)
        print(f"[generate] Pre-tokenizing prompts once across {len(k_list)} k-value(s) …", flush=True)
        task_cache: dict[tuple[str, str], tuple[list[dict], list[list[dict]], tuple]] = {}
        for task in tasks:
            for lang_set_name, lang_list in lang_sets.items():
                raw_eval = get_eval_records(cfg, by_lang, lang_list, task=task)
                records  = prepare_task_records(task, raw_eval)
                if not records:
                    continue
                chat_inputs = build_chat_inputs_for_task(
                    task, records, dev_recs,
                    num_fewshot=cfg.num_fewshot, seed=cfg.seed,
                )
                pretok = _pretokenize(chat_inputs, tokenizer)
                task_cache[(task, lang_set_name)] = (records, chat_inputs, pretok)

        first_none_paths: dict[tuple[str, str], Path] = {}
        # Build held-out plain English LM chunks once from unseen-language translations (~1–2s/cond)
        eng_ppl_records = (
            task_cache[("b2", "unseen")][0]
            if ("b2", "unseen") in task_cache
            else (task_cache[("eng", "unseen")][0] if ("eng", "unseen") in task_cache else [])
        )
        eng_ppl_chunks = _build_english_ppl_chunks(eng_ppl_records, tokenizer)
        cached_none_eng_ppl: dict[str, float] | None = None

        for kval in k_list:
            kcfg = copy.copy(cfg)
            kcfg.k = kval
            print(f"\n[generate] --- {spec.short_name} | k={kval} ---", flush=True)

            condition_neuron_map = _assemble_conditions(spec, kcfg, skip_set_difference)
            _item_id_diagnostic(kcfg, spec.short_name, kcfg.seen_languages)

            condition_neuron_map_dev: dict[str, dict[int, torch.Tensor] | None] = {
                cond: ({l: v.to(device) for l, v in ns.items()} if ns is not None else None)
                for cond, ns in condition_neuron_map.items()
            }
            conditions = list(condition_neuron_map_dev.keys())

            if not skip_positive_control and "b2" in tasks and "b1" in tasks:
                eval_seen = {
                    "b2": task_cache[("b2", "seen")][0],
                    "b1": task_cache[("b1", "seen")][0],
                }
                ok = positive_control_check(
                    model, tokenizer,
                    condition_neuron_map_dev["ablate-MT"],
                    condition_neuron_map_dev["ablate-IGT"],
                    eval_seen, dev_recs, kcfg, device,
                )
                if not ok:
                    continue

            # Pure-English LM perplexity control (~1–2s per condition, zero generation)
            if eng_ppl_chunks:
                ppl_path = kcfg.run_output_dir(spec.short_name) / "ablation_eng_ppl.json"
                ppl_results: dict[str, dict[str, float]] = {}
                if ppl_path.exists() and not overwrite:
                    try:
                        ppl_results = json.loads(ppl_path.read_text())
                    except Exception:
                        ppl_results = {}
                for cond in conditions:
                    if cond in ppl_results and not overwrite:
                        if cond == "none" and cached_none_eng_ppl is None:
                            cached_none_eng_ppl = ppl_results["none"]
                        continue
                    if cond == "none" and cached_none_eng_ppl is not None:
                        ppl_results["none"] = cached_none_eng_ppl
                        continue
                    res = _eval_english_ppl(model, eng_ppl_chunks, condition_neuron_map_dev[cond], device)
                    ppl_results[cond] = res
                    if cond == "none":
                        cached_none_eng_ppl = res
                    print(f"[generate]   eng_ppl k={kval} | {cond:18s}: nll={res['nll']:.4f}, ppl={res['ppl']:.2f}", flush=True)
                ppl_path.parent.mkdir(parents=True, exist_ok=True)
                ppl_path.write_text(json.dumps(ppl_results, indent=2))

            for task in tasks:
                max_new = _max_new_for_task(kcfg, task)
                closing_tag = f"</{TASK_XML_TAG[task]}>"
                for lang_set_name in lang_sets:
                    if (task, lang_set_name) not in task_cache:
                        print(f"[generate] WARN: 0 eval records for task={task}/{lang_set_name}, skipping")
                        continue
                    records, chat_inputs, pretok = task_cache[(task, lang_set_name)]

                    for cond in conditions:
                        out_path = (
                            kcfg.run_output_dir(spec.short_name)
                            / f"ablation_{task}_{lang_set_name}_{cond}.jsonl"
                        )
                        if out_path.exists() and not overwrite:
                            print(f"[generate] Skipping (exists): {out_path.name}")
                            if cond == "none":
                                first_none_paths.setdefault((task, lang_set_name), out_path)
                            continue

                        # Reuse k-invariant 'none' baseline across k values
                        if cond == "none" and (task, lang_set_name) in first_none_paths:
                            src_none = first_none_paths[(task, lang_set_name)]
                            if src_none.exists() and src_none != out_path:
                                out_path.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(src_none, out_path)
                                print(f"[generate] Reused 'none' baseline → {out_path.name}")
                                continue

                        print(f"[generate]   k={kval} | {lang_set_name} / task={task} / cond={cond} "
                              f"({len(records)} records) …", flush=True)
                        out_path.parent.mkdir(parents=True, exist_ok=True)

                        preds = _generate_task(
                            model, tokenizer, records, chat_inputs,
                            condition_neuron_map_dev[cond], device, max_new,
                            kcfg.gen_batch_size, desc=f"k={kval}/{task}/{lang_set_name}/{cond}",
                            pretokenized=pretok,
                            closing_tag=closing_tag,
                            gt_ids=gt_ids,
                            max_prompt_tokens=kcfg.max_prompt_tokens,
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
                        if cond == "none":
                            first_none_paths.setdefault((task, lang_set_name), out_path)

            # Score each k immediately on completion so partial multi-k runs have scores on disk
            if len(k_list) > 1:
                try:
                    from score import run_score
                    score_cfg = copy.copy(kcfg)
                    score_cfg.models = [spec]
                    run_score(score_cfg)
                except Exception as e:
                    print(f"[generate] WARN: inline scoring failed for k={kval} ({e}); run score stage separately")

        del model
        torch.cuda.empty_cache()
