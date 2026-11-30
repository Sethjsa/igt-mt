"""
task-neuron/data.py — Data loading and prompt construction for the neuron pipeline.

Reuses polygloss_bench infrastructure for data loading and prompt formatting so
that our teacher-forced inputs match the inference prompts exactly.
"""

import json
import random
import sys
from pathlib import Path

import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from polygloss_bench.conditions import (
    build_chat_for_condition,
    _build_dev_pool,
    COND_GLOSS_OUTPUT,
)
from polygloss_bench.prompts import _sample_same_lang

from config import Config


# ---------------------------------------------------------------------------
# Raw data loading
# ---------------------------------------------------------------------------

def load_test_by_lang(cfg: Config) -> dict[str, list[dict]]:
    """Load test.jsonl and return records grouped by glottocode (order preserved)."""
    test_path = cfg.data_dir / "test.jsonl"
    by_lang: dict[str, list[dict]] = {}
    with open(test_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            gc = rec["glottocode"]
            by_lang.setdefault(gc, []).append(rec)
    print(f"[data] Loaded test records for {len(by_lang)} languages")
    return by_lang


def load_dev_records(cfg: Config) -> list[dict]:
    dev_path = cfg.data_dir / "dev.jsonl"
    records = []
    with open(dev_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    print(f"[data] Loaded {len(records):,} dev records")
    return records


# ---------------------------------------------------------------------------
# Record filtering by item range
# ---------------------------------------------------------------------------

def get_id_records(cfg: Config, by_lang: dict[str, list[dict]], lang_list: list[str]) -> list[dict]:
    """Items cfg.id_item_start..cfg.id_item_end (1-indexed, inclusive) for each lang."""
    records = []
    for gc in lang_list:
        items = by_lang.get(gc, [])
        # Convert 1-indexed inclusive range to 0-indexed slice
        chunk = items[cfg.id_item_start - 1 : cfg.id_item_end]
        records.extend(chunk)
    print(f"[data] ID records: {len(records):,} across {len(lang_list)} langs")
    return records


def get_eval_records(cfg: Config, by_lang: dict[str, list[dict]], lang_list: list[str]) -> list[dict]:
    """Items cfg.eval_item_start+ (1-indexed) for each lang, capped at max_eval_per_lang."""
    records = []
    for gc in lang_list:
        items = by_lang.get(gc, [])
        chunk = items[cfg.eval_item_start - 1:]
        if cfg.max_eval_per_lang is not None:
            chunk = chunk[:cfg.max_eval_per_lang]
        records.extend(chunk)
    cap_str = f" (capped at {cfg.max_eval_per_lang}/lang)" if cfg.max_eval_per_lang else ""
    print(f"[data] Eval records: {len(records):,} across {len(lang_list)} langs{cap_str}")
    return records


# ---------------------------------------------------------------------------
# Teacher-forced sequence construction
# ---------------------------------------------------------------------------

def build_teacher_forced_inputs(
    records: list[dict],
    task: str,
    dev_records: list[dict],
    cfg: Config,
    tokenizer,
    verbose_first: bool = False,
) -> list[dict]:
    """Build tokenised teacher-forced inputs for activation recording.

    Returns a list of dicts with:
        input_ids:    LongTensor [1, full_seq_len]
        source_mask:  BoolTensor [full_seq_len] — True at query source tokens
        target_mask:  BoolTensor [full_seq_len] — True at query target tokens
        record:       the original data record (for metadata)
    """
    # task "b1" → IGT (source → gloss), task "b2" → MT (source → translation)
    cond = task  # "b1" or "b2"
    dev_pool = _build_dev_pool(cond, dev_records)
    rng = random.Random(cfg.seed)

    # Gold completion wrapper depends on condition output type
    def gold_completion(rec: dict) -> str:
        if cond in COND_GLOSS_OUTPUT:
            gls = rec.get("glosses", "")
            return f"<gloss>{gls}</gloss>"
        else:
            tgt = rec.get("translation", "")
            return f"<translation>{tgt}</translation>"

    results = []
    for i, rec in enumerate(records):
        fewshot = _sample_same_lang(rec["glottocode"], dev_pool, cfg.num_fewshot, rng)
        chat_msgs = build_chat_for_condition(cond, rec, fewshot)

        # Build the full message list: prompt + gold assistant turn
        full_msgs = chat_msgs + [{"role": "assistant", "content": gold_completion(rec)}]

        # Tokenise in three passes to locate boundaries without special-token ambiguity.
        # apply_chat_template with tokenize=True may return a BatchEncoding or a plain list
        # depending on the transformers version; _tok_ids normalises to a plain list.

        def _tok_ids(msgs, add_gen_prompt):
            out = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=add_gen_prompt,
            )
            return out["input_ids"] if hasattr(out, "__getitem__") and not isinstance(out, list) else out

        prefix_ids = _tok_ids(chat_msgs[:-1], False)   # all but the final user message
        prompt_ids = _tok_ids(chat_msgs,       True)    # prompt up to assistant turn start
        full_ids_list = _tok_ids(full_msgs,    False)   # complete sequence incl. gold
        full_ids = torch.tensor(full_ids_list, dtype=torch.long).unsqueeze(0)  # [1, seq]

        full_len = full_ids.shape[1]
        source_start = len(prefix_ids)    # where the final user message begins
        source_end = len(prompt_ids)      # where assistant response begins
        target_start = source_end
        target_end = full_len

        source_mask = torch.zeros(full_len, dtype=torch.bool)
        source_mask[source_start:source_end] = True

        target_mask = torch.zeros(full_len, dtype=torch.bool)
        target_mask[target_start:target_end] = True

        if verbose_first and i == 0:
            _print_token_region_debug(tokenizer, full_ids[0], source_mask, target_mask, rec)

        results.append({
            "input_ids":   full_ids,          # [1, full_len]
            "source_mask": source_mask,        # [full_len]
            "target_mask": target_mask,        # [full_len]
            "record":      rec,
        })

    print(f"[data] Built {len(results):,} teacher-forced inputs for task={task}")
    return results


def get_region_mask(inp: dict, token_region: str) -> Tensor:
    """Return a boolean index mask for the chosen token_region."""
    if token_region == "source":
        return inp["source_mask"]
    elif token_region == "target":
        return inp["target_mask"]
    elif token_region == "all":
        return inp["source_mask"] | inp["target_mask"]
    else:
        raise ValueError(f"Unknown token_region: {token_region!r}")


# ---------------------------------------------------------------------------
# Debug helper — called once during smoke-test
# ---------------------------------------------------------------------------

def _print_token_region_debug(tokenizer, full_ids: Tensor, source_mask, target_mask, rec):
    """Print token-region masks to confirm query tokens exclude exemplar tokens."""
    tokens = tokenizer.convert_ids_to_tokens(full_ids.tolist())
    n = len(tokens)
    print(f"\n[data] Token-region debug for: {rec.get('transcription', '')!r}")
    print(f"  Full seq length: {n} tokens")
    print(f"  Source mask tokens ({source_mask.sum().item()} tokens):")
    src_toks = [tokens[i] for i in range(n) if source_mask[i]]
    print("   ", " ".join(src_toks[:40]))
    print(f"  Target mask tokens ({target_mask.sum().item()} tokens):")
    tgt_toks = [tokens[i] for i in range(n) if target_mask[i]]
    print("   ", " ".join(tgt_toks[:40]))
    print()
