"""
task-neuron/data.py — Data loading and prompt construction for the neuron pipeline.

Reuses polygloss_bench infrastructure for b1 (IGT) and b2 (MT) so teacher-forced
inputs match inference prompts exactly, and adds two matched control tasks:
  - eng: English-only sentence unscrambling (lowercased, punctuation-stripped,
         deterministically shuffled words → restored grammatical English sentence)
         on the exact same English target sentences as MT (zero foreign text, zero
         linguistic analysis) — forces genuine English syntactic composition &
         fluency rather than trivial copying, cleanly isolating English-generation
         and always-on backbone neurons.
  - seg: Zero-English morpheme segmentation (src → segmentation) on items with
         genuine morpheme boundaries — isolates formal morphological analysis
         without English metalanguage.

Fixes vs. original pipeline:
  1. Passes enable_thinking=False for Qwen3 / Qwen3.5 tokenizers in teacher-forced
     recording (matching generate.py).
  2. Masks strictly the content tokens INSIDE <tag>...</tag> (excluding XML
     wrapper tags and EOS) so target-region activations aren't contaminated by
     task-specific wrapper tokens.
  3. Computes token-level b1_lex_mask (lowercase stems) and b1_gram_mask
     (UPPERCASE Leipzig grammatical tags) during b1 recording at zero extra GPU
     cost.
"""

import json
import random
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from polygloss_bench.conditions import (
    build_chat_for_condition,
    build_chat_inputs_for_condition,
    prepare_condition,
    _build_dev_pool,
    COND_GLOSS_OUTPUT,
)
from polygloss_bench.prompts import _sample_same_lang

from config import Config

TASK_XML_TAG: dict[str, str] = {
    "b1":  "gloss",
    "b2":  "translation",
    "seg": "segmentation",
    "eng": "output",
}

_SYS_SEG = (
    "You are an expert morphological annotator. "
    "Segment the given source text into morphemes separated by '-' or '='. "
    "Output only the segmented text inside <segmentation>...</segmentation> tags. "
    "Do not add any explanation."
)

_SYS_ENG = (
    "You are an expert English editor. "
    "Reorder the scrambled English words into a grammatical English sentence, "
    "restoring standard capitalization and punctuation. "
    "Output only the restored sentence inside <output>...</output> tags. "
    "Do not add any explanation."
)

_PUNCT_RE = re.compile(r"[^\w\s'-]+", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Control-task helpers
# ---------------------------------------------------------------------------

def has_real_segmentation(rec: dict) -> bool:
    """Return True if record has genuine morpheme boundaries beyond transcription."""
    src = (rec.get("transcription") or "").strip()
    seg = (rec.get("segmentation") or "").strip()
    if not src or not seg:
        return False
    src_b = src.count("-") + src.count("=")
    seg_b = seg.count("-") + seg.count("=")
    return seg_b > src_b


def degrade_english(text: str) -> str:
    """Lowercase, strip punctuation, and deterministically scramble word order.

    Forces genuine English syntactic composition and fluency (rather than trivial
    surface copying) while producing the exact same English target tokens as MT.
    Deterministic across Python processes via CRC32 of the input string.
    """
    s = _SPACE_RE.sub(" ", _PUNCT_RE.sub(" ", text.lower())).strip()
    words = s.split()
    if len(words) < 2 or len(set(words)) < 2:
        return s
    rng = random.Random(zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF)
    shuffled = list(words)
    for _ in range(10):
        rng.shuffle(shuffled)
        if shuffled != words:
            break
    if shuffled == words:
        shuffled = words[1:] + words[:1]
    return " ".join(shuffled)


def _seg_request(lang_name: str, transcription: str) -> str:
    return (
        f"Segment the following {lang_name} text into morphemes.\n\n"
        f"Text in {lang_name}: {transcription}\n\n"
        f"Segmentation:"
    )


def _eng_request(text: str) -> str:
    return (
        "Reorder these scrambled words into a grammatical English sentence "
        "with standard capitalization and punctuation.\n\n"
        f"Words: {degrade_english(text)}\n\n"
        "Sentence:"
    )


def _gold_content(task: str, rec: dict) -> str:
    if task == "b1":
        gls = rec.get("glosses", "")
        return " ".join(gls) if isinstance(gls, list) else str(gls)
    elif task == "b2":
        return str(rec.get("translation", ""))
    elif task == "seg":
        return str(rec.get("segmentation", ""))
    elif task == "eng":
        return str(rec.get("translation", ""))
    else:
        raise ValueError(f"Unknown task: {task!r}")


def _gold_completion(task: str, rec: dict) -> str:
    tag = TASK_XML_TAG[task]
    return f"<{tag}>{_gold_content(task, rec)}</{tag}>"


def _build_task_dev_pool(task: str, dev_records: list[dict]) -> dict[str, list[dict]]:
    if task in ("b1", "b2"):
        return _build_dev_pool(task, dev_records)
    pool: dict[str, list[dict]] = defaultdict(list)
    for r in dev_records:
        if task == "seg":
            if has_real_segmentation(r):
                pool[r["glottocode"]].append(r)
        elif task == "eng":
            if (r.get("translation") or "").strip():
                pool[r["glottocode"]].append(r)
        else:
            raise ValueError(f"Unknown task: {task!r}")
    return pool


def _sample_fewshot_for_task(
    task: str,
    gc: str,
    dev_pool: dict[str, list[dict]],
    all_valid_dev: list[dict],
    num_fewshot: int,
    rng: random.Random,
) -> list[dict]:
    if task in ("b1", "b2"):
        return _sample_same_lang(gc, dev_pool, num_fewshot, rng)
    candidates = dev_pool.get(gc, [])
    if len(candidates) >= num_fewshot:
        return rng.sample(candidates, num_fewshot)
    # Pad with other valid dev items if same-language dev has fewer than num_fewshot
    chosen = list(candidates)
    needed = num_fewshot - len(chosen)
    if needed > 0 and all_valid_dev:
        fallback = [r for r in all_valid_dev if r.get("glottocode") != gc]
        if fallback:
            chosen.extend(rng.sample(fallback, min(needed, len(fallback))))
    return chosen


def build_chat_for_task(task: str, rec: dict, fewshot: list[dict]) -> list[dict]:
    """Build single-turn few-shot chat message list for any task in {b1, b2, seg, eng}."""
    if task in ("b1", "b2"):
        return build_chat_for_condition(task, rec, fewshot)
    elif task == "seg":
        msgs: list[dict] = [{"role": "system", "content": _SYS_SEG}]
        for ex in fewshot:
            ex_lang = ex.get("lang_name") or ex.get("glottocode", "")
            msgs.append({"role": "user", "content": _seg_request(ex_lang, ex["transcription"])})
            msgs.append({"role": "assistant", "content": _gold_completion("seg", ex)})
        lang = rec.get("lang_name") or rec.get("glottocode", "")
        msgs.append({"role": "user", "content": _seg_request(lang, rec["transcription"])})
        return msgs
    elif task == "eng":
        msgs = [{"role": "system", "content": _SYS_ENG}]
        for ex in fewshot:
            msgs.append({"role": "user", "content": _eng_request(ex["translation"])})
            msgs.append({"role": "assistant", "content": _gold_completion("eng", ex)})
        msgs.append({"role": "user", "content": _eng_request(rec["translation"])})
        return msgs
    else:
        raise ValueError(f"Unknown task: {task!r}")


def prepare_task_records(task: str, raw_records: list[dict]) -> list[dict]:
    """Filter/prepare evaluation or ID records for any task in {b1, b2, seg, eng}."""
    if task in ("b1", "b2"):
        return prepare_condition(task, raw_records)
    elif task == "seg":
        return [r for r in raw_records if has_real_segmentation(r)]
    elif task == "eng":
        return [r for r in raw_records if (r.get("translation") or "").strip()]
    else:
        raise ValueError(f"Unknown task: {task!r}")


def build_chat_inputs_for_task(
    task: str,
    records: list[dict],
    dev_records: list[dict],
    num_fewshot: int = 10,
    seed: int = 42,
) -> list[list[dict]]:
    """Build chat inputs parallel to `records` for any task in {b1, b2, seg, eng}."""
    if task in ("b1", "b2"):
        return build_chat_inputs_for_condition(
            task, records, dev_records, num_fewshot=num_fewshot, seed=seed,
        )
    dev_pool = _build_task_dev_pool(task, dev_records)
    all_valid_dev = [r for items in dev_pool.values() for r in items]
    rng = random.Random(seed)
    return [
        build_chat_for_task(
            task, rec,
            _sample_fewshot_for_task(task, rec["glottocode"], dev_pool, all_valid_dev, num_fewshot, rng),
        )
        for rec in records
    ]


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

def get_id_records(
    cfg: Config,
    by_lang: dict[str, list[dict]],
    lang_list: list[str],
    task: str | None = None,
) -> list[dict]:
    """Items cfg.id_item_start..cfg.id_item_end (1-indexed, inclusive) for each lang.

    When task=='seg', filters to genuinely segmented items per language first
    so languages with partial segmentation still yield up to 25 clean ID items.
    """
    records = []
    for gc in lang_list:
        items = by_lang.get(gc, [])
        if task == "seg":
            items = [r for r in items if has_real_segmentation(r)]
            if len(items) < 5:
                continue
        elif task == "eng":
            items = [r for r in items if (r.get("translation") or "").strip()]
        chunk = items[cfg.id_item_start - 1 : cfg.id_item_end]
        records.extend(chunk)
    print(f"[data] ID records ({task or 'any'}): {len(records):,} across {len(lang_list)} candidate langs")
    return records


def get_eval_records(
    cfg: Config,
    by_lang: dict[str, list[dict]],
    lang_list: list[str],
    task: str | None = None,
) -> list[dict]:
    """Items cfg.eval_item_start+ (1-indexed) for each lang, capped at max_eval_per_lang.

    For task=='seg', requires at least 10 eval items (len >= eval_item_start + 9)
    so languages with only 1–2 segmented items don't inject extreme per-language noise.
    """
    records = []
    for gc in lang_list:
        items = by_lang.get(gc, [])
        if task == "seg":
            items = [r for r in items if has_real_segmentation(r)]
            if len(items) < cfg.eval_item_start + 9:
                continue
        elif task == "eng":
            items = [r for r in items if (r.get("translation") or "").strip()]
        chunk = items[cfg.eval_item_start - 1 :]
        if cfg.max_eval_per_lang is not None:
            chunk = chunk[:cfg.max_eval_per_lang]
        records.extend(chunk)
    cap_str = f" (capped at {cfg.max_eval_per_lang}/lang)" if cfg.max_eval_per_lang else ""
    print(f"[data] Eval records ({task or 'any'}): {len(records):,} across {len(lang_list)} candidate langs{cap_str}")
    return records


# ---------------------------------------------------------------------------
# Teacher-forced sequence construction & token masking
# ---------------------------------------------------------------------------

def _template_kwargs(tokenizer) -> dict:
    name = getattr(tokenizer, "name_or_path", "") or ""
    if "qwen3" in name.lower():
        return {"enable_thinking": False}
    return {}


def _encode_no_special(tokenizer, text: str) -> list[int]:
    out = tokenizer(text, add_special_tokens=False)
    ids = out["input_ids"]
    return list(ids)


def _content_char_classes(content: str) -> list[int]:
    """Per-character class labels on b1 gloss content: 0=skip/delim, 1=lex, 2=gram.

    Uses the exact same rule as glossing/eval.py: morphemes delimited by
    whitespace / '-' / '=' with isupper()==True → gram, else → lex (skipping
    non-alphabetic tokens and [SEP]/[UNK]).
    """
    char_cls = [0] * len(content)
    for m in re.finditer(r"[^\s\-=]+", content):
        tok = m.group(0)
        if tok in ("[SEP]", "[UNK]") or not any(c.isalpha() for c in tok):
            continue
        cls = 2 if tok.isupper() else 1
        for pos in range(m.start(), m.end()):
            char_cls[pos] = cls
    return char_cls


def _compute_masks_from_offsets(
    offsets: list[tuple[int, int]],
    src_span: tuple[int, int],
    tgt_span: tuple[int, int],
    content: str | None = None,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    """Compute exact token masks directly from single-pass full_str offset_mapping.

    Immune to BPE / SentencePiece cross-boundary token merges between prompt,
    opening XML tag, content, and closing XML tag.
    """
    full_len = len(offsets)
    source_mask = torch.zeros(full_len, dtype=torch.bool)
    target_mask = torch.zeros(full_len, dtype=torch.bool)
    lex_mask = torch.zeros(full_len, dtype=torch.bool) if content is not None else None
    gram_mask = torch.zeros(full_len, dtype=torch.bool) if content is not None else None
    char_cls = _content_char_classes(content) if content is not None else None

    src_c0, src_c1 = src_span
    tgt_c0, tgt_c1 = tgt_span

    for tok_idx, (c0, c1) in enumerate(offsets):
        if c1 <= c0:
            continue
        # Source mask: any token whose character span overlaps the final user turn
        if c1 > src_c0 and c0 < src_c1:
            source_mask[tok_idx] = True
        # Target mask: tokens overlapping the content strictly inside <tag>...</tag>
        ov0 = max(c0, tgt_c0)
        ov1 = min(c1, tgt_c1)
        if ov1 > ov0:
            # Exclude XML wrapper tokens that only barely touch content unless majority is content
            if (ov1 - ov0) * 2 >= (c1 - c0):
                target_mask[tok_idx] = True
            if char_cls is not None and lex_mask is not None and gram_mask is not None:
                s0 = ov0 - tgt_c0
                s1 = ov1 - tgt_c0
                n_lex = sum(1 for p in range(s0, s1) if char_cls[p] == 1)
                n_gram = sum(1 for p in range(s0, s1) if char_cls[p] == 2)
                if n_gram > n_lex:
                    gram_mask[tok_idx] = True
                elif n_lex > n_gram:
                    lex_mask[tok_idx] = True

    return source_mask, target_mask, lex_mask, gram_mask


def _compute_b1_lex_gram_fallback(
    tokenizer,
    content: str,
    full_ids_list: list[int],
    target_start: int,
    target_end: int,
) -> tuple[Tensor, Tensor]:
    """Cumulative-decode fallback for slow tokenizers without return_offsets_mapping."""
    full_len = len(full_ids_list)
    lex_mask = torch.zeros(full_len, dtype=torch.bool)
    gram_mask = torch.zeros(full_len, dtype=torch.bool)
    if target_end <= target_start or not content:
        return lex_mask, gram_mask

    char_cls = _content_char_classes(content)
    prev_len = 0
    for tok_idx in range(target_start, target_end):
        decoded = tokenizer.decode(
            full_ids_list[target_start : tok_idx + 1],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        cur_len = min(len(content), len(decoded))
        s0 = min(prev_len, len(content))
        s1 = max(s0, cur_len)
        prev_len = cur_len
        if s1 <= s0:
            continue
        n_lex = sum(1 for p in range(s0, s1) if char_cls[p] == 1)
        n_gram = sum(1 for p in range(s0, s1) if char_cls[p] == 2)
        if n_gram > n_lex:
            gram_mask[tok_idx] = True
        elif n_lex > n_gram:
            lex_mask[tok_idx] = True

    return lex_mask, gram_mask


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
        source_mask:  BoolTensor [full_seq_len] — True at final user turn tokens
        target_mask:  BoolTensor [full_seq_len] — True strictly at content tokens
                      inside <tag>...</tag> (excluding XML tags and EOS)
        lex_mask:     BoolTensor [full_seq_len] (task=='b1' only; lowercase stems)
        gram_mask:    BoolTensor [full_seq_len] (task=='b1' only; UPPERCASE tags)
        record:       the original data record (for metadata)
    """
    dev_pool = _build_task_dev_pool(task, dev_records)
    all_valid_dev = [r for items in dev_pool.values() for r in items]
    rng = random.Random(cfg.seed)
    tkw = _template_kwargs(tokenizer)
    tag = TASK_XML_TAG[task]
    use_offsets = bool(getattr(tokenizer, "is_fast", False))

    results = []
    for i, rec in enumerate(records):
        fewshot = _sample_fewshot_for_task(
            task, rec["glottocode"], dev_pool, all_valid_dev, cfg.num_fewshot, rng
        )
        chat_msgs = build_chat_for_task(task, rec, fewshot)
        content = _gold_content(task, rec)

        # Render template strings so boundaries align across all architectures
        # (Qwen3/3.5 with enable_thinking=False, Llama-3.1, EuroLLM, Gemma-4).
        prefix_str = tokenizer.apply_chat_template(
            chat_msgs[:-1], tokenize=False, add_generation_prompt=False, **tkw,
        )
        prompt_str = tokenizer.apply_chat_template(
            chat_msgs, tokenize=False, add_generation_prompt=True, **tkw,
        )
        open_str = prompt_str + f"<{tag}>"
        content_str = open_str + content
        full_str = content_str + f"</{tag}>"

        used_fast = False
        if use_offsets:
            try:
                enc = tokenizer(full_str, add_special_tokens=False, return_offsets_mapping=True)
                full_ids_list = list(enc["input_ids"])
                offsets = enc["offset_mapping"]
                source_mask, target_mask, lex_mask, gram_mask = _compute_masks_from_offsets(
                    offsets,
                    src_span=(len(prefix_str), len(prompt_str)),
                    tgt_span=(len(open_str), len(content_str)),
                    content=(content if task == "b1" else None),
                )
                used_fast = True
            except Exception:
                use_offsets = False

        if not used_fast:
            prefix_ids = _encode_no_special(tokenizer, prefix_str)
            prompt_ids = _encode_no_special(tokenizer, prompt_str)
            open_ids = _encode_no_special(tokenizer, open_str)
            content_ids = _encode_no_special(tokenizer, content_str)
            full_ids_list = _encode_no_special(tokenizer, full_str)

            full_len = len(full_ids_list)
            source_start = min(len(prefix_ids), full_len)
            source_end = min(len(prompt_ids), full_len)
            target_start = min(len(open_ids), full_len)
            target_end = max(target_start, min(len(content_ids), full_len))

            source_mask = torch.zeros(full_len, dtype=torch.bool)
            source_mask[source_start:source_end] = True
            target_mask = torch.zeros(full_len, dtype=torch.bool)
            target_mask[target_start:target_end] = True
            lex_mask = gram_mask = None
            if task == "b1":
                lex_mask, gram_mask = _compute_b1_lex_gram_fallback(
                    tokenizer, content, full_ids_list, target_start, target_end
                )

        full_ids = torch.tensor(full_ids_list, dtype=torch.long).unsqueeze(0)  # [1, seq]

        item: dict = {
            "input_ids":   full_ids,
            "source_mask": source_mask,
            "target_mask": target_mask,
            "record":      rec,
        }
        if task == "b1" and lex_mask is not None and gram_mask is not None:
            item["lex_mask"] = lex_mask
            item["gram_mask"] = gram_mask

        if verbose_first and i == 0:
            _print_token_region_debug(
                tokenizer, full_ids[0], source_mask, target_mask, rec,
                lex_mask=item.get("lex_mask"), gram_mask=item.get("gram_mask"),
            )

        results.append(item)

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
# Debug helper — called once during recording
# ---------------------------------------------------------------------------

def _print_token_region_debug(
    tokenizer,
    full_ids: Tensor,
    source_mask: Tensor,
    target_mask: Tensor,
    rec: dict,
    lex_mask: Tensor | None = None,
    gram_mask: Tensor | None = None,
) -> None:
    """Print token-region masks to confirm query tokens exclude exemplar & XML tokens."""
    tokens = tokenizer.convert_ids_to_tokens(full_ids.tolist())
    n = len(tokens)
    print(f"\n[data] Token-region debug for: {rec.get('transcription', '')!r}")
    print(f"  Full seq length: {n} tokens")
    print(f"  Source mask tokens ({source_mask.sum().item()} tokens):")
    src_toks = [tokens[i] for i in range(n) if source_mask[i]]
    print("   ", " ".join(src_toks[:40]))
    print(f"  Target mask tokens ({target_mask.sum().item()} tokens — content only, no XML/EOS):")
    tgt_toks = [tokens[i] for i in range(n) if target_mask[i]]
    print("   ", " ".join(tgt_toks[:40]))
    if lex_mask is not None and gram_mask is not None:
        lex_toks = [tokens[i] for i in range(n) if lex_mask[i]]
        gram_toks = [tokens[i] for i in range(n) if gram_mask[i]]
        print(f"  IGT lex tokens ({len(lex_toks)}):  {' '.join(lex_toks[:25])}")
        print(f"  IGT gram tokens ({len(gram_toks)}): {' '.join(gram_toks[:25])}")
    print()
