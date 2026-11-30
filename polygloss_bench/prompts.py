"""
polygloss_bench/prompts.py — Prompt templates for MT and IGT benchmarking.

All functions return a chat messages list for use with llm.chat():
  [{"role": "system",    "content": ...},
   {"role": "user",      "content": <ex1_query>},
   {"role": "assistant", "content": <ex1_answer>},
   ...
   {"role": "user",      "content": <target_query>}]

Few-shot examples are always drawn from the same language's dev pool, giving
the model in-language demonstrations rather than cross-lingual context.
prepare_data.py guarantees at least MIN_DEV_PER_LANG (10) examples per language,
so num_fewshot up to 10 is always satisfiable.
"""

import random

# ---------------------------------------------------------------------------
# System messages
# ---------------------------------------------------------------------------

_SYS_MT = (
    "You are an expert multilingual translator. "
    "Output only the translation inside <translation>...</translation> tags. "
    "Do not add any explanation."
)

_SYS_IGT = (
    "You are an expert linguistic annotator specialising in interlinear glossing. "
    "Given a text and its translation, provide the interlinear gloss line inside "
    "<gloss>...</gloss> tags. Use standard Leipzig Glossing Rules notation. "
    "Do not add any explanation."
)

_SYS_IGT_INTER = (
    "You are an expert linguistic annotator specialising in interlinear glossing. "
    "For each morpheme, output GLOSS(morpheme). Morphemes within a word are "
    "separated by hyphens: STEM(stem)-SUFFIX(suffix). Clitics use '='. "
    "Example: ART.M.NOM(Der) man.NOM(Mann) sleep.3SG(schläft) .(.) "
    "Do not add any explanation."
)


# ---------------------------------------------------------------------------
# Same-language few-shot sampler
# ---------------------------------------------------------------------------

def _sample_same_lang(
    target_lang: str,
    dev_by_lang: dict[str, list[dict]],
    num_fewshot: int,
    rng: random.Random,
) -> list[dict]:
    """Sample up to num_fewshot examples from the same language's dev pool."""
    pool = dev_by_lang.get(target_lang, [])
    if not pool:
        return []
    return rng.sample(pool, min(num_fewshot, len(pool)))


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def make_mt_prompt(
    record: dict,
    fewshot: list[dict],
) -> list[dict]:
    """Build chat messages list for an MT record."""
    msgs: list[dict] = [{"role": "system", "content": _SYS_MT}]
    for ex in fewshot:
        msgs.append({"role": "user",      "content": ex["prompt"]})
        msgs.append({"role": "assistant", "content": ex["completion"]})
    msgs.append({"role": "user", "content": record["prompt"]})
    return msgs


def make_igt_prompt(
    record: dict,
    fewshot: list[dict],
) -> list[dict]:
    """Build chat messages list for standard IGT (unsegmented)."""
    msgs: list[dict] = [{"role": "system", "content": _SYS_IGT}]
    for ex in fewshot:
        msgs.append({"role": "user",      "content": ex["prompt"]})
        msgs.append({"role": "assistant", "content": ex["completion"]})
    msgs.append({"role": "user", "content": record["prompt"]})
    return msgs


def make_igt_interleaved_prompt(
    record: dict,
    fewshot: list[dict],
) -> list[dict]:
    """Build chat messages list for interleaved IGT.

    Few-shot assistant turns use fewshot_completion (interleaved format) so the
    model sees the expected output format, while completion stores plain glosses
    for evaluation.
    """
    msgs: list[dict] = [{"role": "system", "content": _SYS_IGT_INTER}]
    for ex in fewshot:
        msgs.append({"role": "user",      "content": ex["prompt"]})
        msgs.append({"role": "assistant", "content": ex.get("fewshot_completion", ex["completion"])})
    msgs.append({"role": "user", "content": record["prompt"]})
    return msgs


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def build_chat_inputs(
    records: list[dict],
    task: str,
    num_fewshot: int = 5,
    dev_by_lang: dict[str, list[dict]] | None = None,
    seed: int = 42,
) -> list[list[dict]]:
    """Build a list of chat message lists for llm.chat().

    Few-shot examples are drawn from the same language's dev pool (dev_by_lang).
    prepare_data.py guarantees ≥10 dev examples per included language, so
    num_fewshot up to 10 is always satisfiable.
    If dev_by_lang is empty or None, prompts are built with no few-shot examples.

    Args:
        records:      Test records prepared by prepare_*_data().
        task:         'mt' | 'igt' | 'igt_interleaved'
        num_fewshot:  Number of same-language few-shot examples (default 5, max 10).
        dev_by_lang:  {glottocode → list[dev_record]} mapping built from devset.
        seed:         RNG seed for reproducible sampling.
    """
    rng = random.Random(seed)
    pool = dev_by_lang or {}

    if task in ("mt", "mt-fr"):
        builder = make_mt_prompt
    elif task == "igt":
        builder = make_igt_prompt
    elif task == "igt_interleaved":
        builder = make_igt_interleaved_prompt
    else:
        raise ValueError(f"Unknown task: {task!r}")

    result = []
    for record in records:
        fewshot = _sample_same_lang(record["lang"], pool, num_fewshot, rng)
        result.append(builder(record, fewshot))

    n_with_fewshot = sum(1 for msgs in result if len(msgs) > 2)
    print(f"[prompts] {task}: built {len(result):,} prompts "
          f"({n_with_fewshot:,} with ≥1 few-shot example)")
    return result
