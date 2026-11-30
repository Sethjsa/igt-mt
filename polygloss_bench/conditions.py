"""
polygloss_bench/conditions.py — The 6 evaluation conditions for gloss/MT analysis.

All conditions use single-turn prompts (Ginn et al. 2026): context is embedded in the
user message body.  Structure: [system] + N × [user, assistant] + [user].

Conditions:
  B1: source → gloss              (10-shot; no context)
  B2: source → MT                 (10-shot; no context)
  G1: source + gold_gloss → MT    (10-shot; gloss embedded in user message)
  G2: source + gold_MT → gloss    (10-shot; translation embedded in user message)
  S1: source + self_gloss → MT    (10-shot; needs B1 JSONL for self-predictions)
  S2: source + self_MT → gloss    (10-shot; needs B2 JSONL for self-predictions)

Output:  results/bench/{model}/cond_{condition}.jsonl
Scoring: evaluate.py --task igt  (for b1/g2/s2)
         evaluate.py --task mt   (for b2/g1/s1)
"""

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "glossing" / "src"))

from glossing.igt import gloss_string_to_word_glosses

from polygloss_bench.metrics import extract_xml, extract_mt_prediction

def extract_igt_prediction(pred: str) -> str:
    return extract_xml("gloss", pred)
from polygloss_bench.prompts import _sample_same_lang

# ---------------------------------------------------------------------------
# Which task metric each condition uses for scoring
# ---------------------------------------------------------------------------

COND_SCORE_TASK: dict[str, str] = {
    "b1":  "igt",
    "b2":  "mt",
    "g1":  "mt",
    "g2":  "igt",
    "s1":  "mt",
    "s2":  "igt",
    "g1l": "mt",   # source + lex-only gold gloss → MT
    "g1g": "mt",   # source + gram-only gold gloss → MT
}

# Conditions whose generated output is a gloss (→ 768 max tokens in vLLM)
COND_GLOSS_OUTPUT: frozenset[str] = frozenset({"b1", "g2", "s2"})

# ---------------------------------------------------------------------------
# System messages
# ---------------------------------------------------------------------------

# B1, G2, S2 — model outputs a gloss
_SYS_GLOSS = (
    "You are an expert linguistic annotator specialising in interlinear glossing. "
    "Given a source text, provide the interlinear gloss line inside "
    "<gloss>...</gloss> tags. "
    "Use standard Leipzig Glossing Rules notation. Do not add any explanation."
)

# B2, G1, S1 — model outputs a translation
_SYS_MT = (
    "You are an expert multilingual translator. "
    "Output only the translation inside <translation>...</translation> tags. "
    "Do not add any explanation."
)

# ---------------------------------------------------------------------------
# Turn text helpers (Ginn et al. 2026 single-turn format)
# ---------------------------------------------------------------------------

def _gloss_request(lang_name: str, transcription: str, translation: str | None = None) -> str:
    msg = f"Predict the glosses for the following {lang_name} text.\n\nText in {lang_name}: {transcription}"
    if translation:
        msg += f"\nTranslation in English: {translation}"
    msg += "\n\nGlosses:"
    return msg


def _mt_request(lang_name: str, transcription: str, glosses: str | None = None) -> str:
    msg = f"Translate the following {lang_name} text into English.\n\nText in {lang_name}: {transcription}"
    if glosses:
        msg += f"\nGlosses: {glosses}"
    msg += "\n\nTranslation in English:"
    return msg



# ---------------------------------------------------------------------------
# Prepare functions — filter and build structured record dicts
# ---------------------------------------------------------------------------

def _gls_str(r: dict) -> str:
    gls = r.get("glosses", "")
    return " ".join(gls) if isinstance(gls, list) else gls


def filter_gloss(gloss_string: str, keep: str) -> str:
    """Return a gloss string with only stem ('stem') or gram ('gram') morphemes.

    Removed morphemes are replaced with [UNK], preserving hyphen/equals delimiters
    so the morpheme slot structure remains visible to the model.
    Classification: morpheme.isupper() == True → gram, else → stem.
    This matches the rule used in the glossing module for stem/gram F1.
    """
    words = gloss_string_to_word_glosses(gloss_string)
    filtered_words = []
    for word in words:
        parts = re.split(r"([-=])", word)  # delimiters captured and interleaved
        out = []
        for tok in parts:
            if tok in ("-", "="):
                out.append(tok)
            elif not tok:
                continue
            elif (keep == "gram") == tok.isupper():
                out.append(tok)
            else:
                out.append("[UNK]")
        filtered_words.append("".join(out))
    return " ".join(filtered_words)


def _base_record(r: dict, condition: str, completion: str) -> dict:
    return {
        "condition":     condition,
        "task":          COND_SCORE_TASK[condition],
        "completion":    completion,
        "lang":          r.get("glottocode", r.get("lang", "")),
        "lang_name":     r.get("lang_name", ""),
        "family":        r.get("family", ""),
        "glottocode":    r.get("glottocode", ""),
        "group":         r.get("group"),
        "transcription": r.get("transcription", ""),
        "translation":   r.get("translation", ""),
        "glosses":       _gls_str(r),
        "dataset":       "polygloss",
        "split":         r.get("hf_split", r.get("split", "")),
        "hf_index":      r.get("hf_index"),
    }


def prepare_b1(records: list[dict]) -> list[dict]:
    """B1: source only → gloss (no translation context)."""
    out = []
    for r in records:
        gls = _gls_str(r).strip()
        src = r.get("transcription", "").strip()
        if not gls or not src:
            continue
        out.append(_base_record(r, "b1", f"<gloss>{gls}</gloss>"))
    return out


def prepare_b2(records: list[dict]) -> list[dict]:
    """B2: source only → MT (src→eng)."""
    out = []
    for r in records:
        src = r.get("transcription", "").strip()
        tgt = r.get("translation", "").strip()
        if not src or not tgt:
            continue
        rec = _base_record(r, "b2", f"<translation>{tgt}</translation>")
        rec["direction"] = "src_to_eng"
        out.append(rec)
    return out


def prepare_g1(records: list[dict]) -> list[dict]:
    """G1: source + gold gloss → MT."""
    out = []
    for r in records:
        src = r.get("transcription", "").strip()
        gls = _gls_str(r).strip()
        tgt = r.get("translation", "").strip()
        if not src or not gls or not tgt:
            continue
        rec = _base_record(r, "g1", f"<translation>{tgt}</translation>")
        rec["direction"] = "src_to_eng"
        out.append(rec)
    return out


def prepare_g1l(records: list[dict]) -> list[dict]:
    """G1L: source + lex-only gold gloss (gram slots → [UNK]) → MT."""
    out = []
    for r in records:
        src = r.get("transcription", "").strip()
        gls = _gls_str(r).strip()
        tgt = r.get("translation", "").strip()
        if not src or not gls or not tgt:
            continue
        rec = _base_record(r, "g1l", f"<translation>{tgt}</translation>")
        rec["direction"] = "src_to_eng"
        out.append(rec)
    return out


def prepare_g1g(records: list[dict]) -> list[dict]:
    """G1G: source + gram-only gold gloss (stem slots → [UNK]) → MT."""
    out = []
    for r in records:
        src = r.get("transcription", "").strip()
        gls = _gls_str(r).strip()
        tgt = r.get("translation", "").strip()
        if not src or not gls or not tgt:
            continue
        rec = _base_record(r, "g1g", f"<translation>{tgt}</translation>")
        rec["direction"] = "src_to_eng"
        out.append(rec)
    return out


def prepare_g2(records: list[dict]) -> list[dict]:
    """G2: source + gold MT → gloss."""
    out = []
    for r in records:
        src = r.get("transcription", "").strip()
        gls = _gls_str(r).strip()
        tgt = r.get("translation", "").strip()
        if not src or not gls or not tgt:
            continue
        out.append(_base_record(r, "g2", f"<gloss>{gls}</gloss>"))
    return out


def prepare_s1(records: list[dict], b1_preds: list[tuple[str, str]]) -> list[dict]:
    """S1: source + self-gloss (B1 output) → MT."""
    assert len(records) == len(b1_preds), (
        f"S1: records/b1_preds length mismatch ({len(records)} vs {len(b1_preds)})"
    )
    out = []
    for i, r in enumerate(records):
        src = r.get("transcription", "").strip()
        tgt = r.get("translation", "").strip()
        if not src or not tgt:
            continue
        b1_src, self_gloss = b1_preds[i]
        assert b1_src.strip() == src, (
            f"S1 alignment mismatch at index {i}: "
            f"test={src!r} vs b1={b1_src!r}"
        )
        rec = _base_record(r, "s1", f"<translation>{tgt}</translation>")
        rec["direction"]    = "src_to_eng"
        rec["self_context"] = f"<gloss>{self_gloss}</gloss>"
        out.append(rec)
    return out


def prepare_s2(records: list[dict], b2_preds: list[tuple[str, str]]) -> list[dict]:
    """S2: source + self-MT (B2 output) → gloss."""
    assert len(records) == len(b2_preds), (
        f"S2: records/b2_preds length mismatch ({len(records)} vs {len(b2_preds)})"
    )
    out = []
    for i, r in enumerate(records):
        src = r.get("transcription", "").strip()
        gls = _gls_str(r).strip()
        if not src or not gls:
            continue
        b2_src, self_mt = b2_preds[i]
        assert b2_src.strip() == src, (
            f"S2 alignment mismatch at index {i}: "
            f"test={src!r} vs b2={b2_src!r}"
        )
        rec = _base_record(r, "s2", f"<gloss>{gls}</gloss>")
        rec["self_context"] = f"<translation>{self_mt}</translation>"
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def prepare_condition(
    cond: str,
    test_records: list[dict],
    b_predictions: list[tuple[str, str]] | None = None,
) -> list[dict]:
    """Prepare test records for a given condition.

    Args:
        cond:          One of 'b1','b2','g1','g2','s1','s2'.
        test_records:  Raw records from load_local_data()[0].
        b_predictions: Pre-loaded self-predictions (required for s1/s2).
    """
    if cond == "b1":
        records = prepare_b1(test_records)
    elif cond == "b2":
        records = prepare_b2(test_records)
    elif cond == "g1":
        records = prepare_g1(test_records)
    elif cond == "g1l":
        records = prepare_g1l(test_records)
    elif cond == "g1g":
        records = prepare_g1g(test_records)
    elif cond == "g2":
        records = prepare_g2(test_records)
    elif cond == "s1":
        if b_predictions is None:
            raise ValueError("S1 requires B1 predictions — pass --self_predictions path/to/cond_b1.jsonl")
        records = prepare_s1(test_records, b_predictions)
    elif cond == "s2":
        if b_predictions is None:
            raise ValueError("S2 requires B2 predictions — pass --self_predictions path/to/cond_b2.jsonl")
        records = prepare_s2(test_records, b_predictions)
    else:
        raise ValueError(f"Unknown condition: {cond!r}")

    print(f"[conditions] {cond.upper()}: {len(records):,} records prepared")
    return records


# ---------------------------------------------------------------------------
# Self-prediction loading
# ---------------------------------------------------------------------------

def load_self_predictions(jsonl_path: Path, extract_fn) -> list[tuple[str, str]]:
    """Load a condition JSONL and return an ordered list of (transcription, extracted_pred).

    Position i in the returned list corresponds to line i of the JSONL, which
    in turn corresponds to raw_test[i] (both files are ordered identically).
    The transcription is carried so callers can verify alignment.
    extract_fn should be extract_igt_prediction (for B1) or extract_mt_prediction (for B2).
    """
    preds: list[tuple[str, str]] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            preds.append((rec.get("transcription", ""), extract_fn(rec.get("prediction", ""))))
    print(f"[conditions] Loaded {len(preds):,} self-predictions from {jsonl_path.name}")
    return preds


# Maps S condition → extract function for its prerequisite B output
COND_SELF_EXTRACT = {
    "s1": extract_igt_prediction,  # B1 outputs gloss
    "s2": extract_mt_prediction,   # B2 outputs MT
}

# ---------------------------------------------------------------------------
# Dev pool builder
# ---------------------------------------------------------------------------

def _build_dev_pool(cond: str, dev_records: list[dict]) -> dict[str, list[dict]]:
    """Build per-language dev pool from raw records, filtered for the condition's needs."""
    if cond == "b1":
        required = ("transcription", "glosses")
    elif cond == "b2":
        required = ("transcription", "translation")
    else:
        required = ("transcription", "glosses", "translation")

    pool: dict[str, list[dict]] = defaultdict(list)
    for r in dev_records:
        gls = _gls_str(r)
        vals = {
            "transcription": r.get("transcription", ""),
            "glosses":       gls,
            "translation":   r.get("translation", ""),
        }
        if all(vals[f].strip() for f in required):
            lang = r.get("glottocode", r.get("lang", ""))
            pool[lang].append({**r, "glosses": gls})  # normalise glosses to str
    return pool


# ---------------------------------------------------------------------------
# Chat building
# ---------------------------------------------------------------------------

def build_chat_for_condition(
    cond: str,
    record: dict,
    fewshot_records: list[dict],
) -> list[dict]:
    """Build the full chat message list for one test record under the given condition.

    All conditions use single-turn prompts (Ginn et al. 2026): context (gold gloss or
    gold/self translation) is embedded in the user message, not prefilled as an assistant
    turn.  Every condition follows: [system] + N × [user, assistant] + [user].
    """
    lang_name     = record["lang_name"]
    transcription = record["transcription"]

    if cond in ("b1", "g2", "s2"):
        # Output is a gloss
        msgs = [{"role": "system", "content": _SYS_GLOSS}]
        for ex in fewshot_records:
            ex_tgt = ex.get("translation", "") if cond != "b1" else None
            msgs.append({"role": "user",      "content": _gloss_request(ex["lang_name"], ex["transcription"], translation=ex_tgt)})
            msgs.append({"role": "assistant", "content": f"<gloss>{ex['glosses']}</gloss>"})
        if cond == "b1":
            test_tgt = None
        elif cond == "g2":
            test_tgt = record.get("translation", "")
        else:  # s2 — self_context stored as "<translation>…</translation>"
            test_tgt = extract_mt_prediction(record.get("self_context", ""))
        msgs.append({"role": "user", "content": _gloss_request(lang_name, transcription, translation=test_tgt)})

    elif cond in ("b2", "g1", "g1l", "g1g", "s1"):
        # Output is a translation
        msgs = [{"role": "system", "content": _SYS_MT}]
        for ex in fewshot_records:
            if cond == "b2":
                ex_gls = None
            elif cond == "g1l":
                ex_gls = filter_gloss(_gls_str(ex), "stem")
            elif cond == "g1g":
                ex_gls = filter_gloss(_gls_str(ex), "gram")
            else:  # g1, s1
                ex_gls = _gls_str(ex)
            msgs.append({"role": "user",      "content": _mt_request(ex["lang_name"], ex["transcription"], glosses=ex_gls)})
            msgs.append({"role": "assistant", "content": f"<translation>{ex['translation']}</translation>"})
        if cond == "b2":
            test_gls = None
        elif cond == "g1":
            test_gls = _gls_str(record)
        elif cond == "g1l":
            test_gls = filter_gloss(_gls_str(record), "stem")
        elif cond == "g1g":
            test_gls = filter_gloss(_gls_str(record), "gram")
        else:  # s1 — self_context stored as "<gloss>…</gloss>"
            test_gls = extract_igt_prediction(record.get("self_context", ""))
        msgs.append({"role": "user", "content": _mt_request(lang_name, transcription, glosses=test_gls)})

    else:
        raise ValueError(f"Unknown condition: {cond!r}")

    return msgs


def build_chat_inputs_for_condition(
    cond: str,
    records: list[dict],
    dev_records: list[dict],
    num_fewshot: int = 10,
    seed: int = 42,
) -> list[list[dict]]:
    """Build all chat inputs for a condition. Returns list parallel to records."""
    rng      = random.Random(seed)
    dev_pool = _build_dev_pool(cond, dev_records)

    n_with_fewshot = 0
    result = []
    for record in records:
        fewshot = _sample_same_lang(record["lang"], dev_pool, num_fewshot, rng)
        if fewshot:
            n_with_fewshot += 1
        result.append(build_chat_for_condition(cond, record, fewshot))

    n_langs_with_dev = sum(1 for v in dev_pool.values() if v)
    print(f"[conditions] {cond.upper()}: {len(result):,} prompts "
          f"({n_with_fewshot:,} with ≥1 few-shot, {n_langs_with_dev} languages in dev pool)")
    return result
