"""
polygloss_bench/metrics.py — Evaluation metrics for MT tasks.
IGT is scored directly via the glossing package in evaluate.py.
"""

import re

from sacrebleu.metrics import CHRF


def extract_xml(tag: str, s: str) -> str:
    """Return content of first <tag>…</tag>, or full string if absent."""
    m = re.search(rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", s, re.DOTALL)
    return m.group(1).strip() if m else s.strip()


def extract_mt_prediction(pred: str) -> str:
    return extract_xml("translation", pred)


def chrf_score(hyps: list[str], refs: list[str]) -> float:
    chrf = CHRF(char_order=6, word_order=2, beta=2)
    return round(chrf.corpus_score(hyps, [refs]).score, 4)


_INTER_TOK = re.compile(r"([-=]?)([A-Za-z][A-Za-z0-9._]*)\(([^)]+)\)")


def parse_interleaved(pred: str) -> str:
    """Extract glosses from GLOSS(morpheme) interleaved format.

    Handles hyphens and '=' connectors within words.
    Returns space-joined gloss tokens reconstructed from the labels.
    Falls back to pred unchanged if no GLOSS(morpheme) patterns are found.

    Example:
      "house(Talo)-INESS(ssa) be.3SG(on) man.NOM(mies)"
      → "house-INESS be.3SG man.NOM"
    """
    if not _INTER_TOK.search(pred):
        return pred

    out_tokens = []
    for word in pred.split():
        parts: list[str] = []
        for m in _INTER_TOK.finditer(word):
            connector = m.group(1)
            gloss     = m.group(2)
            if not parts:
                parts.append(gloss)
            else:
                parts.append(connector + gloss)
        if parts:
            out_tokens.append("".join(parts))
        else:
            out_tokens.append(word)

    return " ".join(out_tokens)


def score_mt(records: list[dict]) -> dict[str, float]:
    """Score MT predictions. Returns overall ChrF++ plus per-direction scores."""
    hyps = [extract_mt_prediction(r["prediction"]) for r in records]
    refs = [extract_xml("translation", r["completion"]) for r in records]

    overall  = chrf_score(hyps, refs)
    src_hyps = [h   for h,   r in zip(hyps, records) if r.get("direction") == "src_to_eng"]
    src_refs = [ref for ref, r in zip(refs, records) if r.get("direction") == "src_to_eng"]
    eng_hyps = [h   for h,   r in zip(hyps, records) if r.get("direction") == "eng_to_src"]
    eng_refs = [ref for ref, r in zip(refs, records) if r.get("direction") == "eng_to_src"]

    return {
        "chrf++":          overall,
        "chrf++_src_eng":  chrf_score(src_hyps, src_refs) if src_hyps else 0.0,
        "chrf++_eng_src":  chrf_score(eng_hyps, eng_refs) if eng_hyps else 0.0,
    }


def score_mt_fr(records: list[dict]) -> dict[str, float]:
    """Score mt-fr predictions (language→French only)."""
    hyps = [extract_mt_prediction(r["prediction"]) for r in records]
    refs = [extract_xml("translation", r["completion"]) for r in records]

    overall  = chrf_score(hyps, refs)
    src_hyps = [h   for h,   r in zip(hyps, records) if r.get("direction") == "src_to_fra"]
    src_refs = [ref for ref, r in zip(refs, records) if r.get("direction") == "src_to_fra"]

    return {
        "chrf++":          overall,
        "chrf++_src_fra":  chrf_score(src_hyps, src_refs) if src_hyps else 0.0,
    }


SCORE_FNS = {
    "mt":    score_mt,
    "mt-fr": score_mt_fr,
}
