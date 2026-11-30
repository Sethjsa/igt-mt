"""
polygloss_bench/make_mpw.py — Compute morphemes-per-word (MPW) from gold glosses.

Reads all records in test.jsonl, counts morphemes per word in each example's
glosses field using the same morpheme-boundary logic as the glossing module
(split on '-' and '='), then averages per glottocode.

Output: polygloss_bench/data/mpw.json — same format as l2v_distances.json:
  {"glottocode": {"iso3": "...", "mpw": float}, ...}

Usage:
  python polygloss_bench/make_mpw.py
  python polygloss_bench/make_mpw.py --data polygloss_bench/data/test.jsonl \
                                      --out  polygloss_bench/data/mpw.json
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "glossing" / "src"))

from glossing.igt import gloss_string_to_word_glosses


def morphemes_per_word(gloss_string: str) -> float | None:
    """Return morpheme count / word count for one gloss string, or None if empty."""
    words = gloss_string_to_word_glosses(gloss_string)
    if not words:
        return None
    morpheme_count = sum(len(re.split(r"[-=]", w)) for w in words)
    return morpheme_count / len(words)


def compute_mpw(data_path: Path) -> dict[str, dict]:
    accum: dict[str, list[float]] = defaultdict(list)
    meta:  dict[str, dict]        = {}

    with open(data_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            gc      = rec.get("glottocode")
            glosses = rec.get("glosses", "")
            if not gc or not glosses:
                continue

            if gc not in meta:
                meta[gc] = {"iso3": rec.get("iso3")}

            mpw = morphemes_per_word(glosses)
            if mpw is not None:
                accum[gc].append(mpw)

    result: dict[str, dict] = {}
    for gc in sorted(accum):
        vals = accum[gc]
        result[gc] = {
            "iso3": meta[gc]["iso3"],
            "mpw":  round(sum(vals) / len(vals), 8),
            "n":    len(vals),
        }
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="polygloss_bench/data/test.jsonl")
    p.add_argument("--out",  default="polygloss_bench/data/mpw.json")
    args = p.parse_args()

    data_path = Path(args.data)
    out_path  = Path(args.out)

    print(f"[mpw] Reading {data_path} …")
    result = compute_mpw(data_path)
    print(f"[mpw] Computed MPW for {len(result)} languages")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[mpw] Saved → {out_path}")

    # ── Example ──────────────────────────────────────────────────────────────
    print("\n[mpw] Example calculations:")
    examples = [
        "our-son milk drank",
        "A3SG.H-play-DYN",
        "that 3SI-after",
        "be.small grass.hut exist.SG and place-POSS at",
    ]
    for gloss in examples:
        words = gloss_string_to_word_glosses(gloss)
        morpheme_counts = [len(re.split(r"[-=]", w)) for w in words]
        mpw = sum(morpheme_counts) / len(words) if words else 0
        print(f"  gloss  : {gloss!r}")
        print(f"  words  : {words}")
        print(f"  morphs : {morpheme_counts}  (total={sum(morpheme_counts)}, words={len(words)})")
        print(f"  MPW    : {mpw:.4f}")
        print()

    # Show a sample of language MPW values
    print("[mpw] Sample language MPW values:")
    sample = list(result.items())[:10]
    print(f"  {'Glottocode':<15}  {'ISO3':<6}  {'MPW':>8}  {'N examples':>10}")
    for gc, v in sample:
        print(f"  {gc:<15}  {v['iso3'] or '?':<6}  {v['mpw']:>8.4f}  {v['n']:>10}")


if __name__ == "__main__":
    main()
