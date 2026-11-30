"""
task-neuron/find_qualifying_langs.py — Compute the qualifying language list.

A language qualifies if ALL three conditions hold (using Qwen3-8B cond_b1/b2 scores):
  1. n_test > MIN_TEST      (enough test examples for ID + eval split)
  2. MT ChrF++ > MT_FLOOR   (model is competent at the MT task)
  3. IGT MER < MER_CEIL     (model is competent at the IGT task; MER lower = better)

The MT floor and MER ceiling are chosen so that ablation has measurable headroom in
both directions. Languages where the model already fails have no signal to ablate.

Output: task-neuron/cache/qualifying_langs.json
        — list of glottocodes, plus a summary table printed to stdout.
"""

import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------------------
# Thresholds (override via CLI: --mt_floor 30 --mer_ceil 0.7 --min_test 50)
# ---------------------------------------------------------------------------
DEFAULT_MT_FLOOR   = 30.0   # ChrF++ (src→eng), B2 condition
DEFAULT_MER_CEIL   = 0.70   # morpheme error rate, B1 condition
DEFAULT_MIN_TEST   = 50     # raw test examples
DEFAULT_MODEL      = "Qwen3-8B"
DEFAULT_MAX_LANGS  = 50     # cap pool size; 0 = no cap
DEFAULT_SEED       = 42


def load_scores(results_dir: Path, model: str) -> tuple[dict, dict]:
    """Load per-lang B1 (IGT) and B2 (MT) score dicts keyed by glottocode."""
    b1_path = results_dir / model / "cond_b1_scores.json"
    b2_path = results_dir / model / "cond_b2_scores.json"
    assert b1_path.exists(), f"Missing: {b1_path}"
    assert b2_path.exists(), f"Missing: {b2_path}"
    b1 = json.loads(b1_path.read_text())["per_lang"]   # {glottocode: {scores, n, ...}}
    b2 = json.loads(b2_path.read_text())["per_lang"]
    return b1, b2


def find_qualifying(
    b1: dict,
    b2: dict,
    meta_per_lang: dict,
    mt_floor:  float = DEFAULT_MT_FLOOR,
    mer_ceil:  float = DEFAULT_MER_CEIL,
    min_test:  int   = DEFAULT_MIN_TEST,
) -> list[dict]:
    """Return a list of dicts with qualifying language info, sorted by glottocode."""
    all_gcs = set(b1.keys()) & set(b2.keys())
    qualifying = []
    for gc in sorted(all_gcs):
        b1e, b2e = b1[gc], b2[gc]

        # Use n_test from meta.json if available (more reliable than scores n);
        # fall back to the scores record count.
        n_test = meta_per_lang.get(gc, {}).get("n_test", b1e["n"])

        mt_chrf = b2e["scores"].get("chrf++_src_eng", b2e["scores"].get("chrf++", 0.0))
        igt_mer = b1e["scores"].get("morpheme_er", None)

        # Skip languages with incomplete scores (empty scores dict, etc.)
        if igt_mer is None:
            continue

        passes = n_test > min_test and mt_chrf > mt_floor and igt_mer < mer_ceil
        qualifying.append({
            "glottocode":  gc,
            "lang_name":   b1e["lang_name"],
            "family":      b1e["family"],
            "n_test":      n_test,
            "mt_chrf":     round(mt_chrf, 2),
            "igt_mer":     round(igt_mer, 4),
            "qualifies":   passes,
        })

    return [r for r in qualifying if r["qualifies"]]


def main():
    import argparse
    p = argparse.ArgumentParser(description="Find qualifying languages for the neuron pipeline")
    p.add_argument("--model",     default=DEFAULT_MODEL)
    p.add_argument("--mt_floor",  type=float, default=DEFAULT_MT_FLOOR)
    p.add_argument("--mer_ceil",  type=float, default=DEFAULT_MER_CEIL)
    p.add_argument("--min_test",  type=int,   default=DEFAULT_MIN_TEST)
    p.add_argument("--max_langs", type=int,   default=DEFAULT_MAX_LANGS,
                   help="Cap the pool at this many languages (0 = no cap); "
                        "if exceeded, sample randomly and split seen/unseen 50/50")
    p.add_argument("--seed",      type=int,   default=DEFAULT_SEED)
    p.add_argument("--out",       default=None,
                   help="Output JSON path (default: task-neuron/cache/qualifying_langs.json)")
    args = p.parse_args()

    results_dir = REPO_ROOT / "results" / "bench"
    meta_per_lang = json.loads((REPO_ROOT / "polygloss_bench" / "data" / "meta.json").read_text())["per_lang"]

    b1, b2 = load_scores(results_dir, args.model)
    qualifying = find_qualifying(b1, b2, meta_per_lang,
                                 mt_floor=args.mt_floor,
                                 mer_ceil=args.mer_ceil,
                                 min_test=args.min_test)

    print(f"\nQualifying languages ({args.model}, "
          f"ChrF++>{args.mt_floor}, MER<{args.mer_ceil}, n>{args.min_test}):")
    print(f"  {'Glottocode':<12}  {'Language':<30}  {'Family':<25}  "
          f"{'n_test':>6}  {'MT ChrF++':>10}  {'IGT MER':>8}")
    print(f"  {'-'*12}  {'-'*30}  {'-'*25}  {'-'*6}  {'-'*10}  {'-'*8}")
    for r in qualifying:
        print(f"  {r['glottocode']:<12}  {r['lang_name']:<30}  {r['family']:<25}  "
              f"{r['n_test']:>6}  {r['mt_chrf']:>10.2f}  {r['igt_mer']:>8.4f}")
    print(f"\nTotal: {len(qualifying)} qualifying languages")

    glottocodes = [r["glottocode"] for r in qualifying]

    # Cap pool and produce a seen/unseen split when max_langs is set
    seen: list[str] | None = None
    unseen: list[str] | None = None
    if args.max_langs > 0 and len(glottocodes) > args.max_langs:
        rng = random.Random(args.seed)
        sampled = rng.sample(glottocodes, args.max_langs)
        rng.shuffle(sampled)
        half = args.max_langs // 2
        seen   = sampled[:half]
        unseen = sampled[half: half * 2]
        glottocodes = sampled
        print(f"\nCapped to {args.max_langs} (seed={args.seed}): "
              f"{len(seen)} seen, {len(unseen)} unseen")
        print(f"  seen:   {seen}")
        print(f"  unseen: {unseen}")

    out_path = Path(args.out) if args.out else REPO_ROOT / "task-neuron" / "cache" / "qualifying_langs.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "model":       args.model,
        "mt_floor":    args.mt_floor,
        "mer_ceil":    args.mer_ceil,
        "min_test":    args.min_test,
        "max_langs":   args.max_langs,
        "seed":        args.seed,
        "n":           len(glottocodes),
        "glottocodes": glottocodes,
        "details":     qualifying,
    }
    if seen is not None:
        payload["seen"]   = seen
        payload["unseen"] = unseen
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved → {out_path}")
    print(f"\nglottocodes = {glottocodes!r}")


if __name__ == "__main__":
    main()
