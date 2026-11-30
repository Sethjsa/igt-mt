"""
polygloss_bench/evaluate.py — Score prediction JSONL files.

Usage:
  python polygloss_bench/evaluate.py \
      --predictions results/bench/Qwen2.5-7B-Instruct/mt.jsonl --task mt
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from glossing.eval import evaluate_glosses

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from polygloss_bench.metrics import (
    extract_xml, chrf_score, parse_interleaved, SCORE_FNS,
)

_IGT_TASKS = frozenset({"igt", "igt_interleaved"})
_ALL_TASKS  = sorted(set(SCORE_FNS) | _IGT_TASKS)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True,
                   help="Path to prediction JSONL")
    p.add_argument("--task", required=True, choices=_ALL_TASKS,
                   help="Task type (mt / mt-fr / igt / igt_interleaved)")
    p.add_argument("--output_dir", default=None,
                   help="Output dir (default: same directory as predictions)")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _extract_igt_pairs(records: list[dict], task: str) -> tuple[list[str], list[str]]:
    hyps, refs = [], []
    for r in records:
        pred = r["prediction"]
        # if task == "igt_interleaved":
        #     pred = f"<gloss>{parse_interleaved(pred)}</gloss>"
        hyps.append(extract_xml("gloss", pred))
        refs.append(extract_xml("gloss", r["completion"]))
    return hyps, refs


def _score_igt(records: list[dict], task: str) -> dict[str, float]:
    hyps, refs = _extract_igt_pairs(records, task)
    scores = evaluate_glosses(hyps, refs)
    cls = scores["morphemes"]["classes"]
    return {
        "word_acc":     round(100 * scores["words"]["accuracy"]["micro"], 4),
        "morpheme_acc": round(100 * scores["morphemes"]["accuracy"]["micro"], 4),
        "stem_f1":      round(100 * cls["stem"]["f1"], 4),
        "gram_f1":      round(100 * cls["gram"]["f1"], 4),
        "morpheme_er":  round(scores["morphemes"]["error_rate"], 4),
        "chrf++":       chrf_score(hyps, refs),
    }


def _scores_or_empty(records: list[dict], task: str) -> dict:
    if not records:
        return {}
    try:
        if task in _IGT_TASKS:
            return _score_igt(records, task)
        return SCORE_FNS[task](records)
    except Exception as e:
        print(f"  [warn] scoring failed for group of {len(records)}: {e}")
        return {}


def evaluate(records: list[dict], task: str) -> dict:
    """Compute overall, per-language, and per-family scores."""
    overall = _scores_or_empty(records, task)

    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_lang[r.get("lang", "unk")].append(r)

    per_lang = {}
    for lang, recs in by_lang.items():
        per_lang[lang] = {
            "scores":    _scores_or_empty(recs, task),
            "n":         len(recs),
            "lang_name": recs[0].get("lang_name", lang),
            "family":    recs[0].get("family", "Unknown"),
        }

    by_family: dict[str, list[dict]] = defaultdict(list)
    lang_per_family: dict[str, set]  = defaultdict(set)
    for r in records:
        fam = r.get("family") or "Unknown"
        by_family[fam].append(r)
        lang_per_family[fam].add(r.get("lang", "unk"))

    per_family = {}
    for fam, recs in by_family.items():
        per_family[fam] = {
            "scores":  _scores_or_empty(recs, task),
            "n":       len(recs),
            "n_langs": len(lang_per_family[fam]),
        }

    return {
        "n":          len(records),
        "overall":    overall,
        "per_lang":   per_lang,
        "per_family": per_family,
    }


def main():
    args = parse_args()
    pred_path = Path(args.predictions)

    print(f"[evaluate] Loading {pred_path} …")
    records = load_jsonl(pred_path)
    print(f"[evaluate] {len(records)} records, task={args.task}")

    model_name = records[0].get("model", pred_path.parent.name) if records else "unknown"

    result = evaluate(records, args.task)
    result["model"] = model_name
    result["task"]  = args.task

    overall = result["overall"]
    print(f"[evaluate] Overall: {overall}")
    print(f"[evaluate] Covered {len(result['per_lang'])} languages, "
          f"{len(result['per_family'])} families")

    out_dir = Path(args.output_dir) if args.output_dir else pred_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pred_path.stem}_scores.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[evaluate] Saved → {out_path}")


if __name__ == "__main__":
    main()
