"""
polygloss_bench/comet_score.py — COMET scoring for the high-resource-language
MT rebuttal check (see polygloss_bench/new_analysis/rebuttal.py).

MT in this dataset is always src_to_eng (confirmed: every record in every
cond_{b2,g1,s1}.jsonl has direction == "src_to_eng"), so no language-code
mapping is needed — reference-based COMET's (src, mt, ref) triple comes
straight from each record's transcription / prediction / translation fields.

Each (model, condition) pair is scored independently and writes its own
complete, self-contained output — never combined with any other job's output,
so running these in parallel (e.g. via run_comet_slurm.sh) needs no merge
step. Two files are written per (model, condition):
  cond_<c>_comet_raw.jsonl     one line per scored segment (source of truth)
  cond_<c>_comet_scores.json   aggregated from the raw file, same per_lang
                                schema evaluate.py already writes for ChrF++

Usage:
  # one-time: freeze the 18-language subset every scoring job reads
  python -m polygloss_bench.comet_score --select_languages

  # score one (model, condition) pair — see run_comet_slurm.sh for the full
  # sweep (MODELS_RQ12 x {b2, g1, s1})
  python -m polygloss_bench.comet_score --model Qwen3.5-9B --condition b2
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from polygloss_bench.metrics import extract_mt_prediction

RESULTS_BENCH = REPO_ROOT / "results" / "bench"
META_PATH = REPO_ROOT / "polygloss_bench" / "data" / "meta.json"
LANGS_OUT = REPO_ROOT / "polygloss_bench" / "analysis" / "new" / "rebuttal" / "comet_languages.json"

CHECKPOINT = "Unbabel/wmt22-comet-da"
N_LANGUAGES = 18

# High-resource candidate ISO 639-3 codes — languages with large modern
# written corpora, plausibly within COMET's/XLM-R's well-validated set.
# Membership here is necessary but not sufficient: still intersected below
# with what's actually present in the 394-language test set, and further
# capped to the top N_LANGUAGES by n_test.
HIGH_RESOURCE_ISO3 = {
    "deu", "fra", "spa", "rus", "cmn", "jpn", "kor", "arb", "hin", "por",
    "ita", "nld", "pol", "tur", "vie", "ind", "swe", "fin", "ces", "ron",
    "hun", "tha", "heb", "dan",
}


def select_comet_languages(n: int = N_LANGUAGES) -> list[str]:
    meta = json.loads(META_PATH.read_text())["per_lang"]
    candidates = [(gc, info) for gc, info in meta.items()
                  if info.get("iso3") in HIGH_RESOURCE_ISO3]
    candidates.sort(key=lambda kv: kv[1].get("n_test", 0), reverse=True)
    chosen = candidates[:n]
    print(f"[comet_score] {len(candidates)} high-resource candidates found in "
          f"the test set; selecting top {len(chosen)} by n_test:")
    for gc, info in chosen:
        print(f"  {gc:<12} {info.get('iso3', ''):<4} "
              f"{info.get('lang_name', ''):<25} n_test={info.get('n_test')}")
    return [gc for gc, _ in chosen]


def load_or_select_languages() -> list[str]:
    """Read the frozen language subset if one exists, else select and freeze
    one. Every scoring job and the downstream analysis call this so they all
    see the identical language set, however many jobs run in parallel."""
    if LANGS_OUT.exists():
        return json.loads(LANGS_OUT.read_text())
    langs = select_comet_languages()
    LANGS_OUT.parent.mkdir(parents=True, exist_ok=True)
    LANGS_OUT.write_text(json.dumps(langs, indent=2))
    print(f"[comet_score] → {LANGS_OUT}")
    return langs


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_comet(model_dir: str, condition: str, glottocodes: set[str],
             checkpoint: str = CHECKPOINT) -> None:
    import comet

    pred_path = RESULTS_BENCH / model_dir / f"cond_{condition}.jsonl"
    records = [r for r in load_jsonl(pred_path) if r["glottocode"] in glottocodes]
    n_langs = len({r["glottocode"] for r in records})
    print(f"[comet_score] {model_dir}/{condition}: {len(records)} segments "
          f"across {n_langs} languages")
    if not records:
        raise ValueError(f"No matching records in {pred_path} for the selected languages")

    data = [{"src": r["transcription"], "mt": extract_mt_prediction(r["prediction"]),
             "ref": r["translation"]} for r in records]

    model_path = comet.download_model(checkpoint)
    comet_model = comet.load_from_checkpoint(model_path)
    output = comet_model.predict(data, batch_size=32, gpus=1)
    scores = output.scores

    out_dir = RESULTS_BENCH / model_dir
    raw_path = out_dir / f"cond_{condition}_comet_raw.jsonl"
    with open(raw_path, "w", encoding="utf-8") as f:
        for r, s in zip(records, scores):
            f.write(json.dumps({"glottocode": r["glottocode"],
                                "hf_index": r.get("hf_index"), "comet": float(s)}) + "\n")
    print(f"[comet_score] → {raw_path}")

    aggregate(model_dir, condition)


def aggregate(model_dir: str, condition: str) -> None:
    """Rebuild the aggregated _comet_scores.json purely from the raw
    per-segment file — idempotent and re-runnable, same design as
    evaluate.py's ChrF++ path. `overall` is the mean over every scored
    segment pooled, never a mean of per-language means (which would silently
    reweight toward small languages)."""
    raw_path = RESULTS_BENCH / model_dir / f"cond_{condition}_comet_raw.jsonl"
    rows = load_jsonl(raw_path)
    if not rows:
        raise ValueError(f"{raw_path} is empty — nothing to aggregate")
    meta = json.loads(META_PATH.read_text())["per_lang"]

    by_lang: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_lang[r["glottocode"]].append(r["comet"])

    per_lang = {}
    for gc, vals in by_lang.items():
        info = meta.get(gc, {})
        per_lang[gc] = {"scores": {"comet": sum(vals) / len(vals)}, "n": len(vals),
                        "lang_name": info.get("lang_name", gc), "family": info.get("family")}

    overall = sum(r["comet"] for r in rows) / len(rows)
    result = {"model": model_dir, "task": "mt-comet", "n": len(rows),
              "overall": {"comet": overall}, "per_lang": per_lang}

    out_path = RESULTS_BENCH / model_dir / f"cond_{condition}_comet_scores.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[comet_score] → {out_path}  (overall comet={overall:.4f}, "
          f"{len(per_lang)} languages)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--select_languages", action="store_true",
                   help="Freeze the language subset (comet_languages.json) and exit")
    p.add_argument("--model", help="results/bench/<model> directory name")
    p.add_argument("--condition", choices=["b2", "g1", "s1"])
    p.add_argument("--checkpoint", default=CHECKPOINT)
    args = p.parse_args()

    if args.select_languages:
        load_or_select_languages()
        return

    if not args.model or not args.condition:
        p.error("--model and --condition are required unless --select_languages is given")

    langs = set(load_or_select_languages())
    run_comet(args.model, args.condition, langs, args.checkpoint)


if __name__ == "__main__":
    main()
