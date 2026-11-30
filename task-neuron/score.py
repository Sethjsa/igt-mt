"""
task-neuron/score.py — Scoring wrapper for ablation prediction JSOALs.

Calls polygloss_bench scoring logic on the output JSOALs from generate.py.
Produces:
  - ablation_scores.json  : full results with metadata (model, k, token_region)
  - ablation_table.csv    : flat CSV suitable for LaTeX table generation

Columns in CSV:
  model, k, token_region, task, lang_set, condition,
  chrf_pp, mer, n, delta_chrf_pp, delta_mer

delta_* = condition_score - none_score (negative = degradation).
"""

import csv
import json
import math
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "glossing" / "src"))  # glossing submodule
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config, ModelSpec
from polygloss_bench.metrics import chrf_score, extract_xml


TAN_CONDITIONS = (
    "none", "ablate-MT", "ablate-IGT", "ablate-random",
    "ablate-intersection", "ablate-mt-only", "ablate-igt-only",
)
CONTRASTIVE_CONDITIONS = ("ablate-mt-pref", "ablate-igt-pref")
CONDITIONS  = TAN_CONDITIONS + CONTRASTIVE_CONDITIONS   # full set; missing files are skipped
LANG_SETS   = ("seen", "unseen")
TASKS       = ("b2", "b1")

# Extra random-control draws (--random_seed N) are written as
# ablate-random-s<N>; discover them from disk so they are scored too.
_EXTRA_RANDOM_RE = re.compile(r"^ablation_b[12]_(?:seen|unseen)_(ablate-random-s\d+)\.jsonl$")


def discover_conditions(run_dir: Path) -> tuple[str, ...]:
    """CONDITIONS plus any ablate-random-s<N> files present in `run_dir`."""
    extra = sorted({m.group(1) for p in run_dir.glob("ablation_*.jsonl")
                    if (m := _EXTRA_RANDOM_RE.match(p.name))})
    if extra:
        print(f"[score] extra random-control conditions found: {extra}")
    return CONDITIONS + tuple(extra)


# ---------------------------------------------------------------------------
# Per-task scoring
# ---------------------------------------------------------------------------

def _score_mt(records: list[dict]) -> float:
    hyps = [extract_xml("translation", r["prediction"]) for r in records]
    refs = [r.get("translation", "") for r in records]
    return chrf_score(hyps, refs)


def _score_igt_mer(records: list[dict]) -> float:
    """Morpheme error rate — lower is better. Falls back to NaN on import failure."""
    try:
        from glossing.eval import evaluate_glosses
        hyps = [extract_xml("gloss", r["prediction"]) for r in records]
        refs = [r.get("glosses", "") for r in records]
        return evaluate_glosses(hyps, refs)["morphemes"]["error_rate"]
    except Exception as e:
        print(f"[score] IGT MER failed ({e}), returning NaN")
        return float("nan")


def score_predictions(records: list[dict], task: str) -> dict:
    if task == "b2":
        return {"chrf++": _score_mt(records), "n": len(records)}
    elif task == "b1":
        chrf = chrf_score(
            [extract_xml("gloss", r["prediction"]) for r in records],
            [r.get("glosses", "") for r in records],
        )
        return {"mer": _score_igt_mer(records), "chrf++": chrf, "n": len(records)}
    else:
        raise ValueError(f"Unknown task: {task!r}")


# ---------------------------------------------------------------------------
# Per-language scoring and item-set assertion
# ---------------------------------------------------------------------------

def score_per_lang(records: list[dict], task: str) -> dict[str, dict]:
    """Score records per glottocode. Returns {glottocode: {metric, n, items}}."""
    by_lang: dict[str, list[dict]] = {}
    for r in records:
        gc = r.get("glottocode") or r.get("lang", "unknown")
        by_lang.setdefault(gc, []).append(r)

    result: dict[str, dict] = {}
    for gc, recs in by_lang.items():
        scores = score_predictions(recs, task)
        scores["items"]     = [r.get("hf_index") for r in recs]
        scores["lang_name"] = recs[0].get("lang_name", "")
        scores["family"]    = recs[0].get("family", "")
        result[gc] = scores
    return result


def assert_item_sets_match(
    per_lang_by_cond: dict[str, dict[str, dict]],
) -> set[str]:
    """Check that all ablated conditions used the same items as 'none' per language.

    per_lang_by_cond: {condition → {glottocode → {items: list, ...}}}

    Returns the set of glottocodes with mismatches (to exclude from paired tests).
    """
    baseline = per_lang_by_cond.get("none", {})
    flagged: set[str] = set()
    for cond, per_lang in per_lang_by_cond.items():
        if cond == "none":
            continue
        for gc, data in per_lang.items():
            base_items = sorted(x for x in baseline.get(gc, {}).get("items", []) if x is not None)
            cond_items = sorted(x for x in data.get("items", []) if x is not None)
            if base_items != cond_items:
                print(f"[score] ITEM MISMATCH: {gc} / {cond} — "
                      f"none={len(base_items)} items, {cond}={len(cond_items)} items")
                flagged.add(gc)
    return flagged


# ---------------------------------------------------------------------------
# Load and aggregate
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def score_model(spec: ModelSpec, cfg: Config) -> tuple[dict, dict]:
    """Score all ablation outputs for one model run.

    Returns (aggregate_results, per_lang_results).
    per_lang_results: {task → {lang_set → {condition → {glottocode → {metric, n, items}}}}}
    """
    out_dir = cfg.run_output_dir(spec.short_name)
    conditions = discover_conditions(out_dir)
    results: dict = {}
    per_lang: dict = {}

    for task in TASKS:
        results[task] = {}
        per_lang[task] = {}
        for lang_set in LANG_SETS:
            results[task][lang_set] = {}
            per_lang[task][lang_set] = {}
            for cond in conditions:
                path = out_dir / f"ablation_{task}_{lang_set}_{cond}.jsonl"
                if not path.exists():
                    continue
                records = _load_jsonl(path)
                if not records:
                    print(f"[score] Empty: {path.name}")
                    continue
                results[task][lang_set][cond] = score_predictions(records, task)
                per_lang[task][lang_set][cond] = score_per_lang(records, task)
                print(f"[score]   {task}/{lang_set}/{cond}: n={len(records)}")

    # Assert item-set consistency per (task, lang_set) and flag mismatched languages
    flagged_langs: set[str] = set()
    for task in TASKS:
        for lang_set in LANG_SETS:
            flagged = assert_item_sets_match(per_lang[task][lang_set])
            flagged_langs |= flagged

    return results, per_lang, flagged_langs


# ---------------------------------------------------------------------------
# Delta computation
# ---------------------------------------------------------------------------

def _add_deltas(results: dict) -> dict:
    """Add delta_chrf++ and delta_mer relative to the 'none' baseline, in-place.

    Convention: positive delta = degradation for both metrics.
      delta_chrf++ = condition - baseline  (negative = worse ChrF++)
      delta_mer    = baseline - condition  (positive = worse MER, i.e. more errors)
    """
    for task in TASKS:
        for lang_set in LANG_SETS:
            cell = results.get(task, {}).get(lang_set, {})
            baseline = cell.get("none", {})
            base_chrf = baseline.get("chrf++", float("nan"))
            base_mer  = baseline.get("mer",    float("nan"))
            for cond, scores in cell.items():
                if cond == "none":
                    scores["delta_chrf++"] = 0.0
                    if "mer" in scores:
                        scores["delta_mer"] = 0.0
                else:
                    c = scores.get("chrf++", float("nan"))
                    scores["delta_chrf++"] = c - base_chrf if not (math.isnan(c) or math.isnan(base_chrf)) else float("nan")
                    if "mer" in scores:
                        m = scores.get("mer", float("nan"))
                        scores["delta_mer"] = base_mer - m if not (math.isnan(m) or math.isnan(base_mer)) else float("nan")
    return results


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{v:.3f}"


def _save_per_lang_csv(
    spec: ModelSpec,
    cfg: Config,
    per_lang: dict,
    flagged_langs: set[str],
    scores_dir: Path,
) -> None:
    """Write per-language scores to ablation_per_lang.csv.

    Columns: model, k, token_region, selection, task, lang_set, condition,
             glottocode, lang_name, family, score_chrf, score_mer, n,
             delta_chrf, delta_mer
    """
    fieldnames = [
        "model", "k", "token_region", "selection",
        "task", "lang_set", "condition",
        "glottocode", "lang_name", "family",
        "score_chrf", "score_mer", "n",
        "delta_chrf", "delta_mer",
    ]
    rows = []
    for task in TASKS:
        primary_metric = "chrf++" if task == "b2" else "mer"
        for lang_set in LANG_SETS:
            cond_data = per_lang.get(task, {}).get(lang_set, {})
            baseline_per_lang = cond_data.get("none", {})
            # Iterate what was actually scored, so extra ablate-random-s<N>
            # draws reach the per-language CSV the analyses read.
            for cond in cond_data:
                for gc, data in cond_data[cond].items():
                    if gc in flagged_langs:
                        continue
                    base = baseline_per_lang.get(gc, {})
                    # Sample a record to get lang_name / family
                    chrf_val = data.get("chrf++", float("nan"))
                    mer_val  = data.get("mer",    float("nan"))
                    base_chrf = base.get("chrf++", float("nan"))
                    base_mer  = base.get("mer",    float("nan"))

                    def delta(v, b):
                        return float("nan") if (math.isnan(v) or math.isnan(b)) else v - b

                    rows.append({
                        "model":        spec.short_name,
                        "k":            cfg.k,
                        "token_region": cfg.token_region,
                        "selection":    cfg.selection,
                        "task":         task,
                        "lang_set":     lang_set,
                        "condition":    cond,
                        "glottocode":   gc,
                        "lang_name":    data.get("lang_name", ""),
                        "family":       data.get("family", ""),
                        "score_chrf":   _fmt(chrf_val),
                        "score_mer":    _fmt(mer_val),
                        "n":            data.get("n", ""),
                        "delta_chrf":   _fmt(delta(chrf_val, base_chrf)),
                        "delta_mer":    _fmt(delta(mer_val,  base_mer)),
                    })

    csv_path = scores_dir / "ablation_per_lang.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[score] Saved per-lang CSV → {csv_path}")


def _save_csv(spec: ModelSpec, cfg: Config, results: dict, scores_dir: Path) -> None:
    fieldnames = [
        "model", "k", "token_region", "selection", "task", "lang_set", "condition",
        "chrf_pp", "mer", "n", "delta_chrf_pp", "delta_mer",
    ]
    rows = []
    for task in TASKS:
        for lang_set in LANG_SETS:
            for cond in CONDITIONS:
                s = results.get(task, {}).get(lang_set, {}).get(cond)
                if s is None:
                    continue
                rows.append({
                    "model":         spec.short_name,
                    "k":             cfg.k,
                    "token_region":  cfg.token_region,
                    "selection":     cfg.selection,
                    "task":          task,
                    "lang_set":      lang_set,
                    "condition":     cond,
                    "chrf_pp":       _fmt(s.get("chrf++")),
                    "mer":           _fmt(s.get("mer")),
                    "n":             s.get("n", ""),
                    "delta_chrf_pp": _fmt(s.get("delta_chrf++")),
                    "delta_mer":     _fmt(s.get("delta_mer")),
                })

    csv_path = scores_dir / "ablation_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[score] Saved CSV → {csv_path}")


def print_score_table(spec: ModelSpec, cfg: Config, results: dict) -> None:
    print(f"\n{'='*72}")
    print(f"Results: {spec.short_name}  |  k={cfg.k}  |  region={cfg.token_region}")
    print(f"{'='*72}")

    for task in TASKS:
        task_label = "MT  (ChrF++↑  Δ<0=worse)" if task == "b2" else "IGT (MER↓  Δ>0=worse)"
        primary    = "chrf++" if task == "b2" else "mer"
        print(f"\n  Task: {task_label}")
        print(f"  {'Condition':<22}  {'Seen':>8}  {'Δ':>7}  {'Unseen':>8}  {'Δ':>7}")
        print(f"  {'-'*22}  {'-'*8}  {'-'*7}  {'-'*8}  {'-'*7}")
        for cond in CONDITIONS:
            seen   = results.get(task, {}).get("seen",   {}).get(cond, {})
            unseen = results.get(task, {}).get("unseen", {}).get(cond, {})
            sv = seen.get(primary,        float("nan"))
            sd = seen.get(f"delta_{primary}", float("nan"))
            uv = unseen.get(primary,      float("nan"))
            ud = unseen.get(f"delta_{primary}", float("nan"))
            sf = _fmt(sv) if not math.isnan(sv) else "  -"
            uf = _fmt(uv) if not math.isnan(uv) else "  -"
            sdf = (f"{sd:+.2f}" if not math.isnan(sd) else "      -") if cond != "none" else "     —"
            udf = (f"{ud:+.2f}" if not math.isnan(ud) else "      -") if cond != "none" else "     —"
            print(f"  {cond:<22}  {sf:>8}  {sdf:>7}  {uf:>8}  {udf:>7}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_score(cfg: Config) -> None:
    for spec in cfg.models:
        print(f"\n[score] === {spec.short_name} | k={cfg.k} | region={cfg.token_region} ===")
        results, per_lang, flagged_langs = score_model(spec, cfg)
        _add_deltas(results)
        print_score_table(spec, cfg, results)
        if flagged_langs:
            print(f"[score] Flagged languages (item-set mismatch, excluded from per-lang CSV): "
                  f"{sorted(flagged_langs)}")

        scores_dir = cfg.run_output_dir(spec.short_name) / "scores"
        scores_dir.mkdir(parents=True, exist_ok=True)

        full_output = {
            "config": {
                "model":        spec.short_name,
                "k":            cfg.k,
                "token_region": cfg.token_region,
                "selection":    cfg.selection,
            },
            "results": results,
        }
        json_path = scores_dir / "ablation_scores.json"
        json_path.write_text(json.dumps(full_output, indent=2, default=str))
        print(f"[score] Saved JSON  → {json_path}")

        _save_csv(spec, cfg, results, scores_dir)
        _save_per_lang_csv(spec, cfg, per_lang, flagged_langs, scores_dir)
