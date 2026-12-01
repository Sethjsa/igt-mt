"""
task-neuron/score.py — Scoring wrapper for ablation prediction JSONLs.

Supports all tasks:
  - b2  (MT):           ChrF++, format_valid
  - b1  (IGT):          MER, ChrF++, Stem F1, Gram F1, Bag Stem F1, Bag Gram F1, format_valid
  - seg (Segmentation): Morpheme-boundary F1 (seg_f1), ChrF++, format_valid
  - eng (English ctrl): ChrF++, format_valid

Produces:
  - ablation_scores.json   : full aggregate results + cross-task/own-task damage ratios
  - ablation_table.csv     : flat CSV for LaTeX tables
  - ablation_per_lang.csv  : per-language scores & deltas for paired stats
"""

import csv
import json
import math
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "glossing" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config, ModelSpec
from data import TASK_XML_TAG
from polygloss_bench.evaluate import _bag_f1_stems_grams
from polygloss_bench.metrics import chrf_score, extract_xml


KNOWN_CONDITIONS = (
    "none",
    "ablate-MT",
    "ablate-IGT",
    "ablate-IGT-lex",
    "ablate-IGT-gram",
    "ablate-Seg",
    "ablate-Eng",
    "ablate-random",
    "ablate-random-s43",
    "ablate-random-s44",
    "ablate-random-freq",
    "ablate-intersection",
    "ablate-mt-only",
    "ablate-igt-only",
    "ablate-mt-pref",
    "ablate-igt-pref",
)
LANG_SETS = ("seen", "unseen")
ALL_TASKS = ("b2", "b1", "seg", "eng")

_ABLAT_RE = re.compile(r"^ablation_(b1|b2|seg|eng)_(seen|unseen)_(.+)\.jsonl$")


def discover_tasks_and_conditions(run_dir: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Discover all tasks and conditions actually present in `run_dir`."""
    found_tasks: set[str] = set()
    found_conds: set[str] = set()
    for p in run_dir.glob("ablation_*.jsonl"):
        m = _ABLAT_RE.match(p.name)
        if m:
            found_tasks.add(m.group(1))
            found_conds.add(m.group(3))
    ordered_tasks = tuple(t for t in ALL_TASKS if t in found_tasks)
    ordered_conds = tuple(c for c in KNOWN_CONDITIONS if c in found_conds)
    extras = tuple(sorted(c for c in found_conds if c not in KNOWN_CONDITIONS))
    return ordered_tasks, ordered_conds + extras


# ---------------------------------------------------------------------------
# Format-validity & Segmentation boundary F1
# ---------------------------------------------------------------------------

def _format_valid_rate(records: list[dict], tag: str) -> float:
    if not records:
        return float("nan")
    pat = re.compile(rf"<{tag}>.*?</{tag}>", flags=re.DOTALL)
    valid = sum(1 for r in records if pat.search(r.get("prediction", "")))
    return valid / len(records)


def _extract_boundary_positions(seg_str: str) -> set[tuple[int, int]]:
    """Extract (word_idx, char_offset_in_unsegmented_word) morpheme split positions.

    Follows standard SIGMORPHON morphological segmentation boundary evaluation:
    for each whitespace-separated word, split on '-' and '=' and record the
    character offsets where morpheme boundaries occur inside the word.
    """
    boundaries: set[tuple[int, int]] = set()
    for w_idx, word in enumerate(seg_str.strip().split()):
        parts = [p for p in re.split(r"[-=]", word) if p]
        if len(parts) <= 1:
            continue
        pos = 0
        for part in parts[:-1]:
            pos += len(part)
            boundaries.add((w_idx, pos))
    return boundaries


def segmentation_boundary_f1(hyps: list[str], refs: list[str]) -> float:
    """Micro-averaged morpheme boundary F1 (0..100 scale)."""
    tp = fp = fn = 0
    for hyp, ref in zip(hyps, refs):
        hb = _extract_boundary_positions(hyp)
        rb = _extract_boundary_positions(ref)
        tp += len(hb & rb)
        fp += len(hb - rb)
        fn += len(rb - hb)
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec  = tp / (tp + fn)
    return 100.0 * (2.0 * prec * rec / (prec + rec))


# ---------------------------------------------------------------------------
# Per-task scoring
# ---------------------------------------------------------------------------

def score_predictions(records: list[dict], task: str) -> dict:
    tag = TASK_XML_TAG[task]
    hyps = [extract_xml(tag, r.get("prediction", "")) for r in records]
    fmt_valid = _format_valid_rate(records, tag)

    if task == "b2":
        refs = [r.get("translation", "") for r in records]
        return {
            "chrf++": chrf_score(hyps, refs),
            "format_valid": fmt_valid,
            "n": len(records),
        }
    elif task == "eng":
        refs = [r.get("translation", "") for r in records]
        return {
            "chrf++": chrf_score(hyps, refs),
            "format_valid": fmt_valid,
            "n": len(records),
        }
    elif task == "seg":
        refs = [r.get("segmentation", "") for r in records]
        return {
            "seg_f1": segmentation_boundary_f1(hyps, refs),
            "chrf++": chrf_score(hyps, refs),
            "format_valid": fmt_valid,
            "n": len(records),
        }
    elif task == "b1":
        refs = [r.get("glosses", "") for r in records]
        chrf = chrf_score(hyps, refs)
        out: dict = {"chrf++": chrf, "format_valid": fmt_valid, "n": len(records)}
        try:
            from glossing.eval import evaluate_glosses
            ev = evaluate_glosses(hyps, refs)
            cls = ev["morphemes"]["classes"]
            out["mer"]     = ev["morphemes"]["error_rate"]
            out["stem_f1"] = cls["stem"]["f1"] * 100.0
            out["gram_f1"] = cls["gram"]["f1"] * 100.0
        except Exception as e:
            print(f"[score] IGT evaluate_glosses failed ({e}), returning NaN")
            out["mer"]     = float("nan")
            out["stem_f1"] = float("nan")
            out["gram_f1"] = float("nan")
        stem_bag, gram_bag = _bag_f1_stems_grams(hyps, refs)
        out["stem_f1_bag"] = stem_bag
        out["gram_f1_bag"] = gram_bag
        return out
    else:
        raise ValueError(f"Unknown task: {task!r}")


# ---------------------------------------------------------------------------
# Per-language scoring and item-set assertion
# ---------------------------------------------------------------------------

def score_per_lang(records: list[dict], task: str) -> dict[str, dict]:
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


def assert_item_sets_match(per_lang_by_cond: dict[str, dict[str, dict]]) -> set[str]:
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
                      f"none={len(base_items)}, {cond}={len(cond_items)}")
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


def score_model(spec: ModelSpec, cfg: Config) -> tuple[dict, dict, set[str], tuple[str, ...], tuple[str, ...]]:
    out_dir = cfg.run_output_dir(spec.short_name)
    tasks, conditions = discover_tasks_and_conditions(out_dir)
    results: dict = {}
    per_lang: dict = {}

    for task in tasks:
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
                    continue
                results[task][lang_set][cond] = score_predictions(records, task)
                per_lang[task][lang_set][cond] = score_per_lang(records, task)
                print(f"[score]   {task}/{lang_set}/{cond}: n={len(records)}")

    flagged_langs: set[str] = set()
    for task in tasks:
        for lang_set in LANG_SETS:
            flagged_langs |= assert_item_sets_match(per_lang[task][lang_set])

    return results, per_lang, flagged_langs, tasks, conditions


# ---------------------------------------------------------------------------
# Delta computation
# ---------------------------------------------------------------------------

_METRICS_HIGHER_BETTER = ("chrf++", "stem_f1", "gram_f1", "stem_f1_bag", "gram_f1_bag", "seg_f1", "format_valid")


def _safe_diff(a: float, b: float) -> float:
    return float("nan") if (math.isnan(a) or math.isnan(b)) else a - b


def _add_deltas(results: dict, tasks: tuple[str, ...]) -> dict:
    """Add deltas relative to 'none' baseline.

    Convention (matching original score.py):
      - For higher-is-better metrics (chrf++, stem_f1, gram_f1, seg_f1, format_valid):
        delta_m = cond - base  (negative = degradation)
      - For lower-is-better MER:
        delta_mer = base - cond  (negative = degradation when cond > base; wait: original
        score.py used base - cond, i.e., negative = worse MER! Keep exact same sign!)
    """
    for task in tasks:
        for lang_set in LANG_SETS:
            cell = results.get(task, {}).get(lang_set, {})
            baseline = cell.get("none", {})
            for cond, scores in cell.items():
                for m in _METRICS_HIGHER_BETTER:
                    if m in scores:
                        scores[f"delta_{m}"] = (
                            0.0 if cond == "none"
                            else _safe_diff(scores[m], baseline.get(m, float("nan")))
                        )
                if "mer" in scores:
                    scores["delta_mer"] = (
                        0.0 if cond == "none"
                        else _safe_diff(baseline.get("mer", float("nan")), scores["mer"])
                    )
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
    tasks: tuple[str, ...],
    scores_dir: Path,
) -> None:
    fieldnames = [
        "model", "k", "token_region", "selection",
        "task", "lang_set", "condition",
        "glottocode", "lang_name", "family", "n",
        "score_chrf", "score_mer", "score_stem_f1", "score_gram_f1",
        "score_stem_f1_bag", "score_gram_f1_bag", "score_seg_f1", "format_valid",
        "delta_chrf", "delta_mer", "delta_stem_f1", "delta_gram_f1",
        "delta_stem_f1_bag", "delta_gram_f1_bag", "delta_seg_f1",
    ]
    rows = []
    for task in tasks:
        for lang_set in LANG_SETS:
            cond_data = per_lang.get(task, {}).get(lang_set, {})
            baseline_per_lang = cond_data.get("none", {})
            for cond in cond_data:
                for gc, data in cond_data[cond].items():
                    if gc in flagged_langs:
                        continue
                    base = baseline_per_lang.get(gc, {})

                    def g(d, k):
                        return d.get(k, float("nan"))

                    rows.append({
                        "model":             spec.short_name,
                        "k":                 cfg.k,
                        "token_region":      cfg.token_region,
                        "selection":         cfg.selection,
                        "task":              task,
                        "lang_set":          lang_set,
                        "condition":         cond,
                        "glottocode":        gc,
                        "lang_name":         data.get("lang_name", ""),
                        "family":            data.get("family", ""),
                        "n":                 data.get("n", ""),
                        "score_chrf":        _fmt(g(data, "chrf++")),
                        "score_mer":         _fmt(g(data, "mer")),
                        "score_stem_f1":     _fmt(g(data, "stem_f1")),
                        "score_gram_f1":     _fmt(g(data, "gram_f1")),
                        "score_stem_f1_bag": _fmt(g(data, "stem_f1_bag")),
                        "score_gram_f1_bag": _fmt(g(data, "gram_f1_bag")),
                        "score_seg_f1":      _fmt(g(data, "seg_f1")),
                        "format_valid":      _fmt(g(data, "format_valid")),
                        "delta_chrf":        _fmt(_safe_diff(g(data, "chrf++"),      g(base, "chrf++"))),
                        # Consistent with ablation_table.csv: base - cond (negative = worse MER)
                        "delta_mer":         _fmt(_safe_diff(g(base, "mer"),         g(data, "mer"))),
                        "delta_stem_f1":     _fmt(_safe_diff(g(data, "stem_f1"),     g(base, "stem_f1"))),
                        "delta_gram_f1":     _fmt(_safe_diff(g(data, "gram_f1"),     g(base, "gram_f1"))),
                        "delta_stem_f1_bag": _fmt(_safe_diff(g(data, "stem_f1_bag"), g(base, "stem_f1_bag"))),
                        "delta_gram_f1_bag": _fmt(_safe_diff(g(data, "gram_f1_bag"), g(base, "gram_f1_bag"))),
                        "delta_seg_f1":      _fmt(_safe_diff(g(data, "seg_f1"),      g(base, "seg_f1"))),
                    })

    csv_path = scores_dir / "ablation_per_lang.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[score] Saved per-lang CSV → {csv_path}")


def _save_csv(
    spec: ModelSpec,
    cfg: Config,
    results: dict,
    tasks: tuple[str, ...],
    conditions: tuple[str, ...],
    scores_dir: Path,
) -> None:
    fieldnames = [
        "model", "k", "token_region", "selection", "task", "lang_set", "condition", "n",
        "chrf_pp", "mer", "stem_f1", "gram_f1", "stem_f1_bag", "gram_f1_bag", "seg_f1", "format_valid",
        "delta_chrf_pp", "delta_mer", "delta_stem_f1", "delta_gram_f1",
        "delta_stem_f1_bag", "delta_gram_f1_bag", "delta_seg_f1", "delta_format_valid",
    ]
    rows = []
    for task in tasks:
        for lang_set in LANG_SETS:
            for cond in conditions:
                s = results.get(task, {}).get(lang_set, {}).get(cond)
                if s is None:
                    continue
                rows.append({
                    "model":              spec.short_name,
                    "k":                  cfg.k,
                    "token_region":       cfg.token_region,
                    "selection":          cfg.selection,
                    "task":               task,
                    "lang_set":           lang_set,
                    "condition":          cond,
                    "n":                  s.get("n", ""),
                    "chrf_pp":            _fmt(s.get("chrf++")),
                    "mer":                _fmt(s.get("mer")),
                    "stem_f1":            _fmt(s.get("stem_f1")),
                    "gram_f1":            _fmt(s.get("gram_f1")),
                    "stem_f1_bag":        _fmt(s.get("stem_f1_bag")),
                    "gram_f1_bag":        _fmt(s.get("gram_f1_bag")),
                    "seg_f1":             _fmt(s.get("seg_f1")),
                    "format_valid":       _fmt(s.get("format_valid")),
                    "delta_chrf_pp":      _fmt(s.get("delta_chrf++")),
                    "delta_mer":          _fmt(s.get("delta_mer")),
                    "delta_stem_f1":      _fmt(s.get("delta_stem_f1")),
                    "delta_gram_f1":      _fmt(s.get("delta_gram_f1")),
                    "delta_stem_f1_bag":  _fmt(s.get("delta_stem_f1_bag")),
                    "delta_gram_f1_bag":  _fmt(s.get("delta_gram_f1_bag")),
                    "delta_seg_f1":       _fmt(s.get("delta_seg_f1")),
                    "delta_format_valid": _fmt(s.get("delta_format_valid")),
                })

    csv_path = scores_dir / "ablation_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[score] Saved CSV → {csv_path}")


def print_score_table(
    spec: ModelSpec,
    cfg: Config,
    results: dict,
    tasks: tuple[str, ...],
    conditions: tuple[str, ...],
) -> None:
    print(f"\n{'='*86}")
    print(f"Results: {spec.short_name}  |  sel={cfg.selection}  |  k={cfg.k}  |  region={cfg.token_region}")
    print(f"{'='*86}")

    task_meta = {
        "b2":  ("MT  (ChrF++↑)",         "chrf++"),
        "b1":  ("IGT (MER↓ / Stem/Gram)", "mer"),
        "seg": ("SEG (Boundary F1↑)",     "seg_f1"),
        "eng": ("ENG (ChrF++↑ ctrl)",     "chrf++"),
    }
    for task in tasks:
        label, primary = task_meta[task]
        print(f"\n  Task: {label}")
        if task == "b1":
            print(f"  {'Condition':<20}  {'Seen MER':>8} {'ΔMER':>7} {'Stem':>6} {'Gram':>6} {'Fmt':>5}  |  "
                  f"{'Uns MER':>8} {'ΔMER':>7} {'Stem':>6} {'Gram':>6} {'Fmt':>5}")
            print(f"  {'-'*20}  {'-'*36}  |  {'-'*36}")
            for cond in conditions:
                s = results.get(task, {}).get("seen",   {}).get(cond, {})
                u = results.get(task, {}).get("unseen", {}).get(cond, {})
                if not s and not u:
                    continue
                print(
                    f"  {cond:<20}  {_fmt(s.get('mer')):>8} {_fmt(s.get('delta_mer')):>7} "
                    f"{_fmt(s.get('stem_f1')):>6} {_fmt(s.get('gram_f1')):>6} {_fmt(s.get('format_valid')):>5}  |  "
                    f"{_fmt(u.get('mer')):>8} {_fmt(u.get('delta_mer')):>7} "
                    f"{_fmt(u.get('stem_f1')):>6} {_fmt(u.get('gram_f1')):>6} {_fmt(u.get('format_valid')):>5}"
                )
        else:
            print(f"  {'Condition':<20}  {'Seen':>8} {'Δ':>7} {'Fmt':>5}  |  {'Unseen':>8} {'Δ':>7} {'Fmt':>5}")
            print(f"  {'-'*20}  {'-'*22}  |  {'-'*22}")
            for cond in conditions:
                s = results.get(task, {}).get("seen",   {}).get(cond, {})
                u = results.get(task, {}).get("unseen", {}).get(cond, {})
                if not s and not u:
                    continue
                print(
                    f"  {cond:<20}  {_fmt(s.get(primary)):>8} {_fmt(s.get(f'delta_{primary}')):>7} "
                    f"{_fmt(s.get('format_valid')):>5}  |  "
                    f"{_fmt(u.get(primary)):>8} {_fmt(u.get(f'delta_{primary}')):>7} "
                    f"{_fmt(u.get('format_valid')):>5}"
                )


def run_score(cfg: Config) -> None:
    for spec in cfg.models:
        print(f"\n[score] === {spec.short_name} | sel={cfg.selection} | k={cfg.k} | region={cfg.token_region} ===")
        results, per_lang, flagged_langs, tasks, conditions = score_model(spec, cfg)
        _add_deltas(results, tasks)
        print_score_table(spec, cfg, results, tasks, conditions)
        if flagged_langs:
            print(f"[score] Flagged languages (item-set mismatch): {sorted(flagged_langs)}")

        run_dir = cfg.run_output_dir(spec.short_name)
        eng_ppl: dict = {}
        eng_ppl_path = run_dir / "ablation_eng_ppl.json"
        if eng_ppl_path.exists():
            try:
                eng_ppl = json.loads(eng_ppl_path.read_text())
                base_nll = eng_ppl.get("none", {}).get("nll")
                print("\n  Task: ENG-LM (held-out plain English NLL↓ / PPL↓)")
                print(f"  {'Condition':<20}  {'NLL':>8} {'ΔNLL':>8} {'PPL':>8}")
                print(f"  {'-'*20}  {'-'*26}")
                for cond in conditions:
                    if cond in eng_ppl:
                        e = eng_ppl[cond]
                        dnll = (e["nll"] - base_nll) if base_nll is not None else float("nan")
                        e["delta_nll"] = round(dnll, 5) if not math.isnan(dnll) else None
                        print(f"  {cond:<20}  {e['nll']:>8.4f} {dnll:>+8.4f} {e['ppl']:>8.2f}")
            except Exception as e:
                print(f"[score] WARN: failed to read {eng_ppl_path}: {e}")

        scores_dir = run_dir / "scores"
        scores_dir.mkdir(parents=True, exist_ok=True)

        full_output = {
            "config": {
                "model":        spec.short_name,
                "k":            cfg.k,
                "token_region": cfg.token_region,
                "selection":    cfg.selection,
            },
            "tasks":      list(tasks),
            "conditions": list(conditions),
            "results":    results,
            "eng_ppl":    eng_ppl,
        }
        json_path = scores_dir / "ablation_scores.json"
        json_path.write_text(json.dumps(full_output, indent=2, default=str))
        print(f"[score] Saved JSON  → {json_path}")

        _save_csv(spec, cfg, results, tasks, conditions, scores_dir)
        _save_per_lang_csv(spec, cfg, per_lang, flagged_langs, tasks, scores_dir)
