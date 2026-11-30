"""
task-neuron/analyze.py — Per-language significance analysis.

Reads the per-language CSV written by score.py and runs:

1. Asymmetry test (full MT-set / IGT-set only):
   ratio_MT  = D(MT-set→IGT)  / D(MT-set→MT)   per language
   ratio_IGT = D(IGT-set→MT)  / D(IGT-set→IGT) per language
   Paired Wilcoxon signed-rank on ratio_MT vs ratio_IGT, per model, seen/unseen.

2. Distinctive-subset test (mt_only / igt_only, and contrastive if present):
   Paired Wilcoxon of delta_condition vs delta_ablate-random across languages,
   per model, per seen/unseen.

Report includes median, median paired diff, W statistic, p-value, rank-biserial
effect size r, n_used, n_dropped.

Usage:
    python task-neuron/analyze.py --run_dir task-neuron/outputs/Qwen3-8B_k0p10_source
    python task-neuron/analyze.py --run_dir task-neuron/outputs/Qwen3-8B_k0p10_source \\
        --threshold_chrf 1.0 --threshold_mer 0.01
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Wilcoxon signed-rank (no scipy dependency)
# ---------------------------------------------------------------------------

def _sign_rank(diffs: list[float]) -> tuple[float, float, float]:
    """Wilcoxon signed-rank test on a list of paired differences.

    Returns (W, p_two_sided, rank_biserial_r).
    W is the smaller of W+ and W-.
    p is approximated via normal approximation (valid for n ≥ 10).
    Rank-biserial r = (W+ - W-) / (n*(n+1)/2).
    """
    import math

    nonzero = [d for d in diffs if d != 0.0]
    n = len(nonzero)
    if n == 0:
        return float("nan"), float("nan"), float("nan")

    abs_diffs = [abs(d) for d in nonzero]
    order = sorted(range(n), key=lambda i: abs_diffs[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n - 1 and abs_diffs[order[j + 1]] == abs_diffs[order[j]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    w_plus  = sum(ranks[i] for i in range(n) if nonzero[i] > 0)
    w_minus = sum(ranks[i] for i in range(n) if nonzero[i] < 0)
    w_stat  = min(w_plus, w_minus)

    total = n * (n + 1) / 2.0
    r = (w_plus - w_minus) / total

    # Normal approximation
    mean_w = total / 2.0
    var_w  = n * (n + 1) * (2 * n + 1) / 24.0
    if var_w == 0:
        return w_stat, float("nan"), r
    z = (w_stat - mean_w) / math.sqrt(var_w)
    # Two-tailed p via error function
    p = 2.0 * (0.5 * (1 + math.erf(-abs(z) / math.sqrt(2))))
    return w_stat, p, r


def _median(values: list[float]) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_per_lang_csv(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def _float(v: str) -> float:
    try:
        return float(v) if v != "" else float("nan")
    except ValueError:
        return float("nan")


def pivot(rows: list[dict]) -> dict:
    """Return {(model, task, lang_set, glottocode) → {condition → {score_chrf, score_mer, delta_chrf, delta_mer, n}}}"""
    data: dict = defaultdict(dict)
    for row in rows:
        key = (row["model"], row["task"], row["lang_set"], row["glottocode"])
        data[key][row["condition"]] = {
            "score_chrf": _float(row["score_chrf"]),
            "score_mer":  _float(row["score_mer"]),
            "delta_chrf": _float(row["delta_chrf"]),
            "delta_mer":  _float(row["delta_mer"]),
            "n":          int(row["n"]) if row["n"] else 0,
        }
    return dict(data)


# ---------------------------------------------------------------------------
# Asymmetry test
# ---------------------------------------------------------------------------

def _damage(cond_data: dict, task: str) -> float:
    """Signed degradation: negative delta_chrf (MT worse) or positive delta_mer (IGT worse).

    Returns NaN if data unavailable.
    """
    if task == "b2":
        d = cond_data.get("delta_chrf", float("nan"))
        return -d if not math.isnan(d) else float("nan")   # positive = worse
    else:
        return cond_data.get("delta_mer", float("nan"))


def asymmetry_test(
    pivoted: dict,
    model: str,
    lang_set: str,
    threshold_chrf: float = 1.0,
    threshold_mer: float = 0.01,
) -> dict:
    """Compute ratio_MT and ratio_IGT per language, run Wilcoxon, return report dict."""
    ratio_mt_vals:  list[float] = []
    ratio_igt_vals: list[float] = []
    n_dropped = 0

    for (m, task_key, ls, gc), cond_map in pivoted.items():
        if m != model or ls != lang_set:
            continue
        # We need both b2 and b1 data for the same language — collect by gc
    # Re-pivot by glottocode
    by_gc: dict[str, dict] = defaultdict(dict)
    for (m, task_key, ls, gc), cond_map in pivoted.items():
        if m != model or ls != lang_set:
            continue
        by_gc[gc][task_key] = cond_map

    for gc, tasks in by_gc.items():
        b2_map = tasks.get("b2", {})
        b1_map = tasks.get("b1", {})
        if not b2_map or not b1_map:
            n_dropped += 1
            continue

        # D(MT-set→MT): damage on MT task by MT-set ablation
        d_mt_mt   = _damage(b2_map.get("ablate-MT",  {}), "b2")
        # D(MT-set→IGT): damage on IGT task by MT-set ablation
        d_mt_igt  = _damage(b1_map.get("ablate-MT",  {}), "b1")
        # D(IGT-set→IGT): damage on IGT task by IGT-set ablation
        d_igt_igt = _damage(b1_map.get("ablate-IGT", {}), "b1")
        # D(IGT-set→MT): damage on MT task by IGT-set ablation
        d_igt_mt  = _damage(b2_map.get("ablate-IGT", {}), "b2")

        # Drop if own-task damage below threshold
        mt_denom_ok  = not math.isnan(d_mt_mt)  and d_mt_mt  >= threshold_chrf
        igt_denom_ok = not math.isnan(d_igt_igt) and d_igt_igt >= threshold_mer

        if not (mt_denom_ok and igt_denom_ok):
            n_dropped += 1
            continue

        if math.isnan(d_mt_igt) or math.isnan(d_igt_mt):
            n_dropped += 1
            continue

        ratio_mt  = d_mt_igt  / d_mt_mt
        ratio_igt = d_igt_mt  / d_igt_igt
        ratio_mt_vals.append(ratio_mt)
        ratio_igt_vals.append(ratio_igt)

    if len(ratio_mt_vals) < 2:
        return {"n_used": len(ratio_mt_vals), "n_dropped": n_dropped, "error": "too few languages"}

    diffs = [a - b for a, b in zip(ratio_mt_vals, ratio_igt_vals)]
    w, p, r = _sign_rank(diffs)

    return {
        "n_used":           len(ratio_mt_vals),
        "n_dropped":        n_dropped,
        "median_ratio_MT":  _median(ratio_mt_vals),
        "median_ratio_IGT": _median(ratio_igt_vals),
        "median_diff":      _median(diffs),
        "W":                w,
        "p":                p,
        "r":                r,
    }


# ---------------------------------------------------------------------------
# Distinctive-subset test
# ---------------------------------------------------------------------------

DISTINCTIVE_CONDITIONS = [
    "ablate-mt-only",
    "ablate-igt-only",
    "ablate-intersection",
    "ablate-mt-pref",
    "ablate-igt-pref",
]


def distinctive_subset_test(
    pivoted: dict,
    model: str,
    lang_set: str,
    task: str,
) -> dict:
    """For each distinctive-subset condition, paired Wilcoxon of delta_condition vs delta_ablate-random."""
    results = {}
    for cond in DISTINCTIVE_CONDITIONS:
        deltas_cond:   list[float] = []
        deltas_random: list[float] = []

        for (m, t, ls, gc), cond_map in pivoted.items():
            if m != model or t != task or ls != lang_set:
                continue
            if cond not in cond_map or "ablate-random" not in cond_map:
                continue
            d_cond   = _damage(cond_map[cond],            task)
            d_random = _damage(cond_map["ablate-random"],  task)
            if math.isnan(d_cond) or math.isnan(d_random):
                continue
            deltas_cond.append(d_cond)
            deltas_random.append(d_random)

        if len(deltas_cond) < 2:
            results[cond] = {"n": len(deltas_cond), "error": "too few languages"}
            continue

        diffs = [a - b for a, b in zip(deltas_cond, deltas_random)]
        w, p, r = _sign_rank(diffs)
        results[cond] = {
            "n":            len(diffs),
            "median_delta_cond":   _median(deltas_cond),
            "median_delta_random": _median(deltas_random),
            "median_diff":  _median(diffs),
            "W":            w,
            "p":            p,
            "r":            r,
        }
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt_p(p: float) -> str:
    if math.isnan(p):
        return "    n/a"
    if p < 0.001:
        return "  <.001"
    return f"  {p:.3f}"


def print_asymmetry_report(report: dict, model: str, lang_set: str) -> None:
    print(f"\n  Asymmetry test: {model} | {lang_set}")
    if "error" in report:
        print(f"    {report['error']} (n={report.get('n_used', 0)}, dropped={report.get('n_dropped', 0)})")
        return
    print(f"    n={report['n_used']} (dropped={report['n_dropped']})")
    print(f"    median ratio_MT={report['median_ratio_MT']:.3f}  "
          f"ratio_IGT={report['median_ratio_IGT']:.3f}  "
          f"diff={report['median_diff']:.3f}")
    print(f"    Wilcoxon W={report['W']:.1f}  p={_fmt_p(report['p']).strip()}  "
          f"r={report['r']:.3f}")


def print_subset_report(report: dict, model: str, lang_set: str, task: str) -> None:
    task_label = "MT (ChrF++)" if task == "b2" else "IGT (MER)"
    print(f"\n  Distinctive-subset test: {model} | {lang_set} | {task_label}")
    for cond, res in report.items():
        if "error" in res:
            print(f"    {cond:<25}  {res.get('error')} (n={res.get('n', 0)})")
            continue
        print(f"    {cond:<25}  n={res['n']}  "
              f"Δ_cond={res['median_delta_cond']:.3f}  "
              f"Δ_rand={res['median_delta_random']:.3f}  "
              f"diff={res['median_diff']:.3f}  "
              f"W={res['W']:.1f}  p={_fmt_p(res['p']).strip()}  r={res['r']:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Per-language significance analysis for neuron ablation")
    p.add_argument("--run_dir", required=True,
                   help="Path to an ablation output directory, e.g. task-neuron/outputs/Qwen3-8B_k0p10_source")
    p.add_argument("--threshold_chrf", type=float, default=1.0,
                   help="Min own-task ChrF++ damage to include a language in asymmetry test (default: 1.0)")
    p.add_argument("--threshold_mer", type=float, default=0.01,
                   help="Min own-task MER damage to include a language in asymmetry test (default: 0.01)")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    csv_path = run_dir / "scores" / "ablation_per_lang.csv"
    if not csv_path.exists():
        sys.exit(f"Per-language CSV not found: {csv_path}\nRun: python task-neuron/pipeline.py score first.")

    rows = load_per_lang_csv(csv_path)
    if not rows:
        sys.exit("CSV is empty.")

    models   = sorted({r["model"]    for r in rows})
    lang_sets = sorted({r["lang_set"] for r in rows})

    pivoted = pivot(rows)

    report: dict = {
        "run_dir":      str(run_dir),
        "thresholds":   {"chrf": args.threshold_chrf, "mer": args.threshold_mer},
        "asymmetry":    {},
        "subset_tests": {},
    }

    print(f"\n{'='*72}")
    print(f"Significance analysis: {run_dir.name}")
    print(f"{'='*72}")

    # --- Asymmetry test ---
    print(f"\n{'--- Asymmetry test (full sets) ':-<72}")
    print("  ratio_MT  = D(MT-set→IGT)  / D(MT-set→MT)   per language")
    print("  ratio_IGT = D(IGT-set→MT)  / D(IGT-set→IGT) per language")
    print("  H0: ratio_MT == ratio_IGT  (Wilcoxon signed-rank, two-tailed)")

    for model in models:
        report["asymmetry"][model] = {}
        for lang_set in lang_sets:
            res = asymmetry_test(
                pivoted, model, lang_set,
                threshold_chrf=args.threshold_chrf,
                threshold_mer=args.threshold_mer,
            )
            report["asymmetry"][model][lang_set] = res
            print_asymmetry_report(res, model, lang_set)

    # --- Distinctive-subset test ---
    print(f"\n{'--- Distinctive-subset ablation vs ablate-random ':-<72}")
    print("  Paired Wilcoxon: Δ_condition vs Δ_ablate-random per language")

    report["subset_tests"] = {}
    for model in models:
        report["subset_tests"][model] = {}
        for lang_set in lang_sets:
            report["subset_tests"][model][lang_set] = {}
            for task in ("b2", "b1"):
                res = distinctive_subset_test(pivoted, model, lang_set, task)
                report["subset_tests"][model][lang_set][task] = res
                print_subset_report(res, model, lang_set, task)

    # Save JSON report
    out_path = run_dir / "scores" / "analysis_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"\n[analyze] Saved report → {out_path}")


if __name__ == "__main__":
    main()
