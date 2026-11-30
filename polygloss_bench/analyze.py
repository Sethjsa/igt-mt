"""
polygloss_bench/analyze.py — Cross-model correlation analysis.

Loads all *_scores.json files, computes within-language correlations
between IGT and MT performance (with bootstrap CIs), and generates plots.

Usage:
  python polygloss_bench/analyze.py
  python polygloss_bench/analyze.py --results_dir results/bench --min_lang_n 3
  python polygloss_bench/analyze.py --models Qwen3-8B Qwen3-14B Llama-3.1-8B-Instruct
  python polygloss_bench/analyze.py --n_boot 500
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Model metadata: (family, params_billions)
# ---------------------------------------------------------------------------

MODEL_META: dict[str, tuple[str, float]] = {
    # "Qwen2.5-0.5B-Instruct":      ("Qwen2.5",  0.5),
    # "Qwen2.5-1.5B-Instruct":      ("Qwen2.5",  1.5),
    # "Qwen2.5-3B-Instruct":        ("Qwen2.5",  3.0),
    # "Qwen2.5-7B-Instruct":        ("Qwen2.5",  7.0),
    # "Qwen2.5-14B-Instruct":       ("Qwen2.5",  14.0),
    # "Qwen2.5-32B-Instruct":       ("Qwen2.5",  32.0),
    # "Qwen2.5-72B-Instruct":       ("Qwen2.5",  72.0),
    
    "Qwen3-0.6B":                 ("Qwen3",    0.6),
    "Qwen3-1.7B":                 ("Qwen3",    1.7),
    "Qwen3-4B":                   ("Qwen3",    4.0),
    "Qwen3-8B":                   ("Qwen3",    8.0),
    "Qwen3-14B":                  ("Qwen3",    14.0),
    "Qwen3-32B":                  ("Qwen3",    32.0),

    "Qwen3.5-0.8B":               ("Qwen3.5",  0.8),
    "Qwen3.5-2B":                 ("Qwen3.5",  2.0),
    "Qwen3.5-4B":                 ("Qwen3.5",  4.0),
    "Qwen3.5-9B":                 ("Qwen3.5",  9.0),
    "Qwen3.5-27B":                ("Qwen3.5",  27.0),

    "Llama-3.2-1B-Instruct":      ("Llama-3",  1.0),
    "Llama-3.2-3B-Instruct":      ("Llama-3",  3.0),
    "Llama-3.1-8B-Instruct":      ("Llama-3",  8.0),

    "EuroLLM-1.7B-Instruct":      ("EuroLLM",  1.7),
    "EuroLLM-9B-Instruct":        ("EuroLLM",  9.0),
    "EuroLLM-22B-Instruct-2512":  ("EuroLLM",  22.0),

    # "TowerInstruct-7B-v0.2":      ("Tower",    7.0),
    # "Tower-Plus-9B":              ("Tower",    9.0),

    "gemma-4-E2B-it":             ("Gemma",    2.0),
    "gemma-4-E4B-it":             ("Gemma",    4.0),
    "gemma-4-12B-it":             ("Gemma",    12.0),
    # "gemma-4-31B-it":             ("Gemma",    31.0),   # not generated

    # "aya-expanse-8b":             ("Aya",      8.0),
    # "tiny-aya-global":            ("Aya",      3.5),
    # "Babel-9B-Chat":              ("Babel",    9.0),
    # "Mistral-Nemo-Instruct-2407": ("Mistral",  12.0),
}


def sort_models(model_names: list[str]) -> list[str]:
    """Sort models by (family, params_B); unknowns go last alphabetically."""
    known   = [m for m in model_names if m in MODEL_META]
    unknown = sorted(m for m in model_names if m not in MODEL_META)
    known.sort(key=lambda m: MODEL_META[m])
    return known + unknown


IGT_METRICS = [
    "morpheme_f1",
    "word_acc",
    "morpheme_acc",
    "stem_f1",
    "gram_f1",
    "chrf++",
    "morpheme_er",
]

IGT_METRIC_LABELS = {
    "word_acc":     "Word Accuracy",
    "morpheme_acc": "Morpheme Accuracy",
    "morpheme_f1":  "Morpheme F1",
    "stem_f1":      "Stem F1",
    "gram_f1":      "Gram F1",
    "chrf++":       "ChrF++",
    "morpheme_er":  "Morpheme ER",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results/bench")
    p.add_argument("--output_dir",  default="results/bench/analysis")
    p.add_argument("--min_lang_n",  type=int, default=5,
                   help="Minimum examples per language to include in correlation")
    p.add_argument("--models", nargs="+", default=None,
                   help="Whitelist of model directory names to include")
    p.add_argument("--n_boot", type=int, default=1000,
                   help="Bootstrap iterations for correlation CIs (0 = skip)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_scores(results_dir: Path) -> dict[str, dict[str, dict]]:
    """Discover all *_scores.json files. Returns {model: {task: scores_dict}}."""
    all_scores: dict[str, dict[str, dict]] = defaultdict(dict)
    for scores_file in sorted(results_dir.glob("*/*_scores.json")):
        model_short = scores_file.parent.name
        stem = scores_file.stem
        task = stem.replace("_scores", "")
        try:
            with open(scores_file, encoding="utf-8") as f:
                data = json.load(f)
            all_scores[model_short][task] = data
            print(f"[analyze] Loaded {model_short}/{task}: "
                  f"n={data.get('n', '?')}, overall={data.get('overall', {})}")
        except Exception as e:
            print(f"[analyze] Warning: could not load {scores_file}: {e}")
    return dict(all_scores)


# ---------------------------------------------------------------------------
# Correlation helpers
# ---------------------------------------------------------------------------

def align_lang_scores_all_metrics(
    mt_scores: dict,
    igt_scores: dict,
    min_n: int = 5,
) -> tuple[list[float], dict[str, list[float]], list[str], list[str]]:
    """Extract MT ChrF++ and all IGT metrics per language.

    Returns (mt_vals, {metric: igt_vals}, langs, families) for languages
    present in both dicts with sufficient examples.
    """
    mt_langs  = mt_scores.get("per_lang", {})
    igt_langs = igt_scores.get("per_lang", {})
    common    = set(mt_langs) & set(igt_langs)

    mt_vals: list[float] = []
    igt_vals: dict[str, list[float]] = {m: [] for m in IGT_METRICS}
    langs: list[str] = []
    families: list[str] = []

    for lang in sorted(common):
        mt_entry  = mt_langs[lang]
        igt_entry = igt_langs[lang]
        if mt_entry.get("n", 0) < min_n or igt_entry.get("n", 0) < min_n:
            continue
        mt_chrf = mt_entry.get("scores", {}).get("chrf++")
        if mt_chrf is None:
            continue
        metric_vals: dict[str, float] = {}
        for m in IGT_METRICS:
            v = igt_entry.get("scores", {}).get(m)
            if v is None:
                break
            metric_vals[m] = v
        else:
            mt_vals.append(mt_chrf)
            for m in IGT_METRICS:
                igt_vals[m].append(metric_vals[m])
            langs.append(lang)
            families.append(mt_entry.get("family") or igt_entry.get("family") or "Unknown")

    return mt_vals, igt_vals, langs, families


def pearson_r(x: list[float], y: list[float]) -> tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    try:
        from scipy.stats import pearsonr
        r, p = pearsonr(x, y)
        return float(r), float(p)
    except ImportError:
        n   = len(x)
        mx  = sum(x) / n
        my  = sum(y) / n
        num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
        dx  = sum((xi - mx) ** 2 for xi in x) ** 0.5
        dy  = sum((yi - my) ** 2 for yi in y) ** 0.5
        r   = num / (dx * dy) if dx * dy else float("nan")
        return r, float("nan")


def spearman_r(x: list[float], y: list[float]) -> tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    try:
        from scipy.stats import spearmanr
        r, p = spearmanr(x, y)
        return float(r), float(p)
    except ImportError:
        return float("nan"), float("nan")
    except Exception as e:
        print(f"[analyze] Error: {e}")
        return float("nan"), float("nan")


def bootstrap_corr(
    x: list[float],
    y: list[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Bootstrap 95% CIs for Pearson r and Spearman ρ by resampling (x, y) pairs.

    Returns (r_ci_lo, r_ci_hi, s_ci_lo, s_ci_hi).
    """
    if len(x) < 3 or n_boot < 1:
        nan = float("nan")
        return nan, nan, nan, nan

    rng = np.random.default_rng(seed)
    xa  = np.array(x)
    ya  = np.array(y)
    n   = len(x)

    rs = np.empty(n_boot)
    ss = np.empty(n_boot)

    try:
        from scipy.stats import pearsonr, spearmanr as spearmanr_fn
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            xb, yb = xa[idx], ya[idx]
            if np.std(xb) == 0 or np.std(yb) == 0:
                rs[i] = float("nan")
                ss[i] = float("nan")
            else:
                rs[i] = pearsonr(xb, yb)[0]
                ss[i] = spearmanr_fn(xb, yb)[0]
    except ImportError:
        return float("nan"), float("nan"), float("nan"), float("nan")

    lo, hi = 2.5, 97.5
    r_lo = float(np.nanpercentile(rs, lo))
    r_hi = float(np.nanpercentile(rs, hi))
    s_lo = float(np.nanpercentile(ss, lo))
    s_hi = float(np.nanpercentile(ss, hi))
    return r_lo, r_hi, s_lo, s_hi


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

_FAMILY_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def _family_colormap(families: list[str]) -> tuple[dict[str, str], list[str]]:
    counts: dict[str, int] = defaultdict(int)
    for f in families:
        counts[f] += 1
    top10 = sorted(counts, key=lambda k: -counts[k])[:10]
    color_map = {f: _FAMILY_PALETTE[i] for i, f in enumerate(top10)}
    return color_map, top10


def _corr_title(
    model: str,
    r: float, p: float, r_lo: float, r_hi: float,
    s: float, sp: float, s_lo: float, s_hi: float,
    n: int,
) -> str:
    title = model
    lines = []
    if not np.isnan(r):
        ci = f" [{r_lo:.2f},{r_hi:.2f}]" if not np.isnan(r_lo) else ""
        lines.append(f"r={r:.2f}{ci} (p={p:.3f})")
    if not np.isnan(s):
        ci = f" [{s_lo:.2f},{s_hi:.2f}]" if not np.isnan(s_lo) else ""
        lines.append(f"ρ={s:.2f}{ci} (p={sp:.3f})")
    if lines:
        title += "\n" + ", ".join(lines) + f"  n={n}"
    return title


def _scatter_subplots(
    model_data: dict[str, dict],
    ordered_models: list[str],
    metric: str,
    color_map: dict[str, str],
    top_families: list[str],
    output_dir: Path,
    filename: str,
) -> None:
    """One figure, one subplot per model (in order), MT ChrF++ vs one IGT metric."""
    models_present = [m for m in ordered_models if m in model_data]
    n_models = len(models_present)
    if n_models == 0:
        return

    # Compute global axis limits for comparability
    all_x: list[float] = []
    all_y: list[float] = []
    for m in models_present:
        all_x.extend(model_data[m]["mt_vals"])
        all_y.extend(model_data[m]["igt_vals"].get(metric, []))
    if not all_x:
        return
    pad_x = (max(all_x) - min(all_x)) * 0.05 or 1.0
    pad_y = (max(all_y) - min(all_y)) * 0.05 or 1.0
    xlim = (min(all_x) - pad_x, max(all_x) + pad_x)
    ylim = (min(all_y) - pad_y, max(all_y) + pad_y)

    ncols = min(4, n_models)
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5.5 * ncols, 4.5 * nrows),
                             squeeze=False)

    ylabel = IGT_METRIC_LABELS.get(metric, metric)

    for ax_idx, model in enumerate(models_present):
        row, col = divmod(ax_idx, ncols)
        ax = axes[row][col]
        md = model_data[model]

        mt_vals  = md["mt_vals"]
        igt_vals = md["igt_vals"].get(metric, [])
        families = md["families"]
        corr     = md["corr"].get(metric, {})
        r    = corr.get("pearson_r",   float("nan"))
        p    = corr.get("pearson_p",   float("nan"))
        r_lo = corr.get("pearson_ci_lo", float("nan"))
        r_hi = corr.get("pearson_ci_hi", float("nan"))
        s    = corr.get("spearman_r",  float("nan"))
        sp   = corr.get("spearman_p",  float("nan"))
        s_lo = corr.get("spearman_ci_lo", float("nan"))
        s_hi = corr.get("spearman_ci_hi", float("nan"))

        colors = [color_map.get(f, "#aaaaaa") for f in families]
        ax.scatter(mt_vals, igt_vals, c=colors, alpha=0.6, s=15, edgecolors="none")

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("MT ChrF++", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(
            _corr_title(model, r, p, r_lo, r_hi, s, sp, s_lo, s_hi, len(mt_vals)),
            fontsize=7.5,
        )

    for ax_idx in range(n_models, nrows * ncols):
        row, col = divmod(ax_idx, ncols)
        axes[row][col].set_visible(False)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=color_map[f], markersize=7, label=f)
        for f in top_families
    ]
    handles.append(
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#aaaaaa", markersize=7, label="Other")
    )
    fig.legend(handles=handles, loc="lower center",
               ncol=min(6, len(handles)), bbox_to_anchor=(0.5, -0.02),
               fontsize=7, frameon=False)
    fig.suptitle(f"MT ChrF++ vs IGT {ylabel}", fontsize=11, y=1.01)
    fig.tight_layout()
    out = output_dir / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[analyze] Saved scatter → {out}")


def plot_scatter_all_metrics(
    model_data: dict[str, dict],
    ordered_models: list[str],
    output_dir: Path,
) -> None:
    """One figure per IGT metric: subplots per model in sorted order."""
    if not model_data:
        return

    all_families: list[str] = []
    for md in model_data.values():
        all_families.extend(md["families"])
    color_map, top_families = _family_colormap(all_families)

    for metric in IGT_METRICS:
        safe_name = metric.replace("+", "p").replace(" ", "_")
        filename  = f"scatter_igt_{safe_name}_vs_mt.png"
        _scatter_subplots(
            model_data, ordered_models, metric,
            color_map, top_families, output_dir, filename,
        )


def plot_model_scores_heatmap(
    all_scores: dict[str, dict[str, dict]],
    ordered_models: list[str],
    output_dir: Path,
) -> None:
    """Heatmap of overall scores: models (sorted) × tasks."""
    tasks  = sorted({t for m in all_scores.values() for t in m})
    models = [m for m in ordered_models if m in all_scores]
    if not tasks or not models:
        return

    task_metric = {"mt": "chrf++", "igt": "morpheme_f1"}

    matrix = np.full((len(models), len(tasks)), fill_value=np.nan)
    for i, model in enumerate(models):
        for j, task in enumerate(tasks):
            entry  = all_scores.get(model, {}).get(task, {})
            metric = task_metric.get(task, "chrf++")
            val    = entry.get("overall", {}).get(metric)
            if val is not None:
                matrix[i, j] = val

    fig, ax = plt.subplots(
        figsize=(max(4, len(tasks) * 1.5), max(3, len(models) * 0.5 + 1))
    )
    im = ax.imshow(matrix, aspect="auto", cmap="YlGn", vmin=0)
    plt.colorbar(im, ax=ax, label="Score")

    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels(tasks, rotation=30, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=8)

    for i in range(len(models)):
        for j in range(len(tasks)):
            val = matrix[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7)

    ax.set_title("Overall benchmark scores (models × tasks)")
    fig.tight_layout()
    out = output_dir / "model_scores_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[analyze] Saved heatmap → {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    rdir = Path(args.results_dir)
    odir = Path(args.output_dir)
    odir.mkdir(parents=True, exist_ok=True)

    all_scores = load_scores(rdir)
    if not all_scores:
        print("[analyze] No score files found. Run evaluate.py first.")
        return

    # Only keep models present in MODEL_META
    all_scores = {m: v for m, v in all_scores.items() if m in MODEL_META}
    if args.models:
        all_scores = {m: v for m, v in all_scores.items() if m in args.models}
        if not all_scores:
            print("[analyze] No matching models found after filtering.")
            return

    ordered_models = sort_models(list(all_scores.keys()))

    summary: dict[str, dict] = {}
    model_data: dict[str, dict] = {}

    for model in ordered_models:
        task_scores = all_scores[model]
        mt_key  = next((k for k in task_scores if k == "mt"), None)
        igt_key = "igt" if "igt" in task_scores else next((k for k in task_scores if k == "igt_interleaved"), None)
        if not mt_key or not igt_key:
            print(f"[analyze] {model}: missing mt or igt scores, skipping correlation.")
            summary[model] = {"note": f"missing {mt_key or 'mt'} or {igt_key or 'igt'}"}
            continue

        mt_vals, igt_vals_by_metric, langs, families = align_lang_scores_all_metrics(
            task_scores[mt_key],
            task_scores[igt_key],
            min_n=args.min_lang_n,
        )

        corr: dict[str, dict] = {}
        for metric in IGT_METRICS:
            yv   = igt_vals_by_metric.get(metric, [])
            r,  p  = pearson_r(mt_vals, yv)
            s,  sp = spearman_r(mt_vals, yv)
            if args.n_boot > 0:
                r_lo, r_hi, s_lo, s_hi = bootstrap_corr(mt_vals, yv, n_boot=args.n_boot)
            else:
                r_lo = r_hi = s_lo = s_hi = float("nan")
            corr[metric] = {
                "pearson_r":    r,    "pearson_p":    p,
                "pearson_ci_lo": r_lo, "pearson_ci_hi": r_hi,
                "spearman_r":   s,    "spearman_p":   sp,
                "spearman_ci_lo": s_lo, "spearman_ci_hi": s_hi,
            }

        primary = corr.get("morpheme_f1", {})
        print(
            f"[analyze] {model}: morpheme_f1 — "
            f"r={primary.get('pearson_r', float('nan')):.3f} "
            f"[{primary.get('pearson_ci_lo', float('nan')):.3f},"
            f"{primary.get('pearson_ci_hi', float('nan')):.3f}], "
            f"ρ={primary.get('spearman_r', float('nan')):.3f} "
            f"[{primary.get('spearman_ci_lo', float('nan')):.3f},"
            f"{primary.get('spearman_ci_hi', float('nan')):.3f}], "
            f"n_langs={len(langs)}"
        )

        summary[model] = {
            "n_langs":         len(langs),
            "mt_overall_chrf": task_scores[mt_key].get("overall", {}).get("chrf++"),
            "correlations":    corr,
        }
        model_data[model] = {
            "mt_vals":  mt_vals,
            "igt_vals": igt_vals_by_metric,
            "langs":    langs,
            "families": families,
            "corr":     corr,
        }

    plot_scatter_all_metrics(model_data, ordered_models, odir)
    plot_model_scores_heatmap(all_scores, ordered_models, odir)

    out_summary = odir / "summary.json"
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[analyze] Saved summary → {out_summary}")


if __name__ == "__main__":
    main()
