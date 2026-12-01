"""
polygloss_bench/new_analysis/rq3_contrastive.py — RQ3 analysis for the
Eng-subtracted contrastive equal-budget ablation experiments (`contrastive_eng`).

Reads outputs under:
  task-neuron/outputs/{model}_k{k}_{region}_contrastive_eng/
    - scores/ablation_per_lang.csv
    - overlap_k{k}_{region}.json
    - language_agnosticism_k{k}_{region}.json

Produces → polygloss_bench/analysis/new/rq3_contrastive/:
  - rq3_contrastive_results.json      full numerical output
  - rq3_contrastive_summary.txt       plain-text report & paired Wilcoxon tests
  - tableC1_damage_matrix.tex         pooled task × ablation damage & cross/own ratios
  - tableC2_stem_gram_seg.tex         lexical vs. grammatical vs. zero-English seg breakdown
  - tableC3_lang_agnosticism.tex      split-half language-agnosticism (random / IE-nonIE / BPC)
  - figC1_ablation_heatmap.{pdf,png}  7-ablation × 6-metric excess-over-random heatmap
  - figC2_stem_gram_seg.{pdf,png}     ablate-MT vs ablate-Eng vs ablate-IGT-lex/gram/Seg bars
  - figC3_k_sweep_ratio.{pdf,png}     cross/own damage ratio across k ∈ {0.01, 0.02, 0.05}
  - figC4_lang_agnosticism.{pdf,png}  random + IE/non-IE + high/low-BPC split-half IoU

Usage:
  python -m polygloss_bench.new_analysis.rq3_contrastive
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np

from polygloss_bench.new_analysis import config as cfg
from polygloss_bench.new_analysis.common import (
    boot_median_ci, holm, pstr, save_json, star, wilcoxon_paired, write_text,
)

cfg.apply_plot_style()
import matplotlib.pyplot as plt  # noqa: E402


ABLATION_CONDITIONS = [
    "ablate-MT",
    "ablate-IGT",
    "ablate-IGT-lex",
    "ablate-IGT-gram",
    "ablate-Seg",
    "ablate-Eng",
    "ablate-random-mean",
]

COND_DISPLAY = {
    "ablate-MT":          "−MT",
    "ablate-IGT":         "−IGT",
    "ablate-IGT-lex":     "−IGT-lex",
    "ablate-IGT-gram":    "−IGT-gram",
    "ablate-Seg":         "−Seg",
    "ablate-Eng":         "−Eng",
    "ablate-random-mean": "−Rand(3)",
}

# Evaluated capability metrics: (key, task, csv_col, is_error_rate, guard_min_base, display)
METRIC_SPECS = [
    ("mt_chrf",      "b2",  "score_chrf",        False, 5.0,  "MT (ChrF++)"),
    ("igt_cap",      "b1",  "score_mer",         True,  0.05, "IGT (1−MER)"),
    ("igt_stem",     "b1",  "score_stem_f1",     False, 5.0,  "IGT Stem F1"),
    ("igt_gram",     "b1",  "score_gram_f1",     False, 5.0,  "IGT Gram F1"),
    ("igt_stem_bag", "b1",  "score_stem_f1_bag", False, 5.0,  "IGT Bag Stem"),
    ("igt_gram_bag", "b1",  "score_gram_f1_bag", False, 5.0,  "IGT Bag Gram"),
    ("seg_f1",       "seg", "score_seg_f1",      False, 5.0,  "Seg F1 (0-Eng)"),
    ("eng_chrf",     "eng", "score_chrf",        False, 10.0, "Eng (ChrF++)"),
]

# Own-task condition for each evaluated metric (for Cross / Own damage ratio)
OWN_COND_FOR_METRIC = {
    "mt_chrf":      "ablate-MT",
    "igt_cap":      "ablate-IGT",
    "igt_stem":     "ablate-IGT-lex",
    "igt_gram":     "ablate-IGT-gram",
    "igt_stem_bag": "ablate-IGT-lex",
    "igt_gram_bag": "ablate-IGT-gram",
    "seg_f1":       "ablate-Seg",
    "eng_chrf":     "ablate-Eng",
}

_DIR_RE = re.compile(r"^(?P<model>.+)_k(?P<k>[0-9p]+)_(?P<region>source|target|all)_contrastive_eng$")


def _parse_float(v: str) -> float:
    if v is None or v == "":
        return float("nan")
    try:
        return float(v)
    except ValueError:
        return float("nan")


def _k_to_str(k: float) -> str:
    if abs(k - round(k, 2)) < 1e-9:
        return f"{k:.2f}".replace(".", "p")
    return f"{k:g}".replace(".", "p")


def discover_contrastive_runs(outputs_dir: Path, models: list[str], region: str) -> dict[str, dict[float, Path]]:
    """Return {model: {k: run_dir}} for all scored contrastive_eng runs on disk."""
    found: dict[str, dict[float, Path]] = {m: {} for m in models}
    if not outputs_dir.exists():
        return {}
    for d in sorted(outputs_dir.iterdir()):
        if not d.is_dir():
            continue
        m = _DIR_RE.match(d.name)
        if not m or m.group("region") != region:
            continue
        model = m.group("model")
        if model not in found:
            continue
        csv_path = d / "scores" / "ablation_per_lang.csv"
        if not csv_path.exists():
            continue
        k = float(m.group("k").replace("p", "."))
        found[model][k] = d
    return {m: dict(sorted(ks.items())) for m, ks in found.items() if ks}


def _load_per_lang_rows(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("glottocode") in cfg.EXCLUDE_LANGS:
                continue
            rows.append(r)
    return rows


def build_metric_damage_tables(
    rows: list[dict],
    lang_set: str,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, float]], dict[str, float]]:
    """Build per-language relative damage tables for one (model, k, lang_set).

    Returns:
      rd_tables:   {metric_key → {glottocode → {cond → rel_damage}}}
                   where rel_damage = (cap_base - cap_cond) / cap_base,
                   and ablate-random-mean averages all ablate-random* seeds per lang.
      fmt_summary: {task → {cond → mean format_valid}}
      rand_spread: {metric_key → median across langs of SD across random seeds}
    """
    # Index raw rows by (task, glottocode, condition)
    by_tgc: dict[tuple[str, str, str], dict] = {}
    tasks_present: set[str] = set()
    conds_present: set[str] = set()
    for r in rows:
        if r.get("lang_set") != lang_set:
            continue
        t, gc, c = r["task"], r["glottocode"], r["condition"]
        by_tgc[(t, gc, c)] = r
        tasks_present.add(t)
        conds_present.add(c)

    random_conds = sorted(
        c for c in conds_present
        if c == "ablate-random" or c.startswith("ablate-random-s")
    )
    non_rand_conds = [c for c in ABLATION_CONDITIONS if c != "ablate-random-mean" and c in conds_present]
    if "ablate-random-freq" in conds_present and "ablate-random-freq" not in non_rand_conds:
        non_rand_conds.append("ablate-random-freq")

    def _cap(row: dict, col: str, is_err: bool) -> float:
        v = _parse_float(row.get(col, ""))
        if math.isnan(v):
            return float("nan")
        return 1.0 - min(v, 1.0) if is_err else v

    rd_tables: dict[str, dict[str, dict[str, float]]] = {}
    rand_spread: dict[str, float] = {}

    for mkey, task, col, is_err, guard_min, _ in METRIC_SPECS:
        langs = sorted({gc for (t, gc, c) in by_tgc if t == task and c == "none"})
        m_table: dict[str, dict[str, float]] = {}
        seed_sds: list[float] = []

        for gc in langs:
            base_row = by_tgc.get((task, gc, "none"))
            if not base_row:
                continue
            base_cap = _cap(base_row, col, is_err)
            if math.isnan(base_cap) or base_cap < guard_min:
                continue

            entry: dict[str, float] = {
                "_base": base_cap,
                "_family": base_row.get("family", "Unknown"),
            }
            for cond in non_rand_conds:
                crow = by_tgc.get((task, gc, cond))
                if not crow:
                    continue
                ccap = _cap(crow, col, is_err)
                if not math.isnan(ccap):
                    entry[cond] = (base_cap - ccap) / base_cap

            rvals = []
            for rc in random_conds:
                rrow = by_tgc.get((task, gc, rc))
                if rrow:
                    rcap = _cap(rrow, col, is_err)
                    if not math.isnan(rcap):
                        rvals.append((base_cap - rcap) / base_cap)
            if rvals:
                entry["ablate-random-mean"] = float(np.mean(rvals))
                if len(rvals) > 1:
                    seed_sds.append(float(np.std(rvals, ddof=1)))

            m_table[gc] = entry

        rd_tables[mkey] = m_table
        rand_spread[mkey] = float(np.median(seed_sds)) if seed_sds else float("nan")

    # Format validity summary by task × condition
    fmt_summary: dict[str, dict[str, float]] = {}
    for task in sorted(tasks_present):
        fmt_summary[task] = {}
        for cond in ["none"] + non_rand_conds:
            vals = [
                _parse_float(r.get("format_valid", ""))
                for (t, _, c), r in by_tgc.items()
                if t == task and c == cond
            ]
            vals = [v for v in vals if not math.isnan(v)]
            if vals:
                fmt_summary[task][cond] = float(np.mean(vals))
        if random_conds:
            vals = [
                _parse_float(r.get("format_valid", ""))
                for (t, _, c), r in by_tgc.items()
                if t == task and c in random_conds
            ]
            vals = [v for v in vals if not math.isnan(v)]
            if vals:
                fmt_summary[task]["ablate-random-mean"] = float(np.mean(vals))

    return rd_tables, fmt_summary, rand_spread


def _paired_vectors(
    table_a: dict[str, dict[str, float]], cond_a: str,
    table_b: dict[str, dict[str, float]], cond_b: str,
    subtract_random: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract paired per-language vectors across languages present in both tables."""
    common = sorted(set(table_a.keys()) & set(table_b.keys()))
    va, vb = [], []
    for gc in common:
        ra, rb = table_a[gc], table_b[gc]
        if cond_a not in ra or cond_b not in rb:
            continue
        xa, xb = ra[cond_a], rb[cond_b]
        if subtract_random:
            if "ablate-random-mean" not in ra or "ablate-random-mean" not in rb:
                continue
            xa -= ra["ablate-random-mean"]
            xb -= rb["ablate-random-mean"]
        if not (math.isnan(xa) or math.isnan(xb)):
            va.append(xa)
            vb.append(xb)
    return np.array(va, dtype=float), np.array(vb, dtype=float)


def analyse_model_k(run_dir: Path, model: str, k: float, region: str) -> dict:
    """Compute full metrics, ratios, Wilcoxon tests, and unseen IE/non-IE splits."""
    rows = _load_per_lang_rows(run_dir / "scores" / "ablation_per_lang.csv")
    out: dict = {"model": model, "k": k, "region": region, "lang_sets": {}}

    for ls in cfg.LANG_SETS:
        rd_tables, fmt_summary, rand_spread = build_metric_damage_tables(rows, ls)
        ls_out: dict = {
            "medians": {},
            "excess_medians": {},
            "cross_over_own": {},
            "format_valid": fmt_summary,
            "random_seed_median_sd": rand_spread,
            "tests": {},
            "family_split": {},
        }

        # Medians & excess-over-random medians per metric × condition
        for mkey, *_ in METRIC_SPECS:
            tbl = rd_tables.get(mkey, {})
            ls_out["medians"][mkey] = {"n_langs": len(tbl)}
            ls_out["excess_medians"][mkey] = {}
            for cond in ABLATION_CONDITIONS:
                vals = [r[cond] for r in tbl.values() if cond in r and not math.isnan(r[cond])]
                if vals:
                    med, lo, hi = boot_median_ci(np.array(vals))
                    ls_out["medians"][mkey][cond] = {"med": med, "lo": lo, "hi": hi}
                if cond != "ablate-random-mean":
                    ex = [
                        r[cond] - r["ablate-random-mean"]
                        for r in tbl.values()
                        if cond in r and "ablate-random-mean" in r
                        and not (math.isnan(r[cond]) or math.isnan(r["ablate-random-mean"]))
                    ]
                    if ex:
                        med, lo, hi = boot_median_ci(np.array(ex))
                        ls_out["excess_medians"][mkey][cond] = {"med": med, "lo": lo, "hi": hi}

            # Cross-task / own-task damage ratio (answers 2kKv W4 fragility objection)
            own_c = OWN_COND_FOR_METRIC[mkey]
            own_med = ls_out["medians"][mkey].get(own_c, {}).get("med", float("nan"))
            ls_out["cross_over_own"][mkey] = {}
            if not math.isnan(own_med) and abs(own_med) > 1e-4:
                for cond in ABLATION_CONDITIONS:
                    if cond in (own_c, "ablate-random-mean"):
                        continue
                    cmed = ls_out["medians"][mkey].get(cond, {}).get("med", float("nan"))
                    if not math.isnan(cmed):
                        ls_out["cross_over_own"][mkey][cond] = float(cmed / own_med)

        # Key paired Wilcoxon tests
        tests: dict = {}
        # 1. Positive controls (own > random)
        for mkey, cond in [
            ("mt_chrf", "ablate-MT"),
            ("igt_cap", "ablate-IGT"),
            ("seg_f1",  "ablate-Seg"),
            ("eng_chrf","ablate-Eng"),
        ]:
            a, b = _paired_vectors(rd_tables[mkey], cond, rd_tables[mkey], "ablate-random-mean")
            tests[f"pos_{mkey}"] = wilcoxon_paired(a, b, "greater")

        # 2. Eng-control selectivity: ablate-MT vs ablate-Eng on MT, IGT-Stem, IGT-Gram, Seg, Eng
        for mkey in ("mt_chrf", "igt_cap", "igt_stem", "igt_gram", "seg_f1", "eng_chrf"):
            a, b = _paired_vectors(rd_tables[mkey], "ablate-MT", rd_tables[mkey], "ablate-Eng")
            tests[f"mt_gt_eng_on_{mkey}"] = wilcoxon_paired(a, b, "greater")

        # 3. Core directional asymmetry (random-corrected):
        #    (ablate-MT → IGT/Stem/Gram/Seg) vs (ablate-IGT/Gram/Seg → MT)
        for label, m_a, c_a, m_b, c_b in [
            ("asym_igt_vs_mt",      "igt_cap",  "ablate-MT", "mt_chrf", "ablate-IGT"),
            ("asym_stem_vs_mt",     "igt_stem", "ablate-MT", "mt_chrf", "ablate-IGT-lex"),
            ("asym_gram_vs_mt",     "igt_gram", "ablate-MT", "mt_chrf", "ablate-IGT-gram"),
            ("asym_seg_vs_mt",      "seg_f1",   "ablate-MT", "mt_chrf", "ablate-Seg"),
            ("mt_dmg_stem_gt_gram", "igt_stem", "ablate-MT", "igt_gram","ablate-MT"),
            ("igt_lex_gt_gram_on_mt","mt_chrf", "ablate-IGT-lex", "mt_chrf", "ablate-IGT-gram"),
        ]:
            a, b = _paired_vectors(rd_tables[m_a], c_a, rd_tables[m_b], c_b, subtract_random=True)
            tests[label] = wilcoxon_paired(a, b, "greater")

        ls_out["tests"] = tests

        # 4. Family breakdown (IE vs Non-IE) for seen/unseen generalization
        for fam_lbl, pred in [
            ("IE",     lambda f: f == "Indo-European"),
            ("Non-IE", lambda f: f != "Indo-European"),
        ]:
            fam_entry: dict = {}
            for mkey in ("mt_chrf", "igt_cap", "igt_stem", "igt_gram", "seg_f1"):
                sub = {gc: r for gc, r in rd_tables[mkey].items() if pred(r.get("_family", ""))}
                fam_entry[mkey] = {"n": len(sub)}
                for cond in ("ablate-MT", "ablate-IGT", "ablate-Eng", "ablate-random-mean"):
                    vals = [r[cond] for r in sub.values() if cond in r]
                    if vals:
                        fam_entry[mkey][cond] = float(np.median(vals))
            ls_out["family_split"][fam_lbl] = fam_entry

        out["lang_sets"][ls] = ls_out

    # Attach overlap, language-agnosticism, and pure-English LM PPL JSONs if present
    ks = _k_to_str(k)
    ov_path = run_dir / f"overlap_k{ks}_{region}.json"
    if ov_path.exists():
        out["overlap"] = json.loads(ov_path.read_text())
    la_path = run_dir / f"language_agnosticism_k{ks}_{region}.json"
    if la_path.exists():
        out["language_agnosticism"] = json.loads(la_path.read_text())
    ppl_path = run_dir / "ablation_eng_ppl.json"
    if ppl_path.exists():
        out["eng_ppl"] = json.loads(ppl_path.read_text())

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_ablation_heatmap(all_res: dict, k_plot: float, lang_set: str, odir: Path) -> None:
    """Pooled (mean across models) excess-over-random damage heatmap: ablations × metrics."""
    conds = [c for c in ABLATION_CONDITIONS if c != "ablate-random-mean"]
    metrics = ["mt_chrf", "igt_cap", "igt_stem", "igt_gram", "seg_f1", "eng_chrf"]
    metric_labels = {m: d for m, _, _, _, _, d in METRIC_SPECS}

    mat = np.full((len(conds), len(metrics)), np.nan)
    for i, c in enumerate(conds):
        for j, m in enumerate(metrics):
            vals = []
            for model, kdict in all_res.items():
                cell = kdict.get(k_plot, {}).get("lang_sets", {}).get(lang_set, {})
                v = cell.get("excess_medians", {}).get(m, {}).get(c, {}).get("med")
                if v is not None and not math.isnan(v):
                    vals.append(v)
            if vals:
                mat[i, j] = float(np.mean(vals))

    if np.all(np.isnan(mat)):
        return

    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.95, 3.8))
    vmax = max(0.3, float(np.nanmax(np.abs(mat))))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.15, vmax=min(1.0, vmax), aspect="auto")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([metric_labels[m] for m in metrics], rotation=22, ha="right", fontsize=9.5)
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([COND_DISPLAY[c] for c in conds], fontsize=10)
    for i in range(len(conds)):
        for j in range(len(metrics)):
            v = mat[i, j]
            if not math.isnan(v):
                txt_col = "white" if v > 0.55 * min(1.0, vmax) else "black"
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.5, color=txt_col)
    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Excess damage over random", fontsize=9.5)
    ax.set_title(f"Contrastive ablation matrix (k={k_plot:g}, {lang_set}, mean over {len(all_res)} models)", fontsize=10.5)
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"figC1_ablation_heatmap_k{_k_to_str(k_plot)}_{lang_set}")


def plot_stem_gram_seg_bars(all_res: dict, k_plot: float, lang_set: str, odir: Path) -> None:
    """Grouped bar chart comparing −MT, −Eng, −IGT-lex, −IGT-gram, −Seg across MT/Stem/Gram/Seg."""
    metrics = [
        ("mt_chrf",  "MT"),
        ("igt_stem", "IGT Stem"),
        ("igt_gram", "IGT Gram"),
        ("seg_f1",   "Seg (0-Eng)"),
        ("eng_chrf", "Eng Ctrl"),
    ]
    conds = [
        ("ablate-MT",       "−MT",       cfg.C_MT),
        ("ablate-Eng",      "−Eng",      "#888888"),
        ("ablate-IGT-lex",  "−IGT-lex",  cfg.C_LEX),
        ("ablate-IGT-gram", "−IGT-gram", cfg.C_GRAM),
        ("ablate-Seg",      "−Seg",      cfg.C_IGT),
    ]

    x = np.arange(len(metrics))
    w = 0.78 / len(conds)
    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN, 3.4))
    any_data = False
    for ci, (cond, lbl, col) in enumerate(conds):
        off = -0.39 + w * (ci + 0.5)
        means, errs = [], []
        for mkey, _ in metrics:
            vals = []
            for model, kdict in all_res.items():
                v = kdict.get(k_plot, {}).get("lang_sets", {}).get(lang_set, {}).get(
                    "excess_medians", {}
                ).get(mkey, {}).get(cond, {}).get("med")
                if v is not None and not math.isnan(v):
                    vals.append(v)
            if vals:
                any_data = True
                means.append(float(np.mean(vals)))
                errs.append(float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0)
            else:
                means.append(0.0)
                errs.append(0.0)
        ax.bar(x + off, means, w, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        ax.errorbar(x + off, means, yerr=errs, fmt="none", color="black", lw=0.9, capsize=2)

    if not any_data:
        plt.close(fig)
        return
    ax.axhline(0.0, color="#555555", lw=0.9, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([ml for _, ml in metrics], fontsize=10)
    ax.set_ylabel("Excess damage over random")
    ax.legend(loc="upper right", ncol=3, fontsize=8.5)
    ax.set_title(f"Lexical vs. grammatical & English control (k={k_plot:g}, {lang_set})", fontsize=10.5)
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"figC2_stem_gram_seg_k{_k_to_str(k_plot)}_{lang_set}")


def plot_k_sweep_ratios(all_res: dict, lang_set: str, odir: Path) -> None:
    """Plot cross/own damage ratios across k for key directional pairs."""
    ks = sorted({k for kd in all_res.values() for k in kd})
    if len(ks) < 2:
        return
    pairs = [
        ("igt_cap",  "ablate-MT",       "MT → IGT / own",     cfg.C_IGT,  "-",  "o"),
        ("igt_stem", "ablate-MT",       "MT → Stem / own",    cfg.C_LEX,  "--", "^"),
        ("igt_gram", "ablate-MT",       "MT → Gram / own",    cfg.C_GRAM, "-.", "s"),
        ("seg_f1",   "ablate-MT",       "MT → Seg / own",     "#9467bd",  ":",  "D"),
        ("mt_chrf",  "ablate-IGT",      "IGT → MT / own",     cfg.C_MT,   "-",  "v"),
        ("igt_cap",  "ablate-Eng",      "Eng → IGT / own",    "#777777",  "--", "x"),
    ]
    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.85, 3.4))
    for mkey, cond, lbl, col, ls, mk in pairs:
        ys = []
        for k in ks:
            vals = [
                kd[k]["lang_sets"][lang_set]["cross_over_own"].get(mkey, {}).get(cond)
                for kd in all_res.values() if k in kd
            ]
            vals = [v for v in vals if v is not None and not math.isnan(v)]
            ys.append(float(np.mean(vals)) if vals else np.nan)
        if any(not math.isnan(y) for y in ys):
            ax.plot(ks, ys, label=lbl, color=col, ls=ls, marker=mk, lw=1.6, markersize=5)
    ax.axhline(1.0, color="#888888", lw=0.9, ls=":")
    ax.set_xlabel("$k$ (global FFN neuron fraction)")
    ax.set_ylabel("Cross-task / Own-task damage ratio")
    ax.set_xticks(ks)
    ax.legend(loc="best", ncol=2, fontsize=8.5)
    ax.set_title(f"Cross-task / own-task damage ratio across $k$ ({lang_set})", fontsize=10.5)
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"figC3_k_sweep_ratio_{lang_set}")


def plot_lang_agnosticism(all_res: dict, k_plot: float, odir: Path) -> None:
    """Plot split-half IoU across random / IE-vs-non-IE / high-vs-low-BPC partitions."""
    tasks = ["b2", "b1", "b1_lex", "b1_gram", "seg", "eng"]
    task_labels = {"b2": "MT", "b1": "IGT", "b1_lex": "IGT-lex", "b1_gram": "IGT-gram", "seg": "Seg", "eng": "Eng"}
    splits = [
        ("random", "Random 50/50",    "#0072B2"),
        ("family", "IE vs. Non-IE",   "#E69F00"),
        ("bpc",    "High vs. Low BPC","#009E73"),
    ]

    present_tasks = []
    for t in tasks:
        if any(t in kd.get(k_plot, {}).get("language_agnosticism", {}) for kd in all_res.values()):
            present_tasks.append(t)
    if not present_tasks:
        return

    x = np.arange(len(present_tasks))
    w = 0.25
    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.85, 3.2))
    chance_vals = []
    for si, (skey, slbl, col) in enumerate(splits):
        off = (si - 1) * w
        vals_t = []
        for t in present_tasks:
            vs = []
            for kd in all_res.values():
                la = kd.get(k_plot, {}).get("language_agnosticism", {}).get(t, {})
                if skey == "random" and "mean_split_half_iou" in la:
                    vs.append(la["mean_split_half_iou"])
                    if "chance_iou" in la:
                        chance_vals.append(la["chance_iou"])
                elif skey == "family" and "family_ie_vs_non_ie" in la:
                    vs.append(la["family_ie_vs_non_ie"]["iou"])
                elif skey == "bpc" and "exposure_high_vs_low_bpc" in la:
                    vs.append(la["exposure_high_vs_low_bpc"]["iou"])
            vals_t.append(float(np.mean(vs)) if vs else 0.0)
        ax.bar(x + off, vals_t, w, color=col, label=slbl, edgecolor="white", linewidth=0.5)

    if chance_vals:
        ax.axhline(float(np.mean(chance_vals)), color="#555555", lw=1.0, ls="--", label="Chance IoU")
    ax.set_xticks(x)
    ax.set_xticklabels([task_labels[t] for t in present_tasks], fontsize=10)
    ax.set_ylabel("Split-half IoU")
    ax.set_title(f"Language-agnosticism of task neurons (k={k_plot:g}, mean across models)", fontsize=10.5)
    ax.legend(loc="best", fontsize=8.5, ncol=2)
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"figC4_lang_agnosticism_k{_k_to_str(k_plot)}")


# ─────────────────────────────────────────────────────────────────────────────
# Summary tables (plain text + booktabs LaTeX)
# ─────────────────────────────────────────────────────────────────────────────

def build_summary_and_tables(all_res: dict, k_plot: float, odir: Path) -> str:
    lines = ["=" * 96, f"RQ3 CONTRASTIVE_ENG SUMMARY  (headline k={k_plot:g})", "=" * 96]

    for ls in cfg.LANG_SETS:
        lines += ["", f"── {ls.upper()} LANGUAGES (excess damage over 3-seed random mean; raw median in parens) ──"]
        metrics = ["mt_chrf", "igt_cap", "igt_stem", "igt_gram", "seg_f1", "eng_chrf"]
        conds = [c for c in ABLATION_CONDITIONS if c != "ablate-random-mean"]
        hdr = f"{'Model':<14} {'Ablation':<11}" + "".join(f"{m:>11}" for m in metrics)
        lines += [hdr, "-" * len(hdr)]
        for model, kdict in all_res.items():
            cell = kdict.get(k_plot, {}).get("lang_sets", {}).get(ls)
            if not cell:
                continue
            for c in conds:
                row = f"{cfg.display(model):<14} {COND_DISPLAY[c]:<11}"
                for m in metrics:
                    ex = cell["excess_medians"].get(m, {}).get(c, {}).get("med", float("nan"))
                    row += f"{ex:>+11.3f}" if not math.isnan(ex) else f"{'—':>11}"
                lines.append(row)
            # Random seed mean + SD diagnostic
            rrow = f"{cfg.display(model):<14} {'Rand(3)':<11}"
            for m in metrics:
                rm = cell["medians"].get(m, {}).get("ablate-random-mean", {}).get("med", float("nan"))
                rrow += f"{rm:>11.3f}" if not math.isnan(rm) else f"{'—':>11}"
            lines.append(rrow)
            lines.append("-" * len(hdr))

        # Key paired Wilcoxon tests per model
        lines += ["", f"  Key Paired Wilcoxon Tests ({ls}, k={k_plot:g}):"]
        for model, kdict in all_res.items():
            cell = kdict.get(k_plot, {}).get("lang_sets", {}).get(ls)
            if not cell:
                continue
            t = cell["tests"]
            lines.append(
                f"    {cfg.display(model):<14} "
                f"MT>Eng(MT)={pstr(t.get('mt_gt_eng_on_mt_chrf', {}).get('p', float('nan'))).strip():<7} "
                f"MT>Eng(IGT)={pstr(t.get('mt_gt_eng_on_igt_cap', {}).get('p', float('nan'))).strip():<7} "
                f"MT>Eng(Gram)={pstr(t.get('mt_gt_eng_on_igt_gram', {}).get('p', float('nan'))).strip():<7} "
                f"MT>Eng(Seg)={pstr(t.get('mt_gt_eng_on_seg_f1', {}).get('p', float('nan'))).strip():<7} "
                f"Asym(IGT>MT)={pstr(t.get('asym_igt_vs_mt', {}).get('p', float('nan'))).strip():<7} "
                f"Asym(Seg>MT)={pstr(t.get('asym_seg_vs_mt', {}).get('p', float('nan'))).strip():<7}"
            )

    # Pure-English LM PPL summary (zero-unscrambling control)
    has_ppl = any(kdict.get(k_plot, {}).get("eng_ppl") for kdict in all_res.values())
    if has_ppl:
        lines += ["", f"── PURE-ENGLISH LM PERPLEXITY CONTROL (ΔNLL vs none, k={k_plot:g}) ──"]
        ppl_conds = ["none", "ablate-MT", "ablate-IGT", "ablate-IGT-lex", "ablate-IGT-gram", "ablate-Seg", "ablate-Eng", "ablate-random", "ablate-random-freq"]
        for model, kdict in all_res.items():
            ep = kdict.get(k_plot, {}).get("eng_ppl", {})
            if not ep:
                continue
            base_nll = ep.get("none", {}).get("nll")
            parts = []
            for c in ppl_conds:
                if c not in ep:
                    continue
                nll = ep[c]["nll"]
                ppl = ep[c]["ppl"]
                if c == "none" or base_nll is None:
                    parts.append(f"none={ppl:.2f}")
                else:
                    parts.append(f"{COND_DISPLAY.get(c, c)}:{nll - base_nll:+.3f}({ppl:.2f})")
            lines.append(f"  {cfg.display(model):<14} " + " | ".join(parts))

    # Language-agnosticism table (pkou Q2)
    lines += ["", "── SPLIT-HALF LANGUAGE-AGNOSTICISM (pkou Q2) ──"]
    la_tex = [r"\begin{tabular}{llrrr}", r"\toprule",
              r"Model & Task & Random 50/50 IoU & IE vs.\ Non-IE IoU & High vs.\ Low BPC IoU \\",
              r"\midrule"]
    for model, kdict in all_res.items():
        la = kdict.get(k_plot, {}).get("language_agnosticism", {})
        if not la:
            continue
        for t, d in la.items():
            ri = d.get("mean_split_half_iou", float("nan"))
            fi = d.get("family_ie_vs_non_ie", {}).get("iou", float("nan"))
            bi = d.get("exposure_high_vs_low_bpc", {}).get("iou", float("nan"))
            enr = d.get("enrichment_over_chance", float("nan"))
            lines.append(
                f"  {cfg.display(model):<14} {t:<8} rand={ri:.3f} ({enr:.1f}x) | "
                f"IE/non-IE={fi:.3f} | hi/lo-BPC={bi:.3f}"
            )
            la_tex.append(
                f"{cfg.display(model)} & {t.replace('_', r'\_')} & {ri:.3f} & "
                f"{'—' if math.isnan(fi) else f'{fi:.3f}'} & "
                f"{'—' if math.isnan(bi) else f'{bi:.3f}'} \\\\"
            )
    la_tex += [r"\bottomrule", r"\end{tabular}"]
    write_text("\n".join(la_tex), odir / "tableC3_lang_agnosticism.tex")

    # Pooled LaTeX Table C1 (excess damage matrix, seen & unseen)
    metrics = ["mt_chrf", "igt_cap", "igt_stem", "igt_gram", "seg_f1", "eng_chrf"]
    conds = [c for c in ABLATION_CONDITIONS if c != "ablate-random-mean"]
    c1_tex = [
        r"\begin{tabular}{lrrrrrr}", r"\toprule",
        r"Ablated Set & MT & IGT & Stem F1 & Gram F1 & Seg F1 & Eng Ctrl \\",
        r"\midrule",
    ]
    for c in conds:
        vals = []
        for m in metrics:
            vs = [
                kd.get(k_plot, {}).get("lang_sets", {}).get("unseen", {}).get(
                    "excess_medians", {}
                ).get(m, {}).get(c, {}).get("med")
                for kd in all_res.values()
            ]
            vs = [v for v in vs if v is not None and not math.isnan(v)]
            vals.append(f"${float(np.mean(vs)):+.3f}$" if vs else "—")
        c1_tex.append(f"{COND_DISPLAY[c]} & " + " & ".join(vals) + r" \\")
    c1_tex += [r"\bottomrule", r"\end{tabular}"]
    write_text("\n".join(c1_tex), odir / "tableC1_damage_matrix_unseen.tex")

    summary_str = "\n".join(lines)
    write_text(summary_str, odir / "rq3_contrastive_summary.txt")
    return summary_str


def main() -> None:
    p = argparse.ArgumentParser(description="RQ3 contrastive_eng analysis")
    p.add_argument("--outputs_dir", default=str(cfg.TASK_NEURON_OUTPUTS))
    p.add_argument("--output_dir",  default=str(cfg.ANALYSIS_OUT / "rq3_contrastive"))
    p.add_argument("--region",      default="target")
    p.add_argument("--headline_k",  type=float, default=0.02,
                   help="Headline k for main figures/tables (falls back to middle available k)")
    args = p.parse_args()

    odir = Path(args.output_dir)
    odir.mkdir(parents=True, exist_ok=True)
    runs = discover_contrastive_runs(Path(args.outputs_dir), cfg.MODELS_RQ3, args.region)
    if not runs:
        print(f"[rq3_contrastive] No scored *_contrastive_eng runs found under {args.outputs_dir}")
        return

    all_res: dict[str, dict[float, dict]] = {}
    for model, kmap in runs.items():
        all_res[model] = {}
        for k, rdir in kmap.items():
            print(f"[rq3_contrastive] Analysing {model} k={k:g} ({rdir.name})")
            all_res[model][k] = analyse_model_k(rdir, model, k, args.region)

    all_ks = sorted({k for kd in all_res.values() for k in kd})
    k_plot = args.headline_k if args.headline_k in all_ks else all_ks[len(all_ks) // 2]

    for ls in cfg.LANG_SETS:
        for k in all_ks:
            plot_ablation_heatmap(all_res, k, ls, odir)
            plot_stem_gram_seg_bars(all_res, k, ls, odir)
        plot_k_sweep_ratios(all_res, ls, odir)
    plot_lang_agnosticism(all_res, k_plot, odir)

    summary = build_summary_and_tables(all_res, k_plot, odir)
    print(summary)

    serializable = {
        m: {str(k): v for k, v in kd.items()}
        for m, kd in all_res.items()
    }
    save_json({"headline_k": k_plot, "region": args.region, "results": serializable},
              odir / "rq3_contrastive_results.json")
    print(f"\n[rq3_contrastive] Done → {odir}/")


if __name__ == "__main__":
    main()
