"""
polygloss_bench/new_analysis/rq2.py — RQ2: can use and analysis draw on one
another's outputs? (input–output level)

  E4  Condition contrasts                        → Fig 2, Fig 2b
        score ~ condition + (1|lang) + (1|model), condition ∈ {baseline, self, gold}
        Holm-corrected G−B, S−B, G−S per task, plus the headroom-normalised
        self-penalty compared across tasks (paired, per language).
        Decision: G−B > 0 both tasks → external cross-task signal is usable.
                  S−B < 0 both tasks → self-generated signal costs performance.
  E5  Competence × task interaction (RQ2 headline) → Fig 3
        penalty_norm ~ z(competence) * task + (1|lang) + (1|model), run twice
        (competence = baseline score; competence = BPC, an independent proxy).
        Decision: IGT slope > MT slope, interaction CI excludes 0, BPC agrees
                  → H2 signature at the input–output level.
  E6  Lexical vs grammatical gloss content (supporting) → Fig 4
        MT ~ gloss_type + (1|lang) + (1|model) in raw ChrF++ units.
        Decision: lex ≈ full and gram ≈ 0 → the usable signal is lexical.

Old steps 7/8/10 live in rq2_appendix.py.
Model set: config.MODELS_RQ12  ← edit there, nowhere else.
Outputs  → polygloss_bench/analysis/new/rq2/

Usage:
  python polygloss_bench/new_analysis/rq2.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from polygloss_bench.new_analysis import config as cfg
from polygloss_bench.new_analysis.common import (
    coef, fit_mixedlm, holm, impute_l2v, load_dataframe, pstr, report_coverage,
    save_json, star, wald_contrast, write_text, zscore_inplace,
)

cfg.apply_plot_style()
import matplotlib.pyplot as plt  # noqa: E402

Z_COLS = ["src_bpc", "log_params", "l2v_dist", "mpw"]

# Task specs: (label, baseline col, self col, gold col, higher_is_better)
TASKS = {
    "MT":  ("b2_chrf", "s1_chrf", "g1_chrf", True),
    "IGT": ("b1_morpheme_er", "s2_morpheme_er", "g2_morpheme_er", False),
}
UNITS = {"MT": "ChrF++", "IGT": "MER"}


def _require(cols: list[str], df: pd.DataFrame, step: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"RQ2 {step}: dataframe is missing {missing}")


# ─────────────────────────────────────────────────────────────────────────────
# E4 — condition contrasts
# ─────────────────────────────────────────────────────────────────────────────

_TREAT = "C(condition, Treatment('baseline'))"


def _condition_model(df: pd.DataFrame, task: str) -> dict:
    """Long-format score ~ condition + (1|lang) + (1|model); Holm contrasts."""
    base, self_c, gold_c, higher_better = TASKS[task]
    _require(["lang", "model", base, self_c, gold_c], df, f"E4 ({task})")
    wide = df[["lang", "model", base, self_c, gold_c]].dropna()

    long = pd.concat([
        wide[["lang", "model", base]].rename(columns={base: "score"}).assign(condition="baseline"),
        wide[["lang", "model", self_c]].rename(columns={self_c: "score"}).assign(condition="self"),
        wide[["lang", "model", gold_c]].rename(columns={gold_c: "score"}).assign(condition="gold"),
    ])
    fit, re_struct = fit_mixedlm(f"score ~ {_TREAT}", long)
    if fit is None:
        raise RuntimeError(f"RQ2 E4 ({task}): condition model failed to fit")

    t_gold, t_self = f"{_TREAT}[T.gold]", f"{_TREAT}[T.self]"
    contrasts = {"G−B": coef(fit, t_gold), "S−B": coef(fit, t_self),
                 "G−S": wald_contrast(fit, t_gold, t_self)}
    p_holm = holm({k: v.get("p", float("nan")) for k, v in contrasts.items()})

    print(f"\n  {task}  (n={len(wide)} rows, {wide['lang'].nunique()} langs, "
          f"{wide['model'].nunique()} models, RE={re_struct}, units={UNITS[task]})")
    print(f"    {'contrast':<9} {'estimate':>10} {'95% CI':>20} {'p_holm':>11}")
    for label, c in contrasts.items():
        ph = p_holm[label]
        print(f"    {label:<9} {c['coef']:>+10.3f} "
              f"[{c['ci_lo']:>+8.3f},{c['ci_hi']:>+8.3f}] {ph:>10.3g}{star(ph)}")
    direction = ("positive = better" if higher_better
                 else "negative = fewer errors = better")
    print(f"    ({direction})")

    return {"task": task, "units": UNITS[task], "higher_is_better": higher_better,
            "re_structure": re_struct, "n_rows": int(len(wide)),
            "n_langs": int(wide["lang"].nunique()),
            "contrasts": contrasts, "p_holm": p_holm}


def _self_penalty_symmetry(df: pd.DataFrame) -> dict:
    """
    Headroom-normalised self-penalty, same quantity on both sides — the fraction
    of the model's own baseline capability that routing through its own output
    destroys:  MT (B2−S1)/B2   IGT (S2−B1)/(1−B1)   ... in capability terms both
    are (baseline capability − self capability) / baseline capability.
    """
    cols = ["lang", "model", "b2_chrf", "s1_chrf", "b1_morpheme_er", "s2_morpheme_er"]
    _require(cols, df, "E4 penalty symmetry")
    sub = df[cols].dropna()
    sub = sub[(sub["b2_chrf"] > 0) & (sub["b1_morpheme_er"] < 1)].copy()

    cap_b1 = 1 - sub["b1_morpheme_er"].clip(upper=1)
    cap_s2 = 1 - sub["s2_morpheme_er"].clip(upper=1)
    sub["pen_mt"]  = (sub["b2_chrf"] - sub["s1_chrf"]) / sub["b2_chrf"]
    sub["pen_igt"] = (cap_b1 - cap_s2) / cap_b1

    lang_means = sub.groupby("lang")[["pen_mt", "pen_igt"]].mean().dropna()
    w = scipy_stats.wilcoxon(lang_means["pen_mt"], lang_means["pen_igt"],
                             alternative="two-sided", zero_method="zsplit")
    res = {"n_langs": int(len(lang_means)),
           "median_pen_mt": float(lang_means["pen_mt"].median()),
           "median_pen_igt": float(lang_means["pen_igt"].median()),
           "p": float(w.pvalue),
           "note": "fraction of baseline capability lost by routing through "
                   "self-generated cross-task signal; paired over languages"}
    print(f"\n  Self-penalty symmetry (fraction of baseline capability lost): "
          f"MT {res['median_pen_mt']:+.3f} vs IGT {res['median_pen_igt']:+.3f}, "
          f"paired p={res['p']:.3g}{star(res['p'])}")
    return res


def fig2_forest(results: dict, odir: Path) -> None:
    """Forest plot: two panels (MT | IGT), y = contrast, x = estimate ± 95% CI."""
    order = ["G−B", "S−B", "G−S"]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
    for ax, task in zip(axes, ["MT", "IGT"]):
        r = results[task]
        ys = np.arange(len(order))[::-1]
        for y, label in zip(ys, order):
            c = r["contrasts"][label]
            ax.plot([c["ci_lo"], c["ci_hi"]], [y, y], color=cfg.C_NEUTRAL, lw=1.8)
            ax.plot(c["coef"], y, "o", color=cfg.C_MT if task == "MT" else cfg.C_IGT,
                    markersize=7, zorder=3)
        ax.axvline(0, color="#999999", lw=1.0, ls="--")
        ax.set_yticks(ys)
        ax.set_yticklabels(order)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlabel(f"Δ {r['units']}"
                      + ("" if r["higher_is_better"] else "  (negative = better)"))
        ax.set_title(task)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    fig.tight_layout()
    cfg.save_fig(fig, odir, "fig2_condition_contrasts")


QUARTERS = ["Q1", "Q2", "Q3", "Q4"]


def _match_panel_sizes(axes) -> None:
    """
    Force two side-by-side panels to the identical physical width/height.
    tight_layout() can leave subtle differences when the panels' y-tick label
    widths differ (e.g. ChrF++'s "60" vs MER's "0.90"), since each axes'
    left margin is sized to its own labels.
    """
    pos0, pos1 = axes[0].get_position(), axes[1].get_position()
    w = min(pos0.width, pos1.width)
    h = min(pos0.height, pos1.height)
    axes[0].set_position([pos0.x0, pos0.y0, w, h])
    axes[1].set_position([pos1.x0, pos1.y0, w, h])


def _quartile_frame(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Rows for one task with a Q1–Q4 baseline-competence label attached.

    Q1 is always the LEAST competent quartile: MER is an error rate, so it is
    negated before binning to keep both tasks reading the same direction.
    """
    base, self_c, gold_c, higher_better = TASKS[task]
    sub = df[["lang", "model", base, self_c, gold_c]].dropna().copy()
    ability = sub.groupby("lang")[base].mean() * (1 if higher_better else -1)
    sub["quartile"] = sub["lang"].map(
        pd.qcut(ability, 4, labels=QUARTERS, duplicates="drop"))
    return sub.dropna(subset=["quartile"])


def fig2_quartiles(df: pd.DataFrame, odir: Path) -> dict:
    """
    Fig 2 (RQ2) — raw score by baseline-competence quartile, three lines per
    panel (gold / baseline / self), one panel per task. The reader sees, with no
    statistics, that gold sits above baseline and self below it at every
    competence level, in both tasks.
    """
    quarters = QUARTERS
    out: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(cfg.TEXT_WIDTH_IN, 3.2))
    for ax, task in zip(axes, ["MT", "IGT"]):
        base, self_c, gold_c, higher_better = TASKS[task]
        sub = _quartile_frame(df, task)
        out[task] = {}
        for col, label, colour, ls, mk in [
            (base,   "Baseline", cfg.C_NEUTRAL, ":",  "o"),
            (self_c, "Self",     cfg.C_SELF,    "--", "s"),
            (gold_c, "Gold",     cfg.C_GOLD,    "-",  "D"),
        ]:
            means = [sub.loc[sub["quartile"] == q, col].mean() for q in quarters]
            sems  = [sub.loc[sub["quartile"] == q, col].sem() for q in quarters]
            out[task][label.lower()] = {q: float(m) for q, m in zip(quarters, means)}
            ax.errorbar(range(4), means, yerr=[1.96 * s for s in sems],
                        label=label, color=colour, linestyle=ls, marker=mk,
                        linewidth=1.3, markersize=4.2)
        ax.set_xticks(range(4))
        ax.set_xticklabels(quarters)
        ax.set_xlabel("Competence quartile")
        ax.set_ylabel("ChrF++" if higher_better
                      else "MER")
        ax.set_title(task)
    axes[0].legend(loc="best", fontsize=11, title="Condition", title_fontsize=11)
    fig.tight_layout()
    _match_panel_sizes(axes)
    cfg.save_fig(fig, odir, "fig2_conditions_by_quartile")
    return out


def _draw_quartile_bars(ax, sub: pd.DataFrame, quarters: list[str],
                        series: list[tuple[str, str, str]]) -> None:
    """
    Grouped-bar version of the quartile line plots: `series` is a list of
    (col, label, colour), drawn as one cluster of len(series) bars per
    quartile with 95% CI error bars — same data as the matching line plot,
    denser to read at a glance.
    """
    x = np.arange(len(quarters))
    n = len(series)
    w = 0.8 / n
    offsets = [-0.4 + w * (i + 0.5) for i in range(n)]
    for off, (col, label, colour) in zip(offsets, series):
        means = [sub.loc[sub["quartile"] == q, col].mean() for q in quarters]
        sems  = [sub.loc[sub["quartile"] == q, col].sem()  for q in quarters]
        ax.bar(x + off, means, w, color=colour, label=label,
               edgecolor="white", linewidth=0.6)
        ax.errorbar(x + off, means, yerr=[1.96 * s for s in sems],
                    fmt="none", color="black", lw=1.0, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(quarters)


def fig2_quartiles_bars(df: pd.DataFrame, odir: Path) -> None:
    """
    Bar-chart companion to Fig 2 — identical data (baseline/self/gold by
    competence quartile), as 3 grouped bars per quartile instead of lines.
    Kept alongside the line version, not instead of it.
    """
    fig, axes = plt.subplots(1, 2, figsize=(cfg.TEXT_WIDTH_IN, 3.2))
    for ax, task in zip(axes, ["MT", "IGT"]):
        base, self_c, gold_c, higher_better = TASKS[task]
        sub = _quartile_frame(df, task)
        series = [(base, "Baseline", cfg.C_NEUTRAL),
                  (self_c, "Self", cfg.C_SELF),
                  (gold_c, "Gold", cfg.C_GOLD)]
        _draw_quartile_bars(ax, sub, QUARTERS, series)
        ax.set_xlabel("Competence quartile")
        ax.set_ylabel("ChrF++" if higher_better else "MER")
        ax.set_title(task)
    axes[0].legend(loc="best", fontsize=10, title="Condition", title_fontsize=10)
    fig.tight_layout()
    _match_panel_sizes(axes)
    cfg.save_fig(fig, odir, "fig2_conditions_by_quartile_bars")


def fig3_penalty_by_quartile(df: pd.DataFrame, odir: Path) -> dict:
    """
    Fig 3 (RQ2 headline) — the gap between the self and baseline lines in Fig 2,
    on the same quartile axis. Plotted as the normalised self-penalty: the
    fraction of baseline capability lost by routing through the model's own
    output. IGT solid, MT dashed.

    Uses the SAME normalisation as E4/E5 (fraction of capability lost, 1−MER on
    the IGT side) — a mismatch between adjacent figures is the first thing a
    careful reader checks, so it is asserted rather than assumed.
    """
    cols = ["lang", "model", "b2_chrf", "s1_chrf", "b1_morpheme_er", "s2_morpheme_er"]
    _require(cols, df, "Fig 3")
    sub = df[cols].dropna()
    sub = sub[(sub["b2_chrf"] > 0) & (sub["b1_morpheme_er"] < 1)].copy()
    cap_b1 = 1 - sub["b1_morpheme_er"].clip(upper=1)
    cap_s2 = 1 - sub["s2_morpheme_er"].clip(upper=1)
    sub["MT"]  = (sub["b2_chrf"] - sub["s1_chrf"]) / sub["b2_chrf"]
    sub["IGT"] = (cap_b1 - cap_s2) / cap_b1

    # Quartiles per task, on that task's own baseline competence.
    q_mt  = sub.groupby("lang")["b2_chrf"].mean()
    q_igt = sub.groupby("lang").apply(
        lambda g: 1 - g["b1_morpheme_er"].clip(upper=1).mean(), include_groups=False)
    lab = {"MT": sub["lang"].map(pd.qcut(q_mt, 4, labels=QUARTERS, duplicates="drop")),
           "IGT": sub["lang"].map(pd.qcut(q_igt, 4, labels=QUARTERS, duplicates="drop"))}

    out: dict = {}
    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.62, 3.2))
    for task, colour, ls, mk in [("IGT", cfg.C_IGT, "-", "o"),
                                 ("MT", cfg.C_MT, "--", "s")]:
        s = sub.assign(q=lab[task]).dropna(subset=["q"])
        means = [s.loc[s["q"] == q, task].mean() for q in QUARTERS]
        sems  = [s.loc[s["q"] == q, task].sem() for q in QUARTERS]
        out[task] = {q: float(m) for q, m in zip(QUARTERS, means)}
        ax.errorbar(range(4), means, yerr=[1.96 * x for x in sems],
                    label=task, color=colour, linestyle=ls, marker=mk)
    ax.axhline(0, color="#999999", lw=0.8, ls=":")
    ax.set_xticks(range(4))
    ax.set_xticklabels(QUARTERS)
    ax.set_xlabel("baseline competence quartile")
    ax.set_ylabel("self-penalty\n(fraction of baseline lost)")
    ax.legend(loc="best", fontsize=11, title="Task", title_fontsize=11)
    fig.tight_layout()
    cfg.save_fig(fig, odir, "fig3_penalty_by_quartile")
    print("\n  Fig 3 — normalised self-penalty by competence quartile:")
    for task in ("IGT", "MT"):
        vals = "  ".join(f"{q}={out[task][q]:+.3f}" for q in QUARTERS)
        print(f"    {task:<4} {vals}")
    return out


def fig3b_penalty_by_quartile_absolute(df: pd.DataFrame, odir: Path) -> dict:
    """
    Fig 3b (RQ2) — companion to Fig 3, in absolute (native-unit) self-penalty
    instead of headroom-normalised fraction: two side-by-side panels, MT
    (ChrF++ points lost) | IGT (MER points gained), both by baseline-
    competence quartile. Fig 3's normalisation divides by each language's own
    (competence-varying) baseline, which can make a shrinking absolute penalty
    look stable, or a stable absolute penalty look like it is shrinking; this
    shows the raw penalty directly, oriented so positive = worse (self output
    costs performance).

    Quartiles use the same per-task competence ranking as Fig 3 (each task's
    own baseline capability, not the shared normalised metric).
    """
    cols = ["lang", "model", "b2_chrf", "s1_chrf", "b1_morpheme_er", "s2_morpheme_er"]
    _require(cols, df, "Fig 3b")
    sub = df[cols].dropna()
    sub = sub[(sub["b2_chrf"] > 0) & (sub["b1_morpheme_er"] < 1)].copy()

    sub["MT"] = sub["b2_chrf"] - sub["s1_chrf"]                    # ChrF++ points lost
    sub["IGT"] = sub["s2_morpheme_er"] - sub["b1_morpheme_er"]      # MER points gained

    q_mt = sub.groupby("lang")["b2_chrf"].mean()
    q_igt = sub.groupby("lang").apply(
        lambda g: 1 - g["b1_morpheme_er"].clip(upper=1).mean(), include_groups=False)
    lab = {"MT": sub["lang"].map(pd.qcut(q_mt, 4, labels=QUARTERS, duplicates="drop")),
           "IGT": sub["lang"].map(pd.qcut(q_igt, 4, labels=QUARTERS, duplicates="drop"))}

    units = {"MT": "ChrF++ lost", "IGT": "MER gained"}
    out: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(cfg.TEXT_WIDTH_IN, 3.2))
    for ax, task, colour in [(axes[0], "MT", cfg.C_MT), (axes[1], "IGT", cfg.C_IGT)]:
        s = sub.assign(q=lab[task]).dropna(subset=["q"])
        means = [s.loc[s["q"] == q, task].mean() for q in QUARTERS]
        sems  = [s.loc[s["q"] == q, task].sem() for q in QUARTERS]
        out[task] = {q: float(m) for q, m in zip(QUARTERS, means)}
        ax.errorbar(range(4), means, yerr=[1.96 * x for x in sems],
                    color=colour, marker="o", linewidth=1.3, markersize=4.5)
        ax.axhline(0, color="#999999", lw=0.8, ls=":")
        ax.set_xticks(range(4))
        ax.set_xticklabels(QUARTERS)
        ax.set_xlabel("Competence quartile")
        ax.set_ylabel(f"Self-penalty\n({units[task]})")
        ax.set_title(task)
    fig.tight_layout()
    _match_panel_sizes(axes)
    cfg.save_fig(fig, odir, "fig3b_penalty_by_quartile_absolute")
    print("\n  Fig 3b — absolute self-penalty by competence quartile:")
    for task in ("MT", "IGT"):
        vals = "  ".join(f"{q}={out[task][q]:+.3f}" for q in QUARTERS)
        print(f"    {task:<4} ({units[task]})  {vals}")
    return out


def fig3bi_gold_benefit_by_quartile_absolute(df: pd.DataFrame, odir: Path) -> dict:
    """
    Fig 3b-i (RQ2) — companion to Fig 3b, showing the gold-input BENEFIT instead
    of the self-penalty: two side-by-side panels, MT (ChrF++ points gained) |
    IGT (MER points lost), both by baseline-competence quartile, oriented so
    positive = better (gold input helps performance). Everything else — data
    filter, quartile binning (each task's own baseline competence), panel
    layout, styling — matches Fig 3b exactly; only the condition (gold vs.
    baseline instead of self vs. baseline) and the resulting sign differ.
    """
    cols = ["lang", "model", "b2_chrf", "g1_chrf", "b1_morpheme_er", "g2_morpheme_er"]
    _require(cols, df, "Fig 3b-i")
    sub = df[cols].dropna()
    sub = sub[(sub["b2_chrf"] > 0) & (sub["b1_morpheme_er"] < 1)].copy()

    sub["MT"] = sub["g1_chrf"] - sub["b2_chrf"]                      # ChrF++ points gained
    sub["IGT"] = sub["b1_morpheme_er"] - sub["g2_morpheme_er"]       # MER points lost

    q_mt = sub.groupby("lang")["b2_chrf"].mean()
    q_igt = sub.groupby("lang").apply(
        lambda g: 1 - g["b1_morpheme_er"].clip(upper=1).mean(), include_groups=False)
    lab = {"MT": sub["lang"].map(pd.qcut(q_mt, 4, labels=QUARTERS, duplicates="drop")),
           "IGT": sub["lang"].map(pd.qcut(q_igt, 4, labels=QUARTERS, duplicates="drop"))}

    units = {"MT": "ChrF++ gained", "IGT": "MER lost"}
    out: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(cfg.TEXT_WIDTH_IN, 3.2))
    for ax, task, colour in [(axes[0], "MT", cfg.C_MT), (axes[1], "IGT", cfg.C_IGT)]:
        s = sub.assign(q=lab[task]).dropna(subset=["q"])
        means = [s.loc[s["q"] == q, task].mean() for q in QUARTERS]
        sems  = [s.loc[s["q"] == q, task].sem() for q in QUARTERS]
        out[task] = {q: float(m) for q, m in zip(QUARTERS, means)}
        ax.errorbar(range(4), means, yerr=[1.96 * x for x in sems],
                    color=colour, marker="o", linewidth=1.3, markersize=4.5)
        ax.axhline(0, color="#999999", lw=0.8, ls=":")
        ax.set_xticks(range(4))
        ax.set_xticklabels(QUARTERS)
        ax.set_xlabel("Competence quartile")
        ax.set_ylabel(f"Gold benefit\n({units[task]})")
        ax.set_title(task)
    fig.tight_layout()
    _match_panel_sizes(axes)
    cfg.save_fig(fig, odir, "fig3bi_gold_benefit_by_quartile_absolute")
    print("\n  Fig 3b-i — absolute gold benefit by competence quartile:")
    for task in ("MT", "IGT"):
        vals = "  ".join(f"{q}={out[task][q]:+.3f}" for q in QUARTERS)
        print(f"    {task:<4} ({units[task]})  {vals}")
    return out


def run_e4(df: pd.DataFrame, odir: Path) -> dict:
    print("\n── E4: condition contrasts (baseline | self | gold) ─────────────")
    results = {task: _condition_model(df, task) for task in TASKS}
    results["penalty_symmetry"] = _self_penalty_symmetry(df)
    # Fig 2 is the quartile plot; the contrast estimates go in a text table
    # (E4), so the forest plot is kept only as a diagnostic.
    fig2_forest(results, odir)
    results["quartiles"] = fig2_quartiles(df, odir)
    fig2_quartiles_bars(df, odir)
    results["penalty_by_quartile"] = fig3_penalty_by_quartile(df, odir)
    results["penalty_by_quartile_absolute"] = fig3b_penalty_by_quartile_absolute(df, odir)
    results["gold_benefit_by_quartile_absolute"] = fig3bi_gold_benefit_by_quartile_absolute(df, odir)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# E4b — stem F1 / gram F1 by condition (does translation help lexical or
# grammatical gloss content, or neither?)
# ─────────────────────────────────────────────────────────────────────────────

_F1_TASKS = {
    "Stem F1": ("b1_stem_f1", "s2_stem_f1", "g2_stem_f1"),
    "Gram F1": ("b1_gram_f1", "s2_gram_f1", "g2_gram_f1"),
}

_F1_BAG_TASKS = {
    "Bag Stem F1": ("b1_stem_f1_bag", "s2_stem_f1_bag", "g2_stem_f1_bag"),
    "Bag Gram F1": ("b1_gram_f1_bag", "s2_gram_f1_bag", "g2_gram_f1_bag"),
}


def _condition_model_f1_cols(df: pd.DataFrame, label: str, cols_tuple: tuple[str, str, str]) -> dict:
    """Same long-format condition model as E4 (score ~ condition + (1|lang) +
    (1|model)), applied to stem/gram F1 (positional or bag) instead of pooled MER."""
    base, self_c, gold_c = cols_tuple
    _require(["lang", "model", base, self_c, gold_c], df, f"E4b ({label})")
    wide = df[["lang", "model", base, self_c, gold_c]].dropna()

    long = pd.concat([
        wide[["lang", "model", base]].rename(columns={base: "score"}).assign(condition="baseline"),
        wide[["lang", "model", self_c]].rename(columns={self_c: "score"}).assign(condition="self"),
        wide[["lang", "model", gold_c]].rename(columns={gold_c: "score"}).assign(condition="gold"),
    ])
    fit, re_struct = fit_mixedlm(f"score ~ {_TREAT}", long)
    if fit is None:
        raise RuntimeError(f"RQ2 E4b ({label}): condition model failed to fit")

    t_gold, t_self = f"{_TREAT}[T.gold]", f"{_TREAT}[T.self]"
    contrasts = {"G−B": coef(fit, t_gold), "S−B": coef(fit, t_self),
                 "G−S": wald_contrast(fit, t_gold, t_self)}
    p_holm = holm({k: v.get("p", float("nan")) for k, v in contrasts.items()})

    print(f"\n  {label}  (n={len(wide)} rows, {wide['lang'].nunique()} langs, "
          f"{wide['model'].nunique()} models, RE={re_struct})")
    print(f"    {'contrast':<9} {'estimate':>10} {'95% CI':>20} {'p_holm':>11}")
    for lab, c in contrasts.items():
        ph = p_holm[lab]
        print(f"    {lab:<9} {c['coef']:>+10.3f} "
              f"[{c['ci_lo']:>+8.3f},{c['ci_hi']:>+8.3f}] {ph:>10.3g}{star(ph)}")

    means = {cond: float(wide[c].mean()) for cond, c in
             [("baseline", base), ("self", self_c), ("gold", gold_c)]}
    sems  = {cond: float(wide[c].sem())  for cond, c in
             [("baseline", base), ("self", self_c), ("gold", gold_c)]}
    return {"label": label, "re_structure": re_struct, "n_rows": int(len(wide)),
            "n_langs": int(wide["lang"].nunique()),
            "contrasts": contrasts, "p_holm": p_holm,
            "means": means, "sems": sems}


def _condition_model_f1(df: pd.DataFrame, label: str) -> dict:
    return _condition_model_f1_cols(df, label, _F1_TASKS[label])


def fig5a_stem_gram_f1(results: dict, odir: Path) -> None:
    """
    Fig 5a (RQ2) — two panels (Stem F1 | Gram F1), each a 3-bar group
    (baseline / self / gold), no quartile axis. Shows whether routing through
    translation (self / gold) helps lexical content, grammatical content,
    both, or neither, in plain averaged values (no contrasts on the plot).

    stem_f1/gram_f1 are on a 0-100 scale in evaluate.py (`round(100 * f1, 4)`),
    unlike morpheme_er which is a 0-1 fraction — a fixed 0-1 y-limit here
    silently clips every bar to the top of the axis, which is exactly the "all
    bars look like 1.0" bug this figure had before the fix.
    """
    order = [("baseline", "Baseline", cfg.C_NEUTRAL),
             ("self", "Self", cfg.C_SELF),
             ("gold", "Gold", cfg.C_GOLD)]
    fig, axes = plt.subplots(1, 2, figsize=(cfg.TEXT_WIDTH_IN * 0.72, 3.2))
    for ax, label in zip(axes, ["Stem F1", "Gram F1"]):
        r = results[label]
        means = [r["means"][c] for c, _, _ in order]
        sems  = [r["sems"][c]  for c, _, _ in order]
        colours = [c for _, _, c in order]
        ax.bar(range(3), means, width=0.6, color=colours)
        ax.errorbar(range(3), means, yerr=[1.96 * s for s in sems], fmt="none",
                    color="black", lw=1.2)
        ax.set_xticks(range(3))
        ax.set_xticklabels([lab for _, lab, _ in order])
        ax.set_ylim(bottom=0)
        ax.set_ylabel(label)
    fig.tight_layout()
    cfg.save_fig(fig, odir, "fig5a_stem_gram_f1")


def _f1_quartile_frame(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """
    Same pattern as _quartile_frame, for the stem/gram F1 triple. Quartiles
    come from b1_morpheme_er (the same IGT baseline competence used by Fig 2/3)
    aggregated per language, NOT from the stem/gram F1 columns themselves —
    those measure a different thing (lexical vs grammatical accuracy) and
    would define a different, incompatible competence ranking.
    """
    base, self_c, gold_c = _F1_TASKS[label]
    cols = ["lang", "model", base, self_c, gold_c, "b1_morpheme_er"]
    sub = df[cols].dropna().copy()
    ability = sub.groupby("lang")["b1_morpheme_er"].mean() * -1   # lower MER = more competent
    sub["quartile"] = sub["lang"].map(
        pd.qcut(ability, 4, labels=QUARTERS, duplicates="drop"))
    return sub.dropna(subset=["quartile"])


def fig5b_stem_gram_by_quartile(df: pd.DataFrame, odir: Path) -> dict:
    """
    Fig 5b (RQ2) — the same stem/gram F1 triple as Fig 5a, by baseline
    competence quartile instead of pooled means, in the same style as Fig 2 /
    Fig 4b: plain averaged values per quartile, no contrasts on the plot.
    """
    out: dict = {}
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(cfg.TEXT_WIDTH_IN, 3.2))
    for ax, label in zip(axes, ["Stem F1", "Gram F1"]):
        base, self_c, gold_c = _F1_TASKS[label]
        sub = _f1_quartile_frame(df, label)
        out[label] = {}
        for col, cond_label, colour, ls, mk in [
            (base,   "Baseline", cfg.C_NEUTRAL, ":",  "o"),
            (self_c, "Self",     cfg.C_SELF,    "--", "s"),
            (gold_c, "Gold",     cfg.C_GOLD,    "-",  "D"),
        ]:
            means = [sub.loc[sub["quartile"] == q, col].mean() for q in QUARTERS]
            sems  = [sub.loc[sub["quartile"] == q, col].sem() for q in QUARTERS]
            out[label][cond_label.lower()] = {q: float(m) for q, m in zip(QUARTERS, means)}
            ax.errorbar(range(4), means, yerr=[1.96 * s for s in sems],
                        label=cond_label, color=colour, linestyle=ls, marker=mk,
                        linewidth=1.3, markersize=4.2)
        ax.set_xticks(range(4))
        ax.set_xticklabels(QUARTERS)
        ax.set_xlabel("Competence quartile")
        ax.set_ylabel(label)
    axes[0].legend(loc="best", fontsize=11, title="Condition", title_fontsize=11)
    fig.tight_layout()
    _match_panel_sizes(axes)
    cfg.save_fig(fig, odir, "fig5b_stem_gram_by_quartile")
    return out


def fig5b_stem_gram_by_quartile_bars(df: pd.DataFrame, odir: Path) -> None:
    """Bar-chart companion to Fig 5b — same data, 3 grouped bars per quartile."""
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(cfg.TEXT_WIDTH_IN, 3.2))
    for ax, label in zip(axes, ["Stem F1", "Gram F1"]):
        base, self_c, gold_c = _F1_TASKS[label]
        sub = _f1_quartile_frame(df, label)
        series = [(base, "Baseline", cfg.C_NEUTRAL),
                  (self_c, "Self", cfg.C_SELF),
                  (gold_c, "Gold", cfg.C_GOLD)]
        _draw_quartile_bars(ax, sub, QUARTERS, series)
        ax.set_xlabel("Competence quartile")
        ax.set_ylabel(label)
    axes[0].legend(loc="best", fontsize=10, title="Condition", title_fontsize=10)
    fig.tight_layout()
    _match_panel_sizes(axes)
    cfg.save_fig(fig, odir, "fig5b_stem_gram_by_quartile_bars")


def table_e4b(e4b: dict) -> str:
    """Table 2b (E4b) — stem F1 / gram F1 condition contrasts."""
    txt = ["", "=" * 78, "TABLE 2b (E4b) — Stem F1 / Gram F1 by condition",
           "=" * 78,
           f"{'metric':<10}{'contrast':<9}{'estimate':>10}{'95% CI':>20}{'p_holm':>10}",
           "-" * 78]
    for label in ["Stem F1", "Gram F1"]:
        r = e4b[label]
        for lab in ["G−B", "S−B", "G−S"]:
            c = r["contrasts"][lab]
            ph = r["p_holm"][lab]
            txt.append(f"{label:<10}{lab:<9}{c['coef']:>+10.3f} "
                       f"[{c['ci_lo']:>+7.3f},{c['ci_hi']:>+7.3f}] {pstr(ph):>10}")
    txt.append("-" * 78)
    sf_gain = e4b["Stem F1"]["contrasts"]["G−B"]["coef"]
    gf_gain = e4b["Gram F1"]["contrasts"]["G−B"]["coef"]
    if sf_gain > gf_gain:
        v = "gold translation helps stem (lexical) content more than gram content"
    elif gf_gain > sf_gain:
        v = "gold translation helps grammatical content more than stem content"
    else:
        v = "gold translation helps stem and gram content about equally"
    txt.append(f"  gold−baseline: stem {sf_gain:+.3f}, gram {gf_gain:+.3f} → {v}")
    if "bag" in e4b:
        bs = e4b["bag"]["Bag Stem F1"]["contrasts"]["G−B"]["coef"]
        bg = e4b["bag"]["Bag Gram F1"]["contrasts"]["G−B"]["coef"]
        txt.append(f"  bag-of-morphemes G−B: stem {bs:+.3f}, gram {bg:+.3f}")
    if "format_clean_ge98" in e4b:
        fc = e4b["format_clean_ge98"]
        n_fc = fc["Stem F1"]["n_rows"]
        fs = fc["Stem F1"]["contrasts"]["G−B"]["coef"]
        fg = fc["Gram F1"]["contrasts"]["G−B"]["coef"]
        txt.append(f"  format-clean (b1_fmt≥0.98, n={n_fc}) G−B: stem {fs:+.3f}, gram {fg:+.3f}")
    return "\n".join(txt)


def run_e4b(df: pd.DataFrame, odir: Path) -> dict:
    print("\n── E4b: Stem F1 / Gram F1 by condition ───────────────────────────")
    report_coverage(df, "E4b (b1/s2/g2 stem+gram F1)",
                    ["b1_stem_f1", "s2_stem_f1", "g2_stem_f1",
                     "b1_gram_f1", "s2_gram_f1", "g2_gram_f1"])
    results = {label: _condition_model_f1(df, label) for label in _F1_TASKS}
    # Alignment-invariant bag-of-morphemes F1 companion
    if all(c in df.columns for cols in _F1_BAG_TASKS.values() for c in cols):
        results["bag"] = {
            label: _condition_model_f1_cols(df, label, cols)
            for label, cols in _F1_BAG_TASKS.items()
        }
    # Format-clean baseline subset (b1_format_valid >= 0.98) to separate
    # XML-formatting stabilization from genuine lexical/grammatical gains
    if "b1_format_valid" in df.columns:
        clean = df[df["b1_format_valid"] >= 0.98]
        if len(clean) >= 100:
            results["format_clean_ge98"] = {
                label: _condition_model_f1_cols(clean, f"{label} (fmt≥0.98)", cols)
                for label, cols in _F1_TASKS.items()
            }
            if all(c in clean.columns for cols in _F1_BAG_TASKS.values() for c in cols):
                for label, cols in _F1_BAG_TASKS.items():
                    results["format_clean_ge98"][label] = _condition_model_f1_cols(
                        clean, f"{label} (fmt≥0.98)", cols
                    )
    fig5a_stem_gram_f1(results, odir)
    fig5b_stem_gram_by_quartile(df, odir)
    fig5b_stem_gram_by_quartile_bars(df, odir)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# E5 — competence × task interaction (RQ2 headline)
# ─────────────────────────────────────────────────────────────────────────────

_INT_KEY = "z_comp:C(task, Treatment('MT'))[T.IGT]"


def _e5_long(df: pd.DataFrame, proxy: str) -> pd.DataFrame:
    """
    Long frame of headroom-normalised self-penalties with a competence predictor.
    proxy 'baseline': competence is each task's own baseline score (z within task).
    proxy 'bpc':      competence is −BPC (higher = more exposure), shared by both
                      tasks, which removes the shared-denominator circularity.
    """
    cols = ["lang", "model", "b2_chrf", "s1_chrf", "b1_morpheme_er",
            "s2_morpheme_er", "src_bpc"]
    _require(cols, df, "E5")
    sub = df[cols].dropna()
    sub = sub[(sub["b2_chrf"] > 1.0) & (sub["b1_morpheme_er"] < 0.99)].copy()

    cap_b1 = 1 - sub["b1_morpheme_er"].clip(upper=1)
    cap_s2 = 1 - sub["s2_morpheme_er"].clip(upper=1)
    sub["pen_mt"]  = (sub["b2_chrf"] - sub["s1_chrf"]) / sub["b2_chrf"]
    sub["pen_igt"] = (cap_b1 - cap_s2) / cap_b1

    def z(s):
        sd = s.std(ddof=1)
        return (s - s.mean()) / sd if sd > 0 else s * 0.0

    if proxy == "baseline":
        comp_mt, comp_igt = z(sub["b2_chrf"]), z(cap_b1)
    else:                                    # more exposure = lower BPC
        comp_mt = comp_igt = z(-sub["src_bpc"])

    return pd.concat([
        pd.DataFrame({"lang": sub["lang"], "model": sub["model"],
                      "penalty": sub["pen_mt"], "z_comp": comp_mt, "task": "MT"}),
        pd.DataFrame({"lang": sub["lang"], "model": sub["model"],
                      "penalty": sub["pen_igt"], "z_comp": comp_igt, "task": "IGT"}),
    ]).dropna()


def _e5_fit(long: pd.DataFrame) -> dict:
    fit, re_struct = fit_mixedlm(
        "penalty ~ z_comp * C(task, Treatment('MT'))", long)
    if fit is None:
        raise RuntimeError("RQ2 E5: interaction model failed to fit")
    slopes = {}
    for task in ["MT", "IGT"]:
        f_t, _ = fit_mixedlm("penalty ~ z_comp", long[long["task"] == task])
        slopes[task] = coef(f_t, "z_comp")
    return {"re_structure": re_struct, "n": int(len(long)),
            "interaction": coef(fit, _INT_KEY),
            "mt_slope_in_model": coef(fit, "z_comp"),
            "per_task_slopes": slopes}


def fig3_competence(fits: dict, longs: dict, odir: Path) -> None:
    """x = z(competence), y = normalised self-penalty; fitted line + CI band,
    binned means behind it. Two panels, one per competence proxy."""
    titles = {"baseline": "competence = baseline score",
              "bpc": "competence = exposure (−BPC)"}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    for ax, proxy in zip(axes, ["baseline", "bpc"]):
        long, res = longs[proxy], fits[proxy]
        xs = np.linspace(long["z_comp"].quantile(0.02), long["z_comp"].quantile(0.98), 100)
        for task, colour, ls in [("IGT", cfg.C_IGT, cfg.LS_IGT), ("MT", cfg.C_MT, cfg.LS_MT)]:
            d = long[long["task"] == task]
            # binned means (recessive, behind the fit)
            bins = pd.qcut(d["z_comp"], 10, duplicates="drop")
            b = d.groupby(bins, observed=True).agg(x=("z_comp", "mean"),
                                                   y=("penalty", "mean"))
            ax.plot(b["x"], b["y"], marker="o", linestyle="none", color=colour,
                    alpha=0.35, markersize=5)
            slope = res["per_task_slopes"][task]
            intercept = d["penalty"].mean() - slope["coef"] * d["z_comp"].mean()
            ys = intercept + slope["coef"] * xs
            half = 1.96 * slope["se"] * np.abs(xs - d["z_comp"].mean())
            ax.plot(xs, ys, color=colour, linestyle=ls, label=task)
            ax.fill_between(xs, ys - half, ys + half, color=colour, alpha=0.13, linewidth=0)
        p = res["interaction"]["p"]
        ax.text(0.03, 0.96, f"interaction p = {p:.2g}{star(p)}",
                transform=ax.transAxes, ha="left", va="top")
        ax.set_xlabel("z(competence)")
        ax.set_title(titles[proxy])
    axes[0].set_ylabel("self-penalty\n(fraction of baseline lost)")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    cfg.save_fig(fig, odir, "fig3_competence_interaction")


def run_e5(df: pd.DataFrame, odir: Path) -> dict:
    print("\n── E5: competence × task interaction (RQ2 headline) ─────────────")
    # BPC-complete rows only, so both proxies are fit on the identical sample.
    df = df.dropna(subset=["src_bpc"]).copy()
    longs = {p: _e5_long(df, p) for p in ("baseline", "bpc")}
    fits  = {p: _e5_fit(longs[p]) for p in ("baseline", "bpc")}

    for proxy, res in fits.items():
        i = res["interaction"]
        print(f"\n  proxy = {proxy}  (n={res['n']}, RE={res['re_structure']})")
        for task in ["MT", "IGT"]:
            s = res["per_task_slopes"][task]
            print(f"    slope {task:<3} = {s['coef']:+.4f} "
                  f"[{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}]  p={s['p']:.3g}{star(s['p'])}")
        print(f"    interaction (IGT−MT) = {i['coef']:+.4f} "
              f"[{i['ci_lo']:+.4f}, {i['ci_hi']:+.4f}]  p={i['p']:.3g}{star(i['p'])}")

    fig3_competence(fits, longs, odir)

    # Both proxies are oriented so that HIGHER = MORE COMPETENT (BPC is negated,
    # since higher bits-per-character means less exposure). A positive interaction
    # therefore means the IGT penalty grows with competence faster than MT's.
    i_b, i_p = fits["baseline"]["interaction"], fits["bpc"]["interaction"]
    both_sig  = i_b["p"] < cfg.ALPHA and i_p["p"] < cfg.ALPHA
    same_sign = np.sign(i_b["coef"]) == np.sign(i_p["coef"])
    fits["agreement"] = {
        "both_significant": bool(both_sig),
        "same_sign": bool(same_sign),
        "agree": bool(both_sig and same_sign),
        "igt_slope_steeper_baseline": bool(i_b["coef"] > 0),
        "igt_slope_steeper_bpc": bool(i_p["coef"] > 0),
        "note": "both proxies oriented higher = more competent (BPC negated)",
    }
    print(f"\n  Proxies agree in sign: {'YES' if same_sign else 'NO'}"
          f"   (baseline {i_b['coef']:+.4f}, exposure {i_p['coef']:+.4f})")
    if not same_sign:
        print("  → E5 UNRESOLVED: the independent exposure proxy contradicts the")
        print("    baseline-score proxy, whose denominator is also its predictor.")
    return fits


# ─────────────────────────────────────────────────────────────────────────────
# E6 — lexical vs grammatical gloss content
# ─────────────────────────────────────────────────────────────────────────────

_GLOSS_TREAT = "C(gloss_type, Treatment('baseline'))"
_GLOSS_ORDER = ["baseline", "lex-only", "gram-only", "full"]


def _load_gloss_variants(df: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Attach g1l / g1g ChrF++ from per-condition score JSONs."""
    import json
    for cond, col in [("g1l", "g1l_chrf"), ("g1g", "g1g_chrf")]:
        if col in df.columns:
            continue
        rows = []
        for model in df["model"].unique():
            p = results_dir / model.split("/")[-1] / f"cond_{cond}_scores.json"
            if not p.exists():
                continue
            for gc, entry in json.loads(p.read_text()).get("per_lang", {}).items():
                rows.append({"model": model, "lang": gc,
                             col: entry.get("scores", {}).get("chrf++", float("nan"))})
        if not rows:
            raise RuntimeError(f"RQ2 E6: no {cond} scores under {results_dir}")
        df = df.merge(pd.DataFrame(rows), on=["model", "lang"], how="left")
    return df


def fig4b_gloss_content_by_quartile(wide: pd.DataFrame, odir: Path) -> dict:
    """
    Fig 4b — the same four gloss-type conditions as Fig 4 (baseline / gram-only
    / lex-only / full), now split by MT baseline-competence quartile instead of
    pooled means. Shows whether gram-only's near-flatness (E6/Fig 4) holds at
    every competence level or only on average.
    """
    ability = wide.groupby("lang")["b2_chrf"].mean()
    quartile = wide["lang"].map(pd.qcut(ability, 4, labels=QUARTERS, duplicates="drop"))
    sub = wide.assign(quartile=quartile).dropna(subset=["quartile"])

    out: dict = {}
    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.62, 3.2))
    for col, label, colour, ls, mk in [
        ("b2_chrf",  "Baseline",   cfg.C_RANDOM,  ":",  "o"),
        ("g1g_chrf", "Ablate-Lex",  cfg.C_GRAM,    "--", "s"),
        ("g1l_chrf", "Ablate-Gram",   cfg.C_LEX,     "-.", "^"),
        ("g1_chrf",  "Full",       cfg.C_NEUTRAL, "-",  "D"),
    ]:
        means = [sub.loc[sub["quartile"] == q, col].mean() for q in QUARTERS]
        sems  = [sub.loc[sub["quartile"] == q, col].sem()  for q in QUARTERS]
        out[label.lower()] = {q: float(m) for q, m in zip(QUARTERS, means)}
        ax.errorbar(range(4), means, yerr=[1.96 * s for s in sems],
                    label=label, color=colour, linestyle=ls, marker=mk,
                    linewidth=1.3, markersize=4.2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(QUARTERS)
    ax.set_xlabel("MT baseline competence quartile")
    ax.set_ylabel("ChrF++")
    ax.legend(loc="best", fontsize=11, title="Gloss Content", title_fontsize=11)
    fig.tight_layout()
    cfg.save_fig(fig, odir, "fig4b_gloss_content_quartile")
    return out


def fig4b_gloss_content_by_quartile_bars(wide: pd.DataFrame, odir: Path) -> None:
    """Bar-chart companion to Fig 4b — same data, 4 grouped bars per quartile."""
    ability = wide.groupby("lang")["b2_chrf"].mean()
    quartile = wide["lang"].map(pd.qcut(ability, 4, labels=QUARTERS, duplicates="drop"))
    sub = wide.assign(quartile=quartile).dropna(subset=["quartile"])
    series = [("b2_chrf", "Baseline", cfg.C_RANDOM),
              ("g1g_chrf", "Ablate-Lex", cfg.C_GRAM),
              ("g1l_chrf", "Ablate-Gram", cfg.C_LEX),
              ("g1_chrf", "Full", cfg.C_NEUTRAL)]
    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.72, 3.2))
    _draw_quartile_bars(ax, sub, QUARTERS, series)
    ax.set_xlabel("MT baseline competence quartile")
    ax.set_ylabel("ChrF++")
    ax.legend(loc="best", fontsize=10, title="Gloss Content", title_fontsize=10)
    fig.tight_layout()
    cfg.save_fig(fig, odir, "fig4b_gloss_content_quartile_bars")


def run_e6(df: pd.DataFrame, results_dir: Path, odir: Path) -> dict:
    """
    Stem F1 / Gram F1 (glossing/src/glossing/eval.py::_f1_stems_grams) score a
    predicted GLOSS line against gold — they don't apply here: every E6
    condition (b2/g1l/g1g/g1) is an MT output scored by ChrF++, not a gloss
    the model produced, so there is nothing for those metrics to score.
    """
    print("\n── E6: lexical vs grammatical gloss content ─────────────────────")
    df = _load_gloss_variants(df, results_dir)
    cols = ["lang", "model", "b2_chrf", "g1l_chrf", "g1g_chrf", "g1_chrf"]
    _require(cols, df, "E6")
    report_coverage(df, "E6 (b2, g1l, g1g, g1)",
                    ["b2_chrf", "g1l_chrf", "g1g_chrf", "g1_chrf"])
    wide = df[cols].dropna()
    quartiles = fig4b_gloss_content_by_quartile(wide, odir)
    fig4b_gloss_content_by_quartile_bars(wide, odir)

    long = pd.concat([
        wide[["lang", "model", c]].rename(columns={c: "mt"}).assign(gloss_type=g)
        for c, g in [("b2_chrf", "baseline"), ("g1l_chrf", "lex-only"),
                     ("g1g_chrf", "gram-only"), ("g1_chrf", "full")]
    ])
    fit, re_struct = fit_mixedlm(f"mt ~ {_GLOSS_TREAT}", long)
    if fit is None:
        raise RuntimeError("RQ2 E6: gloss-type model failed to fit")

    t = {g: f"{_GLOSS_TREAT}[T.{g}]" for g in _GLOSS_ORDER[1:]}
    contrasts = {f"{g}−baseline": coef(fit, t[g]) for g in _GLOSS_ORDER[1:]}
    contrasts["full−lex-only"] = wald_contrast(fit, t["full"], t["lex-only"])
    p_holm = holm({k: v.get("p", float("nan")) for k, v in contrasts.items()})

    print(f"  n={len(wide)} rows ({wide['lang'].nunique()} langs), RE={re_struct}, "
          f"units = ChrF++")
    for label, c in contrasts.items():
        ph = p_holm[label]
        print(f"    {label:<18} {c['coef']:>+8.3f} "
              f"[{c['ci_lo']:>+7.3f},{c['ci_hi']:>+7.3f}]  p_holm={ph:.3g}{star(ph)}")

    # Fig 4: four bars in raw ChrF++, ordered baseline → gram-only → lex-only →
    # full, with a dashed line at the baseline so gram-only's near-flatness is
    # immediately visible rather than something the reader has to compute.
    order = [("b2_chrf", "Baseline"), ("g1g_chrf", "Gram\nonly"),
             ("g1l_chrf", "Lex\nonly"), ("g1_chrf", "Full")]
    means = [wide[c].mean() for c, _ in order]
    sems  = [wide[c].sem()  for c, _ in order]
    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.55, 3.2))
    ax.bar(range(4), means, width=0.68,
           color=[cfg.C_RANDOM, cfg.C_GRAM, cfg.C_LEX, cfg.C_NEUTRAL])
    ax.errorbar(range(4), means, yerr=[1.96 * s for s in sems], fmt="none",
                color="black", lw=1.2)
    ax.axhline(means[0], color="#999999", lw=1.0, ls="--", zorder=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels([lab for _, lab in order])
    ax.set_ylabel("Translation quality (ChrF++)")
    fig.tight_layout()
    cfg.save_fig(fig, odir, "fig4_gloss_content")
    gram_share = (means[1] - means[0]) / (means[3] - means[0]) if means[3] != means[0] else float("nan")
    print(f"  gram-only recovers {100 * gram_share:.1f}% of the full-gloss benefit")

    lex, gram = contrasts["lex-only−baseline"], contrasts["gram-only−baseline"]
    verdict = ("lexical content carries the usable signal"
               if abs(lex["coef"]) > abs(gram["coef"])
               else "grammatical content contributes at least as much as lexical")
    print(f"  → {verdict}")
    return {"re_structure": re_struct, "n_rows": int(len(wide)),
            "contrasts": contrasts, "p_holm": p_holm,
            # `order` above is [baseline, gram-only, lex-only, full] — NOT
            # _GLOSS_ORDER's [baseline, lex-only, gram-only, full] — so zipping
            # against _GLOSS_ORDER previously swapped the lex-only/gram-only
            # values (contrasts were unaffected; they come from `long`, which
            # is built in the correct order).
            "means_chrf": dict(zip(["baseline", "gram-only", "lex-only", "full"],
                                   map(float, means))),
            "quartiles": quartiles,
            "verdict": verdict}


# ─────────────────────────────────────────────────────────────────────────────
# Formatted statistics tables (saved to disk, not just printed)
# ─────────────────────────────────────────────────────────────────────────────

def table_e4(e4: dict) -> str:
    """Table 2 (E4) — condition contrasts (gold/self vs baseline), Holm-corrected."""
    txt = ["", "=" * 78, "TABLE 2 (E4) — Condition contrasts: gold helps, self hurts",
           "=" * 78,
           f"{'task':<5}{'contrast':<9}{'estimate':>10}{'95% CI':>20}{'p_holm':>10}  units",
           "-" * 78]
    for task in ["MT", "IGT"]:
        r = e4[task]
        for label in ["G−B", "S−B", "G−S"]:
            c = r["contrasts"][label]
            ph = r["p_holm"][label]
            txt.append(f"{task:<5}{label:<9}{c['coef']:>+10.3f} "
                       f"[{c['ci_lo']:>+7.3f},{c['ci_hi']:>+7.3f}] {pstr(ph):>10}  "
                       f"{r['units']}")
    txt.append("-" * 78)
    ps = e4["penalty_symmetry"]
    txt.append(f"  self-penalty (fraction of baseline capability lost, paired over "
               f"languages): MT {ps['median_pen_mt']:+.3f}  IGT {ps['median_pen_igt']:+.3f}"
               f"  p={pstr(ps['p']).strip()}")
    txt.append("  units: MT = ChrF++ (positive = better); IGT = MER (negative = better).")
    txt.append("  G−B/S−B/G−S from score ~ condition + (1|lang) + (1|model).")
    return "\n".join(txt)


def table_e5(e5: dict) -> str:
    """Table 3 (E5) — competence × task interaction (RQ2 headline), both proxies."""
    txt = ["", "=" * 78, "TABLE 3 (E5) — Competence × task interaction (RQ2 headline)",
           "=" * 78,
           f"{'proxy':<10}{'term':<14}{'estimate':>10}{'95% CI':>20}{'p':>10}",
           "-" * 78]
    for proxy in ("baseline", "bpc"):
        res = e5[proxy]
        for task in ["MT", "IGT"]:
            s = res["per_task_slopes"][task]
            txt.append(f"{proxy:<10}{'slope ' + task:<14}{s['coef']:>+10.4f} "
                       f"[{s['ci_lo']:>+7.4f},{s['ci_hi']:>+7.4f}] {pstr(s['p']):>10}")
        i = res["interaction"]
        txt.append(f"{proxy:<10}{'interaction':<14}{i['coef']:>+10.4f} "
                   f"[{i['ci_lo']:>+7.4f},{i['ci_hi']:>+7.4f}] {pstr(i['p']):>10}")
    txt.append("-" * 78)
    ag = e5["agreement"]
    txt.append(f"  interaction = IGT slope − MT slope (both proxies oriented higher = "
               f"more competent).")
    txt.append(f"  Proxies agree in sign: {'YES' if ag['same_sign'] else 'NO'}"
               f"   both significant: {'YES' if ag['both_significant'] else 'NO'}")
    return "\n".join(txt)


def table_e6(e6: dict) -> str:
    """Table 4 (E6) — lexical vs grammatical gloss content, raw ChrF++ units."""
    txt = ["", "=" * 78, "TABLE 4 (E6) — Lexical vs grammatical gloss content",
           "=" * 78,
           f"{'contrast':<20}{'estimate':>10}{'95% CI':>20}{'p_holm':>10}",
           "-" * 78]
    for label, c in e6["contrasts"].items():
        ph = e6["p_holm"][label]
        txt.append(f"{label:<20}{c['coef']:>+10.3f} "
                   f"[{c['ci_lo']:>+7.3f},{c['ci_hi']:>+7.3f}] {pstr(ph):>10}")
    txt.append("-" * 78)
    means = e6["means_chrf"]
    gram_share = ((means["gram-only"] - means["baseline"]) /
                  (means["full"] - means["baseline"])
                  if means["full"] != means["baseline"] else float("nan"))
    txt.append(f"  means (ChrF++): baseline {means['baseline']:.2f}  gram-only "
               f"{means['gram-only']:.2f}  lex-only {means['lex-only']:.2f}  "
               f"full {means['full']:.2f}")
    txt.append(f"  gram-only recovers {100 * gram_share:.1f}% of the full-gloss benefit.")
    txt.append(f"  → {e6['verdict']}")
    return "\n".join(txt)


# ─────────────────────────────────────────────────────────────────────────────
# E7 — moderators: morphological typology (MPW) and model scale
# ─────────────────────────────────────────────────────────────────────────────

def fig_mpw_vs_mer(df: pd.DataFrame, odir: Path) -> dict:
    """
    MPW (morphemes per word, x) vs IGT baseline error rate (MER, y), one point
    per language (mean over models). A first-pass check on whether raw glossing
    difficulty tracks morphological complexity, prior to (and independent of)
    the MT–IGT coupling-by-typology analysis this motivates.
    """
    sub = df[["lang", "mpw", "b1_morpheme_er"]].dropna()
    per_lang = sub.groupby("lang")[["mpw", "b1_morpheme_er"]].mean()
    x, y = per_lang["mpw"], per_lang["b1_morpheme_er"]
    r, p = scipy_stats.pearsonr(x, y)

    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.62, 3.4))
    ax.scatter(x, y, color=cfg.C_IGT, alpha=0.5, s=18, edgecolor="none")
    coeffs = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, np.polyval(coeffs, xs), color=cfg.C_NEUTRAL, lw=1.5, ls="--")
    p_str = "p<0.001" if p < 0.001 else f"p={p:.3f}"
    ax.text(0.97, 0.05, f"r={r:+.2f}, {p_str}", transform=ax.transAxes,
            ha="right", va="bottom")
    ax.set_xlabel("Morphemes per word (MPW)")
    ax.set_ylabel("MER")
    fig.tight_layout()
    cfg.save_fig(fig, odir, "fig7_mpw_vs_mer")

    print(f"\n  MPW vs MER: n={len(per_lang)} langs, r={r:+.3f}, p={p:.3g}{star(p)}")
    return {"n_langs": int(len(per_lang)), "pearson_r": float(r), "p": float(p)}


def fig_condition_effect_by_scale(df: pd.DataFrame, odir: Path) -> dict:
    """
    Self-penalty and gold-gain (both headroom-normalised, same convention as
    E4/E5) per model, plotted against model scale (log2 params) — one panel per
    task. Motivated by whether the self/gold condition effects (and hence the
    use/analysis asymmetry) emerge at, or shift with, a scale threshold, rather
    than being scale-invariant.
    """
    cols = ["model", "lang", "b2_chrf", "s1_chrf", "g1_chrf",
            "b1_morpheme_er", "s2_morpheme_er", "g2_morpheme_er", "log_params"]
    _require(cols, df, "E7 scale")
    sub = df[cols].dropna()
    sub = sub[(sub["b2_chrf"] > 0) & (sub["b1_morpheme_er"] < 1)].copy()

    cap_b1 = 1 - sub["b1_morpheme_er"].clip(upper=1)
    cap_s2 = 1 - sub["s2_morpheme_er"].clip(upper=1)
    cap_g2 = 1 - sub["g2_morpheme_er"].clip(upper=1)
    sub["pen_mt"]  = (sub["b2_chrf"] - sub["s1_chrf"]) / sub["b2_chrf"]
    sub["gain_mt"] = (sub["g1_chrf"] - sub["b2_chrf"]) / sub["b2_chrf"]
    sub["pen_igt"]  = (cap_b1 - cap_s2) / cap_b1
    sub["gain_igt"] = (cap_g2 - cap_b1) / cap_b1

    per_model = (sub.groupby(["model", "log_params"])
                 [["pen_mt", "gain_mt", "pen_igt", "gain_igt"]]
                 .mean().reset_index().sort_values("log_params"))

    # Scatter, not a connected line: distinct model families share x-values
    # (log2 params) at several scale points, so a line through points sorted
    # only by scale would connect unrelated families and draw a spurious
    # zigzag "trend" between them. A per-condition linear fit instead shows
    # the genuine scale trend without implying a continuous path between
    # families.
    out: dict = {"MT": {}, "IGT": {}}
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(cfg.TEXT_WIDTH_IN, 3.4))
    for ax, task, pen_c, gain_c in [(axes[0], "MT", "pen_mt", "gain_mt"),
                                    (axes[1], "IGT", "pen_igt", "gain_igt")]:
        for col, label, colour in [(pen_c, "Self (penalty)", cfg.C_SELF),
                                   (gain_c, "Gold (gain)", cfg.C_GOLD)]:
            x, y = per_model["log_params"].to_numpy(), per_model[col].to_numpy()
            ax.scatter(x, y, color=colour, s=22, alpha=0.75, edgecolor="none",
                      label=label, zorder=3)
            coeffs = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, np.polyval(coeffs, xs), color=colour, lw=1.3, ls="--",
                    alpha=0.8, zorder=2)
            out[task][label] = dict(zip(per_model["model"].tolist(), map(float, y)))
        ax.axhline(0, color="#999999", lw=0.8, ls=":")
        ax.set_xlabel(r"log$_2$(parameters, B)")
        ax.set_title(task, pad=8)
    # NOT "damage": self-penalty (routing through the model's own noisy
    # cross-task output) and gold-gain (routing through gold cross-task
    # context) are opposite-signed effects sharing this axis, only gold-gain
    # is a benefit, not damage — so the label must stay effect-neutral.
    axes[0].set_ylabel("Normalised effect\n(fraction of baseline capability)")
    axes[1].legend(loc="upper right", fontsize=11, title="Condition", title_fontsize=11)
    fig.tight_layout()
    _match_panel_sizes(axes)
    cfg.save_fig(fig, odir, "fig8_condition_effect_by_scale")

    print("\n  Condition effect by scale (model means):")
    for task, pen_c, gain_c in [("MT", "pen_mt", "gain_mt"), ("IGT", "pen_igt", "gain_igt")]:
        print(f"    {task:<4} self-penalty range "
              f"[{per_model[pen_c].min():+.3f}, {per_model[pen_c].max():+.3f}]"
              f"  gold-gain range [{per_model[gain_c].min():+.3f}, {per_model[gain_c].max():+.3f}]")
    return out


def fig9_conditions_by_scale(df: pd.DataFrame, odir: Path) -> dict:
    """
    Companion to Fig 8, in absolute (native-unit) scores instead of a
    normalised fraction: baseline / self / gold, averaged per model, against
    model scale — ChrF++ for MT, MER for IGT (same units as Fig 2). Fig 8's
    normalisation divides by each model's own (scale-varying) baseline, which
    can make a shrinking absolute gap look stable, or a stable absolute gap
    look like it is shrinking; this shows the same three conditions without
    that renormalisation, so the raw scale trend is visible directly.
    """
    out: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(cfg.TEXT_WIDTH_IN, 3.4))
    for ax, task in zip(axes, ["MT", "IGT"]):
        base, self_c, gold_c, higher_better = TASKS[task]
        cols = ["model", "lang", base, self_c, gold_c, "log_params"]
        sub = df[cols].dropna()
        per_model = (sub.groupby(["model", "log_params"])[[base, self_c, gold_c]]
                     .mean().reset_index().sort_values("log_params"))
        out[task] = {}
        for col, label, colour in [(base, "Baseline", cfg.C_NEUTRAL),
                                   (self_c, "Self", cfg.C_SELF),
                                   (gold_c, "Gold", cfg.C_GOLD)]:
            x, y = per_model["log_params"].to_numpy(), per_model[col].to_numpy()
            ax.scatter(x, y, color=colour, s=22, alpha=0.75, edgecolor="none",
                      label=label, zorder=3)
            coeffs = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, np.polyval(coeffs, xs), color=colour, lw=1.3, ls="--",
                    alpha=0.8, zorder=2)
            out[task][label] = dict(zip(per_model["model"].tolist(), map(float, y)))
        ax.set_xlabel(r"log$_2$(parameters, B)")
        ax.set_ylabel("ChrF++" if higher_better else "MER")
        ax.set_title(task, pad=8)
    axes[1].legend(loc="best", fontsize=11, title="Condition", title_fontsize=11)
    fig.tight_layout()
    cfg.save_fig(fig, odir, "fig9_conditions_by_scale")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Verdict
# ─────────────────────────────────────────────────────────────────────────────

def verdict(e4: dict, e5: dict, e6: dict) -> str:
    lines = ["", "=" * 78, "RQ2 VERDICT", "=" * 78]
    for task in ["MT", "IGT"]:
        r = e4[task]
        g, s = r["contrasts"]["G−B"], r["contrasts"]["S−B"]
        better = (lambda v: v > 0) if r["higher_is_better"] else (lambda v: v < 0)
        lines.append(f"  E4 {task:<3}: gold−baseline {g['coef']:+.3f} "
                     f"({'helps' if better(g['coef']) else 'hurts'}), "
                     f"self−baseline {s['coef']:+.3f} "
                     f"({'helps' if better(s['coef']) else 'hurts'})  [{r['units']}]")
    ps = e4["penalty_symmetry"]
    lines.append(f"  E4 sym: self-penalty MT {ps['median_pen_mt']:.3f} vs "
                 f"IGT {ps['median_pen_igt']:.3f}, p={ps['p']:.3g}{star(ps['p'])}")

    i_b, i_p = e5["baseline"]["interaction"], e5["bpc"]["interaction"]
    for name, i in [("baseline", i_b), ("exposure", i_p)]:
        lines.append(f"  E5 {name:<8}: interaction (IGT−MT) {i['coef']:+.4f} "
                     f"[{i['ci_lo']:+.4f}, {i['ci_hi']:+.4f}] p={i['p']:.3g}{star(i['p'])}")
    lines.append(f"  E6    : {e6['verdict']}")
    lines.append("")

    ag = e5["agreement"]
    if ag["agree"] and ag["igt_slope_steeper_baseline"]:
        lines.append("  H2 signature at the input–output level: the better a model")
        lines.append("  glosses, the more its glossing depends on clean translation")
        lines.append("  input, with no matching reverse dependence.")
    elif not ag["same_sign"]:
        lines.append("  E5 UNRESOLVED — do not claim an input–output asymmetry.")
        lines.append("  The two competence proxies (both oriented higher = more")
        lines.append("  competent) give opposite interactions: baseline score says the")
        lines.append("  IGT penalty grows with competence, exposure says it shrinks.")
        lines.append("  The baseline-score proxy shares its denominator with the DV,")
        lines.append("  which is precisely the circularity the exposure proxy controls,")
        lines.append("  so the exposure result is the more trustworthy of the two.")
        lines.append("  The asymmetry claim therefore rests on RQ3 alone.")
    else:
        lines.append("  No competence-dependent asymmetry at the input–output level")
        lines.append("  (H1 here); the asymmetry claim rests on RQ3.")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="RQ2 — E4/E5/E6")
    p.add_argument("--dataframe", default=None)
    p.add_argument("--results_dir", default=str(cfg.RESULTS_BENCH))
    p.add_argument("--output_dir", default=str(cfg.ANALYSIS_OUT / "rq2"))
    args = p.parse_args()
    odir = Path(args.output_dir)
    odir.mkdir(parents=True, exist_ok=True)

    df = load_dataframe(Path(args.dataframe) if args.dataframe else None)
    df = impute_l2v(df)
    # Centre and scale using the complete-case rows only — rq2_appendix feeds this
    # same frame to run_step7/8/10, which use the *_z columns, so deriving the
    # mean/SD from rows those fits then drop would standardise against the wrong
    # sample. Values are still written for every row.
    present = [c for c in Z_COLS if c in df.columns]
    ref = df.dropna(subset=present)
    for c in present:
        mu, sd = ref[c].mean(), ref[c].std(ddof=1)
        df[f"{c}_z"] = (df[c] - mu) / sd if sd > 0 else 0.0

    # Each experiment needs different columns, so their samples legitimately
    # differ. Print the coverage of each so no deviation is silent.
    cov = [
        report_coverage(df, "E4 MT  (b2, s1, g1)", ["b2_chrf", "s1_chrf", "g1_chrf"]),
        report_coverage(df, "E4 IGT (b1, s2, g2)",
                        ["b1_morpheme_er", "s2_morpheme_er", "g2_morpheme_er"]),
        report_coverage(df, "E5     (+ BPC)",
                        ["b2_chrf", "s1_chrf", "b1_morpheme_er", "s2_morpheme_er", "src_bpc"]),
        # E6 also needs g1l/g1g, which are merged inside run_e6; its coverage is
        # reported there, after the merge, so a model silently dropped for
        # missing those two cannot be reported as present here.
    ]

    e4 = run_e4(df, odir);                              save_json(e4, odir / "e4_conditions.json")
    e4b = run_e4b(df, odir);                            save_json(e4b, odir / "e4b_stem_gram.json")
    e5 = run_e5(df, odir);                              save_json(e5, odir / "e5_competence.json")
    e6 = run_e6(df, Path(args.results_dir), odir);      save_json(e6, odir / "e6_gloss_content.json")

    print("\n── E7: moderators (morphological typology, model scale) ─────────")
    mpw_mer = fig_mpw_vs_mer(df, odir)
    scale_fx = fig_condition_effect_by_scale(df, odir)
    scale_abs = fig9_conditions_by_scale(df, odir)
    save_json({"mpw_vs_mer": mpw_mer, "condition_effect_by_scale": scale_fx,
              "conditions_by_scale_absolute": scale_abs},
              odir / "e7_moderators.json")
    save_json(cov, odir / "sample_coverage.json")

    t4, t4b, t5, t6 = table_e4(e4), table_e4b(e4b), table_e5(e5), table_e6(e6)
    for t, name in [(t4, "table2_e4_conditions.txt"), (t4b, "table2b_e4b_stem_gram.txt"),
                    (t5, "table3_e5_competence.txt"), (t6, "table4_e6_gloss.txt")]:
        print(t)
        write_text(t, odir / name)

    v = verdict(e4, e5, e6)
    print(v)
    write_text(t4 + "\n" + t4b + "\n" + t5 + "\n" + t6 + "\n" + v, odir / "rq2_summary.txt")
    print(f"\n[rq2] Done → {odir}/")


if __name__ == "__main__":
    main()
