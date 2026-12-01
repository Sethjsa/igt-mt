"""
polygloss_bench/new_analysis/rq1.py — RQ1: do use (MT) and analysis (IGT) covary
beyond shared exposure?

  E1  Sequential OLS, both directions            → Table 1 (main text)
        M0 intercept → M1 +BPC → M2 +logP,family → M3 +typology,morphology
        → M4 +other-task score.  Key number: ΔR² at M4.
        Decision: ΔR² ≥ 0.05 and F significant → coupling beyond exposure, reject H3.
  E2  Mixed model, within-language (strict)
        task ~ M3 + other_task + (1|lang) + (1|model), both directions.
        Decision: cross-task β CI excludes 0 → coupling holds within a language.
  E3  Residual correlation after M3 controls     → Fig 1
        Decision: bootstrap CI (clustered on language) excludes 0.

Model set: config.MODELS_RQ12  ← edit there, nowhere else.
Outputs  → polygloss_bench/analysis/new/rq1/

Usage:
  python polygloss_bench/new_analysis/rq1.py
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from polygloss_bench.new_analysis import config as cfg
from polygloss_bench.new_analysis.common import (
    coef, fit_mixedlm, impute_l2v, load_dataframe, m3_formula, nakagawa_r2,
    pstr, report_coverage, save_json, star, write_text, zscore_inplace,
)

cfg.apply_plot_style()
import matplotlib.pyplot as plt  # noqa: E402  (must follow style application)

IGT_COL, MT_COL = "b1_morpheme_er", "b2_chrf"   # MER: higher = worse; ChrF++: higher = better
IGT_Z, MT_Z     = f"{IGT_COL}_z", f"{MT_COL}_z"

Z_COLS = ["src_bpc", "log_params", "l2v_dist", "mpw", IGT_COL, MT_COL]

SEQ_BLOCKS = [
    ("M0", "intercept",             []),
    ("M1", "+ BPC",                 ["src_bpc_z"]),
    ("M2", "+ log-params, family",  ["log_params_z", "C(model_family)"]),
    ("M3", "+ typology, morphology", ["l2v_dist_z", "mpw_z"]),
]


def complete_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Complete cases for every predictor and both DVs, then z-score ON that
    subsample (z-scoring the full frame first would use the wrong mean/SD)."""
    df = impute_l2v(df.copy())
    report_coverage(df, "RQ1 sample", Z_COLS)
    keep = Z_COLS + ["model_family", "lang", "model", "source_corpus",
                     "family", cfg.L2V_INDICATOR]
    sub = df[[c for c in keep if c in df.columns]].dropna(
        subset=[c for c in Z_COLS if c in df.columns]).copy()
    print(f"[rq1] Complete cases: {len(sub)}/{len(df)} rows "
          f"({sub['lang'].nunique()} languages, {sub['model'].nunique()} models)")
    return zscore_inplace(sub, Z_COLS)


def _ols(formula: str, df: pd.DataFrame):
    import statsmodels.formula.api as smf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.ols(formula, data=df).fit()


# ─────────────────────────────────────────────────────────────────────────────
# E1 — sequential OLS  →  Table 1
# ─────────────────────────────────────────────────────────────────────────────

def e1_sequential_ols(sub: pd.DataFrame, dv: str, cross_term: str) -> dict:
    # The imputation indicator belongs to the M3 typology block, and only enters
    # when it actually varies (see common.m3_formula).
    blocks = [(mid, lab, list(terms)) for mid, lab, terms in SEQ_BLOCKS]
    ind = cfg.L2V_INDICATOR
    if ind in sub.columns and sub[ind].nunique() > 1:
        next(b for b in blocks if b[0] == "M3")[2].append(ind)
    blocks += [("M4", "+ other-task score", [cross_term])]
    terms, prev_r2, steps, fits = [], 0.0, [], {}
    for model_id, label, new_terms in blocks:
        terms += new_terms
        fit = _ols(f"{dv} ~ {' + '.join(terms) if terms else '1'}", sub)
        step = {"model": model_id, "label": label, "n": int(fit.nobs),
                "r2": float(fit.rsquared), "r2_adj": float(fit.rsquared_adj),
                "delta_r2": float(fit.rsquared) - prev_r2}
        if model_id == "M4":
            f_val, f_p, _ = fit.compare_f_test(fits["M3"])
            step["f_cross"], step["f_cross_p"] = float(f_val), float(f_p)
            ci = fit.conf_int()
            step["beta_cross"] = {
                "coef": float(fit.params[cross_term]), "se": float(fit.bse[cross_term]),
                "t": float(fit.tvalues[cross_term]), "p": float(fit.pvalues[cross_term]),
                "ci_lo": float(ci.loc[cross_term, 0]), "ci_hi": float(ci.loc[cross_term, 1]),
            }
        steps.append(step)
        fits[model_id] = fit
        prev_r2 = float(fit.rsquared)
    return {"dv": dv, "cross_term": cross_term, "steps": steps}


def table1(igt: dict, mt: dict) -> tuple[str, str]:
    """One compact table: 5 rows (M0–M4) × 4 columns (ΔR², R² per direction)."""
    rows = []
    for s_i, s_m in zip(igt["steps"], mt["steps"]):
        d_i = "—" if s_i["model"] == "M0" else f"{s_i['delta_r2']:+.3f}"
        d_m = "—" if s_m["model"] == "M0" else f"{s_m['delta_r2']:+.3f}"
        rows.append((s_i["model"], s_i["label"], d_i, f"{s_i['r2']:.3f}",
                     d_m, f"{s_m['r2']:.3f}"))

    txt = ["", "=" * 78,
           "TABLE 1 (E1) — Sequential OLS: incremental variance explained",
           "=" * 78,
           f"{'':<5} {'Block':<24} {'IGT direction':>18}  {'MT direction':>18}",
           f"{'':<5} {'':<24} {'ΔR²':>8} {'R²':>9}  {'ΔR²':>8} {'R²':>9}",
           "-" * 78]
    for m, lab, d_i, r_i, d_m, r_m in rows:
        txt.append(f"{m:<5} {lab:<24} {d_i:>8} {r_i:>9}  {d_m:>8} {r_m:>9}")
    txt.append("-" * 78)
    for res, name in [(igt, "IGT"), (mt, "MT")]:
        m4 = res["steps"][-1]
        bc = m4["beta_cross"]
        txt.append(f"  {name} direction, M4 cross-task: β={bc['coef']:+.3f} "
                   f"[{bc['ci_lo']:+.3f}, {bc['ci_hi']:+.3f}]  "
                   f"F={m4['f_cross']:.1f}  p={pstr(m4['f_cross_p']).strip()}")
    txt.append(f"  n = {igt['steps'][0]['n']}.  DV = z-scored task score; "
               f"IGT DV is MER, so a negative β means better MT ↔ fewer gloss errors.")

    tex = [r"\begin{tabular}{llrrrr}", r"\toprule",
           r" & & \multicolumn{2}{c}{IGT direction} & \multicolumn{2}{c}{MT direction} \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
           r" & Block & $\Delta R^2$ & $R^2$ & $\Delta R^2$ & $R^2$ \\", r"\midrule"]
    for m, lab, d_i, r_i, d_m, r_m in rows:
        esc = lab.replace("+", r"$+$")
        tex.append(f"{m} & {esc} & {d_i} & {r_i} & {d_m} & {r_m} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(txt), "\n".join(tex)


# ─────────────────────────────────────────────────────────────────────────────
# E2 — mixed model, within-language
# ─────────────────────────────────────────────────────────────────────────────

def e2_mixed(sub: pd.DataFrame, dv: str, cross_term: str, label: str) -> dict:
    fit, re_struct = fit_mixedlm(f"{dv} ~ {m3_formula(sub)} + {cross_term}", sub)
    if fit is None:
        return {}
    r2_m, r2_c = nakagawa_r2(fit)
    res = {"re_structure": re_struct, "n": int(fit.nobs), "r2_marginal": r2_m,
           "r2_conditional": r2_c, "cross_term": cross_term,
           "cross_coef": coef(fit, cross_term)}
    bc = res["cross_coef"]
    print(f"  {label}: RE={re_struct}  R²m={r2_m:.3f}  R²c={r2_c:.3f}  "
          f"β_cross={bc['coef']:+.3f} [{bc['ci_lo']:+.3f}, {bc['ci_hi']:+.3f}]  "
          f"p={bc['p']:.3g}{star(bc['p'])}")
    return res


def table2_mixed(mix_igt: dict, mix_mt: dict) -> str:
    """Table 2 (E2) — within-language mixed model, both directions."""
    txt = ["", "=" * 78, "TABLE 2 (E2) — Mixed model, within-language "
           "(lang random intercept + model variance)", "=" * 78,
           f"{'direction':<10}{'RE':<16}{'β_cross':>10}{'95% CI':>20}{'p':>10}"
           f"{'R²m':>7}{'R²c':>7}", "-" * 78]
    for name, res in [("IGT", mix_igt), ("MT", mix_mt)]:
        if not res:
            txt.append(f"{name:<10}  (model failed to fit)")
            continue
        bc = res["cross_coef"]
        txt.append(f"{name:<10}{res['re_structure']:<16}{bc['coef']:>+10.3f} "
                   f"[{bc['ci_lo']:>+7.3f},{bc['ci_hi']:>+7.3f}] {pstr(bc['p']):>9}"
                   f"{res['r2_marginal']:>7.3f}{res['r2_conditional']:>7.3f}")
    txt.append("-" * 78)
    txt.append("  β_cross = coefficient on the other task's z-scored score, within a")
    txt.append("  language, across models. CI excludes 0 in both directions → the RQ1")
    txt.append("  coupling holds within-language, not merely across languages.")
    return "\n".join(txt)


# ─────────────────────────────────────────────────────────────────────────────
# E3 — residual correlation  →  Fig 1
# ─────────────────────────────────────────────────────────────────────────────

_FAMILY_PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9",
                   "#F0E442", "#8c6d31", cfg.C_MT]


def fig1a_residual_correlation_family(sub: pd.DataFrame, resid_igt: np.ndarray,
                                       resid_mt: np.ndarray, r_ability: float,
                                       ci_lo_ab: float, ci_hi_ab: float,
                                       odir: Path) -> None:
    """
    Fig 1a — the same residual-correlation scatter as Fig 1, coloured by
    language family instead of BPC tercile, so the two can be compared side by
    side. Only the largest families get their own colour; the long tail is
    pooled into "Other" to keep the legend legible.
    """
    fam = sub["family"].fillna("Unknown")
    top = list(fam.value_counts().index[:len(_FAMILY_PALETTE)])
    palette = dict(zip(top, _FAMILY_PALETTE))

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    other = ~fam.isin(top)
    if other.any():
        m = other.to_numpy()
        ax.scatter(resid_mt[m], -resid_igt[m], s=9, alpha=0.35, linewidths=0,
                   color="#cccccc", label="Other")
    for f in top:
        m = (fam == f).to_numpy()
        ax.scatter(resid_mt[m], -resid_igt[m], s=9, alpha=0.6, linewidths=0,
                   color=palette[f], label=f)
    xs = np.linspace(resid_mt.min(), resid_mt.max(), 100)
    slope, intercept = np.polyfit(resid_mt, -resid_igt, 1)
    ax.plot(xs, slope * xs + intercept, color=cfg.C_NEUTRAL, lw=1.8, ls="--")
    ax.axhline(0, color="#cccccc", lw=0.7)
    ax.axvline(0, color="#cccccc", lw=0.7)
    ax.set_xlabel("MT ability (residual)")
    ax.set_ylabel("IGT ability (residual)")
    ax.text(0.04, 0.96, f"r = {r_ability:.2f}  [{ci_lo_ab:.2f}, {ci_hi_ab:.2f}]",
            transform=ax.transAxes, ha="left", va="top")
    ax.legend(loc="lower right", handletextpad=0.3, borderpad=0.2,
              markerscale=2.6, fontsize=9, ncol=2,
              title="Language Family", title_fontsize=9)
    cfg.save_fig(fig, odir, "fig1a_residual_correlation_family")


_MODEL_FAMILY_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def fig1b_residual_correlation_family_shape(sub: pd.DataFrame, resid_igt: np.ndarray,
                                             resid_mt: np.ndarray, r_ability: float,
                                             ci_lo_ab: float, ci_hi_ab: float,
                                             odir: Path) -> None:
    """
    Fig 1b — Fig 1a's language-family colouring plus model family as point
    shape, so within-family clustering (colour) and cross-model-family spread
    (shape) can both be read off the same scatter. Two separate legends
    (colour = language family, shape = model family), since they're
    independent encodings.
    """
    fam = sub["family"].fillna("Unknown")
    top = list(fam.value_counts().index[:len(_FAMILY_PALETTE)])
    palette = dict(zip(top, _FAMILY_PALETTE))
    model_fams = sorted(sub["model_family"].dropna().unique())
    marker_of = {mf: _MODEL_FAMILY_MARKERS[i % len(_MODEL_FAMILY_MARKERS)]
                for i, mf in enumerate(model_fams)}

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    other = ~fam.isin(top)
    for mf in model_fams:
        m = (other & (sub["model_family"] == mf)).to_numpy()
        if m.any():
            ax.scatter(resid_mt[m], -resid_igt[m], s=9, alpha=0.3, linewidths=0,
                       color="#cccccc", marker=marker_of[mf])
    for f in top:
        for mf in model_fams:
            m = ((fam == f) & (sub["model_family"] == mf)).to_numpy()
            if m.any():
                ax.scatter(resid_mt[m], -resid_igt[m], s=9, alpha=0.6, linewidths=0,
                           color=palette[f], marker=marker_of[mf])
    xs = np.linspace(resid_mt.min(), resid_mt.max(), 100)
    slope, intercept = np.polyfit(resid_mt, -resid_igt, 1)
    ax.plot(xs, slope * xs + intercept, color=cfg.C_NEUTRAL, lw=1.8, ls="--")
    ax.axhline(0, color="#cccccc", lw=0.7)
    ax.axvline(0, color="#cccccc", lw=0.7)
    ax.set_xlabel("MT ability (residual)")
    ax.set_ylabel("IGT ability (residual)")
    ax.text(0.04, 0.96, f"r = {r_ability:.2f}  [{ci_lo_ab:.2f}, {ci_hi_ab:.2f}]",
            transform=ax.transAxes, ha="left", va="top")

    from matplotlib.lines import Line2D
    colour_handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=palette[f],
                             markersize=6, label=f) for f in top]
    colour_handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="#cccccc",
                                 markersize=6, label="Other"))
    shape_handles = [Line2D([0], [0], marker=marker_of[mf], color="black", linestyle="None",
                            markersize=6, label=mf) for mf in model_fams]
    # Both legends anchored in the lower-right corner, side by side (Model
    # Family immediately to the left of Language Family) rather than opposite
    # corners. Placed by measuring the rendered width of the Language Family
    # box and offsetting Model Family by exactly that width + a small gap —
    # a fixed offset would drift whenever the family-name text changes (e.g.
    # "Nakh-Daghestanian" vs "IE"), so it's computed from the actual render.
    leg1 = ax.legend(handles=colour_handles, loc="lower right",
                     fontsize=7, title="Language Family", title_fontsize=8,
                     ncol=1, handletextpad=0.3, borderpad=0.2)
    ax.add_artist(leg1)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    leg1_bbox_axes = leg1.get_window_extent(renderer).transformed(ax.transAxes.inverted())
    gap = 0.02
    ax.legend(handles=shape_handles,
             bbox_to_anchor=(leg1_bbox_axes.x0 - gap, leg1_bbox_axes.y0),
             loc="lower right",
             fontsize=7, title="Model Family", title_fontsize=8, ncol=1,
             handletextpad=0.3, borderpad=0.2)
    cfg.save_fig(fig, odir, "fig1b_residual_correlation_family_shape")


def e3_residual_correlation(sub: pd.DataFrame, odir: Path) -> dict:
    m3 = m3_formula(sub)
    resid_igt = _ols(f"{IGT_Z} ~ {m3}", sub).resid.values
    resid_mt  = _ols(f"{MT_Z} ~ {m3}", sub).resid.values
    langs     = sub["lang"].values

    r_pearson, p_pearson   = scipy_stats.pearsonr(resid_igt, resid_mt)
    r_spearman, p_spearman = scipy_stats.spearmanr(resid_igt, resid_mt)
    # Sign flip: MER is an error rate, so a negative raw r means abilities co-vary.
    r_ability = -float(r_pearson)

    rng  = np.random.default_rng(cfg.BOOTSTRAP_SEED)
    uniq = np.unique(langs)
    idx_by_lang = {l: np.where(langs == l)[0] for l in uniq}
    boot = np.empty(cfg.BOOTSTRAP_B)
    for b in range(cfg.BOOTSTRAP_B):
        idx = np.concatenate([idx_by_lang[l] for l in rng.choice(uniq, len(uniq), replace=True)])
        boot[b], _ = scipy_stats.pearsonr(resid_igt[idx], resid_mt[idx])
    ci_lo_ab, ci_hi_ab = -float(np.percentile(boot, 97.5)), -float(np.percentile(boot, 2.5))

    # ── Fig 1: single panel, points coloured by BPC tercile ──────────────────
    terciles = pd.qcut(sub["src_bpc"], 3, labels=["low", "mid", "high"], duplicates="drop")
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for name, colour in zip(["high", "mid", "low"], cfg.RAMP_BLUE):
        m = (terciles == name).to_numpy()
        ax.scatter(resid_mt[m], -resid_igt[m], s=9, alpha=0.45, linewidths=0,
                   color=colour, label=f"{name.capitalize()} BPC")
    xs = np.linspace(resid_mt.min(), resid_mt.max(), 100)
    slope, intercept = np.polyfit(resid_mt, -resid_igt, 1)
    ax.plot(xs, slope * xs + intercept, color=cfg.C_NEUTRAL, lw=1.8, ls="--")
    ax.axhline(0, color="#cccccc", lw=0.7)
    ax.axvline(0, color="#cccccc", lw=0.7)
    # Both residuals are already oriented so higher = more able (IGT is sign-
    # flipped above), so the axis names the quantity rather than instructing.
    ax.set_xlabel("MT ability (residual)")
    ax.set_ylabel("IGT ability (residual)")
    ax.text(0.04, 0.96, f"r = {r_ability:.2f}  [{ci_lo_ab:.2f}, {ci_hi_ab:.2f}]",
            transform=ax.transAxes, ha="left", va="top")
    ax.legend(loc="lower right", handletextpad=0.3, borderpad=0.2, markerscale=2.6,
              title="BPC Tercile", title_fontsize=11)
    cfg.save_fig(fig, odir, "fig1_residual_correlation")

    fig1a_residual_correlation_family(sub, resid_igt, resid_mt, r_ability,
                                      ci_lo_ab, ci_hi_ab, odir)
    fig1b_residual_correlation_family_shape(sub, resid_igt, resid_mt, r_ability,
                                            ci_lo_ab, ci_hi_ab, odir)

    res = {"n": int(len(resid_igt)), "r_pearson": float(r_pearson),
           "p_pearson": float(p_pearson), "r_spearman": float(r_spearman),
           "p_spearman": float(p_spearman), "r_ability": r_ability,
           "ci_lo": ci_lo_ab, "ci_hi": ci_hi_ab,
           "note": "r_ability = −r_pearson (MER is an error rate); "
                   "CI from language-clustered bootstrap"}
    print(f"  r_ability = {r_ability:+.3f}  [{ci_lo_ab:+.3f}, {ci_hi_ab:+.3f}]  "
          f"(ρ = {-float(r_spearman):+.3f})   CI excludes 0: "
          f"{'YES' if ci_lo_ab > 0 or ci_hi_ab < 0 else 'no'}")
    return res


def e3b_stem_gram_decomposition(df_raw: pd.DataFrame, odir: Path) -> dict:
    """
    E3b — Lexical vs. Grammatical decomposition & metric-symmetry check (RQ1).

    Tests the 'glossese' construct-validity objection directly on observational
    covariance (n=7,880, 20 models × 394 languages):
      1. Metric symmetry: MT (ChrF++) ↔ IGT (ChrF++) vs. MT ↔ -MER (both | C).
      2. Lexical vs. grammatical split: partial r(MT, Stem F1 | C) and
         r(MT, Gram F1 | C), both positional and alignment-invariant bag F1.
      3. Mutual conditional independence: r(MT, Gram F1 | C, Stem F1) vs.
         r(MT, Stem F1 | C, Gram F1) + crossed MixedLM (1|lang)+(1|model).
    """
    needed = [
        "b2_chrf", "b1_morpheme_er", "b1_chrfpp",
        "b1_stem_f1", "b1_gram_f1", "b1_stem_f1_bag", "b1_gram_f1_bag",
    ]
    missing = [c for c in needed if c not in df_raw.columns]
    if missing:
        print(f"[rq1] E3b skipped — dataframe missing {missing}")
        return {}

    df = impute_l2v(df_raw.copy())
    df = zscore_inplace(df, ["src_bpc", "log_params", "l2v_dist", "mpw"])
    rhs_base = m3_formula(df) + " + C(family)"

    def _partial_boot(x_col: str, y_col: str, extra: str = "", flip_sign: bool = False) -> dict:
        cols = [x_col, y_col, "src_bpc_z", "log_params_z", "l2v_dist_z", "mpw_z", "family", "lang"]
        if extra:
            cols.append(extra)
        sub = df.dropna(subset=cols).copy()
        rhs = rhs_base if not extra else f"{rhs_base} + {extra}"
        rx = _ols(f"{x_col} ~ {rhs}", sub).resid.values
        ry = _ols(f"{y_col} ~ {rhs}", sub).resid.values
        r_p, p_p = scipy_stats.pearsonr(rx, ry)
        r_s, p_s = scipy_stats.spearmanr(rx, ry)

        rng = np.random.default_rng(cfg.BOOTSTRAP_SEED)
        langs = sub["lang"].values
        uniq = np.unique(langs)
        idx_by_lang = {l: np.where(langs == l)[0] for l in uniq}
        boot = np.empty(cfg.BOOTSTRAP_B)
        for b in range(cfg.BOOTSTRAP_B):
            idx = np.concatenate([idx_by_lang[l] for l in rng.choice(uniq, len(uniq), replace=True)])
            boot[b] = np.corrcoef(rx[idx], ry[idx])[0, 1]
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        r_val, rho_val = float(r_p), float(r_s)
        if flip_sign:
            r_val, rho_val, lo, hi = -r_val, -rho_val, -hi, -lo
        return {
            "n": int(len(sub)), "r": r_val, "ci_lo": lo, "ci_hi": hi,
            "rho": rho_val, "p": float(p_p), "ci_excludes_0": bool(lo > 0 or hi < 0),
        }

    partial_specs = [
        ("mt_vs_neg_mer",        "MT ↔ −MER | C",                  "b2_chrf", "b1_morpheme_er", "",               True),
        ("mt_vs_igt_chrf",       "MT ↔ IGT ChrF++ | C",            "b2_chrf", "b1_chrfpp",      "",               False),
        ("mt_vs_stem",           "MT ↔ Stem F1 | C",               "b2_chrf", "b1_stem_f1",     "",               False),
        ("mt_vs_gram",           "MT ↔ Gram F1 | C",               "b2_chrf", "b1_gram_f1",     "",               False),
        ("mt_vs_gram_ctrl_stem", "MT ↔ Gram F1 | C, Stem F1",      "b2_chrf", "b1_gram_f1",     "b1_stem_f1",     False),
        ("mt_vs_stem_ctrl_gram", "MT ↔ Stem F1 | C, Gram F1",      "b2_chrf", "b1_stem_f1",     "b1_gram_f1",     False),
        ("mt_vs_bag_stem",       "MT ↔ Bag Stem | C",              "b2_chrf", "b1_stem_f1_bag", "",               False),
        ("mt_vs_bag_gram",       "MT ↔ Bag Gram | C",              "b2_chrf", "b1_gram_f1_bag", "",               False),
        ("mt_vs_bag_gram_ctrl",  "MT ↔ Bag Gram | C, Bag Stem",    "b2_chrf", "b1_gram_f1_bag", "b1_stem_f1_bag", False),
        ("mt_vs_bag_stem_ctrl",  "MT ↔ Bag Stem | C, Bag Gram",    "b2_chrf", "b1_stem_f1_bag", "b1_gram_f1_bag", False),
    ]
    partials: dict = {}
    for key, label, x, y, extra, flip in partial_specs:
        res = _partial_boot(x, y, extra=extra, flip_sign=flip)
        res["label"] = label
        partials[key] = res

    # Crossed MixedLM (1|lang) + (1|model) companion
    mixed: dict = {}
    mixed_specs = [
        ("igt_chrf_on_mt",       "IGT ChrF++ ~ MT",          "b1_chrfpp",      ""),
        ("stem_on_mt",           "Stem F1 ~ MT",             "b1_stem_f1",     ""),
        ("gram_on_mt",           "Gram F1 ~ MT",             "b1_gram_f1",     ""),
        ("gram_on_mt_ctrl_stem", "Gram F1 ~ MT + Stem F1",   "b1_gram_f1",     "b1_stem_f1"),
        ("bag_stem_on_mt",       "Bag Stem ~ MT",            "b1_stem_f1_bag", ""),
        ("bag_gram_on_mt",       "Bag Gram ~ MT",            "b1_gram_f1_bag", ""),
        ("bag_gram_on_mt_ctrl",  "Bag Gram ~ MT + Bag Stem", "b1_gram_f1_bag", "b1_stem_f1_bag"),
    ]
    ind_term = f" + {cfg.L2V_INDICATOR}" if (cfg.L2V_INDICATOR in df.columns and df[cfg.L2V_INDICATOR].nunique() > 1) else ""
    for key, label, dv_col, extra_col in mixed_specs:
        cols = [dv_col, "b2_chrf", "src_bpc_z", "log_params_z", "l2v_dist_z", "mpw_z", "lang", "model"]
        if extra_col:
            cols.append(extra_col)
        if ind_term:
            cols.append(cfg.L2V_INDICATOR)
        sub = df.dropna(subset=cols).copy()
        sub["y_z"] = (sub[dv_col] - sub[dv_col].mean()) / sub[dv_col].std(ddof=1)
        sub["x_z"] = (sub["b2_chrf"] - sub["b2_chrf"].mean()) / sub["b2_chrf"].std(ddof=1)
        rhs = f"x_z + src_bpc_z + log_params_z + l2v_dist_z + mpw_z{ind_term}"
        if extra_col:
            sub["e_z"] = (sub[extra_col] - sub[extra_col].mean()) / sub[extra_col].std(ddof=1)
            rhs += " + e_z"
        fit, re_desc = fit_mixedlm(f"y_z ~ {rhs}", sub)
        if fit is None:
            continue
        r2m, r2c = nakagawa_r2(fit)
        entry = {
            "label": label, "re_structure": re_desc, "n": int(fit.nobs),
            "r2_marginal": r2m, "r2_conditional": r2c,
            "beta_mt": coef(fit, "x_z"),
        }
        if extra_col:
            entry["beta_ctrl"] = coef(fit, "e_z")
        mixed[key] = entry

    # Plain-text & LaTeX tables
    txt = ["", "=" * 82,
           "TABLE E3b — Lexical vs. Grammatical Decomposition & Metric-Symmetry Check (RQ1)",
           "=" * 82,
           f"{'Partial correlation (| C = M3 + family)':<34} {'r':>7} {'95% CI':>18} {'ρ':>7} {'n':>6}",
           "-" * 82]
    for key, _, _, _, _, _ in partial_specs:
        r = partials[key]
        txt.append(f"{r['label']:<34} {r['r']:>+7.3f} [{r['ci_lo']:>+6.3f}, {r['ci_hi']:>+6.3f}] "
                   f"{r['rho']:>+7.3f} {r['n']:>6}")
    txt += ["", f"{'Crossed MixedLM (1|lang)+(1|model)':<34} {'β_MT':>7} {'95% CI':>18} {'p':>9} {'R²m':>6} {'R²c':>6}",
            "-" * 82]
    for key, _, _, _ in mixed_specs:
        if key not in mixed:
            continue
        m = mixed[key]
        b = m["beta_mt"]
        txt.append(f"{m['label']:<34} {b['coef']:>+7.3f} [{b['ci_lo']:>+6.3f}, {b['ci_hi']:>+6.3f}] "
                   f"{pstr(b['p']):>9} {m['r2_marginal']:>6.3f} {m['r2_conditional']:>6.3f}")
    txt_str = "\n".join(txt)
    print(txt_str)
    write_text(txt_str, odir / "table_e3b_stem_gram.txt")

    tex = [r"\begin{tabular}{lrrr}", r"\toprule",
           r"Relationship (controlling for $\mathcal{C}$) & Partial $r$ & 95\% CI & Spearman $\rho$ \\",
           r"\midrule"]
    for key in ("mt_vs_neg_mer", "mt_vs_igt_chrf", "mt_vs_stem", "mt_vs_gram",
                "mt_vs_stem_ctrl_gram", "mt_vs_gram_ctrl_stem",
                "mt_vs_bag_stem_ctrl", "mt_vs_bag_gram_ctrl"):
        r = partials[key]
        lab = r["label"].replace("↔", r"$\leftrightarrow$").replace("−", r"$-$").replace("| C", r"$\mid \mathcal{C}$")
        tex.append(f"{lab} & ${r['r']:+.3f}$ & $[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]$ & ${r['rho']:+.3f}$ \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write_text("\n".join(tex), odir / "table_e3b_stem_gram.tex")

    # Compact horizontal forest plot (Fig 1c)
    plot_keys = [
        ("mt_vs_neg_mer",        "−MER | C",               cfg.C_NEUTRAL),
        ("mt_vs_igt_chrf",       "IGT ChrF++ | C",         cfg.C_NEUTRAL),
        ("mt_vs_stem",           "Stem F1 | C",            cfg.C_LEX),
        ("mt_vs_gram",           "Gram F1 | C",            cfg.C_GRAM),
        ("mt_vs_stem_ctrl_gram", "Stem F1 | C, Gram",      cfg.C_LEX),
        ("mt_vs_gram_ctrl_stem", "Gram F1 | C, Stem",      cfg.C_GRAM),
        ("mt_vs_bag_stem_ctrl",  "Bag Stem | C, Bag Gram", cfg.C_LEX),
        ("mt_vs_bag_gram_ctrl",  "Bag Gram | C, Bag Stem", cfg.C_GRAM),
    ]
    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.82, 3.6))
    ys = np.arange(len(plot_keys))[::-1]
    for y, (k, lab, col) in zip(ys, plot_keys):
        r = partials[k]
        ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=col, lw=2.0)
        ax.plot(r["r"], y, "o", color=col, markersize=6.5, zorder=3)
    ax.axvline(0.0, color="#666666", lw=1.0, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab, _ in plot_keys], fontsize=10)
    ax.set_xlabel("Partial Pearson $r$ with MT (ChrF++)")
    ax.set_xlim(-0.22, 0.82)
    fig.tight_layout()
    cfg.save_fig(fig, odir, "fig1c_stem_gram_decomp")

    out = {"partials": partials, "mixed": mixed}
    save_json(out, odir / "e3b_stem_gram_decomp.json")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Collinearity (appendix)
# ─────────────────────────────────────────────────────────────────────────────

def vif_table(sub: pd.DataFrame) -> dict:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    import statsmodels.formula.api as smf
    preds = ["src_bpc_z", "log_params_z", "l2v_dist_z", "mpw_z", MT_Z]
    if cfg.L2V_INDICATOR in sub.columns and sub[cfg.L2V_INDICATOR].nunique() > 1:
        preds.append(cfg.L2V_INDICATOR)
    md = smf.ols(f"{IGT_Z} ~ {' + '.join(preds)}", data=sub)
    vifs = {n: float(variance_inflation_factor(md.exog, i))
            for i, n in enumerate(md.exog_names) if n != "Intercept"}
    print("\n[rq1] VIF (appendix): " +
          "  ".join(f"{n}={v:.2f}" for n, v in vifs.items()))
    return vifs


# ─────────────────────────────────────────────────────────────────────────────
# Verdict
# ─────────────────────────────────────────────────────────────────────────────

def verdict(igt: dict, mt: dict, resid: dict, mix_igt: dict, mix_mt: dict) -> str:
    dr2_i = igt["steps"][-1]["delta_r2"]
    dr2_m = mt["steps"][-1]["delta_r2"]
    ci_excl = resid["ci_lo"] > 0 or resid["ci_hi"] < 0
    b_i, b_m = mix_igt.get("cross_coef", {}), mix_mt.get("cross_coef", {})
    mixed_ok = (b_i.get("ci_lo", 0) * b_i.get("ci_hi", 0) > 0) and \
               (b_m.get("ci_lo", 0) * b_m.get("ci_hi", 0) > 0)

    lines = ["", "=" * 78, "RQ1 VERDICT", "=" * 78,
             f"  E1  ΔR² at M4:  IGT {dr2_i:+.3f}   MT {dr2_m:+.3f}"
             f"   (threshold 0.05)",
             f"  E2  within-language β CI excludes 0 both directions: "
             f"{'YES' if mixed_ok else 'no'}",
             f"  E3  residual r = {resid['r_ability']:+.3f} "
             f"[{resid['ci_lo']:+.3f}, {resid['ci_hi']:+.3f}]   "
             f"CI excludes 0: {'YES' if ci_excl else 'no'}", ""]
    if max(dr2_i, dr2_m) >= 0.05 and ci_excl and mixed_ok:
        lines.append("  H3 (exposure-only) rejected: use and analysis covary beyond")
        lines.append("  exposure, scale, family, typology and morphology, and the")
        lines.append("  coupling holds within a language across models.")
    elif ci_excl:
        lines.append("  Moderate coupling — residual CI excludes 0 but not every")
        lines.append("  criterion is met; weaken the RQ1 claim accordingly.")
    else:
        lines.append("  H3 supported: no reliable coupling once exposure is controlled.")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="RQ1 — E1/E2/E3")
    p.add_argument("--dataframe", default=None)
    p.add_argument("--output_dir", default=str(cfg.ANALYSIS_OUT / "rq1"))
    args = p.parse_args()
    odir = Path(args.output_dir)
    odir.mkdir(parents=True, exist_ok=True)

    df_raw = load_dataframe(Path(args.dataframe) if args.dataframe else None)
    sub = complete_rows(df_raw)

    print("\n── E1: sequential OLS ───────────────────────────────────────────")
    e1_igt = e1_sequential_ols(sub, IGT_Z, MT_Z)
    e1_mt  = e1_sequential_ols(sub, MT_Z, IGT_Z)
    txt, tex = table1(e1_igt, e1_mt)
    print(txt)
    write_text(txt, odir / "table1_seq_ols.txt")
    write_text(tex, odir / "table1_seq_ols.tex")
    save_json({"igt_direction": e1_igt, "mt_direction": e1_mt}, odir / "e1_seq_ols.json")

    print("\n── E2: mixed model, within-language ─────────────────────────────")
    mix_igt = e2_mixed(sub, IGT_Z, MT_Z, "IGT direction")
    mix_mt  = e2_mixed(sub, MT_Z, IGT_Z, "MT  direction")
    save_json({"igt_direction": mix_igt, "mt_direction": mix_mt}, odir / "e2_mixed.json")
    txt2 = table2_mixed(mix_igt, mix_mt)
    print(txt2)
    write_text(txt2, odir / "table2_mixed.txt")

    print("\n── E3: residual correlation ─────────────────────────────────────")
    resid = e3_residual_correlation(sub, odir)
    save_json(resid, odir / "e3_residual_corr.json")

    print("\n── E3b: lexical vs. grammatical decomposition & metric symmetry ─")
    e3b_stem_gram_decomposition(df_raw, odir)

    save_json(vif_table(sub), odir / "vif.json")

    v = verdict(e1_igt, e1_mt, resid, mix_igt, mix_mt)
    print(v)
    write_text(txt + "\n" + txt2 + "\n" + v, odir / "rq1_summary.txt")
    print(f"\n[rq1] Done → {odir}/")


if __name__ == "__main__":
    main()
