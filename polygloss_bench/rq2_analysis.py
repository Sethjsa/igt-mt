"""
polygloss_bench/rq2_analysis.py — RQ2: Interface analysis — oracle benefit,
self-penalty, symmetry, substitution, and gloss-type ablation.

Steps:
  Step 5  — Condition effects, MT side (B2 ref | S1 | G1); Holm-corrected
  Step 6  — Condition effects, IGT side (B1 ref | S2 | G2); Holm-corrected
  Step 7  — Symmetry of oracle benefit (headroom-normalised gains, MT vs IGT)
  Step 8  — Substitution: does oracle benefit ↑ where competence is low?
  Step 9  — G1 variant ablation (B2 | G1_lex=g1l | G1_gram=g1g | G1_full=g1)
  Step 10 — Self-penalty audit: persists in well-formed-gloss subset?
             (G1_scrambled skipped — data not yet generated)

Outputs → polygloss_bench/analysis/rq2/
  step5_mt_conditions.json / .pdf
  step6_igt_conditions.json / .pdf
  step7_symmetry.json / .pdf
  step8_substitution.json
  step9_gloss_variants.json / .pdf   (skipped if g1l/g1g data unavailable)
  step10_self_penalty.json
  rq2_summary.txt

Usage:
  python polygloss_bench/rq2_analysis.py
  python polygloss_bench/rq2_analysis.py --dataframe polygloss_bench/analysis/dataframe.parquet
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

IGT_COL = "b1_morpheme_er"   # primary IGT DV (higher = worse)
MT_COL  = "b2_chrf"          # primary MT DV (higher = better)

M3_CONTROLS = "src_bpc_z + log_params_z + C(model_family) + l2v_dist_z + mpw_z"

STARS = {0.001: "***", 0.01: "**", 0.05: "*", 1.0: ""}


def star(p: float) -> str:
    for t, s in STARS.items():
        if p < t:
            return s
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def _zscore_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    mu, sd = df[col].mean(skipna=True), df[col].std(ddof=1, skipna=True)
    df[f"{col}_z"] = (df[col] - mu) / sd if sd > 0 else 0.0
    return df


def load_df(df_path: Path, mpw_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(df_path) if df_path.suffix == ".parquet" else pd.read_csv(df_path)
    print(f"[rq2] Loaded: {len(df)} rows × {len(df.columns)} cols")

    if "mpw" not in df.columns and mpw_path.exists():
        raw     = json.loads(mpw_path.read_text())
        mpw_map = {gc: float(v["mpw"]) for gc, v in raw.items() if "mpw" in v}
        df["mpw"] = df["lang"].map(mpw_map)
        print(f"[rq2] Patched mpw: {df['mpw'].notna().sum()} rows")

    for col in ["src_bpc", "log_params", "l2v_dist", "mpw"]:
        if col in df.columns and f"{col}_z" not in df.columns:
            df = _zscore_col(df, col)

    return df


def load_cond_scores(results_dir: Path, model: str, cond: str) -> dict:
    p = results_dir / model / f"cond_{cond}_scores.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text())
    return raw.get("per_lang", {})


def load_extra_mt_cond(df: pd.DataFrame, results_dir: Path, cond: str,
                        col_name: str) -> pd.DataFrame:
    """Load a MT condition (chrf++) not already in df, add as col_name."""
    if col_name in df.columns:
        return df
    rows = []
    for model in df["model"].unique():
        model_short = model.split("/")[-1]
        per_lang    = load_cond_scores(results_dir, model_short, cond)
        for gc, entry in per_lang.items():
            chrf = entry.get("scores", {}).get("chrf++", float("nan"))
            rows.append({"model": model, "lang": gc, col_name: chrf})
    if not rows:
        df[col_name] = float("nan")
        return df
    extra = pd.DataFrame(rows)
    df    = df.merge(extra, on=["model", "lang"], how="left")
    n_ok  = df[col_name].notna().sum()
    print(f"[rq2] {cond}: loaded {n_ok}/{len(df)} scores → {col_name}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Mixed-effects helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fit_mixedlm(formula: str, data: pd.DataFrame) -> tuple:
    """Fit mixed model with three-stage fallback. Return (fit, re_struct).

    1. lang RE + model variance component (vc_formula) — preferred
    2. lang RE + C(model) as fixed effect — if vc_formula shapes mismatch
    3. lang RE only — last resort

    Index is always reset before fitting to avoid statsmodels out-of-bounds
    errors on filtered DataFrames with non-contiguous integer indices.
    """
    import statsmodels.formula.api as smf

    data = data.reset_index(drop=True)

    for re_struct in ["lang+model", "lang+C(model)_fixed", "lang"]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if re_struct == "lang+model":
                    md = smf.mixedlm(formula, data=data, groups=data["lang"],
                                     vc_formula={"model": "0 + C(model)"})
                elif re_struct == "lang+C(model)_fixed":
                    md = smf.mixedlm(formula + " + C(model)", data=data,
                                     groups=data["lang"])
                else:
                    md = smf.mixedlm(formula, data=data, groups=data["lang"])
                # Try optimisers in sequence; singular/ill-conditioned models
                # sometimes converge with a different method.
                fit = None
                for method in ("lbfgs", "bfgs", "nm"):
                    try:
                        fit = md.fit(reml=True, method=method)
                        break
                    except Exception:
                        continue
                if fit is None:
                    raise RuntimeError("all optimisers failed")
            return fit, re_struct
        except Exception as exc:
            if re_struct == "lang":
                print(f"[rq2] All RE structures failed: {exc}")
            else:
                print(f"[rq2] RE={re_struct} failed ({exc}), trying next")
    return None, "none"


def _coef(fit, name: str) -> dict:
    if name not in fit.params.index:
        return {}
    ci = fit.conf_int()
    return {
        "coef":  float(fit.params[name]),
        "se":    float(fit.bse[name]),
        "z":     float(fit.tvalues[name]),
        "p":     float(fit.pvalues[name]),
        "ci_lo": float(ci.loc[name, 0]),
        "ci_hi": float(ci.loc[name, 1]),
    }


def _contrast(fit, term1: str, term2: str) -> dict:
    """Compute Wald contrast term1 − term2 from the covariance matrix.

    Avoids fit.t_test(), whose ContrastResults attributes differ between
    MixedLM and OLS result objects.
    """
    param_names = list(fit.params.index)
    if term1 not in param_names or term2 not in param_names:
        missing = [t for t in [term1, term2] if t not in param_names]
        print(f"[rq2] Contrast failed — terms not in params: {missing}")
        return {}
    try:
        i1, i2 = param_names.index(term1), param_names.index(term2)
        coef   = float(fit.params.iloc[i1] - fit.params.iloc[i2])
        cov    = fit.cov_params()
        var    = float(cov.iloc[i1, i1] + cov.iloc[i2, i2] - 2 * cov.iloc[i1, i2])
        se     = float(np.sqrt(max(var, 0.0)))
        z      = coef / se if se > 0 else float("nan")
        p      = float(2 * scipy_stats.norm.sf(abs(z))) if not np.isnan(z) else float("nan")
        return {
            "coef":  coef,
            "se":    se,
            "z":     z,
            "p":     p,
            "ci_lo": coef - 1.96 * se,
            "ci_hi": coef + 1.96 * se,
        }
    except Exception as exc:
        print(f"[rq2] Contrast '{term1} − {term2}' failed: {exc}")
        return {}


def _holm(contrasts: dict[str, dict]) -> dict[str, float]:
    """Apply Holm correction to p-values; return {name: p_holm}."""
    from statsmodels.stats.multitest import multipletests
    names = list(contrasts.keys())
    pvals = [contrasts[n].get("p", 1.0) for n in names]
    _, p_holm, _, _ = multipletests(pvals, method="holm")
    return {n: float(p) for n, p in zip(names, p_holm)}


def _lang_quartiles(df: pd.DataFrame, sort_col: str) -> pd.Series:
    """Return Q1..Q4 labels per row based on per-language mean of sort_col (Q1 = lowest)."""
    lang_means = df.groupby("lang")[sort_col].mean()
    q = pd.qcut(lang_means, q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    return df["lang"].map(q)


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — MT condition effects
# ─────────────────────────────────────────────────────────────────────────────

def run_step5(df: pd.DataFrame, odir: Path) -> dict:
    print("\n── Step 5: MT condition effects (B2 ref | S1 | G1) ─────────────────")

    needed = ["lang", "model", "model_family", "b2_chrf", "s1_chrf", "g1_chrf"]
    sub    = df[[c for c in needed if c in df.columns]].dropna().copy()
    missing = set(needed) - set(df.columns)
    if missing:
        print(f"[rq2] Step 5 skipped — missing columns: {missing}")
        return {}

    sub = sub[sub["b2_chrf"] > 0].copy()
    # DV = % change from B2; all comparisons share the same denominator so
    # coefficients are additive (G1−S1 = G1−B2 minus S1−B2).
    sub["pct_s1"]       = (sub["s1_chrf"] - sub["b2_chrf"]) / sub["b2_chrf"] * 100
    sub["pct_g1"]       = (sub["g1_chrf"] - sub["b2_chrf"]) / sub["b2_chrf"] * 100
    sub["pct_g1_vs_s1"] = (sub["g1_chrf"] - sub["s1_chrf"]) / sub["b2_chrf"] * 100
    print(f"[rq2] Step 5: {len(sub)} rows ({sub['lang'].nunique()} langs, "
          f"{sub['model'].nunique()} models)")

    contrasts = {}
    re_structs = []
    for label, col in [("S1−B2", "pct_s1"), ("G1−B2", "pct_g1"), ("G1−S1", "pct_g1_vs_s1")]:
        fit, re = _fit_mixedlm(f"{col} ~ 1", sub)
        re_structs.append(re)
        contrasts[label] = _coef(fit, "Intercept") if fit else {}

    re       = re_structs[0]
    p_holm   = _holm(contrasts)

    _print_condition_step("Step 5 — MT conditions", re, contrasts, p_holm,
                          sign_note="% change in ChrF++ from B2  (positive = better MT)")
    _plot_condition_step(contrasts, p_holm,
                         title="MT condition effects\n(% change from B2 baseline)",
                         ylabel="% change in ChrF++ from B2",
                         path=odir / "step5_mt_conditions.pdf",
                         sign_positive_good=True)

    quartile_data = _plot_step5_quartiles(sub, odir)

    return {"re_structure": re, "n": len(sub), "contrasts": contrasts, "p_holm": p_holm,
            "quartiles": quartile_data,
            "dv_note": "% change from B2 ChrF++; positive = improvement"}


def _plot_step5_quartiles(sub: pd.DataFrame, odir: Path) -> dict:
    """Step 5: B2 / S1 / G1 ChrF++ by MT competence quartile (Q1 = lowest avg B2)."""
    s = sub.copy()
    s["quartile"] = _lang_quartiles(s, "b2_chrf")
    s = s.dropna(subset=["quartile"])
    if s.empty:
        return {}

    quarters = ["Q1", "Q2", "Q3", "Q4"]
    x = np.arange(len(quarters))
    width = 0.25

    variants = [
        ("b2_chrf", "B2 (baseline)",   "#aec7e8"),
        ("s1_chrf", "S1 (self-gloss)", "#ff7f0e"),
        ("g1_chrf", "G1 (oracle)",     "#2ca02c"),
    ]

    quartile_data: dict = {}
    fig, ax = plt.subplots(figsize=(9, 5))
    offsets = np.linspace(-width, width, len(variants))
    for (col, label, color), offset in zip(variants, offsets):
        if col not in s.columns:
            continue
        means = [s[s["quartile"] == q][col].mean() for q in quarters]
        sems  = [s[s["quartile"] == q][col].sem()  for q in quarters]
        ns    = [int(s[s["quartile"] == q][col].count()) for q in quarters]
        quartile_data[col] = {q: {"mean": float(m), "se": float(se), "n": n}
                              for q, m, se, n in zip(quarters, means, sems, ns)}
        ax.bar(x + offset, means, width, label=label, color=color,
               alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.errorbar(x + offset, means, yerr=[1.96 * se for se in sems],
                    fmt="none", color="black", capsize=4, lw=1.2)

    ax.set_xticks(x)
    ax.set_xticklabels(quarters, fontsize=10)
    ax.set_ylabel("ChrF++", fontsize=11)
    ax.set_xlabel("MT competence quartile  (Q1 = lowest avg B2 ChrF++)", fontsize=10)
    ax.set_title("Step 5 — MT conditions by competence quartile", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(odir / "step5_mt_quartiles.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[rq2] Saved → {odir / 'step5_mt_quartiles.pdf'}")
    return quartile_data


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — IGT condition effects
# ─────────────────────────────────────────────────────────────────────────────

def run_step6(df: pd.DataFrame, odir: Path) -> dict:
    print("\n── Step 6: IGT condition effects (B1 ref | S2 | G2) ────────────────")

    needed = ["lang", "model", "model_family", "b1_morpheme_er", "s2_morpheme_er", "g2_morpheme_er"]
    sub    = df[[c for c in needed if c in df.columns]].dropna().copy()
    missing = set(needed) - set(df.columns)
    if missing:
        print(f"[rq2] Step 6 skipped — missing columns: {missing}")
        return {}

    sub = sub[sub["b1_morpheme_er"] > 0].copy()
    # DV = % change in MER from B1; positive = more errors = worse IGT.
    sub["pct_s2"]       = (sub["s2_morpheme_er"] - sub["b1_morpheme_er"]) / sub["b1_morpheme_er"] * 100
    sub["pct_g2"]       = (sub["g2_morpheme_er"] - sub["b1_morpheme_er"]) / sub["b1_morpheme_er"] * 100
    sub["pct_g2_vs_s2"] = (sub["g2_morpheme_er"] - sub["s2_morpheme_er"]) / sub["b1_morpheme_er"] * 100
    print(f"[rq2] Step 6: {len(sub)} rows ({sub['lang'].nunique()} langs, "
          f"{sub['model'].nunique()} models)")

    contrasts = {}
    re_structs = []
    for label, col in [("S2−B1", "pct_s2"), ("G2−B1", "pct_g2"), ("G2−S2", "pct_g2_vs_s2")]:
        fit, re = _fit_mixedlm(f"{col} ~ 1", sub)
        re_structs.append(re)
        contrasts[label] = _coef(fit, "Intercept") if fit else {}

    re     = re_structs[0]
    p_holm = _holm(contrasts)

    _print_condition_step("Step 6 — IGT conditions", re, contrasts, p_holm,
                          sign_note="% change in MER from B1  (negative = fewer errors = better IGT)")
    _plot_condition_step(contrasts, p_holm,
                         title="IGT condition effects\n(% change in MER from B1 baseline)",
                         ylabel="% change in MER from B1  (negative = better)",
                         path=odir / "step6_igt_conditions.pdf",
                         sign_positive_good=False)

    quartile_data = _plot_step6_quartiles(sub, odir)
    detail_data   = _plot_step6_detail_metrics(df, odir)

    return {"re_structure": re, "n": len(sub), "contrasts": contrasts, "p_holm": p_holm,
            "quartiles": quartile_data,
            "detail_metrics": detail_data,
            "dv_note": "% change from B1 MER; positive = more errors = worse IGT"}


def _plot_step6_quartiles(sub: pd.DataFrame, odir: Path) -> dict:
    """Step 6: B1 / S2 / G2 MER by IGT competence quartile (Q1 = worst = highest MER)."""
    s = sub.copy()
    # Negate MER so Q1 = lowest ability (highest error) for consistent orientation with step 5
    s["_neg_mer"] = -s["b1_morpheme_er"]
    s["quartile"] = _lang_quartiles(s, "_neg_mer")
    s = s.dropna(subset=["quartile"])
    if s.empty:
        return {}

    quarters = ["Q1", "Q2", "Q3", "Q4"]
    x = np.arange(len(quarters))
    width = 0.25

    variants = [
        ("b1_morpheme_er", "B1 (baseline)",   "#aec7e8"),
        ("s2_morpheme_er", "S2 (self-gloss)", "#ff7f0e"),
        ("g2_morpheme_er", "G2 (oracle)",     "#2ca02c"),
    ]

    quartile_data: dict = {}
    fig, ax = plt.subplots(figsize=(9, 5))
    offsets = np.linspace(-width, width, len(variants))
    for (col, label, color), offset in zip(variants, offsets):
        if col not in s.columns:
            continue
        means = [s[s["quartile"] == q][col].mean() for q in quarters]
        sems  = [s[s["quartile"] == q][col].sem()  for q in quarters]
        ns    = [int(s[s["quartile"] == q][col].count()) for q in quarters]
        quartile_data[col] = {q: {"mean": float(m), "se": float(se), "n": n}
                              for q, m, se, n in zip(quarters, means, sems, ns)}
        ax.bar(x + offset, means, width, label=label, color=color,
               alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.errorbar(x + offset, means, yerr=[1.96 * se for se in sems],
                    fmt="none", color="black", capsize=4, lw=1.2)

    ax.set_xticks(x)
    ax.set_xticklabels(quarters, fontsize=10)
    ax.set_ylabel("Morpheme Error Rate  (lower = better)", fontsize=11)
    ax.set_xlabel("IGT competence quartile  (Q1 = worst / highest MER)", fontsize=10)
    ax.set_title("Step 6 — IGT conditions by competence quartile", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(odir / "step6_igt_quartiles.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[rq2] Saved → {odir / 'step6_igt_quartiles.pdf'}")
    return quartile_data


def _plot_step6_detail_metrics(df: pd.DataFrame, odir: Path) -> dict:
    """Step 6: StemF1 and GramF1 for B1, S2, G2 conditions."""
    needed = ["lang", "model",
              "b1_stem_f1", "b1_gram_f1",
              "s2_stem_f1", "s2_gram_f1",
              "g2_stem_f1", "g2_gram_f1"]
    sub = df[[c for c in needed if c in df.columns]].dropna()
    if len(sub) < 10:
        print("[rq2] Step 6 detail metrics skipped — insufficient data")
        return {}

    conditions = [
        ("b1", "B1 (baseline)", "#aec7e8"),
        ("s2", "S2 (self-gloss)", "#ff7f0e"),
        ("g2", "G2 (oracle)",    "#2ca02c"),
    ]
    x = np.arange(len(conditions))

    detail_data: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, title, ylabel in [
        (axes[0], "stem_f1", "Stem F1", "Stem F1  (higher = better)"),
        (axes[1], "gram_f1", "Gram F1", "Gram F1  (higher = better)"),
    ]:
        detail_data[metric] = {}
        for i, (cond, label, color) in enumerate(conditions):
            col = f"{cond}_{metric}"
            if col not in sub.columns:
                continue
            mean_ = sub[col].mean()
            sem_  = sub[col].sem()
            detail_data[metric][cond] = {"mean": float(mean_), "se": float(sem_),
                                         "n": int(sub[col].count())}
            ax.bar(i, mean_, color=color, alpha=0.85, edgecolor="white",
                   linewidth=0.5, label=label)
            ax.errorbar(i, mean_, yerr=1.96 * sem_,
                        fmt="none", color="black", capsize=5, lw=1.5)
            ax.text(i, mean_ + 0.005, f"{mean_:.3f}",
                    ha="center", va="bottom", fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels([c[1] for c in conditions], fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"IGT conditions — {title}", fontsize=10)
        ax.axhline(0, color="black", lw=0.6)
        ax.grid(True, alpha=0.2, axis="y")

    fig.suptitle("Step 6 — IGT detailed metrics (Stem F1 and Gram F1)", fontsize=11)
    fig.tight_layout()
    fig.savefig(odir / "step6_igt_detail_metrics.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[rq2] Saved → {odir / 'step6_igt_detail_metrics.pdf'}")
    return detail_data


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — Symmetry of oracle benefit
# ─────────────────────────────────────────────────────────────────────────────

def run_step7(df: pd.DataFrame, odir: Path) -> dict:
    print("\n── Step 7: Symmetry of oracle benefit ───────────────────────────────")

    mt_gain  = "headroom_mt_base"          # (G1-B2)/(100-B2)
    igt_gain = "headroom_igt_morpheme_er_base"  # (B1-G2)/B1

    for col in [mt_gain, igt_gain, "lang", "model", "model_family"]:
        if col not in df.columns:
            print(f"[rq2] Step 7 skipped — missing column: {col}")
            return {}

    sub  = df[["lang", "model", "model_family", mt_gain, igt_gain]].dropna()
    print(f"[rq2] Step 7: {len(sub)} complete-case rows")

    # Descriptive stats
    mt_mean  = float(sub[mt_gain].mean())
    igt_mean = float(sub[igt_gain].mean())
    print(f"  Mean headroom gain — MT: {mt_mean:+.4f}  IGT: {igt_mean:+.4f}")

    # Per-language means for paired test
    lang_means = sub.groupby("lang")[[mt_gain, igt_gain]].mean().dropna()
    t_stat, t_p = scipy_stats.ttest_rel(lang_means[mt_gain], lang_means[igt_gain])
    print(f"  Paired t (per-language mean MT vs IGT gain): t={t_stat:+.3f}  p={t_p:.4g}")

    # Task-coefficient model: OLS with lang+model dummies (mixed model is
    # singular for a 2-level balanced factor — every lang×model pair appears
    # exactly once per task, leaving no within-group residual variance).
    import statsmodels.formula.api as smf
    long = pd.concat([
        sub[["lang", "model", "model_family", mt_gain]]
            .rename(columns={mt_gain: "gain"}).assign(task="MT"),
        sub[["lang", "model", "model_family", igt_gain]]
            .rename(columns={igt_gain: "gain"}).assign(task="IGT"),
    ]).dropna(subset=["gain"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ols_sym = smf.ols(
            "gain ~ C(task, Treatment('MT')) + C(lang) + C(model)", data=long
        ).fit()
    re = "OLS+lang+model_dummies"

    task_coef = {}
    key = "C(task, Treatment('MT'))[T.IGT]"
    if key in ols_sym.params.index:
        ci = ols_sym.conf_int()
        task_coef = {
            "coef":  float(ols_sym.params[key]),
            "se":    float(ols_sym.bse[key]),
            "z":     float(ols_sym.tvalues[key]),
            "p":     float(ols_sym.pvalues[key]),
            "ci_lo": float(ci.loc[key, 0]),
            "ci_hi": float(ci.loc[key, 1]),
        }
        sig = star(task_coef["p"])
        print(f"  OLS model (lang+model dummies): β_IGT−MT = {task_coef['coef']:+.4f}"
              f"  SE={task_coef['se']:.4f}  t={task_coef['z']:+.2f}"
              f"  p={task_coef['p']:.4g}{sig}")
        print(f"  Interpretation: {'asymmetric — MT gains more' if task_coef['coef'] < 0 and task_coef['p'] < 0.05 else 'asymmetric — IGT gains more' if task_coef['p'] < 0.05 else 'symmetric (H1 supported)'}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # Panel 1: violin/box comparison
    ax = axes[0]
    data_plot = [sub[mt_gain].values, sub[igt_gain].values]
    vp = ax.violinplot(data_plot, positions=[0, 1], showmedians=True, showmeans=False)
    for i, patch in enumerate(vp["bodies"]):
        patch.set_alpha(0.6)
        patch.set_facecolor(["#4878d0", "#d62728"][i])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["MT gain\n(G1−B2)/headroom", "IGT gain\n(B1−G2)/headroom"])
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_ylabel("Headroom-normalised oracle gain")
    ax.set_title("Oracle benefit distribution")
    ax.text(0.97, 0.97, f"Paired t: t={t_stat:+.2f}\np={t_p:.3g}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85))
    ax.grid(True, alpha=0.2, axis="y")

    # Panel 2: per-language scatter
    ax = axes[1]
    ax.scatter(lang_means[mt_gain], lang_means[igt_gain], s=12, alpha=0.5,
               color="#4878d0", linewidths=0)
    lim_lo = min(lang_means[mt_gain].min(), lang_means[igt_gain].min()) - 0.02
    lim_hi = max(lang_means[mt_gain].max(), lang_means[igt_gain].max()) + 0.02
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", lw=1, label="diagonal")
    ax.axhline(0, color="gray", lw=0.6, ls=":")
    ax.axvline(0, color="gray", lw=0.6, ls=":")
    ax.set_xlabel("MT gain (per language mean)")
    ax.set_ylabel("IGT gain (per language mean)")
    ax.set_title("Symmetry scatter (per language)")
    ax.grid(True, alpha=0.2)

    fig.suptitle("Step 7 — Symmetry of oracle benefit (headroom-normalised)", fontsize=11)
    fig.tight_layout()
    fig.savefig(odir / "step7_symmetry.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[rq2] Saved → {odir / 'step7_symmetry.pdf'}")

    return {
        "n_wide": len(sub),
        "n_langs": len(lang_means),
        "mt_gain_mean":  mt_mean,
        "igt_gain_mean": igt_mean,
        "paired_t":      float(t_stat),
        "paired_p":      float(t_p),
        "re_structure":  re,
        "task_coef_igt_minus_mt": task_coef,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 8 — Substitution
# ─────────────────────────────────────────────────────────────────────────────

def run_step8(df: pd.DataFrame, odir: Path) -> dict:
    print("\n── Step 8: Substitution (oracle gain ~ exposure + complexity) ────────")

    mt_gain  = "headroom_mt_base"
    igt_gain = "headroom_igt_morpheme_er_base"
    controls = ["src_bpc_z", "log_params_z", "l2v_dist_z", "mpw_z", "model_family", "lang", "model"]

    results = {}
    for dv, label, sign_note in [
        (mt_gain,  "MT",  "β_bpc > 0 → larger gain where exposure is lower"),
        (igt_gain, "IGT", "β_bpc > 0 → larger gain where exposure is lower"),
    ]:
        print(f"\n  [{label}] DV = {dv}")
        needed = [dv] + controls
        sub    = df[[c for c in needed if c in df.columns]].dropna()
        if len(sub) < 20:
            print(f"  Skipped — too few rows ({len(sub)})")
            results[label] = {}
            continue

        formula = f"{dv} ~ {M3_CONTROLS}"
        fit, re  = _fit_mixedlm(formula, sub)
        if fit is None:
            results[label] = {}
            continue

        coefs = {}
        for name, key in [("src_bpc_z", "bpc"), ("log_params_z", "logP"),
                           ("mpw_z", "mpw"), ("l2v_dist_z", "l2v")]:
            coefs[key] = _coef(fit, name)

        print(f"  n={len(sub)}  RE={re}")
        for key, c in coefs.items():
            if c:
                sig = star(c["p"])
                print(f"    β_{key} = {c['coef']:+.4f}  SE={c['se']:.4f}"
                      f"  z={c['z']:+.2f}  p={c['p']:.4g}{sig}")
        print(f"  Sign note: {sign_note}")

        results[label] = {"re": re, "n": len(sub), "coefs": coefs, "note": sign_note}

    _save(results, odir / "step8_substitution.json")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Step 9 — G1 variant ablation (g1l / g1g)
# ─────────────────────────────────────────────────────────────────────────────

def run_step9(df: pd.DataFrame, results_dir: Path, odir: Path) -> dict:
    print("\n── Step 9: G1 variant ablation (lex-only vs gram-only vs full) ───────")

    # Load g1l and g1g into df
    df = load_extra_mt_cond(df, results_dir, "g1l", "g1l_chrf")
    df = load_extra_mt_cond(df, results_dir, "g1g", "g1g_chrf")

    # Check coverage
    n_g1l = df["g1l_chrf"].notna().sum()
    n_g1g = df["g1g_chrf"].notna().sum()
    if n_g1l < 20 and n_g1g < 20:
        print("[rq2] Step 9 skipped — no g1l/g1g data available")
        print("      Generate with: bash run_conditions_all.sh --conditions g1l g1g")
        return {"skipped": True, "reason": "no g1l/g1g data"}

    needed = ["lang", "model", "model_family", "b2_chrf", "g1l_chrf", "g1g_chrf", "g1_chrf"]
    sub    = df[[c for c in needed if c in df.columns]].dropna()
    print(f"[rq2] Step 9: {len(sub)} rows with all 4 conditions")

    if len(sub) < 20:
        print("[rq2] Step 9 skipped — insufficient complete rows")
        return {"skipped": True, "reason": "insufficient complete rows"}

    long = pd.concat([
        sub[["lang","model","model_family","b2_chrf"]].rename(columns={"b2_chrf":"mt_score"}).assign(gloss_type="B2"),
        sub[["lang","model","model_family","g1l_chrf"]].rename(columns={"g1l_chrf":"mt_score"}).assign(gloss_type="G1_lex"),
        sub[["lang","model","model_family","g1g_chrf"]].rename(columns={"g1g_chrf":"mt_score"}).assign(gloss_type="G1_gram"),
        sub[["lang","model","model_family","g1_chrf"]].rename(columns={"g1_chrf":"mt_score"}).assign(gloss_type="G1_full"),
    ]).dropna(subset=["mt_score"])

    mu, sd = long["mt_score"].mean(), long["mt_score"].std(ddof=1)
    long["mt_z"] = (long["mt_score"] - mu) / sd

    formula = "mt_z ~ C(gloss_type, Treatment('B2'))"
    fit, re  = _fit_mixedlm(formula, long)
    if fit is None:
        return {"skipped": True, "reason": "model fit failed"}

    coef_names = {
        "G1_lex−B2":      "C(gloss_type, Treatment('B2'))[T.G1_lex]",
        "G1_gram−B2":     "C(gloss_type, Treatment('B2'))[T.G1_gram]",
        "G1_full−B2":     "C(gloss_type, Treatment('B2'))[T.G1_full]",
    }
    contrasts = {label: _coef(fit, name) for label, name in coef_names.items()}
    contrasts["G1_full−G1_lex"] = _contrast(
        fit,
        "C(gloss_type, Treatment('B2'))[T.G1_full]",
        "C(gloss_type, Treatment('B2'))[T.G1_lex]",
    )
    contrasts["G1_lex−G1_gram"] = _contrast(
        fit,
        "C(gloss_type, Treatment('B2'))[T.G1_lex]",
        "C(gloss_type, Treatment('B2'))[T.G1_gram]",
    )
    p_holm = _holm(contrasts)

    print(f"\n  RE={re}  n={len(long)}")
    for label, c in contrasts.items():
        if c:
            ph = p_holm.get(label, float("nan"))
            print(f"  {label:<20}: β={c['coef']:+.3f}  p={c['p']:.4g}{star(c['p'])}"
                  f"  p_holm={ph:.4g}{star(ph)}")

    # Plot: bar chart of contrasts vs B2
    fig, ax = plt.subplots(figsize=(7, 4.5))
    base_contrasts = ["G1_lex−B2", "G1_gram−B2", "G1_full−B2"]
    xs      = range(len(base_contrasts))
    coefs   = [contrasts[k].get("coef", 0) for k in base_contrasts]
    ses     = [contrasts[k].get("se", 0)   for k in base_contrasts]
    colors  = ["#4878d0", "#d62728", "#2ca02c"]
    labels  = ["G1_lex\n(stems only)", "G1_gram\n(tags only)", "G1_full\n(complete gloss)"]

    bars = ax.bar(xs, coefs, color=colors, edgecolor="white", linewidth=0.5, alpha=0.85)
    ax.errorbar(xs, coefs, yerr=[1.96 * s for s in ses],
                fmt="none", color="black", capsize=5, lw=1.5)
    for bar, c_val, label, key in zip(bars, coefs, labels, base_contrasts):
        ph = p_holm.get(key, float("nan"))
        ax.text(bar.get_x() + bar.get_width()/2,
                c_val + (0.01 if c_val >= 0 else -0.025),
                f"{star(contrasts[key].get('p', 1))}\np_holm={ph:.3f}",
                ha="center", va="bottom" if c_val >= 0 else "top", fontsize=8)

    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=10)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Δ z(ChrF++) vs B2 baseline")
    ax.set_title("G1 variant ablation: lexical vs grammatical gloss content")
    ax.grid(True, alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(odir / "step9_gloss_variants.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[rq2] Saved → {odir / 'step9_gloss_variants.pdf'}")

    # Interaction: gram benefit × z(morph) — if mpw_z available in sub
    interaction = {}
    if "mpw_z" in df.columns:
        sub2 = sub.merge(df[["lang", "model", "mpw_z"]].dropna(), on=["lang", "model"], how="inner")
        sub2["gram_benefit"] = sub2["g1g_chrf"] - sub2["b2_chrf"]
        sub2_ok = sub2[["lang", "model", "model_family", "gram_benefit", "mpw_z"]].dropna()
        if len(sub2_ok) >= 20:
            import statsmodels.formula.api as smf
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ols_int = smf.ols("gram_benefit ~ mpw_z", data=sub2_ok).fit()
                    interaction = {
                        "n": int(ols_int.nobs),
                        "beta_mpw": float(ols_int.params.get("mpw_z", float("nan"))),
                        "p_mpw":    float(ols_int.pvalues.get("mpw_z", float("nan"))),
                        "r2":       float(ols_int.rsquared),
                        "note": "OLS gram_benefit ~ z(MPW); no RE (simplification)",
                    }
                    print(f"  Gram benefit × MPW: β={interaction['beta_mpw']:+.4f}"
                          f"  p={interaction['p_mpw']:.4g}{star(interaction['p_mpw'])}"
                          f"  R²={interaction['r2']:.3f}")
                except Exception as e:
                    print(f"  Interaction model failed: {e}")

    quartile_data = _plot_step9_quartiles(sub, odir)

    return {
        "re_structure": re, "n": len(long),
        "contrasts": contrasts, "p_holm": p_holm,
        "gram_benefit_x_mpw": interaction,
        "quartiles": quartile_data,
    }


def _plot_step9_quartiles(sub: pd.DataFrame, odir: Path) -> dict:
    """Step 9: G1_lex / G1_gram / G1_full ChrF++ by MT competence quartile (Q1 = lowest avg B2)."""
    s = sub.copy()
    s["quartile"] = _lang_quartiles(s, "b2_chrf")
    s = s.dropna(subset=["quartile"])
    if s.empty:
        return {}

    quarters = ["Q1", "Q2", "Q3", "Q4"]
    x = np.arange(len(quarters))
    width = 0.25

    variants = [
        ("g1l_chrf", "G1_lex\n(stems only)",    "#4878d0"),
        ("g1g_chrf", "G1_gram\n(tags only)",     "#d62728"),
        ("g1_chrf",  "G1_full\n(complete gloss)","#2ca02c"),
    ]

    quartile_data: dict = {}
    fig, ax = plt.subplots(figsize=(10, 5))
    offsets = np.linspace(-width, width, len(variants))
    for (col, label, color), offset in zip(variants, offsets):
        if col not in s.columns:
            continue
        means = [s[s["quartile"] == q][col].mean() for q in quarters]
        sems  = [s[s["quartile"] == q][col].sem()  for q in quarters]
        ns    = [int(s[s["quartile"] == q][col].count()) for q in quarters]
        quartile_data[col] = {q: {"mean": float(m), "se": float(se), "n": n}
                              for q, m, se, n in zip(quarters, means, sems, ns)}
        ax.bar(x + offset, means, width, label=label, color=color,
               alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.errorbar(x + offset, means, yerr=[1.96 * se for se in sems],
                    fmt="none", color="black", capsize=3, lw=1)

    # B2 baseline as a reference line per quartile
    b2_means = [s[s["quartile"] == q]["b2_chrf"].mean() for q in quarters]
    quartile_data["b2_chrf"] = {q: {"mean": float(m), "se": float(s[s["quartile"] == q]["b2_chrf"].sem()), "n": int(s[s["quartile"] == q]["b2_chrf"].count())}
                                for q, m in zip(quarters, b2_means)}
    for xi, b2_mean in zip(x, b2_means):
        ax.hlines(b2_mean, xi - 1.8 * width, xi + 1.8 * width,
                  colors="black", lw=1.5, ls="--", alpha=0.7,
                  label="B2 (baseline)" if xi == x[0] else "_nolegend_")

    ax.set_xticks(x)
    ax.set_xticklabels(quarters, fontsize=10)
    ax.set_ylabel("ChrF++", fontsize=11)
    ax.set_xlabel("MT competence quartile  (Q1 = lowest avg B2 ChrF++)", fontsize=10)
    ax.set_title("Step 9 — G1 gloss variants by MT competence quartile", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(odir / "step9_gloss_variants_quartiles.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[rq2] Saved → {odir / 'step9_gloss_variants_quartiles.pdf'}")
    return quartile_data


# ─────────────────────────────────────────────────────────────────────────────
# Step 10 — Self-penalty audit
# ─────────────────────────────────────────────────────────────────────────────

def run_step10(df: pd.DataFrame, odir: Path) -> dict:
    print("\n── Step 10: Self-penalty audit ──────────────────────────────────────")

    needed = ["lang", "model", "model_family", "b1_morpheme_er", "b2_chrf", "s1_chrf", "g1_chrf"]
    sub    = df[[c for c in needed if c in df.columns]].dropna()
    print(f"[rq2] Step 10: {len(sub)} complete rows")

    if len(sub) < 20:
        print("[rq2] Step 10 skipped — too few rows")
        return {}

    # Overall S1 penalty: z(s1) vs z(b2) long-format
    long_all = pd.concat([
        sub[["lang","model","model_family","b2_chrf"]].rename(columns={"b2_chrf":"mt"}).assign(condition="b2"),
        sub[["lang","model","model_family","s1_chrf"]].rename(columns={"s1_chrf":"mt"}).assign(condition="s1"),
    ]).dropna(subset=["mt"])
    mu, sd = long_all["mt"].mean(), long_all["mt"].std(ddof=1)
    long_all["mt_z"] = (long_all["mt"] - mu) / sd

    fit_all, re_all = _fit_mixedlm("mt_z ~ C(condition, Treatment('b2'))", long_all)
    s1_penalty_all  = _coef(fit_all, "C(condition, Treatment('b2'))[T.s1]") if fit_all else {}

    # S1_wellformed_only: restrict to langs where model can gloss reasonably
    # Operationalised as b1_morpheme_er < 0.5 (proxy for well-formed self-glosses)
    WELLFORMED_THRESHOLD = 0.5
    sub_wf = sub[sub["b1_morpheme_er"] < WELLFORMED_THRESHOLD].copy()
    n_wf   = len(sub_wf)
    pct_wf = 100 * n_wf / len(sub) if len(sub) > 0 else 0
    print(f"  Well-formed subset (b1_MER < {WELLFORMED_THRESHOLD}): "
          f"{n_wf}/{len(sub)} rows ({pct_wf:.1f}%)")

    s1_penalty_wf = {}
    re_wf         = "none"
    if n_wf >= 20:
        long_wf = pd.concat([
            sub_wf[["lang","model","model_family","b2_chrf"]].rename(columns={"b2_chrf":"mt"}).assign(condition="b2"),
            sub_wf[["lang","model","model_family","s1_chrf"]].rename(columns={"s1_chrf":"mt"}).assign(condition="s1"),
        ]).dropna(subset=["mt"])
        long_wf["mt_z"] = (long_wf["mt"] - mu) / sd  # same z-scale as full
        fit_wf, re_wf = _fit_mixedlm("mt_z ~ C(condition, Treatment('b2'))", long_wf)
        if fit_wf:
            s1_penalty_wf = _coef(fit_wf, "C(condition, Treatment('b2'))[T.s1]")

    print(f"\n  S1 penalty (all):                  "
          f"β={s1_penalty_all.get('coef', float('nan')):+.4f}"
          f"  p={s1_penalty_all.get('p', float('nan')):.4g}"
          f"{star(s1_penalty_all.get('p', 1))}  RE={re_all}")
    if s1_penalty_wf:
        print(f"  S1 penalty (well-formed subset):   "
              f"β={s1_penalty_wf.get('coef', float('nan')):+.4f}"
              f"  p={s1_penalty_wf.get('p', float('nan')):.4g}"
              f"{star(s1_penalty_wf.get('p', 1))}  RE={re_wf}")

        # Interpret
        both_sig = (s1_penalty_all.get("p", 1) < 0.05) and (s1_penalty_wf.get("p", 1) < 0.05)
        print(f"\n  Verdict: self-penalty {'persists' if both_sig else 'does NOT persist'} "
              f"in well-formed-gloss subset")
        print("  (G1_scrambled condition not yet generated; compare when available)")

    return {
        "wellformed_threshold": WELLFORMED_THRESHOLD,
        "n_all":   len(sub),
        "n_wf":    n_wf,
        "s1_penalty_all": s1_penalty_all,
        "s1_penalty_wellformed": s1_penalty_wf,
        "re_all":  re_all,
        "re_wf":   re_wf,
        "g1_scrambled": "not yet generated",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Shared display/plot helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_condition_step(title: str, re: str, contrasts: dict, p_holm: dict,
                           sign_note: str) -> None:
    print(f"\n{'='*65}")
    print(f"{title}  (RE={re})")
    print(f"{'='*65}")
    print(f"  {'Contrast':<12}  {'β':>7}  {'SE':>6}  {'z':>7}  {'p_raw':>8}  {'p_holm':>8}")
    print(f"  {'-'*12}  {'-'*7}  {'-'*6}  {'-'*7}  {'-'*8}  {'-'*8}")
    for label, c in contrasts.items():
        if not c:
            print(f"  {label:<12}  [failed]")
            continue
        ph  = p_holm.get(label, float("nan"))
        sig = star(ph)
        print(f"  {label:<12}  {c['coef']:>+7.3f}  {c['se']:>6.3f}  {c['z']:>+7.2f}"
              f"  {c['p']:>8.4g}  {ph:>8.4g}{sig}")
    print(f"  Sign note: {sign_note}")


def _plot_condition_step(contrasts: dict, p_holm: dict, title: str, ylabel: str,
                          path: Path, sign_positive_good: bool) -> None:
    valid  = {k: v for k, v in contrasts.items() if v}
    labels = list(valid.keys())
    coefs  = [valid[k]["coef"] for k in labels]
    ses    = [valid[k]["se"]   for k in labels]

    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 1.5), 4.5))
    colors  = ["#2ca02c" if c >= 0 else "#d62728" for c in coefs]
    bars    = ax.bar(range(len(labels)), coefs, color=colors, alpha=0.8,
                     edgecolor="white", linewidth=0.5)
    ax.errorbar(range(len(labels)), coefs, yerr=[1.96 * s for s in ses],
                fmt="none", color="black", capsize=5, lw=1.5)

    for i, (k, c) in enumerate(zip(labels, coefs)):
        ph  = p_holm.get(k, float("nan"))
        ax.text(i, c + (0.01 if c >= 0 else -0.02),
                f"{star(ph)}\n{ph:.3f}", ha="center",
                va="bottom" if c >= 0 else "top", fontsize=8)

    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[rq2] Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Verdict
# ─────────────────────────────────────────────────────────────────────────────

def _verdict(r5: dict, r6: dict, r7: dict, r8: dict, r9: dict, r10: dict) -> str:
    lines = ["\n" + "="*65, "RQ2 VERDICT", "="*65]

    def _describe_contrast(res: dict, key: str) -> str:
        c = res.get("contrasts", {}).get(key, {})
        ph = res.get("p_holm", {}).get(key, float("nan"))
        if not c:
            return "[no data]"
        return f"β={c['coef']:+.3f}  p_holm={ph:.3g}{star(ph)}"

    lines.append(f"\n  Step 5 (MT):  G1−B2 = {_describe_contrast(r5, 'G1−B2')}")
    lines.append(f"                S1−B2 = {_describe_contrast(r5, 'S1−B2')}")
    lines.append(f"                G1−S1 = {_describe_contrast(r5, 'G1−S1')}")
    lines.append(f"\n  Step 6 (IGT): G2−B1 = {_describe_contrast(r6, 'G2−B1')}")
    lines.append(f"                S2−B1 = {_describe_contrast(r6, 'S2−B1')}")
    lines.append(f"                G2−S2 = {_describe_contrast(r6, 'G2−S2')}")

    if r7:
        t_p  = r7.get("paired_p", float("nan"))
        tc   = r7.get("task_coef_igt_minus_mt", {})
        dir_ = "asymmetric" if (tc.get("p", 1) < 0.05) else "symmetric"
        lines.append(f"\n  Step 7 (symmetry): paired t p={t_p:.3g}  task_coef β={tc.get('coef', float('nan')):+.3f}"
                     f"  p={tc.get('p', float('nan')):.3g}  → {dir_}")

    if r8.get("MT") and r8.get("IGT"):
        for side in ("MT", "IGT"):
            c = r8[side].get("coefs", {}).get("bpc", {})
            lines.append(f"  Step 8 ({side}):     β_bpc={c.get('coef', float('nan')):+.4f}"
                         f"  p={c.get('p', float('nan')):.3g}{star(c.get('p', 1))}")

    if not r9.get("skipped"):
        c_lex  = r9.get("contrasts", {}).get("G1_lex−B2",  {})
        c_gram = r9.get("contrasts", {}).get("G1_gram−B2", {})
        c_full = r9.get("contrasts", {}).get("G1_full−G1_lex", {})
        if c_lex and c_gram:
            lex_sig  = star(r9.get("p_holm",{}).get("G1_lex−B2",  1))
            gram_sig = star(r9.get("p_holm",{}).get("G1_gram−B2", 1))
            lines.append(f"\n  Step 9: lex β={c_lex.get('coef',0):+.3f}{lex_sig}"
                         f"  gram β={c_gram.get('coef',0):+.3f}{gram_sig}"
                         f"  full−lex β={c_full.get('coef',0):+.3f}")
            if abs(c_lex.get("coef", 0)) > abs(c_gram.get("coef", 0)):
                lines.append("         Lexical > grammatical contribution → parallel lexical content hypothesis")
            else:
                lines.append("         Grammatical ≥ lexical → structural interface hypothesis supported")
    else:
        lines.append("\n  Step 9: skipped — g1l/g1g data not yet generated")

    if r10:
        s_all = r10.get("s1_penalty_all", {})
        s_wf  = r10.get("s1_penalty_wellformed", {})
        p_wf  = s_wf.get("p", float("nan")) if s_wf else float("nan")
        lines.append(f"\n  Step 10: S1 penalty (all)={s_all.get('coef',float('nan')):+.3f}"
                     f"  (wellformed)={s_wf.get('coef', float('nan')):+.3f}"
                     f"  p={p_wf:.3g}  → {'persists' if p_wf < 0.05 else 'attenuated/absent'}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# CLI + save helpers
# ─────────────────────────────────────────────────────────────────────────────

def _save(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=lambda x: None)
    print(f"[rq2] Saved → {path}")


def run_penalty_comparison(df: pd.DataFrame, odir: Path) -> dict:
    """Paired comparison of headroom-normalized self-penalties across MT and IGT.

    MT penalty  = (B2 − S1) / B2        positive = fraction of baseline MT lost
    IGT penalty = (S2 − B1) / B1        positive = fraction of baseline MER gained (worse)

    Mirrors the Step 7 gain-symmetry test so gain and penalty asymmetries share
    one consistent normalized framework.
    """
    print("\n── Step 5/6 penalty comparison (headroom-normalized) ────────────────")

    needed = ["lang", "model", "b2_chrf", "s1_chrf", "b1_morpheme_er", "s2_morpheme_er"]
    sub = df[[c for c in needed if c in df.columns]].dropna()
    sub = sub[(sub["b2_chrf"] > 0) & (sub["b1_morpheme_er"] > 0)].copy()
    print(f"[rq2] Penalty comparison: {len(sub)} rows ({sub['lang'].nunique()} langs, "
          f"{sub['model'].nunique()} models)")

    if len(sub) < 20:
        print("[rq2] Penalty comparison skipped — too few rows")
        return {}

    # Same scale as step 5/6 models: % change from baseline
    sub["mt_penalty"]  = (sub["b2_chrf"]         - sub["s1_chrf"])         / sub["b2_chrf"]         * 100
    sub["igt_penalty"] = (sub["s2_morpheme_er"]   - sub["b1_morpheme_er"])  / sub["b1_morpheme_er"]  * 100

    mt_mean  = float(sub["mt_penalty"].mean())
    igt_mean = float(sub["igt_penalty"].mean())
    print(f"  Mean penalty — MT: {mt_mean:+.4f}%  IGT: {igt_mean:+.4f}%")

    lang_means = sub.groupby("lang")[["mt_penalty", "igt_penalty"]].mean().dropna()
    t_stat, t_p = scipy_stats.ttest_rel(lang_means["mt_penalty"], lang_means["igt_penalty"])
    print(f"  Paired t (per-language mean MT vs IGT penalty): "
          f"t={t_stat:+.3f}  p={t_p:.4g}{star(t_p)}")

    # Plot: mirror Step 7 layout
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # Panel 1: violin comparison
    ax = axes[0]
    vp = ax.violinplot([sub["mt_penalty"].values, sub["igt_penalty"].values],
                       positions=[0, 1], showmedians=True, showmeans=False)
    for i, patch in enumerate(vp["bodies"]):
        patch.set_alpha(0.6)
        patch.set_facecolor(["#4878d0", "#d62728"][i])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["MT penalty\n(B2−S1)/B2", "IGT penalty\n(S2−B1)/B1"])
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_ylabel("Headroom-normalized self-penalty")
    ax.set_title("Self-penalty distribution")
    ax.text(0.97, 0.97, f"Paired t: t={t_stat:+.2f}\np={t_p:.3g}{star(t_p)}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85))
    ax.grid(True, alpha=0.2, axis="y")

    # Panel 2: per-language scatter
    ax = axes[1]
    ax.scatter(lang_means["mt_penalty"], lang_means["igt_penalty"],
               s=12, alpha=0.5, color="#4878d0", linewidths=0)
    lo = min(lang_means["mt_penalty"].min(), lang_means["igt_penalty"].min()) - 0.02
    hi = max(lang_means["mt_penalty"].max(), lang_means["igt_penalty"].max()) + 0.02
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="diagonal")
    ax.axhline(0, color="gray", lw=0.6, ls=":")
    ax.axvline(0, color="gray", lw=0.6, ls=":")
    ax.set_xlabel("MT penalty (per language mean)")
    ax.set_ylabel("IGT penalty (per language mean)")
    ax.set_title("Penalty symmetry scatter (per language)")
    ax.grid(True, alpha=0.2)

    fig.suptitle("Steps 5/6 — Self-penalty symmetry (headroom-normalized)", fontsize=11)
    fig.tight_layout()
    fig.savefig(odir / "step5_6_penalty_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[rq2] Saved → {odir / 'step5_6_penalty_comparison.pdf'}")

    return {
        "n": len(sub),
        "n_langs": int(len(lang_means)),
        "mt_penalty_mean":  mt_mean,
        "igt_penalty_mean": igt_mean,
        "paired_t": float(t_stat),
        "paired_p": float(t_p),
        "note": ("MT penalty = (B2−S1)/B2 × 100; IGT penalty = (S2−B1)/B1 × 100. "
                 "Both in %; positive = performance lost relative to baseline."),
    }


def run_competence_interaction(df: pd.DataFrame, odir: Path) -> dict:
    """Competence × self-penalty interaction (Steps 5/6 extension).

    DV (headroom-normalized, ceiling-robust):
      MT penalty  = (ChrF_B2 − ChrF_S1)  / ChrF_B2          ∈ [0, 1]
      IGT penalty = (MER_S2  − MER_B1)   / (1 − MER_B1)      ∈ [0, 1]

    Competence predictor (higher = more competent in both):
      MT:  z(ChrF_B2)
      IGT: z(1 − MER_B1)
    z-scored within task before pooling so axes are comparable.

    Robustness check: same models with z(BPC) as competence proxy.

    Pooled interaction:
      penalty_norm ~ z_comp * C(task, Treatment('MT')) + RE
    Positive interaction = IGT slope steeper than MT.
    """
    print("\n── Competence × penalty interaction ─────────────────────────────────")

    needed = ["lang", "model", "model_family",
              "b2_chrf", "s1_chrf", "b1_morpheme_er", "s2_morpheme_er"]
    bpc_col = "src_bpc_z" if "src_bpc_z" in df.columns else ("src_bpc" if "src_bpc" in df.columns else None)
    if bpc_col:
        needed.append(bpc_col)

    sub = df[[c for c in needed if c in df.columns]].dropna(
        subset=[c for c in needed if c != bpc_col]).copy()

    # Drop near-boundary cells where the DV is numerically unstable
    n_before = len(sub)
    sub = sub[(sub["b2_chrf"] > 1.0) & (sub["b1_morpheme_er"] < 0.99)]
    n_dropped = n_before - len(sub)
    print(f"[rq2]   {len(sub)} rows after dropping {n_dropped} with ChrF_B2≤1 or MER_B1≥0.99")

    if len(sub) < 30:
        print("[rq2] Competence interaction skipped — too few rows")
        return {}

    # ── DVs ───────────────────────────────────────────────────────────────────
    sub["mt_penalty"]  = (sub["b2_chrf"]       - sub["s1_chrf"])        / sub["b2_chrf"]
    sub["igt_penalty"] = (sub["s2_morpheme_er"] - sub["b1_morpheme_er"]) / (1 - sub["b1_morpheme_er"])

    # ── Competence predictors, z-scored within task ───────────────────────────
    def _z(s: pd.Series) -> pd.Series:
        sd = s.std(ddof=1)
        return (s - s.mean()) / sd if sd > 0 else pd.Series(0.0, index=s.index)

    sub["comp_mt"]  = sub["b2_chrf"]
    sub["comp_igt"] = 1 - sub["b1_morpheme_er"]
    sub["z_comp_mt"]  = _z(sub["comp_mt"])
    sub["z_comp_igt"] = _z(sub["comp_igt"])
    if bpc_col:
        sub["z_bpc"] = _z(sub[bpc_col])

    results = {"n": len(sub), "n_dropped": n_dropped}

    # ── Per-task slopes ────────────────────────────────────────────────────────
    print(f"\n  Per-task slopes  (RE={{}}):")
    for task, dv, comp, label in [
        ("MT",  "mt_penalty",  "z_comp_mt",  "z(ChrF_B2)"),
        ("IGT", "igt_penalty", "z_comp_igt", "z(1−MER_B1)"),
    ]:
        fit, re = _fit_mixedlm(f"{dv} ~ {comp}", sub)
        slope   = _coef(fit, comp) if fit else {}
        results[f"{task}_slope"] = slope
        results[f"{task}_re"]    = re
        if slope:
            sig = star(slope["p"])
            print(f"    {task} ({label}): β={slope['coef']:+.4f}  SE={slope['se']:.4f}"
                  f"  z={slope['z']:+.2f}  p={slope['p']:.4g}{sig}"
                  f"  [{slope['ci_lo']:+.4f}, {slope['ci_hi']:+.4f}]  RE={re}")

    # ── Pooled interaction model ───────────────────────────────────────────────
    # z_comp is already within-task-z-scored; stack with a task label
    mt_rows  = (sub[["lang","model","model_family","mt_penalty","z_comp_mt"]]
                .rename(columns={"mt_penalty": "penalty_norm", "z_comp_mt": "z_comp"})
                .assign(task="MT"))
    igt_rows = (sub[["lang","model","model_family","igt_penalty","z_comp_igt"]]
                .rename(columns={"igt_penalty": "penalty_norm", "z_comp_igt": "z_comp"})
                .assign(task="IGT"))
    long = pd.concat([mt_rows, igt_rows]).dropna(subset=["penalty_norm", "z_comp"])

    formula_int = "penalty_norm ~ z_comp * C(task, Treatment('MT'))"
    fit_int, re_int = _fit_mixedlm(formula_int, long)

    INT_KEY = "z_comp:C(task, Treatment('MT'))[T.IGT]"
    interaction = _coef(fit_int, INT_KEY) if fit_int else {}
    comp_main   = _coef(fit_int, "z_comp") if fit_int else {}
    igt_main    = _coef(fit_int, "C(task, Treatment('MT'))[T.IGT]") if fit_int else {}

    results["pooled"] = {
        "re": re_int, "n": int(len(long)),
        "comp_main": comp_main, "igt_main": igt_main,
        "interaction_z_comp_x_igt": interaction,
    }

    if interaction:
        sig = star(interaction["p"])
        print(f"\n  Pooled interaction (z_comp × task[IGT])  RE={re_int}  n={len(long)}")
        print(f"    z_comp (MT slope):   β={comp_main.get('coef', float('nan')):+.4f}")
        print(f"    task[IGT] main:      β={igt_main.get('coef', float('nan')):+.4f}")
        print(f"    z_comp × task[IGT]:  β={interaction['coef']:+.4f}  SE={interaction['se']:.4f}"
              f"  z={interaction['z']:+.2f}  p={interaction['p']:.4g}{sig}"
              f"  [{interaction['ci_lo']:+.4f}, {interaction['ci_hi']:+.4f}]")

    # ── BPC robustness check ──────────────────────────────────────────────────
    if bpc_col:
        print(f"\n  BPC robustness (comp = {bpc_col}):")
        for task, dv in [("MT", "mt_penalty"), ("IGT", "igt_penalty")]:
            fit_b, re_b = _fit_mixedlm(f"{dv} ~ z_bpc", sub)
            slope_b = _coef(fit_b, "z_bpc") if fit_b else {}
            results[f"{task}_bpc_slope"] = slope_b
            if slope_b:
                sig = star(slope_b["p"])
                print(f"    {task}: β={slope_b['coef']:+.4f}  SE={slope_b['se']:.4f}"
                      f"  p={slope_b['p']:.4g}{sig}")

        mt_bpc  = (sub[["lang","model","model_family","mt_penalty","z_bpc"]]
                   .rename(columns={"mt_penalty": "penalty_norm", "z_bpc": "z_comp"})
                   .assign(task="MT"))
        igt_bpc = (sub[["lang","model","model_family","igt_penalty","z_bpc"]]
                   .rename(columns={"igt_penalty": "penalty_norm", "z_bpc": "z_comp"})
                   .assign(task="IGT"))
        long_bpc = pd.concat([mt_bpc, igt_bpc]).dropna(subset=["penalty_norm", "z_comp"])
        fit_bpc_int, re_bpc_int = _fit_mixedlm(formula_int, long_bpc)
        bpc_interaction = _coef(fit_bpc_int, INT_KEY) if fit_bpc_int else {}
        results["bpc_pooled_interaction"] = bpc_interaction
        if bpc_interaction:
            sig = star(bpc_interaction["p"])
            print(f"    BPC interaction: β={bpc_interaction['coef']:+.4f}"
                  f"  p={bpc_interaction['p']:.4g}{sig}  RE={re_bpc_int}")

    # ── Verdict ───────────────────────────────────────────────────────────────
    int_coef = interaction.get("coef", 0.0)
    int_p    = interaction.get("p",    1.0)
    bpc_int  = results.get("bpc_pooled_interaction", {})
    bpc_p    = bpc_int.get("p", float("nan"))

    sig_main = int_p < 0.05
    igt_steeper = int_coef > 0

    if sig_main and igt_steeper:
        verdict = ("ASYMMETRY: interaction significant, IGT slope steeper — "
                   "genuine competence-dependent penalty asymmetry on ceiling-robust DV.")
    elif sig_main and not igt_steeper:
        verdict = ("REVERSE: interaction significant, MT slope steeper — "
                   "unexpected direction; inspect per-task slopes.")
    else:
        verdict = ("SYMMETRY: interaction non-significant on headroom-normalized DV — "
                   "raw-scale asymmetry (if any) is likely a ceiling artifact; report symmetry.")

    if not np.isnan(bpc_p):
        bpc_agrees = (bpc_p < 0.05) == sig_main and (bpc_int.get("coef", 0) > 0) == igt_steeper
        verdict += f"  BPC robustness {'agrees' if bpc_agrees else 'DISAGREES'} (p={bpc_p:.3g})."

    results["verdict"] = verdict
    print(f"\n  VERDICT: {verdict}")

    _save(results, odir / "competence_interaction.json")
    return results


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataframe",   default="polygloss_bench/analysis/dataframe.parquet")
    p.add_argument("--mpw",         default="polygloss_bench/data/mpw.json")
    p.add_argument("--results_dir", default="results/bench",
                   help="Root of per-model score directories (for Step 9 g1l/g1g)")
    p.add_argument("--output_dir",  default="polygloss_bench/analysis/rq2")
    return p.parse_args()


def main():
    args = parse_args()
    odir = Path(args.output_dir)
    odir.mkdir(parents=True, exist_ok=True)

    df  = load_df(Path(args.dataframe), Path(args.mpw))
    rdir = Path(args.results_dir)

    r5  = run_step5(df, odir);  _save(r5,  odir / "step5_mt_conditions.json")
    r6  = run_step6(df, odir);  _save(r6,  odir / "step6_igt_conditions.json")
    r56 = run_penalty_comparison(df, odir); _save(r56, odir / "step5_6_penalty_comparison.json")
    run_competence_interaction(df, odir)  # saves its own JSON
    r7  = run_step7(df, odir);  _save(r7,  odir / "step7_symmetry.json")
    r8  = run_step8(df, odir)
    r9  = run_step9(df, rdir, odir); _save(r9, odir / "step9_gloss_variants.json")
    r10 = run_step10(df, odir); _save(r10, odir / "step10_self_penalty.json")

    verdict = _verdict(r5, r6, r7, r8, r9, r10)
    print(verdict)
    (odir / "rq2_summary.txt").write_text(verdict.strip() + "\n")
    print(f"[rq2] Saved → {odir / 'rq2_summary.txt'}")
    print(f"\n[rq2] Done. Outputs in {odir}/")


if __name__ == "__main__":
    main()
