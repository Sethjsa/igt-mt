"""
polygloss_bench/cond_analysis.py — Condition-based OLS + mixed-effects analysis.

Examines the relationship between IGT and MT performance across six conditions:
  B1: IGT baseline (no context)     B2: MT baseline (no context)
  G1: MT with gold gloss input      G2: IGT with gold translation input
  S1: MT with self-gloss input      S2: IGT with self-translation input

Analyses:
  1. Main OLS regressions — IGT~MT and MT~IGT (baseline + gold conditions)
  2. Mixed-effects models  — language + model random intercepts
  3. Gold-delta analysis   — Δ(gold − self) as DV and as IV
  4. Collinearity          — VIF + correlation matrix

Plots saved to polygloss_bench/analysis/.

Usage:
  python polygloss_bench/cond_analysis.py
  python polygloss_bench/cond_analysis.py --min_mt_chrf 5 --max_igt_mer 0.99
  python polygloss_bench/cond_analysis.py --models Qwen3-8B Llama-3.1-8B-Instruct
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
import matplotlib.cm as cm
import numpy as np
import pandas as pd

from polygloss_bench.analyze import MODEL_META, sort_models


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# All IGT metrics present in cond_b1 / cond_g2 / cond_s2 score files
IGT_METRICS: list[str] = [
    "word_acc", "morpheme_acc", "morpheme_er", "stem_f1", "gram_f1", "chrf++"
]
# Safe column-name suffix (chrf++ → chrfpp so statsmodels formulae work)
_SAFE: dict[str, str] = {"chrf++": "chrfpp"}


def _col(metric: str) -> str:
    return _SAFE.get(metric, metric.replace("++", "pp").replace(" ", "_"))


FOCAL_IGT     = "morpheme_er"            # primary IGT outcome — lower = worse
FOCAL_IGT_COL = _col(FOCAL_IGT)         # "morpheme_er"
FOCAL_MT_COL  = "chrf"                  # MT chrf++ stored as *_chrf

# Regression setups: (name, igt_cond_prefix, mt_cond_prefix, dv_type)
#   dv_type == "igt": DV is an IGT metric, IV is MT chrf
#   dv_type == "mt" : DV is MT chrf,       IV is an IGT metric
REGRESSION_SETUPS = [
    ("B1~B2", "b1", "b2", "igt"),
    ("B2~B1", "b1", "b2", "mt"),
    ("G2~G1", "g2", "g1", "igt"),
    ("G1~G2", "g2", "g1", "mt"),
]

FULL_CONTROLS = (
    "log_params_z + C(model_family) + l2v_dist_z + mpw_z + src_bpc_z"
)

STARS = {0.001: "***", 0.01: "**", 0.05: "*", 1.0: ""}


def star(p: float) -> str:
    for t, s in STARS.items():
        if p < t:
            return s
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_json(obj: object, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"[cond] Saved → {path}")


def load_cond_scores(results_dir: Path, model: str, cond: str) -> dict:
    """Load per_lang dict from cond_{cond}_scores.json; return {} if absent."""
    p = results_dir / model / f"cond_{cond}_scores.json"
    return _load_json(p).get("per_lang", {}) if p.exists() else {}


def load_ppl_scores(results_dir: Path, model: str) -> dict[str, float]:
    """Return {glottocode: bpc}; {} if absent."""
    p = results_dir / model / "ppl_scores.json"
    if not p.exists():
        return {}
    raw = _load_json(p)
    return {gc: float(v["bpc"]) for gc, v in raw.items()
            if isinstance(v, dict) and "bpc" in v}


def load_lang_meta(meta_path: Path) -> dict:
    """Return {glottocode: {lang_name, iso3, family, corpus}} from meta.json."""
    return _load_json(meta_path).get("per_lang", {}) if meta_path.exists() else {}


def load_l2v_dists(dist_path: Path) -> dict[str, float]:
    """Return {glottocode: float}; NaN where dist == -1.0 (missing)."""
    if not dist_path.exists():
        return {}
    raw = _load_json(dist_path)
    return {gc: (float("nan") if v.get("dist", -1.0) < 0 else float(v["dist"]))
            for gc, v in raw.items()}


def load_mpw(mpw_path: Path) -> dict[str, float]:
    """Return {glottocode: float} morphemes-per-word; NaN if missing."""
    if not mpw_path.exists():
        return {}
    raw = _load_json(mpw_path)
    return {gc: float(v["mpw"]) for gc, v in raw.items() if "mpw" in v}


# ─────────────────────────────────────────────────────────────────────────────
# DataFrame construction
# ─────────────────────────────────────────────────────────────────────────────

def _igt_scores(entry: dict | None, prefix: str, row: dict) -> None:
    """Write IGT metric columns into row dict."""
    s = entry.get("scores", {}) if entry else {}
    for m in IGT_METRICS:
        row[f"{prefix}_{_col(m)}"] = s.get(m, float("nan"))
    for extra in ("stem_f1_bag", "gram_f1_bag", "format_valid"):
        if extra in s:
            row[f"{prefix}_{extra}"] = s[extra]


def _mt_score(entry: dict | None, prefix: str, row: dict) -> None:
    """Write MT chrf column into row dict."""
    s = entry.get("scores", {}) if entry else {}
    row[f"{prefix}_chrf"] = s.get("chrf++", float("nan"))


def build_dataframe(
    results_dir: Path,
    models: list[str],
    lang_meta: dict,
    l2v_dists: dict,
    mpw_stats: dict,
    min_lang_n: int,
    min_igt_mer: float | None,
    max_igt_mer: float | None,
    min_mt_chrf: float | None,
    max_mt_chrf: float | None,
) -> pd.DataFrame:
    rows: list[dict] = []

    for model in models:
        family, params_b = MODEL_META.get(model, ("Unknown", float("nan")))
        log_p = float(np.log2(params_b)) if (params_b > 0 and not np.isnan(params_b)) else float("nan")

        cond: dict[str, dict] = {}
        for c in ["b1", "b2", "g1", "g2", "s1", "s2"]:
            cond[c] = load_cond_scores(results_dir, model, c)

        if not cond["b1"] or not cond["b2"]:
            print(f"[cond] {model}: missing b1 or b2 — skipping")
            continue

        ppl    = load_ppl_scores(results_dir, model)
        common = set(cond["b1"]) & set(cond["b2"])
        n_all  = len(common)

        for gc in sorted(common):
            b1 = cond["b1"][gc]
            b2 = cond["b2"][gc]
            if b1.get("n", 0) < min_lang_n or b2.get("n", 0) < min_lang_n:
                continue

            lm = lang_meta.get(gc, {})
            row: dict = {
                "model":         model,
                "model_family":  family,
                "params_b":      params_b,
                "log_params":    log_p,
                "lang":          gc,
                "lang_name":     b1.get("lang_name") or lm.get("lang_name", gc),
                "family":        b1.get("family")    or lm.get("family", ""),
                "source_corpus": lm.get("corpus", "unknown"),
                "l2v_dist":      l2v_dists.get(gc, float("nan")),
                "mpw":           mpw_stats.get(gc, float("nan")),
                "src_bpc":       ppl.get(gc, float("nan")),
                "n_b1":          b1["n"],
                "n_b2":          b2["n"],
            }

            _igt_scores(b1,                   "b1", row)
            _mt_score  (b2,                   "b2", row)
            _mt_score  (cond["g1"].get(gc),   "g1", row)
            _igt_scores(cond["g2"].get(gc),   "g2", row)
            _mt_score  (cond["s1"].get(gc),   "s1", row)
            _igt_scores(cond["s2"].get(gc),   "s2", row)

            rows.append(row)

        n_kept = sum(1 for r in rows if r["model"] == model)
        print(f"[cond] {model} ({family}, {params_b}B): {n_kept}/{n_all} langs kept")

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Gold deltas: Δ_MT = G1 − S1,  Δ_IGT_{m} = G2_{m} − S2_{m}
    df["delta_mt"] = df["g1_chrf"] - df["s1_chrf"]
    for m in IGT_METRICS:
        c = _col(m)
        df[f"delta_igt_{c}"] = df[f"g2_{c}"] - df[f"s2_{c}"]

    # Relative gold deltas: Δ_rel = (gold − self) / |self| × 100  (percent change)
    # NaN where the self-generated score is zero to avoid division by zero.
    s1 = df["s1_chrf"].abs()
    df["delta_mt_rel"] = np.where(s1 > 0, (df["g1_chrf"] - df["s1_chrf"]) / s1 * 100, float("nan"))
    for m in IGT_METRICS:
        c  = _col(m)
        s2 = df[f"s2_{c}"].abs()
        df[f"delta_igt_{c}_rel"] = np.where(
            s2 > 0, (df[f"g2_{c}"] - df[f"s2_{c}"]) / s2 * 100, float("nan")
        )

    # Headroom-normalised gold-vs-self: fraction of available headroom closed.
    # Both oriented so positive = gold condition helped.
    # MT (ChrF++, ceiling 100): (G1 − S1) / (100 − S1)
    # IGT (MER, floor 0):       (S2 − G2) / S2   ← sign flipped so positive = improvement
    s1_raw = df["s1_chrf"]
    df["headroom_mt"] = np.where(
        (100 - s1_raw) > 1e-6, (df["g1_chrf"] - s1_raw) / (100 - s1_raw), float("nan")
    )
    for m in IGT_METRICS:
        c      = _col(m)
        s2_raw = df[f"s2_{c}"]
        if m == "morpheme_er":
            df[f"headroom_igt_{c}"] = np.where(
                s2_raw > 1e-9, (s2_raw - df[f"g2_{c}"]) / s2_raw, float("nan")
            )
        else:
            df[f"headroom_igt_{c}"] = np.where(
                (100 - s2_raw) > 1e-6, (df[f"g2_{c}"] - s2_raw) / (100 - s2_raw), float("nan")
            )

    # Gold-vs-baseline absolute deltas (positive = gold condition better than no-context baseline)
    # MT: G1 − B2  (ChrF++: higher = better)
    # IGT: B1 − G2 for MER (lower = better), G2 − B1 for higher-is-better metrics
    df["delta_mt_base"] = df["g1_chrf"] - df["b2_chrf"]
    for m in IGT_METRICS:
        c = _col(m)
        if m == "morpheme_er":
            df[f"delta_igt_{c}_base"] = df[f"b1_{c}"] - df[f"g2_{c}"]
        else:
            df[f"delta_igt_{c}_base"] = df[f"g2_{c}"] - df[f"b1_{c}"]

    # Headroom-normalised gold-vs-baseline
    # MT: (G1 − B2) / (100 − B2)
    # IGT: (B1 − G2) / B1 for MER; (G2 − B1) / (100 − B1) for higher-is-better metrics
    b2_raw = df["b2_chrf"]
    df["headroom_mt_base"] = np.where(
        (100 - b2_raw) > 1e-6, (df["g1_chrf"] - b2_raw) / (100 - b2_raw), float("nan")
    )
    for m in IGT_METRICS:
        c      = _col(m)
        b1_raw = df[f"b1_{c}"]
        if m == "morpheme_er":
            df[f"headroom_igt_{c}_base"] = np.where(
                b1_raw > 1e-9, (b1_raw - df[f"g2_{c}"]) / b1_raw, float("nan")
            )
        else:
            df[f"headroom_igt_{c}_base"] = np.where(
                (100 - b1_raw) > 1e-6, (df[f"g2_{c}"] - b1_raw) / (100 - b1_raw), float("nan")
            )

    # Score filters (applied to baseline columns)
    n0 = len(df)
    if min_igt_mer is not None:
        df = df[df["b1_morpheme_er"] >= min_igt_mer]
    if max_igt_mer is not None:
        df = df[df["b1_morpheme_er"] <= max_igt_mer]
    if min_mt_chrf is not None:
        df = df[df["b2_chrf"] >= min_mt_chrf]
    if max_mt_chrf is not None:
        df = df[df["b2_chrf"] <= max_mt_chrf]
    n1 = len(df)
    if n0 != n1:
        print(f"[cond] Score filters: {n0 - n1} rows dropped → {n1} remaining")

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Z-scoring
# ─────────────────────────────────────────────────────────────────────────────

_CONT_PREDS = ["log_params", "l2v_dist", "mpw", "src_bpc"]

_SCORE_COLS: list[str] = (
    [f"b1_{_col(m)}" for m in IGT_METRICS]
    + ["b2_chrf", "g1_chrf", "s1_chrf"]
    + [f"g2_{_col(m)}" for m in IGT_METRICS]
    + [f"s2_{_col(m)}" for m in IGT_METRICS]
    + ["delta_mt"]
    + [f"delta_igt_{_col(m)}"           for m in IGT_METRICS]
    + ["delta_mt_rel"]
    + [f"delta_igt_{_col(m)}_rel"       for m in IGT_METRICS]
    + ["headroom_mt", "delta_mt_base", "headroom_mt_base"]
    + [f"headroom_igt_{_col(m)}"        for m in IGT_METRICS]
    + [f"delta_igt_{_col(m)}_base"      for m in IGT_METRICS]
    + [f"headroom_igt_{_col(m)}_base"   for m in IGT_METRICS]
)


def add_zscores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in _CONT_PREDS + _SCORE_COLS:
        if col not in df.columns:
            continue
        mu = df[col].mean(skipna=True)
        sd = df[col].std(ddof=1, skipna=True)
        df[f"{col}_z"] = (df[col] - mu) / sd if (sd > 0 and not np.isnan(sd)) else 0.0
    return df


# ─────────────────────────────────────────────────────────────────────────────
# OLS
# ─────────────────────────────────────────────────────────────────────────────

def _fit_ols(formula: str, df: pd.DataFrame) -> dict | None:
    """Fit OLS via statsmodels; return result dict (with '_fit' key) or None."""
    try:
        import statsmodels.formula.api as smf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.ols(formula, data=df).fit()
    except Exception as e:
        print(f"[ols] FAILED — {formula[:70]}: {e}")
        return None

    if fit.nobs < 10:
        return None

    try:
        ci = fit.conf_int()
        coefs = {
            name: {
                "coef":  float(fit.params[name]),
                "se":    float(fit.bse[name]),
                "t":     float(fit.tvalues[name]),
                "p":     float(fit.pvalues[name]),
                "ci_lo": float(ci.loc[name, 0]),
                "ci_hi": float(ci.loc[name, 1]),
            }
            for name in fit.params.index
        }
    except Exception as e:
        print(f"[ols] Coef extraction failed: {e}")
        return None

    return {
        "formula": formula,
        "n":       int(fit.nobs),
        "r2":      float(fit.rsquared),
        "r2_adj":  float(fit.rsquared_adj),
        "f_stat":  float(fit.fvalue),
        "f_p":     float(fit.f_pvalue),
        "aic":     float(fit.aic),
        "coefs":   coefs,
        "_fit":    fit,   # kept in memory only, stripped before JSON serialisation
    }


def run_ols(df: pd.DataFrame) -> tuple[dict, dict]:
    """Run all OLS regressions; return (serialisable_results, fitted_models).

    Results keyed by (reg_name, igt_metric, variant).
    For dv_type=="igt": DV varies over IGT metrics, IV is MT chrf.
    For dv_type=="mt" : DV is MT chrf, IV varies over IGT metrics.
    """
    results: dict = {}
    fitted:  dict = {}

    for reg_name, igt_cond, mt_cond, dv_type in REGRESSION_SETUPS:
        mt_col  = f"{mt_cond}_chrf_z"

        for m in IGT_METRICS:
            c       = _col(m)
            igt_col = f"{igt_cond}_{c}_z"

            if dv_type == "igt":
                dv, focal_iv = igt_col, mt_col
            else:
                dv, focal_iv = mt_col, igt_col

            for variant, extra in [
                ("simple", ""),
                ("full",   f" + {FULL_CONTROLS}"),
            ]:
                formula = f"{dv} ~ {focal_iv}{extra}"
                key = (reg_name, m, variant)
                res = _fit_ols(formula, df)
                if res is None:
                    continue
                fitted[key]  = res.pop("_fit")
                results[key] = res

    return results, fitted


# ─────────────────────────────────────────────────────────────────────────────
# Mixed-effects models
# ─────────────────────────────────────────────────────────────────────────────

def run_mixedlm(df: pd.DataFrame) -> dict:
    """Mixed-effects models for focal IGT metric across all 4 directions.

    Random structure (attempted in order):
      1. Language + model as crossed random intercepts (via vc_formula)
      2. Language only (fallback if (1) fails to converge)
    """
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        print("[mixed] statsmodels not available — skipping")
        return {}

    results: dict = {}

    for reg_name, igt_cond, mt_cond, dv_type in REGRESSION_SETUPS:
        mt_col  = f"{mt_cond}_chrf_z"
        igt_col = f"{igt_cond}_{FOCAL_IGT_COL}_z"

        dv, focal_iv = (igt_col, mt_col) if dv_type == "igt" else (mt_col, igt_col)
        formula = f"{dv} ~ {focal_iv} + {FULL_CONTROLS}"

        needed = [dv, focal_iv, "log_params_z", "l2v_dist_z", "mpw_z", "src_bpc_z",
                  "model_family", "source_corpus", "lang", "model"]
        sub = df[[c for c in needed if c in df.columns]].dropna()

        if len(sub) < 20:
            print(f"[mixed] {reg_name}: only {len(sub)} complete rows — skipping")
            continue

        fit = None
        re_used = "none"

        # Try progressively simpler random-effect structures
        for re_struct in ["lang+model+corpus", "lang+model", "lang"]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if re_struct == "lang+model+corpus":
                        md = smf.mixedlm(
                            formula, data=sub,
                            groups=sub["lang"],
                            vc_formula={
                                "model":         "0 + C(model)",
                                "source_corpus": "0 + C(source_corpus)",
                            },
                        )
                    elif re_struct == "lang+model":
                        md = smf.mixedlm(
                            formula, data=sub,
                            groups=sub["lang"],
                            vc_formula={"model": "0 + C(model)"},
                        )
                    else:
                        md = smf.mixedlm(formula, data=sub, groups=sub["lang"])
                    fit = md.fit(reml=True, method="lbfgs")
                re_used = re_struct
                break
            except Exception as exc:
                if re_struct != "lang":
                    print(f"[mixed] {reg_name}: {re_struct} RE failed ({exc}), trying simpler")
                else:
                    print(f"[mixed] {reg_name}: lang-only also failed: {exc}")

        if fit is None:
            continue

        try:
            ci = fit.conf_int()
            coefs = {}
            for name in fit.params.index:
                if name in ("Group Var", "model Var"):
                    continue  # variance components, not fixed effects
                coefs[name] = {
                    "coef":  float(fit.params[name]),
                    "se":    float(fit.bse[name]),
                    "z":     float(fit.tvalues[name]),
                    "p":     float(fit.pvalues[name]),
                    "ci_lo": float(ci.loc[name, 0]),
                    "ci_hi": float(ci.loc[name, 1]),
                }
            # AIC/BIC may be NaN for variance-component models in statsmodels;
            # fall back to computing from log-likelihood directly
            k_params = int(fit.df_modelwithintercept) if hasattr(fit, "df_modelwithintercept") else len(fit.params)
            llf   = float(fit.llf)   if not np.isnan(float(fit.llf))   else float("nan")
            aic   = float(-2 * llf + 2 * k_params) if not np.isnan(llf) else float("nan")
            bic   = float(-2 * llf + np.log(fit.nobs) * k_params) if not np.isnan(llf) else float("nan")

            results[reg_name] = {
                "formula":      formula,
                "dv":           dv,
                "focal_iv":     focal_iv,
                "n":            int(fit.nobs),
                "log_lik":      llf,
                "aic":          aic,
                "bic":          bic,
                "re_structure": re_used,
                "coefs":        coefs,
            }
        except Exception as exc:
            print(f"[mixed] {reg_name}: result extraction failed: {exc}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Sequential OLS (incremental R²)
# ─────────────────────────────────────────────────────────────────────────────

# Ordered predictor steps; "__FOCAL__" is replaced with the actual focal IV.
_SEQ_STEPS: list[tuple[str, str | None]] = [
    ("(intercept only)",  None),
    ("+ focal_iv",        "__FOCAL__"),
    ("+ log_params_z",    "log_params_z"),
    ("+ C(model_family)", "C(model_family)"),
    ("+ l2v_dist_z",      "l2v_dist_z"),
    ("+ mpw_z",           "mpw_z"),
    ("+ src_bpc_z",       "src_bpc_z"),
]


def run_sequential_ols(df: pd.DataFrame) -> dict:
    """Fit nested OLS models, reporting incremental R² for each added predictor.

    For each regression direction models are built cumulatively following
    _SEQ_STEPS. ΔR² is guaranteed non-negative and directly interpretable as
    the unique variance contribution of each predictor (Type-I SS order).
    """
    results: dict = {}

    for reg_name, igt_cond, mt_cond, dv_type in REGRESSION_SETUPS:
        mt_col  = f"{mt_cond}_chrf_z"
        igt_col = f"{igt_cond}_{FOCAL_IGT_COL}_z"
        dv, focal_iv = (igt_col, mt_col) if dv_type == "igt" else (mt_col, igt_col)

        needed = [dv, focal_iv, "log_params_z", "l2v_dist_z", "mpw_z", "src_bpc_z", "model_family"]
        sub = df[[c for c in needed if c in df.columns]].dropna()

        if len(sub) < 10:
            print(f"[seq_ols] {reg_name}: only {len(sub)} rows — skipping")
            continue

        steps = []
        current_terms: list[str] = []
        prev_r2 = 0.0

        for step_label, term in _SEQ_STEPS:
            actual_term = focal_iv if term == "__FOCAL__" else term
            display     = step_label if term != "__FOCAL__" else f"+ {focal_iv}"

            if actual_term is not None:
                current_terms.append(actual_term)

            rhs     = " + ".join(current_terms) if current_terms else "1"
            formula = f"{dv} ~ {rhs}"
            res     = _fit_ols(formula, sub)

            if res is None:
                steps.append({
                    "step": display, "formula": formula,
                    "r2": float("nan"), "r2_adj": float("nan"), "delta_r2": float("nan"),
                })
                continue

            r2    = res["r2"]
            delta = r2 - prev_r2
            steps.append({
                "step":     display,
                "formula":  formula,
                "n":        res["n"],
                "r2":       r2,
                "r2_adj":   res["r2_adj"],
                "delta_r2": delta,
            })
            prev_r2 = r2
            res.pop("_fit", None)

        results[reg_name] = {"dv": dv, "focal_iv": focal_iv, "steps": steps}
        print(f"[seq_ols] {reg_name}: {len(steps)} steps")

    return results


def _print_sequential_ols(results: dict) -> None:
    if not results:
        return
    print(f"\n{'='*72}")
    print("SEQUENTIAL OLS — incremental R²  (Type-I entry order)")
    print(f"{'='*72}")
    for reg_name, res in results.items():
        print(f"\n  {reg_name}  DV={res['dv']}  focal_IV={res['focal_iv']}")
        print(f"  {'Step':<32}  {'R²':>7}  {'ΔR²':>8}  {'R²_adj':>7}")
        print(f"  {'-'*32}  {'-'*7}  {'-'*8}  {'-'*7}")
        for s in res["steps"]:
            r2    = f"{s['r2']:>7.4f}"       if not np.isnan(s["r2"])       else f"{'—':>7}"
            dr2   = f"{s['delta_r2']:>+8.4f}" if not np.isnan(s["delta_r2"]) else f"{'—':>8}"
            r2adj = f"{s['r2_adj']:>7.4f}"   if not np.isnan(s["r2_adj"])   else f"{'—':>7}"
            print(f"  {s['step']:<32}  {r2}  {dr2}  {r2adj}")


# ─────────────────────────────────────────────────────────────────────────────
# Gold-delta analysis
# ─────────────────────────────────────────────────────────────────────────────

def run_delta_analysis(df: pd.DataFrame) -> dict:
    """3a: deltas as DVs (what predicts gold benefit?).
       3b: deltas as IVs in the main IGT~MT model.
    """
    results: dict = {}

    # 3a — delta as DV
    for delta_col, label in [
        ("delta_mt_z",                      "delta_mt (g1−s1)"),
        (f"delta_igt_{FOCAL_IGT_COL}_z",    f"delta_igt_{FOCAL_IGT} (g2−s2)"),
    ]:
        if delta_col not in df.columns:
            continue
        formula = f"{delta_col} ~ {FULL_CONTROLS}"
        res = _fit_ols(formula, df)
        if res is not None:
            res.pop("_fit", None)
            results[f"delta_as_dv/{label}"] = res

    # 3b — delta as IV, added to the B1~B2 and B2~B1 full models
    b1_mer = f"b1_{FOCAL_IGT_COL}_z"
    b2_chrf = "b2_chrf_z"

    for dv, focal_iv, extra_iv, label in [
        (b1_mer,  b2_chrf, "delta_mt_z",                   "B1~B2 + Δ_MT as IV"),
        (b2_chrf, b1_mer,  f"delta_igt_{FOCAL_IGT_COL}_z", "B2~B1 + Δ_IGT as IV"),
    ]:
        if extra_iv not in df.columns:
            continue
        formula = f"{dv} ~ {focal_iv} + {extra_iv} + {FULL_CONTROLS}"
        res = _fit_ols(formula, df)
        if res is not None:
            res.pop("_fit", None)
            results[f"delta_as_iv/{label}"] = res

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Collinearity
# ─────────────────────────────────────────────────────────────────────────────

def compute_collinearity(df: pd.DataFrame) -> dict:
    """VIF and Pearson correlation for the predictor set used in 'full' models.

    Note: source_corpus is nested within language (each language has one corpus),
    so its VIF should be interpreted alongside the language random intercept in
    mixed models — these predictors are not truly independent.
    """
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        import statsmodels.api as sm
    except ImportError:
        print("[coll] statsmodels not available — skipping collinearity")
        return {}

    cont_cols = ["log_params", "l2v_dist", "mpw", "src_bpc"]
    cat_df    = pd.get_dummies(
        df[["model_family"]], drop_first=True, dtype=float
    )
    sub = df[cont_cols].join(cat_df).dropna()

    if len(sub) < 10:
        return {}

    sub_c = sm.add_constant(sub)

    vif: dict[str, float] = {}
    for i, col in enumerate(sub_c.columns):
        if col == "const":
            continue
        try:
            vif[col] = float(variance_inflation_factor(sub_c.values.astype(float), i))
        except Exception:
            vif[col] = float("nan")

    # Pearson correlation on continuous + dummies (no constant)
    corr_df = sub.corr()

    return {
        "vif":         vif,
        "correlation": corr_df.to_dict(),
        "note": (
            "source_corpus is treated as a random effect in mixed models "
            "and excluded from the fixed-effect OLS controls here."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

_TOP_N_FAMILIES = 15


def _family_palette(df: pd.DataFrame) -> tuple[list[str], dict[str, tuple]]:
    counts   = df["family"].value_counts()
    top_fams = counts.index[:_TOP_N_FAMILIES].tolist()
    cmap     = matplotlib.colormaps.get_cmap("tab20").resampled(_TOP_N_FAMILIES)
    colors: dict[str, tuple] = {fam: cmap(i) for i, fam in enumerate(top_fams)}
    colors["Other"] = (0.65, 0.65, 0.65, 0.5)
    return top_fams, colors


def _scatter_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: Path,
    top_fams: list[str],
    fam_colors: dict,
) -> None:
    sub = df[[x_col, y_col, "family"]].dropna()
    if sub.empty:
        print(f"[plot] {out_path.name}: no data, skipping")
        return

    fig, ax = plt.subplots(figsize=(7, 5))

    for fam, grp in sub.groupby("family"):
        color = fam_colors.get(fam, fam_colors["Other"])
        label = fam if fam in top_fams else "_nolegend_"
        ax.scatter(
            grp[x_col], grp[y_col],
            color=color, label=label,
            alpha=0.55, s=18, linewidths=0,
        )

    x = sub[x_col].values
    y = sub[y_col].values
    m_slope, b_int = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 200)
    ax.plot(xs, m_slope * xs + b_int, color="black", lw=1.5, ls="--", label="OLS fit")

    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    ax.text(0.97, 0.05, f"R² = {r2:.3f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9)

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.25)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=7, loc="upper left",
              ncol=2, framealpha=0.7, markerscale=1.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] Saved → {out_path}")


def plot_scatters(df: pd.DataFrame, odir: Path) -> None:
    top_fams, fam_colors = _family_palette(df)

    configs = [
        # (x_col,           y_col,            xlabel,                    ylabel,               title,                          fname)
        ("b2_chrf",         "b1_morpheme_er",  "MT ChrF++ (B2 baseline)", "IGT MER (B1)",       "IGT ~ MT  [baseline]",         "scatter_igt_vs_mt.pdf"),
        ("b1_morpheme_er",  "b2_chrf",         "IGT MER (B1 baseline)",   "MT ChrF++ (B2)",     "MT ~ IGT  [baseline]",         "scatter_mt_vs_igt.pdf"),
        ("g1_chrf",         "g2_morpheme_er",  "MT ChrF++ (G1 gold)",     "IGT MER (G2)",       "IGT ~ MT  [gold conditions]",  "scatter_gold_igt_vs_mt.pdf"),
        ("g2_morpheme_er",  "g1_chrf",         "IGT MER (G2 gold)",       "MT ChrF++ (G1)",     "MT ~ IGT  [gold conditions]",  "scatter_gold_mt_vs_igt.pdf"),
    ]

    for x_col, y_col, xlabel, ylabel, title, fname in configs:
        _scatter_plot(df, x_col, y_col, xlabel, ylabel, title,
                      odir / fname, top_fams, fam_colors)


def plot_collinearity(coll: dict, odir: Path) -> None:
    if not coll:
        return

    # VIF bar chart
    if "vif" in coll and coll["vif"]:
        vif     = coll["vif"]
        feats   = list(vif.keys())
        vals    = [vif[f] if not np.isnan(vif[f]) else 0.0 for f in feats]

        fig, ax = plt.subplots(figsize=(max(6, len(feats) * 0.65), 4))
        ax.bar(range(len(feats)), vals, color="steelblue", edgecolor="white", lw=0.5)
        ax.axhline(5,  color="orange", ls="--", lw=1.2, label="VIF = 5")
        ax.axhline(10, color="red",    ls="--", lw=1.2, label="VIF = 10")
        ax.set_xticks(range(len(feats)))
        ax.set_xticklabels(feats, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("VIF", fontsize=11)
        ax.set_title("Variance Inflation Factors (predictor collinearity)", fontsize=10)
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(odir / "vif_plot.pdf")
        plt.close(fig)
        print(f"[plot] Saved → {odir / 'vif_plot.pdf'}")

    # Correlation heatmap
    if "correlation" in coll and coll["correlation"]:
        corr_df = pd.DataFrame(coll["correlation"])
        if corr_df.empty:
            return
        n = len(corr_df)
        fig, ax = plt.subplots(figsize=(max(5, n * 0.7), max(4, n * 0.65)))
        im = ax.imshow(corr_df.values.astype(float), cmap="RdBu_r", vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(corr_df.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(corr_df.index, fontsize=8)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{corr_df.iloc[i, j]:.2f}",
                        ha="center", va="center", fontsize=7)
        ax.set_title("Predictor Correlation Matrix", fontsize=10)
        fig.tight_layout()
        fig.savefig(odir / "corr_heatmap.pdf")
        plt.close(fig)
        print(f"[plot] Saved → {odir / 'corr_heatmap.pdf'}")


# ─────────────────────────────────────────────────────────────────────────────
# Summary tables
# ─────────────────────────────────────────────────────────────────────────────

def build_ols_summary_table(results: dict) -> pd.DataFrame:
    rows = []
    for (reg_name, metric, variant), res in results.items():
        for pred_name, c in res["coefs"].items():
            rows.append({
                "direction":   reg_name,
                "igt_metric":  metric,
                "variant":     variant,
                "predictor":   pred_name,
                "n":           res["n"],
                "r2":          res["r2"],
                "r2_adj":      res["r2_adj"],
                "beta":        c["coef"],
                "se":          c["se"],
                "t":           c["t"],
                "p":           c["p"],
                "ci_lo":       c["ci_lo"],
                "ci_hi":       c["ci_hi"],
                "sig":         star(c["p"]),
            })
    return pd.DataFrame(rows)


def _print_focal_ols(results: dict) -> None:
    print(f"\n{'='*72}")
    print(f"FOCAL OLS — IGT metric: {FOCAL_IGT}  |  MT metric: chrf++")
    print(f"All predictors z-scored. β = SDs change in DV per SD change in predictor.")
    print(f"{'='*72}")

    for reg_name, igt_cond, mt_cond, dv_type in REGRESSION_SETUPS:
        for variant in ("simple", "full"):
            key = (reg_name, FOCAL_IGT, variant)
            res = results.get(key)
            if res is None:
                continue
            print(f"\n  {reg_name} [{variant}]  n={res['n']}  R²={res['r2']:.3f}"
                  f"  R²adj={res['r2_adj']:.3f}  F-p={res['f_p']:.4g}")
            print(f"  {'Predictor':<42}  {'β':>7}  {'SE':>6}  {'95% CI':>20}  {'p':>8}")
            print(f"  {'-'*42}  {'-'*7}  {'-'*6}  {'-'*20}  {'-'*8}")
            for name, c in res["coefs"].items():
                ci = f"[{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}]"
                sig = star(c["p"])
                print(f"  {name:<42}  {c['coef']:>+7.3f}  {c['se']:>6.3f}"
                      f"  {ci:>20}  {c['p']:>8.4f}{sig}")


def _print_all_metrics_overview(results: dict) -> None:
    """MT coefficient across all IGT metrics for baseline full models."""
    print(f"\n{'='*72}")
    print("OVERVIEW — focal IV coefficient across all IGT metrics (full models)")
    print(f"{'='*72}")

    for reg_name, igt_cond, mt_cond, dv_type in REGRESSION_SETUPS:
        if dv_type == "igt":
            iv_col = f"{mt_cond}_chrf_z"
            label  = f"MT ChrF++ ({mt_cond.upper()})"
        else:
            iv_col = None  # will look up per metric below
            label  = "IGT metric (varies)"

        print(f"\n  Direction: {reg_name}  |  IV type: {label}")
        print(f"  {'IGT metric':<20}  {'β (focal IV)':>13}  {'p':>9}  {'R²':>6}")
        print(f"  {'-'*20}  {'-'*13}  {'-'*9}  {'-'*6}")

        for m in IGT_METRICS:
            c   = _col(m)
            key = (reg_name, m, "full")
            res = results.get(key)
            if res is None:
                continue

            if dv_type == "igt":
                focal_coef = res["coefs"].get(iv_col)
            else:
                focal_coef = res["coefs"].get(f"{igt_cond}_{c}_z")

            if focal_coef is None:
                continue
            sig = star(focal_coef["p"])
            print(f"  {m:<20}  {focal_coef['coef']:>+13.3f}  "
                  f"{focal_coef['p']:>9.4f}{sig:<3}  {res['r2']:>6.3f}")


def _print_mixed(results: dict) -> None:
    if not results:
        return
    print(f"\n{'='*72}")
    print("MIXED-EFFECTS RESULTS (focal metric, REML)")
    print(f"{'='*72}")
    for reg_name, res in results.items():
        print(f"\n  {reg_name}  RE={res['re_structure']}  n={res['n']}"
              f"  AIC={res['aic']:.1f}  BIC={res['bic']:.1f}")
        print(f"  {'Predictor':<42}  {'β':>7}  {'SE':>6}  {'z':>6}  {'p':>8}")
        print(f"  {'-'*42}  {'-'*7}  {'-'*6}  {'-'*6}  {'-'*8}")
        for name, c in res["coefs"].items():
            sig = star(c["p"])
            print(f"  {name:<42}  {c['coef']:>+7.3f}  {c['se']:>6.3f}"
                  f"  {c['z']:>+6.2f}  {c['p']:>8.4f}{sig}")


def _print_delta(results: dict) -> None:
    if not results:
        return
    print(f"\n{'='*72}")
    print("GOLD-DELTA ANALYSIS")
    print(f"{'='*72}")
    for label, res in results.items():
        print(f"\n  {label}  n={res['n']}  R²={res['r2']:.3f}  R²adj={res['r2_adj']:.3f}")
        print(f"  {'Predictor':<42}  {'β':>7}  {'p':>8}")
        print(f"  {'-'*42}  {'-'*7}  {'-'*8}")
        for name, c in res["coefs"].items():
            sig = star(c["p"])
            print(f"  {name:<42}  {c['coef']:>+7.3f}  {c['p']:>8.4f}{sig}")


def run_bpc_mer_analysis(df: pd.DataFrame) -> dict:
    """Regress B1 MER on BPC (model perplexity on source text), overall and per model.

    BPC is a proxy for how surprised the model is by the source language;
    higher BPC → lower morpheme recognition → expected positive β on MER.
    """
    results: dict = {}
    dv = "b1_morpheme_er_z"
    iv = "src_bpc_z"

    if dv not in df.columns or iv not in df.columns:
        print("[bpc] Missing columns — skipping")
        return results

    # Pooled across all models
    for variant, formula in [
        ("simple", f"{dv} ~ {iv}"),
        ("full",   f"{dv} ~ {iv} + {FULL_CONTROLS}"),
    ]:
        res = _fit_ols(formula, df)
        if res is not None:
            res.pop("_fit", None)
            results[f"overall/{variant}"] = res

    # Per model (simple only — too few predictors per model for full controls)
    formula_simple = f"{dv} ~ {iv}"
    for model, sub in df.groupby("model"):
        sub_clean = sub[[dv, iv]].dropna()
        if len(sub_clean) < 10:
            continue
        res = _fit_ols(formula_simple, sub_clean)
        if res is not None:
            res.pop("_fit", None)
            results[f"per_model/{model}"] = res

    return results


def _print_bpc_mer(results: dict) -> None:
    if not results:
        return
    print(f"\n{'='*72}")
    print(f"BPC → IGT MER  (DV = b1_morpheme_er_z,  IV = src_bpc_z)")
    print(f"{'='*72}")
    for label, res in results.items():
        iv_coef = res["coefs"].get("src_bpc_z")
        if iv_coef is None:
            continue
        sig = star(iv_coef["p"])
        ci  = f"[{iv_coef['ci_lo']:+.3f}, {iv_coef['ci_hi']:+.3f}]"
        print(f"  {label:<45}  n={res['n']:>4}  R²={res['r2']:.3f}"
              f"  β={iv_coef['coef']:+.3f}  SE={iv_coef['se']:.3f}"
              f"  p={iv_coef['p']:.4f}{sig}  {ci}")


# ─────────────────────────────────────────────────────────────────────────────
# Within-corpus robustness check
# ─────────────────────────────────────────────────────────────────────────────

def run_within_corpus_check(df: pd.DataFrame) -> dict:
    """Re-run both delta analyses restricted to the single largest source corpus.

    If Δ_MT and Δ_IGT signs survive within one corpus they cannot be driven by
    corpus composition differences.
    """
    if "source_corpus" not in df.columns:
        return {}

    counts = df["source_corpus"].value_counts()
    if counts.empty:
        return {}

    largest = counts.index[0]
    sub = df[df["source_corpus"] == largest].copy()
    n_corpus = int(len(sub))
    n_total  = int(len(df))
    print(f"[corpus] Largest corpus: '{largest}'  {n_corpus}/{n_total} rows")

    results: dict = {"corpus": largest, "n": n_corpus, "n_total": n_total}

    # Mean raw deltas within corpus
    for col in ("delta_mt", f"delta_igt_{FOCAL_IGT_COL}"):
        if col in sub.columns:
            results[f"mean_{col}"] = float(sub[col].mean(skipna=True))

    # Re-z-score within the subset so controls are properly scaled, then re-run
    sub_z = add_zscores(sub)
    results["delta_analysis"] = run_delta_analysis(sub_z)

    return results


def _print_within_corpus(results: dict) -> None:
    if not results:
        return
    print(f"\n{'='*72}")
    print(f"WITHIN-CORPUS CHECK  corpus='{results.get('corpus', '?')}'  "
          f"n={results.get('n', '?')}/{results.get('n_total', '?')}")
    print(f"{'='*72}")
    for col, label in [
        ("mean_delta_mt",                    "Mean Δ_MT  (G1−S1)"),
        (f"mean_delta_igt_{FOCAL_IGT_COL}", f"Mean Δ_IGT_{FOCAL_IGT}  (G2−S2)"),
    ]:
        val = results.get(col)
        if val is not None:
            print(f"  {label}: {val:+.4f}")
    if results.get("delta_analysis"):
        print()
        _print_delta(results["delta_analysis"])


# ─────────────────────────────────────────────────────────────────────────────
# Delta plots
# ─────────────────────────────────────────────────────────────────────────────

def _plot_delta_vs_bpc(
    df: pd.DataFrame,
    delta_col: str,
    ylabel: str,
    title: str,
    ax,
    top_fams: list[str],
    fam_colors: dict,
) -> None:
    """Scatter of BPC (x) vs a delta column (y) with OLS fit, drawn onto `ax`."""
    sub = df[["src_bpc", delta_col, "family"]].dropna()
    if sub.empty:
        return

    for fam, grp in sub.groupby("family"):
        color = fam_colors.get(fam, fam_colors["Other"])
        label = fam if fam in top_fams else "_nolegend_"
        ax.scatter(grp["src_bpc"], grp[delta_col], color=color, label=label,
                   alpha=0.6, s=18, linewidths=0)

    x = sub["src_bpc"].values
    y = sub[delta_col].values
    m_slope, b_int = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 200)
    ax.plot(xs, m_slope * xs + b_int, color="black", lw=1.5, ls="--", label="OLS fit")

    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    ax.text(0.97, 0.05, f"R² = {r2:.3f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9)
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("BPC (source perplexity)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.25)


def _emit_delta_plots(
    df: pd.DataFrame,
    odir: Path,
    configs: list[tuple[str, str, str, str]],
    combined_fname: str,
    top_fams: list[str],
    fam_colors: dict,
) -> None:
    """Emit individual PDFs for each config entry, then a combined side-by-side PDF."""
    for col, ylabel, title, fname in configs:
        fig, ax = plt.subplots(figsize=(7, 5))
        _plot_delta_vs_bpc(df, col, ylabel, title, ax, top_fams, fam_colors)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, fontsize=7, loc="upper left",
                  ncol=2, framealpha=0.7, markerscale=1.4)
        fig.tight_layout()
        fig.savefig(odir / fname)
        plt.close(fig)
        print(f"[plot] Saved → {odir / fname}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (col, ylabel, title, _) in zip(axes, configs):
        _plot_delta_vs_bpc(df, col, ylabel, title, ax, top_fams, fam_colors)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, loc="lower center",
               ncol=min(len(top_fams) + 1, 8), framealpha=0.7, markerscale=1.4,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(odir / combined_fname, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved → {odir / combined_fname}")


def plot_deltas(df: pd.DataFrame, odir: Path) -> None:
    """Absolute and relative delta plots vs BPC; individual PDFs + combined pair."""
    top_fams, fam_colors = _family_palette(df)
    igt_col     = f"delta_igt_{FOCAL_IGT_COL}"
    igt_col_rel = f"delta_igt_{FOCAL_IGT_COL}_rel"

    abs_configs = [
        ("delta_mt", "Δ ChrF++ MT (G1 − S1)",    "MT gold benefit vs source difficulty",          "delta_mt.pdf"),
        (igt_col,    "Δ MER IGT (G2 − S2)",        "IGT gold benefit vs source difficulty",         "delta_igt_mer.pdf"),
    ]
    rel_configs = [
        ("delta_mt_rel", "Δ ChrF++ MT (% change)", "MT relative gold benefit vs source difficulty",  "delta_mt_rel.pdf"),
        (igt_col_rel,    "Δ MER IGT (% change)",    "IGT relative gold benefit vs source difficulty", "delta_igt_mer_rel.pdf"),
    ]

    _emit_delta_plots(df, odir, abs_configs, "delta_combined.pdf",     top_fams, fam_colors)
    _emit_delta_plots(df, odir, rel_configs, "delta_combined_rel.pdf", top_fams, fam_colors)


# ─────────────────────────────────────────────────────────────────────────────
# Condition score table
# ─────────────────────────────────────────────────────────────────────────────

# Columns: (display_label, dataframe_column)
_COND_METRICS: list[tuple[str, str]] = [
    ("B1_MER",  "b1_morpheme_er"),
    ("S2_MER",  "s2_morpheme_er"),
    ("G2_MER",  "g2_morpheme_er"),
    ("B2_ChrF", "b2_chrf"),
    ("S1_ChrF", "s1_chrf"),
    ("G1_ChrF", "g1_chrf"),
]


def build_condition_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-model mean scores for MER and ChrF++ across all six conditions.

    Rows = models + AVERAGE; columns = condition metrics.
    Lower MER is better; higher ChrF++ is better.
    """
    rows = []
    for model, sub in df.groupby("model"):
        row: dict = {"model": model}
        for label, col in _COND_METRICS:
            row[label] = float(sub[col].mean(skipna=True)) if col in sub else float("nan")
        rows.append(row)

    avg: dict = {"model": "AVERAGE"}
    for label, col in _COND_METRICS:
        avg[label] = float(df[col].mean(skipna=True)) if col in df else float("nan")
    rows.append(avg)

    tbl = pd.DataFrame(rows).set_index("model")
    return tbl


def _print_condition_table(tbl: pd.DataFrame) -> None:
    cols = list(tbl.columns)
    print(f"\n{'='*72}")
    print("CONDITION SCORE TABLE  (per-model means; MER: lower=better, ChrF++: higher=better)")
    print(f"{'='*72}")
    header = f"  {'Model':<38}" + "".join(f"  {c:>9}" for c in cols)
    print(header)
    print(f"  {'-'*38}" + "".join(f"  {'-'*9}" for _ in cols))
    for model, row in tbl.iterrows():
        sep = "  " + "─" * (38 + (9 + 2) * len(cols)) if model == "AVERAGE" else ""
        if sep:
            print(sep)
        vals = "".join(
            f"  {row[c]:>9.2f}" if not np.isnan(row[c]) else f"  {'—':>9}"
            for c in cols
        )
        print(f"  {model:<38}{vals}")


# ─────────────────────────────────────────────────────────────────────────────
# Headroom-normalised delta analysis
# ─────────────────────────────────────────────────────────────────────────────

def run_headroom_analysis(df: pd.DataFrame) -> dict:
    """OLS of headroom-normalised gold benefits ~ FULL_CONTROLS.

    Four DVs:
      headroom_mt              (G1−S1)/(100−S1)  gold-vs-self MT
      headroom_igt_{focal}     (S2−G2)/S2        gold-vs-self IGT
      headroom_mt_base         (G1−B2)/(100−B2)  gold-vs-baseline MT
      headroom_igt_{focal}_base (B1−G2)/B1       gold-vs-baseline IGT
    """
    results: dict = {}
    dvs = [
        (f"headroom_mt_z",                         "headroom_mt [gold-vs-self MT]"),
        (f"headroom_igt_{FOCAL_IGT_COL}_z",        f"headroom_igt_{FOCAL_IGT} [gold-vs-self IGT]"),
        (f"headroom_mt_base_z",                    "headroom_mt_base [gold-vs-baseline MT]"),
        (f"headroom_igt_{FOCAL_IGT_COL}_base_z",   f"headroom_igt_{FOCAL_IGT}_base [gold-vs-baseline IGT]"),
    ]
    for col, label in dvs:
        if col not in df.columns:
            continue
        res = _fit_ols(f"{col} ~ {FULL_CONTROLS}", df)
        if res is not None:
            res.pop("_fit", None)
            results[label] = res
    return results


def _print_headroom_ols(results: dict) -> None:
    if not results:
        return
    print(f"\n{'='*72}")
    print("HEADROOM-NORMALISED DELTA ANALYSIS  (DV ~ FULL_CONTROLS)")
    print(f"{'='*72}")
    for label, res in results.items():
        print(f"\n  {label}  n={res['n']}  R²={res['r2']:.3f}  R²adj={res['r2_adj']:.3f}")
        print(f"  {'Predictor':<42}  {'β':>7}  {'SE':>6}  {'p':>8}")
        print(f"  {'-'*42}  {'-'*7}  {'-'*6}  {'-'*8}")
        for name, c in res["coefs"].items():
            sig = star(c["p"])
            print(f"  {name:<42}  {c['coef']:>+7.3f}  {c['se']:>6.3f}  {c['p']:>8.4f}{sig}")


def plot_headroom(df: pd.DataFrame, odir: Path) -> None:
    """Six headroom/gold-vs-baseline plots: individual PDFs + three combined PDFs."""
    top_fams, fam_colors = _family_palette(df)
    igt_hr     = f"headroom_igt_{FOCAL_IGT_COL}"
    igt_hr_b   = f"headroom_igt_{FOCAL_IGT_COL}_base"
    igt_abs_b  = f"delta_igt_{FOCAL_IGT_COL}_base"

    # Gold-vs-self headroom
    _emit_delta_plots(df, odir, [
        ("headroom_mt",  "Headroom closed: MT (G1−S1)/(100−S1)",  "MT gold-vs-self headroom vs source difficulty",   "headroom_mt.pdf"),
        (igt_hr,         f"Headroom closed: IGT (S2−G2)/S2",       "IGT gold-vs-self headroom vs source difficulty",  "headroom_igt.pdf"),
    ], "headroom_combined.pdf", top_fams, fam_colors)

    # Gold-vs-baseline: absolute deltas
    _emit_delta_plots(df, odir, [
        ("delta_mt_base",  "Δ ChrF++ MT (G1 − B2)",  "MT: gold gloss vs no-context baseline",   "delta_mt_base.pdf"),
        (igt_abs_b,        "Δ MER IGT (B1 − G2)",     "IGT: gold trans vs no-context baseline",  "delta_igt_base.pdf"),
    ], "delta_combined_base.pdf", top_fams, fam_colors)

    # Gold-vs-baseline: headroom-normalised
    _emit_delta_plots(df, odir, [
        ("headroom_mt_base",  "Headroom closed: MT (G1−B2)/(100−B2)",  "MT gold-vs-baseline headroom vs source difficulty",   "headroom_mt_base.pdf"),
        (igt_hr_b,            f"Headroom closed: IGT (B1−G2)/B1",       "IGT gold-vs-baseline headroom vs source difficulty",  "headroom_igt_base.pdf"),
    ], "headroom_combined_base.pdf", top_fams, fam_colors)


def _print_vif(coll: dict) -> None:
    if not coll or "vif" not in coll:
        return
    print(f"\n{'='*72}")
    print("COLLINEARITY — Variance Inflation Factors")
    if "note" in coll:
        print(f"  Note: {coll['note']}")
    print(f"{'='*72}")
    print(f"  {'Predictor':<35}  {'VIF':>8}")
    print(f"  {'-'*35}  {'-'*8}")
    for feat, v in coll["vif"].items():
        flag = "  *** HIGH" if v > 10 else ("  * elevated" if v > 5 else "")
        print(f"  {feat:<35}  {v:>8.2f}{flag}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Condition-based OLS + mixed-effects analysis of IGT and MT scores."
    )
    p.add_argument("--results_dir", default="results/bench",
                   help="Root directory of model result folders")
    p.add_argument("--output_dir",  default="polygloss_bench/analysis",
                   help="Directory for plots, CSVs, and JSON output")
    p.add_argument("--meta",        default="polygloss_bench/data/meta.json",
                   help="Path to meta.json (language metadata)")
    p.add_argument("--l2v_dists",   default="polygloss_bench/data/l2v_distances.json",
                   help="Path to l2v_distances.json (lang2vec distances)")
    p.add_argument("--mpw",         default="polygloss_bench/data/mpw.json",
                   help="Path to mpw.json (morphemes-per-word per language)")
    p.add_argument("--models",      nargs="+", default=None,
                   help="Whitelist of model names (default: all with B1+B2 condition files)")
    p.add_argument("--min_lang_n",  type=int,   default=5,
                   help="Minimum examples per language to include a row (default: 5)")
    p.add_argument("--dataframe_only", action="store_true",
                   help="Build and save the dataframe then exit (skip OLS, mixed, plots)")
    p.add_argument("--min_igt_mer", type=float, default=None,
                   help="Keep rows where B1 morpheme_er >= this value")
    p.add_argument("--max_igt_mer", type=float, default=None,
                   help="Keep rows where B1 morpheme_er <= this value")
    p.add_argument("--min_mt_chrf", type=float, default=None,
                   help="Keep rows where B2 ChrF++ >= this value")
    p.add_argument("--max_mt_chrf", type=float, default=None,
                   help="Keep rows where B2 ChrF++ <= this value")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    rdir = Path(args.results_dir)
    odir = Path(args.output_dir)
    odir.mkdir(parents=True, exist_ok=True)

    lang_meta  = load_lang_meta(Path(args.meta))
    l2v_dists  = load_l2v_dists(Path(args.l2v_dists))
    mpw_stats  = load_mpw(Path(args.mpw))
    print(f"[cond] lang_meta: {len(lang_meta)} entries, "
          f"l2v_dists: {len(l2v_dists)} entries, "
          f"mpw: {len(mpw_stats)} entries")

    # Discover models: in MODEL_META AND have at least cond_b1 + cond_b2
    available = sorted(
        p.name for p in rdir.iterdir()
        if p.is_dir()
        and p.name in MODEL_META
        and (p / "cond_b1_scores.json").exists()
        and (p / "cond_b2_scores.json").exists()
    )

    if args.models:
        models  = [m for m in args.models if m in available]
        missing = [m for m in args.models if m not in available]
        if missing:
            print(f"[cond] Not found or missing B1/B2: {missing}")
    else:
        models = available

    if not models:
        print("[cond] No models found. Check results_dir and condition files.")
        return

    models = sort_models(models)
    print(f"[cond] {len(models)} models: {models}")

    # ── Build dataframe ───────────────────────────────────────────────────────
    df = build_dataframe(
        rdir, models, lang_meta, l2v_dists, mpw_stats,
        args.min_lang_n,
        args.min_igt_mer, args.max_igt_mer,
        args.min_mt_chrf, args.max_mt_chrf,
    )

    if df.empty:
        print("[cond] Empty dataframe — nothing to analyse.")
        return

    print(f"[cond] Dataframe: {len(df)} rows × {len(df.columns)} columns")

    df = add_zscores(df)

    df.to_csv(odir / "dataframe.csv", index=False)
    print(f"[cond] Saved → {odir / 'dataframe.csv'}")
    # Fatal on purpose: the analyses read the parquet and silently fall back to
    # an older copy if it is absent, so swallowing this error would leave every
    # downstream result computed on stale data.
    df.to_parquet(odir / "dataframe.parquet", index=False)
    print(f"[cond] Saved → {odir / 'dataframe.parquet'}")

    if args.dataframe_only:
        return

    # ── OLS ──────────────────────────────────────────────────────────────────
    print("\n[cond] Running OLS regressions …")
    ols_results, fitted = run_ols(df)
    print(f"[cond] {len(ols_results)} OLS models fitted")

    ser_ols = {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in ols_results.items()}
    _save_json(ser_ols, odir / "ols_results.json")

    summary_df = build_ols_summary_table(ols_results)
    summary_df.to_csv(odir / "ols_summary_table.csv", index=False)
    print(f"[cond] Saved → {odir / 'ols_summary_table.csv'}")

    # ── Mixed effects ─────────────────────────────────────────────────────────
    print("\n[cond] Running mixed-effects models …")
    mixed_results = run_mixedlm(df)
    _save_json(mixed_results, odir / "mixed_results.json")

    # ── Sequential OLS (incremental R²) ──────────────────────────────────────
    print("\n[cond] Running sequential OLS …")
    seq_ols_results = run_sequential_ols(df)
    _save_json(seq_ols_results, odir / "seq_ols_results.json")

    # ── Gold-delta analysis ───────────────────────────────────────────────────
    print("\n[cond] Running gold-delta analysis …")
    delta_results = run_delta_analysis(df)
    _save_json(delta_results, odir / "delta_results.json")

    # ── BPC → MER analysis ────────────────────────────────────────────────────
    print("\n[cond] Running BPC → MER analysis …")
    bpc_results = run_bpc_mer_analysis(df)
    _save_json(bpc_results, odir / "bpc_mer_results.json")

    # ── Collinearity ──────────────────────────────────────────────────────────
    print("\n[cond] Computing collinearity metrics …")
    coll = compute_collinearity(df)
    _save_json(coll, odir / "collinearity.json")

    # ── Within-corpus robustness check ───────────────────────────────────────
    print("\n[cond] Running within-corpus check …")
    corpus_results = run_within_corpus_check(df)
    _save_json(corpus_results, odir / "within_corpus_results.json")

    # ── Condition score table ─────────────────────────────────────────────────
    cond_table = build_condition_table(df)
    cond_table.to_csv(odir / "condition_scores.csv")
    print(f"[cond] Saved → {odir / 'condition_scores.csv'}")

    # ── Headroom analysis ─────────────────────────────────────────────────────
    print("\n[cond] Running headroom-normalised delta analysis …")
    headroom_results = run_headroom_analysis(df)
    _save_json(headroom_results, odir / "headroom_results.json")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\n[cond] Generating plots …")
    plot_scatters(df, odir)
    plot_deltas(df, odir)
    plot_headroom(df, odir)
    plot_collinearity(coll, odir)

    # ── Print summaries ───────────────────────────────────────────────────────
    _print_focal_ols(ols_results)
    _print_all_metrics_overview(ols_results)
    _print_mixed(mixed_results)
    _print_sequential_ols(seq_ols_results)
    _print_delta(delta_results)
    _print_within_corpus(corpus_results)
    _print_bpc_mer(bpc_results)
    _print_headroom_ols(headroom_results)
    _print_condition_table(cond_table)
    _print_vif(coll)

    print(f"\n[cond] Done. Outputs in {odir}/")


if __name__ == "__main__":
    main()
