"""
polygloss_bench/new_analysis/rebuttal.py — two reviewer-facing robustness
checks for the RQ1/RQ2/RQ3 headline findings.

  Section A  ChrF++ <-> COMET agreement on a high-resource language subset
  Section B  RQ1 headline coupling + E4 MT self-penalty, ChrF++ vs COMET,
             same (models, langs) subset
  Section C  Full RQ1/RQ2/RQ3 pipelines rerun with every Qwen model dropped
  Section D  RQ1 headline coupling (E3), stratified by language family —
             full model/language set, before and with the M3 controls
             (minus family itself, since stratifying on it makes it constant
             within each subsample)

This file does not fork rq1.py/rq2.py/rq3.py — every one of their analysis
functions already takes `df`/`sub`/`models`/`all_cells` as a parameter rather
than reading global state, so Section C is a thin driver that imports and
reruns them on a filtered model list. The one exception is rq1.py's
`e3_residual_correlation`, which hardcodes its two score columns via
module-level constants (IGT_COL/MT_COL) rather than taking them as
parameters — its residual+bootstrap core (not its fig1a/b family plots,
which aren't needed here) is copied into `_residual_corr` below so it can be
called with a `comet` column too.

Usage (after `results/bench/*/cond_{b2,g1,s1}_comet_scores.json` exist — see
run_comet_slurm.sh):
  python -m polygloss_bench.new_analysis.rebuttal
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from polygloss_bench.comet_score import load_or_select_languages
from polygloss_bench.new_analysis import config as cfg
from polygloss_bench.new_analysis.common import (
    boot_median_ci, fix_family, impute_l2v, load_dataframe, m3_formula,
    save_json, star, write_text, zscore_inplace,
)

cfg.apply_plot_style()
import matplotlib.pyplot as plt  # noqa: E402  (must follow style application)

from polygloss_bench.new_analysis.rq1 import (  # noqa: E402
    IGT_COL, IGT_Z, MT_COL, MT_Z, _ols, complete_rows, e1_sequential_ols,
    e2_mixed, e3_residual_correlation, table1,
)
from polygloss_bench.new_analysis.rq1 import verdict as rq1_verdict  # noqa: E402
from polygloss_bench.new_analysis.rq2 import Z_COLS as RQ2_Z_COLS  # noqa: E402
from polygloss_bench.new_analysis.rq2 import run_e4, run_e5, run_e6  # noqa: E402
from polygloss_bench.new_analysis.rq2 import verdict as rq2_verdict  # noqa: E402
from polygloss_bench.new_analysis.rq3 import (  # noqa: E402
    _interpolate_random_baseline, fig5a_layer_iou, fig6b, load_all,
)
from polygloss_bench.new_analysis.rq3 import verdict as rq3_verdict  # noqa: E402

# COMET is scored for the full MODELS_RQ12 set (run_comet_slurm.sh submits
# one job per (model, condition), skipping any that's already scored) — read
# from config.py rather than duplicated here, single source of truth.
COMET_MODELS = cfg.MODELS_RQ12
COMET_CONDITIONS = ["b2", "g1", "s1"]
CONDITION_LABEL = {"b2": "Baseline", "g1": "Gold", "s1": "Self"}


# ─────────────────────────────────────────────────────────────────────────────
# Section A — ChrF++ vs COMET agreement
# ─────────────────────────────────────────────────────────────────────────────

def _load_comet_chrf_frame(languages: set[str]) -> pd.DataFrame:
    rows = []
    for model in COMET_MODELS:
        mdir = cfg.RESULTS_BENCH / model
        for cond in COMET_CONDITIONS:
            comet_path = mdir / f"cond_{cond}_comet_scores.json"
            chrf_path = mdir / f"cond_{cond}_scores.json"
            if not comet_path.exists():
                print(f"[rebuttal]   missing {comet_path}, skipping {model}/{cond}")
                continue
            comet_j = json.loads(comet_path.read_text())
            chrf_j = json.loads(chrf_path.read_text())
            for gc in languages:
                c = comet_j["per_lang"].get(gc)
                h = chrf_j["per_lang"].get(gc)
                if not c or not h or "chrf++" not in h.get("scores", {}):
                    continue
                rows.append({"model": model, "condition": cond, "glottocode": gc,
                            "comet": c["scores"]["comet"], "chrf": h["scores"]["chrf++"]})
    frame = pd.DataFrame(rows)
    print(f"[rebuttal]   {len(frame)} (model, condition, language) triples loaded")
    return frame


def section_a_chrf_vs_comet(languages: set[str], odir: Path) -> tuple[dict, pd.DataFrame]:
    frame = _load_comet_chrf_frame(languages)
    if frame.empty:
        raise RuntimeError(
            "No COMET scores found — run run_comet_slurm.sh (or comet_score.py "
            "for each model/condition) before rebuttal.py."
        )
    by_condition = {}
    for cond in COMET_CONDITIONS:
        sub = frame[frame["condition"] == cond]
        r_c, p_c = scipy_stats.pearsonr(sub["chrf"], sub["comet"])
        rho_c, ps_c = scipy_stats.spearmanr(sub["chrf"], sub["comet"])
        by_condition[cond] = {"n": int(len(sub)), "pearson_r": float(r_c),
                              "pearson_p": float(p_c), "spearman_rho": float(rho_c),
                              "spearman_p": float(ps_c)}
        print(f"[rebuttal]   ChrF++ vs COMET [{CONDITION_LABEL.get(cond, cond)}]: "
              f"pearson r={r_c:+.3f}{star(p_c)}  spearman rho={rho_c:+.3f}{star(ps_c)}  "
              f"(n={len(sub)})")

    r, p = scipy_stats.pearsonr(frame["chrf"], frame["comet"])
    rho, ps = scipy_stats.spearmanr(frame["chrf"], frame["comet"])

    n_cond = len(COMET_CONDITIONS)
    fig, axes = plt.subplots(1, n_cond, figsize=(cfg.TEXT_WIDTH_IN, 3.4),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cond in zip(axes, COMET_CONDITIONS):
        sub = frame[frame["condition"] == cond]
        for model in COMET_MODELS:
            m = sub[sub["model"] == model]
            ax.scatter(m["chrf"], m["comet"], s=14, alpha=0.6, label=cfg.display(model))
        ax.set_xlabel("ChrF++")
        ax.set_title(CONDITION_LABEL.get(cond, cond), pad=8)
    axes[0].set_ylabel("COMET")
    axes[-1].legend(loc="lower right", fontsize=7, title="Model", title_fontsize=8,
                    handletextpad=0.3, borderpad=0.2)
    fig.tight_layout()
    cfg.save_fig(fig, odir, "figR1_chrf_vs_comet")

    result = {"overall": {"n": int(len(frame)), "pearson_r": float(r), "pearson_p": float(p),
                          "spearman_rho": float(rho), "spearman_p": float(ps)},
              "by_condition": by_condition}
    print(f"[rebuttal]   ChrF++ vs COMET [Overall]: pearson r={r:+.3f}{star(p)}  "
          f"spearman rho={rho:+.3f}{star(ps)}  (n={len(frame)})")
    return result, frame


# ─────────────────────────────────────────────────────────────────────────────
# Section B — RQ1 headline coupling, ChrF++ vs COMET, same subset
# ─────────────────────────────────────────────────────────────────────────────

def _load_comet_per_lang(model: str, condition: str) -> dict[str, float]:
    p = cfg.RESULTS_BENCH / model / f"cond_{condition}_comet_scores.json"
    if not p.exists():
        return {}
    j = json.loads(p.read_text())
    return {gc: v["scores"]["comet"] for gc, v in j["per_lang"].items()}


def _residual_corr(sub: pd.DataFrame, igt_col: str, mt_col: str,
                   control_cols: list[str] | None = None,
                   formula: str | None = None) -> dict:
    """
    Copy of rq1.py::e3_residual_correlation's statistical core (residualise,
    Pearson r, language-clustered bootstrap CI), minus its fig1a/fig1b
    family-plot calls, parameterised so it can run on a `comet` column too
    (rq1.py hardcodes IGT_COL/MT_COL as module constants, so it can't be
    called directly for that). Sign convention matches rq1.py: igt_col is
    assumed to be an error rate (higher = worse), mt_col a higher-is-better
    score, so r_ability = -r_pearson makes both directions "higher = more
    able" before reporting.

    Pass either `control_cols` (a plain list of column names, z-scored and
    added together — used by Section B's reduced control set) or `formula`
    (a full right-hand-side formula string already referencing z-scored
    column names, e.g. `common.m3_formula(sub)` — used by Section D so the
    per-family fits use the exact same M3 control block as the main text).
    """
    if formula is not None:
        s = sub.dropna(subset=[f"{igt_col}_z", f"{mt_col}_z"]).copy()
        controls = formula
        igt_z, mt_z = f"{igt_col}_z", f"{mt_col}_z"
    else:
        s = sub.dropna(subset=[igt_col, mt_col] + control_cols).copy()
        s = zscore_inplace(s, [igt_col, mt_col] + control_cols)
        controls = " + ".join(f"{c}_z" for c in control_cols)
        igt_z, mt_z = f"{igt_col}_z", f"{mt_col}_z"

    resid_igt = _ols(f"{igt_z} ~ {controls}", s).resid.values
    resid_mt = _ols(f"{mt_z} ~ {controls}", s).resid.values
    langs = s["lang"].values

    r_pearson, p_pearson = scipy_stats.pearsonr(resid_igt, resid_mt)
    r_ability = -float(r_pearson)

    rng = np.random.default_rng(cfg.BOOTSTRAP_SEED)
    uniq = np.unique(langs)
    idx_by_lang = {l: np.where(langs == l)[0] for l in uniq}
    boot = np.empty(cfg.BOOTSTRAP_B)
    for b in range(cfg.BOOTSTRAP_B):
        idx = np.concatenate([idx_by_lang[l] for l in rng.choice(uniq, len(uniq), replace=True)])
        boot[b], _ = scipy_stats.pearsonr(resid_igt[idx], resid_mt[idx])
    ci_lo, ci_hi = -float(np.percentile(boot, 97.5)), -float(np.percentile(boot, 2.5))

    return {"n": int(len(s)), "r_ability": r_ability, "p": float(p_pearson),
            "ci_lo": ci_lo, "ci_hi": ci_hi, "resid_igt": resid_igt, "resid_mt": resid_mt}


def section_b_coupling(languages: set[str], odir: Path) -> dict:
    sub = load_dataframe(models=COMET_MODELS)
    sub = sub[sub["lang"].isin(languages)].copy()
    sub = impute_l2v(sub)

    comet_vals = {}
    for model in COMET_MODELS:
        for gc, v in _load_comet_per_lang(model, "b2").items():
            comet_vals[(model, gc)] = v
    sub["comet"] = [comet_vals.get((m, l)) for m, l in zip(sub["model"], sub["lang"])]
    sub = sub.dropna(subset=["comet"])
    print(f"[rebuttal]   coupling subset: {len(sub)} rows, "
          f"{sub['model'].nunique()} models, {sub['lang'].nunique()} languages")

    # Reduced control set (typology + morphology + exposure only, no
    # scale/family) — kept simple and identical regardless of how many
    # models COMET_MODELS covers, since this is a robustness check on the
    # subset restriction + metric swap, not a restatement of RQ1's full M3.
    controls = ["l2v_dist", "mpw", "src_bpc"]
    chrf_res = _residual_corr(sub, "b1_morpheme_er", "b2_chrf", controls)
    comet_res = _residual_corr(sub, "b1_morpheme_er", "comet", controls)

    fig, axes = plt.subplots(1, 2, figsize=(cfg.TEXT_WIDTH_IN, 3.4))
    for ax, res, label, colour in zip(
        axes, [chrf_res, comet_res], ["ChrF++", "COMET"], [cfg.C_MT, cfg.C_IGT]
    ):
        x, y = res["resid_mt"], -res["resid_igt"]
        ax.scatter(x, y, s=14, alpha=0.6, color=colour, linewidths=0)
        p_str = "p<0.001" if res["p"] < 0.001 else f"p={res['p']:.3f}"
        ax.text(0.97, 0.05, f"r={res['r_ability']:+.2f}{star(res['p'])}, {p_str}",
                transform=ax.transAxes, ha="right", va="bottom")
        ax.set_xlabel(f"MT ability (residual, {label})")
        ax.set_title(label, pad=8)
    axes[0].set_ylabel("IGT ability (residual)")
    fig.tight_layout()
    cfg.save_fig(fig, odir, "figR2_coupling_subset_chrf_vs_comet")

    for res in (chrf_res, comet_res):
        res.pop("resid_igt", None)
        res.pop("resid_mt", None)

    print(f"[rebuttal]   coupling (n={chrf_res['n']}): "
          f"chrf r={chrf_res['r_ability']:+.3f} [{chrf_res['ci_lo']:+.3f},{chrf_res['ci_hi']:+.3f}]"
          f"   comet r={comet_res['r_ability']:+.3f} "
          f"[{comet_res['ci_lo']:+.3f},{comet_res['ci_hi']:+.3f}]")
    return {"chrf": chrf_res, "comet": comet_res}


def section_b2_self_penalty(languages: set[str], odir: Path) -> dict:
    """
    E4's MT self-penalty ((baseline - self)/baseline), ChrF++ vs COMET, on the
    same subset as section_b_coupling. A simple median + language-clustered
    bootstrap CI, not a refit of E4's mixed model — this is a robustness
    spot-check on the self-penalty's sign/magnitude, not a restatement of the
    E4 headline itself.
    """
    sub = load_dataframe(models=COMET_MODELS)
    sub = sub[sub["lang"].isin(languages)].copy()

    comet_b2, comet_s1 = {}, {}
    for model in COMET_MODELS:
        for gc, v in _load_comet_per_lang(model, "b2").items():
            comet_b2[(model, gc)] = v
        for gc, v in _load_comet_per_lang(model, "s1").items():
            comet_s1[(model, gc)] = v
    sub["comet_b2"] = [comet_b2.get((m, l)) for m, l in zip(sub["model"], sub["lang"])]
    sub["comet_s1"] = [comet_s1.get((m, l)) for m, l in zip(sub["model"], sub["lang"])]
    sub = sub.dropna(subset=["comet_b2", "comet_s1", "s1_chrf", "b2_chrf"])
    print(f"[rebuttal]   self-penalty subset: {len(sub)} rows")

    sub["chrf_pen"] = (sub["b2_chrf"] - sub["s1_chrf"]) / sub["b2_chrf"]
    sub["comet_pen"] = (sub["comet_b2"] - sub["comet_s1"]) / sub["comet_b2"]

    def _cluster_boot_median_ci(frame: pd.DataFrame, col: str) -> tuple[float, float, float]:
        langs = frame["lang"].unique()
        by_lang = [frame.loc[frame["lang"] == lg, col].to_numpy() for lg in langs]
        rng = np.random.default_rng(cfg.BOOTSTRAP_SEED)
        boots = np.empty(cfg.BOOTSTRAP_B, dtype=float)
        for b in range(cfg.BOOTSTRAP_B):
            idx = rng.integers(0, len(langs), size=len(langs))
            boots[b] = np.median(np.concatenate([by_lang[i] for i in idx]))
        return (
            float(np.median(frame[col].to_numpy())),
            float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)),
        )

    chrf_med, chrf_lo, chrf_hi = _cluster_boot_median_ci(sub, "chrf_pen")
    comet_med, comet_lo, comet_hi = _cluster_boot_median_ci(sub, "comet_pen")

    print(f"[rebuttal]   MT self-penalty (n={len(sub)}): "
          f"chrf median={chrf_med:+.4f} [{chrf_lo:+.4f},{chrf_hi:+.4f}]   "
          f"comet median={comet_med:+.4f} [{comet_lo:+.4f},{comet_hi:+.4f}]")
    return {"n": int(len(sub)),
            "chrf": {"median": chrf_med, "ci_lo": chrf_lo, "ci_hi": chrf_hi},
            "comet": {"median": comet_med, "ci_lo": comet_lo, "ci_hi": comet_hi}}


# ─────────────────────────────────────────────────────────────────────────────
# Section C — Qwen-removal robustness
# ─────────────────────────────────────────────────────────────────────────────

def run_rq1_no_qwen(odir: Path) -> dict:
    sub = complete_rows(load_dataframe(models=cfg.MODELS_RQ12_NO_QWEN))

    e1_igt = e1_sequential_ols(sub, IGT_Z, MT_Z)
    e1_mt = e1_sequential_ols(sub, MT_Z, IGT_Z)
    txt, tex = table1(e1_igt, e1_mt)
    write_text(txt, odir / "table1_seq_ols.txt")
    save_json({"igt_direction": e1_igt, "mt_direction": e1_mt}, odir / "e1_seq_ols.json")

    mix_igt = e2_mixed(sub, IGT_Z, MT_Z, "IGT direction")
    mix_mt = e2_mixed(sub, MT_Z, IGT_Z, "MT  direction")
    save_json({"igt_direction": mix_igt, "mt_direction": mix_mt}, odir / "e2_mixed.json")

    resid = e3_residual_correlation(sub, odir)
    save_json(resid, odir / "e3_residual_corr.json")

    v = rq1_verdict(e1_igt, e1_mt, resid, mix_igt, mix_mt)
    write_text(txt + "\n" + v, odir / "rq1_summary.txt")
    print(f"[rebuttal]   RQ1 no-Qwen → {odir}/")
    return {"e1_igt": e1_igt, "e1_mt": e1_mt, "e3_resid": resid,
            "mix_igt": mix_igt, "mix_mt": mix_mt}


def run_rq2_no_qwen(odir: Path) -> dict:
    df = load_dataframe(models=cfg.MODELS_RQ12_NO_QWEN)
    df = impute_l2v(df)
    # Same z-scoring block as rq2.py::main() — short enough to copy verbatim
    # rather than refactor rq2.py just for this driver.
    present = [c for c in RQ2_Z_COLS if c in df.columns]
    ref = df.dropna(subset=present)
    for c in present:
        mu, sd = ref[c].mean(), ref[c].std(ddof=1)
        df[f"{c}_z"] = (df[c] - mu) / sd if sd > 0 else 0.0

    e4 = run_e4(df, odir)
    save_json(e4, odir / "e4_conditions.json")
    e5 = run_e5(df, odir)
    save_json(e5, odir / "e5_competence.json")
    e6 = run_e6(df, cfg.RESULTS_BENCH, odir)
    save_json(e6, odir / "e6_gloss_content.json")

    v = rq2_verdict(e4, e5, e6)
    write_text(v, odir / "rq2_summary.txt")
    print(f"[rebuttal]   RQ2 no-Qwen → {odir}/")
    return {"e4": e4, "e5": e5, "e6": e6}


def run_rq3_no_qwen(odir: Path) -> dict:
    models_nq = cfg.MODELS_RQ3_NO_QWEN
    all_cells = load_all(models_nq)
    if "EuroLLM-9B" in models_nq:
        for ls in cfg.LANG_SETS:
            _interpolate_random_baseline(all_cells, "EuroLLM-9B", cfg.REGION_PRIMARY, ls,
                                         k_bad=0.10, k_lo=0.05, k_hi=0.15)

    scored = [m for m in models_nq if all_cells.get(m)]
    if not scored:
        print("[rebuttal]   RQ3 no-Qwen: no scored models left, skipping")
        return {"headline": {}}

    fig5a_layer_iou(scored, cfg.K_HEADLINE, cfg.REGION_PRIMARY, odir)
    fig6b(all_cells, cfg.REGION_PRIMARY, "seen", odir)
    v = rq3_verdict(all_cells)
    write_text(v, odir / "rq3_summary.txt")

    key = (cfg.REGION_PRIMARY, cfg.K_HEADLINE, "seen")
    headline = {m: all_cells[m].get(key, {}).get("headline") for m in scored}
    # ctrl_within = the literal paper claims ("ablating MT neurons hurts own
    # MT more than IGT hurts MT" = ctrl_within.mt; "...hurts IGT more than
    # ablating in-task IGT neurons" = ctrl_within.igt), not just the E8
    # cross-task headline asymmetry.
    ctrl_within = {m: all_cells[m].get(key, {}).get("ctrl_within") for m in scored}
    save_json({"headline": headline, "ctrl_within": ctrl_within}, odir / "e8_headline.json")
    print(f"[rebuttal]   RQ3 no-Qwen → {odir}/  ({len(scored)} models: {scored})")
    return {"headline": headline, "ctrl_within": ctrl_within}


# ─────────────────────────────────────────────────────────────────────────────
# Section D — RQ1 headline coupling, stratified by language family
# ─────────────────────────────────────────────────────────────────────────────

# Same 8 families already named in rq1.py's fig1a/fig1b legends (the rest are
# 1-9-language families too small for a within-family correlation test to
# mean anything, and are left out rather than lumped into a synthetic
# "Other" bucket, which isn't a real family and wouldn't be interpretable).
MIN_LANGUAGES_PER_FAMILY = 10


def _raw_corr(sub: pd.DataFrame, igt_col: str, mt_col: str) -> dict:
    """Zero-order (no controls at all) version of _residual_corr's stats:
    Pearson r directly on the raw scores, same sign convention and
    language-clustered bootstrap CI, no residualisation step."""
    s = sub.dropna(subset=[igt_col, mt_col])
    igt, mt, langs = s[igt_col].to_numpy(), s[mt_col].to_numpy(), s["lang"].to_numpy()

    r_pearson, p_pearson = scipy_stats.pearsonr(igt, mt)
    r_ability = -float(r_pearson)

    rng = np.random.default_rng(cfg.BOOTSTRAP_SEED)
    uniq = np.unique(langs)
    idx_by_lang = {l: np.where(langs == l)[0] for l in uniq}
    boot = np.empty(cfg.BOOTSTRAP_B)
    for b in range(cfg.BOOTSTRAP_B):
        idx = np.concatenate([idx_by_lang[l] for l in rng.choice(uniq, len(uniq), replace=True)])
        boot[b], _ = scipy_stats.pearsonr(igt[idx], mt[idx])
    ci_lo, ci_hi = -float(np.percentile(boot, 97.5)), -float(np.percentile(boot, 2.5))

    return {"n": int(len(s)), "r_ability": r_ability, "p": float(p_pearson),
            "ci_lo": ci_lo, "ci_hi": ci_hi}


def section_d_family_stratified(odir: Path) -> dict:
    """
    RQ1's headline coupling (E3), split by language family: does MT-IGT
    ability correlate WITHIN each family, not just pooled across all of
    them? Two versions per family, matching the user's request:
      - "before controls": raw Pearson r between b1_morpheme_er and b2_chrf,
        no covariates at all.
      - "with controls": the same M3 residualisation E3 uses, computed via
        `common.m3_formula(fam_sub)` on the family's own subsample. We
        obviously can't add family as a covariate here — the whole point is
        to stratify by it, so within one family it would be constant — the
        M3 formula's other terms (BPC, log-params, model family, typology,
        morphology) still vary freely within a language family and are kept
        exactly as-is.
    Uses the full 20-model, 394-language dataframe (this check is orthogonal
    to the COMET checks above — no language subsetting here).
    """
    sub = complete_rows(load_dataframe())
    sub = fix_family(sub)

    counts = sub.groupby("family")["lang"].nunique().sort_values(ascending=False)
    families = [f for f in counts.index if counts[f] >= MIN_LANGUAGES_PER_FAMILY]
    print(f"[rebuttal]   {len(families)} families with >= {MIN_LANGUAGES_PER_FAMILY} "
          f"languages: {families}")

    results = {}
    for fam in families:
        fam_sub = sub[sub["family"] == fam]
        n_langs = fam_sub["lang"].nunique()
        raw = _raw_corr(fam_sub, IGT_COL, MT_COL)
        controlled = _residual_corr(fam_sub, IGT_COL, MT_COL, formula=m3_formula(fam_sub))
        controlled.pop("resid_igt", None)
        controlled.pop("resid_mt", None)
        results[fam] = {"n_languages": int(n_langs), "raw": raw, "controlled": controlled}
        print(f"[rebuttal]   {fam:<20} (n_langs={n_langs}, n_rows={raw['n']}): "
              f"raw r={raw['r_ability']:+.3f}{star(raw['p'])}  "
              f"controlled r={controlled['r_ability']:+.3f}{star(controlled['p'])}")

    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN, 0.55 * len(families) + 1.2))
    ys = np.arange(len(families))
    for offset, key, label, colour in [(-0.15, "raw", "Before controls", cfg.C_RANDOM),
                                       (0.15, "controlled", "With controls", cfg.C_IGT)]:
        rs = np.array([results[f][key]["r_ability"] for f in families])
        los = np.array([results[f][key]["ci_lo"] for f in families])
        his = np.array([results[f][key]["ci_hi"] for f in families])
        ax.errorbar(rs, ys + offset, xerr=[rs - los, his - rs], fmt="o", ms=5,
                   color=colour, label=label, capsize=3, lw=1.3)
    ax.axvline(0, color="#999999", lw=0.8, ls=":")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{f} (n={counts[f]})" for f in families])
    ax.invert_yaxis()
    ax.set_xlabel("r (ability, higher = more coupled)")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    cfg.save_fig(fig, odir, "figR3_coupling_by_family")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def build_summary(a_result: dict, b_result: dict, b2_result: dict, d_result: dict,
                  rq1_nq: dict, rq2_nq: dict, rq3_nq: dict) -> str:
    lines = ["=" * 78, "REBUTTAL SUMMARY", "=" * 78, ""]

    lines.append("(A) ChrF++ <-> COMET agreement, per condition and overall:")
    for cond in COMET_CONDITIONS:
        r = a_result["by_condition"][cond]
        lines.append(f"    {CONDITION_LABEL.get(cond, cond):<9} pearson r = {r['pearson_r']:+.3f}"
                     f"{star(r['pearson_p'])}  spearman rho = {r['spearman_rho']:+.3f}"
                     f"{star(r['spearman_p'])}  (n={r['n']})")
    ov = a_result["overall"]
    lines.append(f"    {'Overall':<9} pearson r = {ov['pearson_r']:+.3f}{star(ov['pearson_p'])}  "
                 f"spearman rho = {ov['spearman_rho']:+.3f}{star(ov['spearman_p'])}  (n={ov['n']})")
    lines.append("")

    lines.append(f"(B) RQ1 headline coupling, on the identical {len(COMET_MODELS)}-model / "
                 "high-resource-language subset:")
    for label, res in [("ChrF++", b_result["chrf"]), ("COMET", b_result["comet"])]:
        excl = res["ci_lo"] > 0 or res["ci_hi"] < 0
        lines.append(f"    {label:<7} r = {res['r_ability']:+.3f} "
                     f"[{res['ci_lo']:+.3f}, {res['ci_hi']:+.3f}]  (n={res['n']})  "
                     f"CI excludes 0: {'YES' if excl else 'no'}")
    lines.append("")

    lines.append(f"(B2) E4 MT self-penalty (baseline-self)/baseline, ChrF++ vs COMET, "
                 f"same subset (n={b2_result['n']}):")
    for label in ["chrf", "comet"]:
        r = b2_result[label]
        excl = r["ci_lo"] > 0 or r["ci_hi"] < 0
        lines.append(f"    {label:<7} median = {r['median']:+.4f} "
                     f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  "
                     f"CI excludes 0: {'YES' if excl else 'no'}")
    lines.append("")

    lines.append(f"(D) RQ1 headline coupling (E3), stratified by language family "
                 f"(full {len(cfg.MODELS_RQ12)}-model set, >= {MIN_LANGUAGES_PER_FAMILY} "
                 f"languages per family):")
    for fam, r in d_result.items():
        raw, ctl = r["raw"], r["controlled"]
        raw_excl = raw["ci_lo"] > 0 or raw["ci_hi"] < 0
        ctl_excl = ctl["ci_lo"] > 0 or ctl["ci_hi"] < 0
        lines.append(f"    {fam:<20} (n_langs={r['n_languages']:>3}) "
                     f"before: r={raw['r_ability']:+.3f} "
                     f"[{raw['ci_lo']:+.3f},{raw['ci_hi']:+.3f}] "
                     f"{'YES' if raw_excl else 'no ':<3}   "
                     f"with controls: r={ctl['r_ability']:+.3f} "
                     f"[{ctl['ci_lo']:+.3f},{ctl['ci_hi']:+.3f}] "
                     f"{'YES' if ctl_excl else 'no'}")
    lines.append("")

    lines.append("(C1) RQ1 — full 20-model set vs 9-model no-Qwen set:")
    full_e1 = _read_json(cfg.ANALYSIS_OUT / "rq1" / "e1_seq_ols.json")
    full_e2 = _read_json(cfg.ANALYSIS_OUT / "rq1" / "e2_mixed.json")
    full_e3 = _read_json(cfg.ANALYSIS_OUT / "rq1" / "e3_residual_corr.json")
    if full_e1 and full_e2 and full_e3:
        dr2_i_full = full_e1["igt_direction"]["steps"][-1]["delta_r2"]
        dr2_m_full = full_e1["mt_direction"]["steps"][-1]["delta_r2"]
        dr2_i_nq = rq1_nq["e1_igt"]["steps"][-1]["delta_r2"]
        dr2_m_nq = rq1_nq["e1_mt"]["steps"][-1]["delta_r2"]
        lines.append(f"    E1 M4 delta-R^2   IGT: {dr2_i_full:+.3f} -> {dr2_i_nq:+.3f}"
                     f"    MT: {dr2_m_full:+.3f} -> {dr2_m_nq:+.3f}")

        for direction in ["igt_direction", "mt_direction"]:
            cc_full = full_e2[direction]["cross_coef"]
            cc_nq = rq1_nq["mix_igt" if direction == "igt_direction" else "mix_mt"]["cross_coef"]
            label = "IGT" if direction == "igt_direction" else "MT "
            lines.append(f"    E2 {label} mixed-model cross-task beta  {cc_full['coef']:+.3f} "
                         f"[{cc_full['ci_lo']:+.3f},{cc_full['ci_hi']:+.3f}]  ->  "
                         f"{cc_nq['coef']:+.3f} [{cc_nq['ci_lo']:+.3f},{cc_nq['ci_hi']:+.3f}]")

        excl_full = full_e3["ci_lo"] > 0 or full_e3["ci_hi"] < 0
        excl_nq = rq1_nq["e3_resid"]["ci_lo"] > 0 or rq1_nq["e3_resid"]["ci_hi"] < 0
        lines.append(f"    E3 residual r     {full_e3['r_ability']:+.3f} "
                     f"[{full_e3['ci_lo']:+.3f}, {full_e3['ci_hi']:+.3f}] (excl.0: "
                     f"{'YES' if excl_full else 'no'})  ->  "
                     f"{rq1_nq['e3_resid']['r_ability']:+.3f} "
                     f"[{rq1_nq['e3_resid']['ci_lo']:+.3f}, {rq1_nq['e3_resid']['ci_hi']:+.3f}] "
                     f"(excl.0: {'YES' if excl_nq else 'no'})")
    else:
        lines.append("    [full-set rq1 JSONs not found — run rq1.py first]")
    lines.append("")

    lines.append("(C2) RQ2 — full set vs no-Qwen set:")
    full_e4 = _read_json(cfg.ANALYSIS_OUT / "rq2" / "e4_conditions.json")
    full_e5 = _read_json(cfg.ANALYSIS_OUT / "rq2" / "e5_competence.json")
    e4_nq, e5_nq = rq2_nq["e4"], rq2_nq["e5"]
    if full_e4 and full_e5:
        for task in ["MT", "IGT"]:
            gb_full = full_e4[task]["contrasts"]["G−B"]
            gb_nq = e4_nq[task]["contrasts"]["G−B"]
            sb_full = full_e4[task]["contrasts"]["S−B"]
            sb_nq = e4_nq[task]["contrasts"]["S−B"]
            lines.append(f"    E4 {task:<3} gold-baseline  {gb_full['coef']:+.3f} "
                         f"[{gb_full['ci_lo']:+.3f},{gb_full['ci_hi']:+.3f}]  ->  "
                         f"{gb_nq['coef']:+.3f} [{gb_nq['ci_lo']:+.3f},{gb_nq['ci_hi']:+.3f}]")
            lines.append(f"    E4 {task:<3} self-baseline  {sb_full['coef']:+.3f} "
                         f"[{sb_full['ci_lo']:+.3f},{sb_full['ci_hi']:+.3f}]  ->  "
                         f"{sb_nq['coef']:+.3f} [{sb_nq['ci_lo']:+.3f},{sb_nq['ci_hi']:+.3f}]")
        int_full = full_e5["baseline"]["interaction"]
        int_nq = e5_nq["baseline"]["interaction"]
        lines.append(f"    E5 competence x task interaction  {int_full['coef']:+.4f} "
                     f"[{int_full['ci_lo']:+.4f},{int_full['ci_hi']:+.4f}]  ->  "
                     f"{int_nq['coef']:+.4f} [{int_nq['ci_lo']:+.4f},{int_nq['ci_hi']:+.4f}]")

        full_e6 = _read_json(cfg.ANALYSIS_OUT / "rq2" / "e6_gloss_content.json")
        e6_nq = rq2_nq["e6"]
        if full_e6:
            for contrast in ["lex-only−baseline", "gram-only−baseline"]:
                c_full = full_e6["contrasts"][contrast]
                c_nq = e6_nq["contrasts"][contrast]
                lines.append(f"    E6 {contrast:<19} {c_full['coef']:+.3f} "
                             f"[{c_full['ci_lo']:+.3f},{c_full['ci_hi']:+.3f}]  ->  "
                             f"{c_nq['coef']:+.3f} [{c_nq['ci_lo']:+.3f},{c_nq['ci_hi']:+.3f}]")
    else:
        lines.append("    [full-set rq2 JSONs not found — run rq2.py first]")
    lines.append("")

    lines.append("(C3) RQ3, full set vs no-Qwen set, per model, at k=0.25/seen:")
    full_rq3 = _read_json(cfg.ANALYSIS_OUT / "rq3" / "rq3_results.json")
    key = f"{cfg.REGION_PRIMARY}_k{cfg.K_HEADLINE:.2f}_seen"
    full_cells = full_rq3.get("cells", {})
    for model, headline in rq3_nq["headline"].items():
        full_headline = full_cells.get(model, {}).get(key, {}).get("headline")
        if headline is None or full_headline is None:
            lines.append(f"    {model:<24} [missing full-set or no-Qwen headline cell]")
            continue
        lines.append(f"    {model:<24} E8 (into-IGT > into-MT damage): "
                     f"full r={full_headline['r']:+.3f} p={full_headline['p']:.4g}   "
                     f"no-Qwen r={headline['r']:+.3f} p={headline['p']:.4g}")

        full_cw = full_cells.get(model, {}).get(key, {}).get("ctrl_within")
        nq_cw = rq3_nq["ctrl_within"].get(model)
        if full_cw and nq_cw:
            lines.append(f"    {model:<24} own MT > cross-from-IGT damage: "
                         f"full r={full_cw['mt']['r']:+.3f} p={full_cw['mt']['p']:.4g}   "
                         f"no-Qwen r={nq_cw['mt']['r']:+.3f} p={nq_cw['mt']['p']:.4g}")
            lines.append(f"    {model:<24} cross-from-MT > own IGT damage: "
                         f"full r={full_cw['igt']['r']:+.3f} p={full_cw['igt']['p']:.4g}   "
                         f"no-Qwen r={nq_cw['igt']['r']:+.3f} p={nq_cw['igt']['p']:.4g}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Rebuttal: COMET validation + Qwen-removal robustness")
    p.add_argument("--output_dir", default=str(cfg.ANALYSIS_OUT / "rebuttal"))
    args = p.parse_args()
    odir = Path(args.output_dir)
    odir.mkdir(parents=True, exist_ok=True)
    comet_odir = odir / "comet"

    languages = set(load_or_select_languages())

    print("\n── Section A: ChrF++ vs COMET agreement ─────────────────────────")
    a_result, _frame = section_a_chrf_vs_comet(languages, comet_odir)

    print("\n── Section B: RQ1 coupling, ChrF++ vs COMET ─────────────────────")
    b_result = section_b_coupling(languages, comet_odir)
    b2_result = section_b2_self_penalty(languages, comet_odir)
    save_json({"agreement": a_result, "coupling": b_result, "self_penalty": b2_result},
              comet_odir / "comet_validation.json")

    print("\n── Section C: Qwen-removal robustness ───────────────────────────")
    rq1_nq = run_rq1_no_qwen(odir / "rq1_no_qwen")
    rq2_nq = run_rq2_no_qwen(odir / "rq2_no_qwen")
    rq3_nq = run_rq3_no_qwen(odir / "rq3_no_qwen")

    print("\n── Section D: RQ1 coupling, stratified by language family ───────")
    d_result = section_d_family_stratified(odir / "family")
    save_json(d_result, odir / "family" / "coupling_by_family.json")

    summary = build_summary(a_result, b_result, b2_result, d_result, rq1_nq, rq2_nq, rq3_nq)
    print(summary)
    write_text(summary, odir / "rebuttal_summary.txt")
    print(f"\n[rebuttal] Done → {odir}/")


if __name__ == "__main__":
    main()
