"""
polygloss_bench/new_analysis/common.py — shared loaders, damage tables and
statistics for the final RQ1/RQ2/RQ3 analyses.

All tunables live in config.py; nothing here hardcodes a model, k, or threshold.

Damage convention (RQ3), identical operation on both tasks:
  IGT capability  C   = 1 − min(MER, 1)          (higher = better)
  MT  capability      = ChrF++                    (higher = better)
  damage      D(c)    = baseline − ablated        (positive = damage)
  relative    RD(c)   = D(c) / baseline           (fraction of baseline lost)
"""

import csv
import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from polygloss_bench.new_analysis import config as cfg

REPO_ROOT = cfg.REPO_ROOT

STARS = {0.001: "***", 0.01: "**", 0.05: "*", 1.0: ""}


def star(p: float) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ""
    for t, s in STARS.items():
        if p < t:
            return s
    return ""


def fstr(v, fmt: str = ".3f") -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, fmt)


def pstr(p: float) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "  —  "
    # Never report p = 0 (the JSON's 0.0 is float underflow) — same width as
    # the f"{p:.4f}{'*'|' '}" branch below so table columns stay aligned.
    if p < 0.001:
        return " <.001*" if p < cfg.ALPHA else " <.001 "
    return f"{p:.4f}{'*' if p < cfg.ALPHA else ' '}"


def tick(passed: bool) -> str:
    return "✓" if passed else "✗"


def save_json(obj, path: Path) -> None:
    def _default(x):
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_default)
    print(f"[save] → {path}")


def write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    print(f"[save] → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# RQ1/RQ2 dataframe
# ─────────────────────────────────────────────────────────────────────────────

# Glottolog's "family" field is the language-level Family_ID's name, but for
# a handful of glottocodes in this dataset that ID resolves to "Bookkeeping"
# (book1242) — Glottolog's own administrative pseudo-family for retired,
# renamed, or duplicate codes that were never given a real genealogical
# classification (confirmed via glottolog-cldf/cldf/languages.csv: all five
# have Family_ID=book1242; west2863 is even named "Western Frisian
# (Retired)"). That is not a linguistic family, so a family-grouped analysis
# (impute_l2v's family-median imputation) or a family-coloured figure would
# treat these five as if they shared a family with each other and with any
# other "Bookkeeping"-labelled language, which they don't. Substituted with
# their actual family from independent classification — not from Glottolog,
# since Glottolog itself doesn't assign one to these specific codes.
FAMILY_OVERRIDES = {
    "jaka1246": "Mayan",              # Jakalteko, Western (Q'anjob'alan)
    "tzel1255": "Mayan",              # Tzeltal, Bachajón (Tzeltalan)
    "tzot1262": "Mayan",              # Tzotzil, Chamula (Tzeltalan)
    "tzot1264": "Mayan",              # Tzotzil, Zinacantán (Tzeltalan)
    "west2863": "Indo-European",      # Western Frisian (Retired) (Germanic)
    # Not "Bookkeeping" codes — these two are simply absent from
    # polygloss_bench/data/lang_meta.json, so the dataset-prep fallback used
    # the glottocode itself for both name and family. Family from ISO
    # 639-3 (nde → North/Zimbabwean Ndebele, xdq → Kaitag), matching the
    # Atlantic-Congo / Nakh-Daghestanian labels already used elsewhere in
    # this table for the same families.
    "nort2795": "Atlantic-Congo",      # Zimbabwean Ndebele (Bantu, Nguni)
    "kajt1238": "Nakh-Daghestanian",   # Kajtal / Kaitag (Dargwic)
}


def fix_family(df: pd.DataFrame) -> pd.DataFrame:
    """Apply FAMILY_OVERRIDES to df['family'], keyed by df['lang']."""
    if "family" in df.columns and "lang" in df.columns:
        override = df["lang"].map(FAMILY_OVERRIDES)
        df["family"] = override.combine_first(df["family"])
    return df


def load_dataframe(df_path: Path | None = None,
                   models: list[str] | None = None) -> pd.DataFrame:
    """Per-(model, language) conditions dataframe from cond_analysis.py,
    restricted to the configured model set (missing models are an error)."""
    candidates = ([df_path] if df_path else []) + cfg.DATAFRAME_CANDIDATES
    path = next((p for p in candidates if p and Path(p).exists()), None)
    if path is None:
        raise FileNotFoundError(f"No dataframe found in {candidates}")
    df = pd.read_parquet(path)
    print(f"[common] {path.name}: {len(df)} rows × {len(df.columns)} cols")
    if path != cfg.DATAFRAME_CANDIDATES[0]:
        print(f"[common] ⚠ FALLBACK dataframe in use: {path}\n"
              f"[common]   {cfg.DATAFRAME_CANDIDATES[0]} is missing — this file may be "
              f"stale. Rebuild with `python polygloss_bench/cond_analysis.py`.")
    df = fix_family(df)

    n_before = df["lang"].nunique()
    df = df[~df["lang"].isin(cfg.EXCLUDE_LANGS)].copy()
    n_after = df["lang"].nunique()
    if n_after != n_before:
        print(f"[common] excluded {sorted(cfg.EXCLUDE_LANGS)} — "
              f"{n_before} → {n_after} languages")

    if "mpw" not in df.columns and cfg.MPW_PATH.exists():
        raw = json.loads(cfg.MPW_PATH.read_text())
        df["mpw"] = df["lang"].map({gc: float(v["mpw"]) for gc, v in raw.items() if "mpw" in v})

    models = models or cfg.MODELS_RQ12
    missing = [m for m in models if m not in set(df["model"].unique())]
    if missing:
        raise ValueError(
            f"Dataframe is missing configured models: {missing}\n"
            f"Present: {sorted(df['model'].unique())}\n"
            f"Either drop them from MODELS_RQ12 in "
            f"polygloss_bench/new_analysis/config.py, or — if their predictions "
            f"exist under results/bench/ — add them to MODEL_META in "
            f"polygloss_bench/analyze.py and rebuild the dataframe with "
            f"`python polygloss_bench/cond_analysis.py`."
        )
    df = df[df["model"].isin(models)].copy()
    print(f"[common] {len(models)} models, {df['lang'].nunique()} languages, {len(df)} rows")
    return df


def zscore_inplace(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """(Re)compute z-scores on THIS frame — e.g. the complete-case subsample."""
    for col in cols:
        if col not in df.columns:
            continue
        mu, sd = df[col].mean(), df[col].std(ddof=1)
        df[f"{col}_z"] = (df[col] - mu) / sd if sd > 0 else 0.0
    return df


def impute_l2v(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing `l2v_dist` with the language family's median (global median when
    the family has no measured member) and add a 0/1 `l2v_imputed` indicator.

    Keeps every language in the sample; the indicator lets the model absorb
    whatever is distinctive about the imputed languages, so the l2v coefficient
    is estimated only from measured distances. No-op if config.IMPUTE_L2V is off.
    """
    ind = cfg.L2V_INDICATOR
    if "l2v_dist" not in df.columns:
        return df
    df[ind] = df["l2v_dist"].isna().astype(int)
    if not cfg.IMPUTE_L2V:
        return df

    n_missing = int(df[ind].sum())
    if n_missing == 0:
        print("[common] l2v_dist complete — no imputation needed")
        return df

    global_med = df["l2v_dist"].median()
    if "family" in df.columns:
        fam_med = df.groupby("family")["l2v_dist"].transform("median")
        df["l2v_dist"] = df["l2v_dist"].fillna(fam_med)
    df["l2v_dist"] = df["l2v_dist"].fillna(global_med)

    langs = sorted(df.loc[df[ind] == 1, "lang"].unique())
    print(f"[common] Imputed l2v_dist for {len(langs)} languages "
          f"({n_missing} rows), indicator '{ind}' added: {langs}")
    return df


def m3_formula(df: pd.DataFrame) -> str:
    """M3 control block, with the imputation indicator only when it varies."""
    ind = cfg.L2V_INDICATOR
    if ind in df.columns and df[ind].nunique() > 1:
        return f"{cfg.M3_BASE} + {ind}"
    return cfg.M3_BASE


def report_coverage(df: pd.DataFrame, label: str, required: list[str]) -> dict:
    """
    Print, and return, the model x language coverage of one analysis sample so
    every deviation from the full grid is explicit rather than silent.
    """
    present = [c for c in required if c in df.columns]
    sub = df.dropna(subset=present)
    full_m, full_l = df["model"].nunique(), df["lang"].nunique()
    got_m, got_l = sub["model"].nunique(), sub["lang"].nunique()
    lost_m = sorted(set(df["model"]) - set(sub["model"]))
    lost_l = sorted(set(df["lang"]) - set(sub["lang"]))
    print(f"[coverage] {label}: {len(sub)}/{len(df)} rows  "
          f"models {got_m}/{full_m}  languages {got_l}/{full_l}")
    if lost_m:
        print(f"[coverage]   models dropped   ({len(lost_m)}): {lost_m}")
    if lost_l:
        shown = lost_l[:12] + (["…"] if len(lost_l) > 12 else [])
        print(f"[coverage]   languages dropped ({len(lost_l)}): {shown}")
    return {"label": label, "n_rows": int(len(sub)), "n_models": int(got_m),
            "n_langs": int(got_l), "models_dropped": lost_m,
            "languages_dropped": lost_l}


# ─────────────────────────────────────────────────────────────────────────────
# RQ3: run discovery and per-language ablation scores
# ─────────────────────────────────────────────────────────────────────────────

_RUN_RE = re.compile(r"^(?P<model>.+)_k(?P<k>\d+p\d+)_(?P<region>source|target)$")


def k_str(k: float) -> str:
    return f"k{k:.2f}".replace(".", "p")


def run_dir(model: str, k: float, region: str) -> Path:
    return cfg.TASK_NEURON_OUTPUTS / f"{model}_{k_str(k)}_{region}"


def discover_k_values(model: str, region: str, k_max: float | None = None) -> list[float]:
    """
    Every k for which this (model, region) has a scored ablation_per_lang.csv.
    Plain Tan runs only — `_lape` / `_contrastive` suffixed dirs are excluded.
    """
    ks = []
    for d in sorted(cfg.TASK_NEURON_OUTPUTS.glob(f"{model}_k*_{region}")):
        m = _RUN_RE.match(d.name)
        if not m or m.group("model") != model:
            continue
        if not (d / "scores" / "ablation_per_lang.csv").exists():
            continue
        k = float(m.group("k").replace("p", "."))
        if k_max is None or k <= k_max + 1e-9:
            ks.append(k)
    return sorted(ks)


def read_per_lang_csv(csv_path: Path) -> dict:
    """
    scores/ablation_per_lang.csv →
    {task(b1|b2) → {lang_set → {condition → {glottocode → {chrf, mer}}}}}.
    An empty MER on a b1 row means no parseable gloss was produced → MER = 1.
    """
    data: dict = {"b1": {"seen": {}, "unseen": {}}, "b2": {"seen": {}, "unseen": {}}}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            task, lang_set = row["task"], row["lang_set"]
            if task not in data or lang_set not in data[task]:
                continue
            if row["glottocode"] in cfg.EXCLUDE_LANGS:
                continue
            data[task][lang_set].setdefault(row["condition"], {})

            def _flt(s):
                try:
                    return float(s)
                except (ValueError, TypeError):
                    return float("nan")

            mer = _flt(row.get("score_mer", ""))
            if math.isnan(mer) and task == "b1":
                mer = 1.0
            data[task][lang_set][row["condition"]][row["glottocode"]] = {
                "chrf": _flt(row.get("score_chrf", "")), "mer": mer,
            }
    return data


def load_ablation_scores(model: str, k: float, region: str) -> dict | None:
    """None if the run does not exist; raises if it exists but was never scored."""
    rd = run_dir(model, k, region)
    if not rd.exists() or not any(rd.iterdir()):
        return None
    csv_path = rd / "scores" / "ablation_per_lang.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{rd.name} has generation outputs but no scores/ablation_per_lang.csv — "
            f"run `bash task-neuron/rescore.sh` first."
        )
    return read_per_lang_csv(csv_path)


def capability(mer: float) -> float:
    """IGT capability C = 1 − min(MER, 1); matches MT's higher-is-better ChrF++."""
    return 1.0 - min(mer, 1.0)


def build_damage_table(model_data: dict, lang_set: str,
                       conditions: list[str] | None = None) -> tuple[dict, list[str]]:
    """
    Per-language damage under the capability framing. Keys per language:
      d_mt_<c>, d_igt_<c>    absolute damage (ChrF++ / capability units)
      rd_mt_<c>, rd_igt_<c>  relative damage (fraction of baseline lost)
    where <c> ∈ {mt, igt, random, ...} derived from the condition name.

    Languages failing the baseline-competence guard (config.GUARD_*) are dropped.
    Returns (table, dropped_glottocodes).
    """
    conditions = conditions or cfg.CONDITIONS_CORE
    b1, b2 = model_data["b1"][lang_set], model_data["b2"][lang_set]

    # Extra random draws (ablate-random-s<N>, from --random_seed) are averaged
    # into the single `ablate-random` control, so the baseline is a mean over
    # independent draws rather than one lucky or unlucky sample.
    extra_random = sorted(c for c in set(b1) & set(b2)
                          if c.startswith("ablate-random-s"))
    if extra_random:
        print(f"    [random] pooling {1 + len(extra_random)} draws: "
              f"ablate-random + {extra_random}")

    ablations = [c for c in conditions if c != "none"]
    if not all(c in b1 and c in b2 for c in conditions):
        return {}, []

    common = (set.intersection(*(set(b1[c]) for c in conditions))
              & set.intersection(*(set(b2[c]) for c in conditions)))

    table, dropped = {}, []
    for gc in sorted(common):
        chrf_none = b2["none"][gc]["chrf"]
        mer_none  = b1["none"][gc]["mer"]
        if math.isnan(chrf_none) or math.isnan(mer_none):
            dropped.append(gc)
            continue
        cap_none = capability(mer_none)
        if cap_none < cfg.GUARD_MIN_CAP_IGT or chrf_none < cfg.GUARD_MIN_CHRF_MT:
            dropped.append(gc)
            continue

        row, ok = {"baseline_chrf": chrf_none, "baseline_cap_igt": cap_none}, True
        for cond in ablations:
            key = cond.replace("ablate-", "").replace("MT", "mt").replace("IGT", "igt")
            # For the random control, average over every available draw.
            srcs = [cond] + extra_random if cond == "ablate-random" else [cond]
            chrfs = [b2[c][gc]["chrf"] for c in srcs if gc in b2.get(c, {})]
            mers  = [b1[c][gc]["mer"]  for c in srcs if gc in b1.get(c, {})]
            if not chrfs or not mers:
                ok = False
                break
            d_mt  = chrf_none - (sum(chrfs) / len(chrfs))
            d_igt = cap_none - (sum(capability(m) for m in mers) / len(mers))
            if math.isnan(d_mt) or math.isnan(d_igt):
                ok = False
                break
            if len(srcs) > 1:
                row["n_random_draws"] = len(chrfs)
            row[f"d_mt_{key}"]   = d_mt
            row[f"d_igt_{key}"]  = d_igt
            row[f"rd_mt_{key}"]  = d_mt / chrf_none
            row[f"rd_igt_{key}"] = d_igt / cap_none
        if ok:
            table[gc] = row
        else:
            dropped.append(gc)
    return table, dropped


def col(table: dict, key: str) -> np.ndarray:
    """Column `key` of a damage table as an array ordered by sorted glottocode."""
    return np.array([table[gc][key] for gc in sorted(table)])


# ─────────────────────────────────────────────────────────────────────────────
# RQ3: per-layer neuron overlap (precomputed by task-neuron/overlap.py)
# ─────────────────────────────────────────────────────────────────────────────

def load_layer_overlap(model: str, k: float, region: str) -> dict | None:
    """
    Read the precomputed overlap summary for one run. Returns
    {layers, task_ious, rand_means, rand_stds, global_task_iou, global_rand_mean}
    or None when absent. These files exist even for runs with no ablation data.
    """
    path = run_dir(model, k, region) / f"overlap_{k_str(k)}_{region}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_neuron_set(path: Path) -> set[tuple[int, int]] | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return {(int(layer), int(nid)) for layer, nids in d.items() for nid in nids}


def neuron_set_sizes(model: str, k: float, region: str) -> dict | None:
    """Pooled set sizes and IoU between the IGT (b1) and MT (b2) neuron sets."""
    igt = load_neuron_set(cfg.TASK_NEURON_CACHE / f"neurons_{model}_b1_{k_str(k)}_{region}.json")
    mt  = load_neuron_set(cfg.TASK_NEURON_CACHE / f"neurons_{model}_b2_{k_str(k)}_{region}.json")
    if igt is None or mt is None:
        return None
    inter, union = igt & mt, igt | mt
    return {
        "n_igt": len(igt), "n_mt": len(mt), "n_inter": len(inter),
        "iou": len(inter) / len(union) if union else float("nan"),
        "frac_igt_in_mt": len(inter) / len(igt) if igt else float("nan"),
        "frac_mt_in_igt": len(inter) / len(mt) if mt else float("nan"),
        "size_ratio_mt_over_igt": len(mt) / len(igt) if igt else float("nan"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────

def wilcoxon_paired(x, y, alternative: str) -> dict:
    """
    Paired Wilcoxon signed-rank of x vs y ('greater' ⇒ H1: x > y).
    Effect size is the rank-biserial correlation on non-zero differences.
    """
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    n = len(diff)
    if n < 5:
        return {"n": n, "p": float("nan"), "r": float("nan"), "stat": float("nan")}
    try:
        res = scipy_stats.wilcoxon(diff, alternative=alternative, zero_method="zsplit")
    except ValueError:
        return {"n": n, "p": float("nan"), "r": float("nan"), "stat": float("nan")}
    nz = diff[diff != 0]
    if len(nz):
        ranks = scipy_stats.rankdata(np.abs(nz))
        r = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
    else:
        r = 0.0
    return {"n": n, "p": float(res.pvalue), "r": float(r), "stat": float(res.statistic)}


def boot_median_ci(x, B: int | None = None, seed: int | None = None):
    """Median and 95% percentile bootstrap CI over the sample (languages)."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed if seed is not None else cfg.BOOTSTRAP_SEED)
    B = B or cfg.BOOTSTRAP_B
    boots = np.median(x[rng.integers(0, len(x), size=(B, len(x)))], axis=1)
    return float(np.median(x)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm–Bonferroni step-down correction; NaNs pass through."""
    valid = {k: v for k, v in pvals.items() if v is not None and not math.isnan(v)}
    if not valid:
        return dict(pvals)
    out, running, m = {}, 0.0, len(valid)
    for i, name in enumerate(sorted(valid, key=lambda k: valid[k])):
        running = max(running, min(1.0, (m - i) * valid[name]))
        out[name] = running
    return {k: out.get(k, v) for k, v in pvals.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Mixed-effects helpers
# ─────────────────────────────────────────────────────────────────────────────

def fit_mixedlm(formula: str, data: pd.DataFrame) -> tuple:
    """
    Fit MixedLM with fallback RE structures:
      - If each (lang, model) cell has 1 row: crossed (1|lang) + (1|model)
        via single-group vc_formula (avoiding statsmodels' nested-vc degeneracy).
      - If (lang, model) cells have repeated rows (e.g., multiple conditions):
        (1|lang) + (1|lang:model) with explicit re_formula='1'.
      Fallbacks: (1|lang) + C(model) fixed  →  (1|lang).
    Returns (fit, re_structure_used).
    """
    import statsmodels.formula.api as smf

    data = data.reset_index(drop=True).copy()
    has_repeated_cells = bool(
        {"lang", "model"}.issubset(data.columns)
        and data.duplicated(subset=["lang", "model"]).any()
    )
    for re_struct in ["lang+model", "lang+C(model)_fixed", "lang"]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if re_struct == "lang+model":
                    if has_repeated_cells:
                        md = smf.mixedlm(
                            formula, data=data, groups=data["lang"],
                            re_formula="1",
                            vc_formula={"model": "0 + C(model)"},
                        )
                    else:
                        data["_one"] = 1
                        md = smf.mixedlm(
                            formula, data=data, groups=data["_one"],
                            re_formula="0",
                            vc_formula={"lang": "0 + C(lang)", "model": "0 + C(model)"},
                        )
                elif re_struct == "lang+C(model)_fixed":
                    md = smf.mixedlm(formula + " + C(model)", data=data, groups=data["lang"])
                else:
                    md = smf.mixedlm(formula, data=data, groups=data["lang"])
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
                print(f"[common] All RE structures failed: {exc}")
            else:
                print(f"[common] RE={re_struct} failed ({exc}); trying next")
    return None, "none"


def coef(fit, name: str) -> dict:
    if fit is None or name not in fit.params.index:
        return {}
    ci = fit.conf_int()
    return {"coef": float(fit.params[name]), "se": float(fit.bse[name]),
            "z": float(fit.tvalues[name]), "p": float(fit.pvalues[name]),
            "ci_lo": float(ci.loc[name, 0]), "ci_hi": float(ci.loc[name, 1])}


def wald_contrast(fit, term1: str, term2: str) -> dict:
    """Wald contrast term1 − term2 from the parameter covariance matrix."""
    if fit is None:
        return {}
    names = list(fit.params.index)
    if term1 not in names or term2 not in names:
        return {}
    i1, i2 = names.index(term1), names.index(term2)
    c = float(fit.params.iloc[i1] - fit.params.iloc[i2])
    cov = fit.cov_params()
    se = math.sqrt(max(float(cov.iloc[i1, i1] + cov.iloc[i2, i2] - 2 * cov.iloc[i1, i2]), 0.0))
    z = c / se if se > 0 else float("nan")
    p = float(2 * scipy_stats.norm.sf(abs(z))) if not math.isnan(z) else float("nan")
    return {"coef": c, "se": se, "z": z, "p": p,
            "ci_lo": c - 1.96 * se, "ci_hi": c + 1.96 * se}


def nakagawa_r2(fit) -> tuple[float, float]:
    """Marginal and conditional R² (Nakagawa & Schielzeth 2013)."""
    try:
        sigma2_f = float(np.var(fit.model.exog @ fit.fe_params, ddof=0))
        sigma2_r = float(fit.cov_re.iloc[0, 0]) if getattr(fit.cov_re, "size", 0) > 0 else 0.0
        if getattr(fit, "vcomp", None) is not None:
            for v in np.atleast_1d(fit.vcomp):
                if not np.isnan(float(v)):
                    sigma2_r += float(v)
        total = sigma2_f + sigma2_r + float(fit.scale)
        if total <= 0:
            return float("nan"), float("nan")
        return sigma2_f / total, (sigma2_f + sigma2_r) / total
    except Exception as exc:
        print(f"[common] Nakagawa R² failed: {exc}")
        return float("nan"), float("nan")
