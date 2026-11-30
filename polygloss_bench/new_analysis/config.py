"""
polygloss_bench/new_analysis/config.py — every tunable for the final analyses.

★ THIS FILE CONTROLS WHICH MODELS THE ANALYSES READ. ★
  MODELS_RQ12 — behavioural set for rq1.py / rq2.py
  MODELS_RQ3  — ablated set for rq3.py

⚠ THE TWO LISTS USE DIFFERENT NAMING SCHEMES. ⚠
  MODELS_RQ12 entries must equal the `model` column of the conditions dataframe,
    which is the directory name under results/bench/  →  "Tower-Plus-9B"
  MODELS_RQ3 entries must equal the task-neuron ModelSpec short_name, which is
    the directory prefix under task-neuron/outputs/   →  "TowerPlus-9B"
  Those really do differ for Tower. Getting it wrong makes rq3.py silently find
  no data for that model. Run `python -m polygloss_bench.new_analysis.config`
  to validate both lists against what is actually on disk.

Adding a model end-to-end touches five lists — this file is only the last step:
  1. run_conditions_all.sh   ALL_MODELS     generate b1/b2/g1/g1l/g1g/g2/s1/s2
  2. run_ppl_scores_all.sh   ALL_MODELS     perplexity → src_bpc
  3. polygloss_bench/analyze.py  MODEL_META  admits it to the dataframe (+family, params)
  4. task-neuron/config.py   ModelSpec(...)  and run_neuron_ablation.sh ALL_MODELS
                                             (RQ3 ablation only)
  5. this file               MODELS_RQ12 / MODELS_RQ3

Experiment map:
  rq1.py  E1 Table 1 · E2 · E3 Fig 1
  rq2.py  E4 Fig 2/2b · E5 Fig 3 · E6 Fig 4
  rq3.py  descriptives Fig 5 · E7 · E8 Fig 6/6b/A1
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Excluded from every analysis (394 of the 395 dataset languages are used).
# cupe1243 (Cupeño)'s gold glosses are all-uppercase grammatical labels, which
# triggered the stem-F1 guard bug in glossing/src/glossing/eval.py — even with
# that fixed, it's judged unreliable enough to drop rather than keep as a
# one-off special case. Single source of truth: every loader that reads
# per-language data (common.load_dataframe, common.read_per_lang_csv,
# language_table.py) filters against this set.
EXCLUDE_LANGS = {"cupe1243"}

# ═════════════════════════════════════════════════════════════════════════════
# ★ MODEL SELECTION ★
# ═════════════════════════════════════════════════════════════════════════════

# RQ1 + RQ2 behavioural set. Names must match the `model` column of the
# conditions dataframe built by polygloss_bench/cond_analysis.py.
MODELS_RQ12 = [
    "Qwen3-0.6B",
    "Qwen3-1.7B",
    "Qwen3-4B",
    "Qwen3-8B",                 # also the RQ3 ablation model
    "Qwen3-14B",
    "Qwen3-32B",

    "Qwen3.5-0.8B",
    "Qwen3.5-2B",
    "Qwen3.5-4B",
    "Qwen3.5-9B",
    "Qwen3.5-27B",

    "Llama-3.2-1B-Instruct",
    "Llama-3.2-3B-Instruct",
    "Llama-3.1-8B-Instruct",

    "EuroLLM-1.7B-Instruct",
    "EuroLLM-9B-Instruct",
    "EuroLLM-22B-Instruct-2512",

    "gemma-4-E2B-it",
    "gemma-4-E4B-it",
    "gemma-4-12B-it",

    # Not in the paper; would need the conditions pipeline + perplexity first.
    # "Tower-Plus-9B",
    # "TowerInstruct-7B-v0.2",   # same, if you want the second Tower point
]

# RQ3 ablation set — task-neuron short_names (dir prefix under
# task-neuron/outputs/), NOT the results/bench names used above.
MODELS_RQ3 = [
    "Qwen3.5-9B",
    "Llama-3.1-8B",
    "Qwen3-8B",
    "EuroLLM-9B",
    # "TowerPlus-9B",     # note: no hyphen before "Plus" — matches ModelSpec short_name
    "Gemma4-E4B",
]

# Rebuttal check: do the headline findings survive dropping every Qwen model?
# Qwen3/Qwen3.5 are 11 of MODELS_RQ12's 20 models (a majority) and are noted as
# less English-centric than the remaining families (Llama, EuroLLM, Gemma) —
# see polygloss_bench/new_analysis/rebuttal.py.
MODELS_RQ12_NO_QWEN = [m for m in MODELS_RQ12 if not m.startswith("Qwen")]
MODELS_RQ3_NO_QWEN  = [m for m in MODELS_RQ3 if not m.startswith("Qwen")]

# Short labels for figure panels (falls back to the raw name).
MODEL_DISPLAY = {
    "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "Llama-3.2-1B-Instruct": "Llama-3.2-1B",
    "Llama-3.2-3B-Instruct": "Llama-3.2-3B",
    "EuroLLM-1.7B-Instruct": "EuroLLM-1.7B",
    "EuroLLM-9B-Instruct": "EuroLLM-9B",
    "EuroLLM-22B-Instruct-2512": "EuroLLM-22B",
    "gemma-4-E2B-it": "Gemma-4-E2B",
    "gemma-4-E4B-it": "Gemma-4-E4B",
    "gemma-4-12B-it": "Gemma-4-12B",
    # # "Tower-Plus-9B": "Tower+-9B",
    # # "TowerPlus-9B": "Tower+-9B",        # RQ3 spelling of the same model
    # "TowerInstruct-7B-v0.2": "Tower-7B",
    "Gemma4-E4B": "Gemma-4-E4B",        # RQ3 spelling
}


def display(model: str) -> str:
    return MODEL_DISPLAY.get(model, model)


# ═════════════════════════════════════════════════════════════════════════════
# RQ3 ablation settings
# ═════════════════════════════════════════════════════════════════════════════

K_HEADLINE   = 0.25    # the pre-specified headline k (Fig 6b, cross-model verdict)
K_UNSATURATED = 0.10   # reported alongside the headline as the unsaturated check
K_MAIN_MAX   = 0.25    # main-text figures span k ≤ this; larger k → appendix Fig A1
SATURATION   = 0.90    # median relative damage above this is flagged as saturated

REGION_PRIMARY   = "target"    # headline region
REGION_SECONDARY = "source"    # regenerated with a _source suffix
REGIONS   = [REGION_PRIMARY, REGION_SECONDARY]
LANG_SETS = ["seen", "unseen"]

# Conditions read from scores/ablation_per_lang.csv.
CONDITIONS_CORE = ["none", "ablate-MT", "ablate-IGT", "ablate-random"]
CONDITIONS_SETDIFF = ["ablate-mt-only", "ablate-igt-only"]   # missing for EuroLLM

# Baseline-competence guard: languages below these are dropped from RQ3 (no
# measurable competence to damage, unstable denominators).
GUARD_MIN_CAP_IGT = 0.05    # capability C = 1 − min(MER, 1)
GUARD_MIN_CHRF_MT = 5.0     # ChrF++ (0–100)

# ═════════════════════════════════════════════════════════════════════════════
# Statistics
# ═════════════════════════════════════════════════════════════════════════════

ALPHA          = 0.05
BOOTSTRAP_B    = 2000
BOOTSTRAP_SEED = 42

# RQ1 control block (M3): exposure, scale, family, typology, morphology.
# Use common.m3_formula(df) rather than M3_BASE directly — it appends the
# imputation indicator only when the sample actually contains imputed rows
# (an all-constant indicator would make the fit singular).
M3_BASE = "src_bpc_z + log_params_z + C(model_family) + l2v_dist_z + mpw_z"

# ── Typological distance: impute rather than drop ────────────────────────────
# Five languages have no ISO 639-3 code, so lang2vec cannot reach them (East
# Mansi, Surgut Khanty, and three pidgins). Dropping them costs whole languages
# from RQ1 only; a sentinel like -1.0 is far worse — real distances live in
# [0, 0.54], so -1.0 lands ~7 SD out, inflates the predictor's SD by 2.3x and
# shifts every other language's z-score by ~0.44. Instead: impute the family
# median (global median as fallback) and carry a 0/1 indicator so the l2v
# coefficient is still estimated from measured values only.
IMPUTE_L2V    = True
L2V_INDICATOR = "l2v_imputed"

# ═════════════════════════════════════════════════════════════════════════════
# Paths
# ═════════════════════════════════════════════════════════════════════════════

TASK_NEURON_OUTPUTS = REPO_ROOT / "task-neuron" / "outputs"
TASK_NEURON_CACHE   = REPO_ROOT / "task-neuron" / "cache"
RESULTS_BENCH       = REPO_ROOT / "results" / "bench"
ANALYSIS_OUT        = REPO_ROOT / "polygloss_bench" / "analysis" / "new"
DATAFRAME_CANDIDATES = [
    REPO_ROOT / "polygloss_bench" / "analysis" / "dataframe.parquet",
    REPO_ROOT / "polygloss_bench" / "analysis" / "old" / "dataframe.parquet",
]
MPW_PATH = REPO_ROOT / "polygloss_bench" / "data" / "mpw.json"

# ═════════════════════════════════════════════════════════════════════════════
# Figure style — 2-column paper
# ═════════════════════════════════════════════════════════════════════════════
#
# Palette drawn from the Okabe-Ito colour-blind-safe set. Identity is never
# colour-alone: line style carries it too, so the figures survive greyscale
# printing.

C_IGT    = "#00B386"   # analysis / glossing — solid, bluish green (slightly more vivid)
C_MT     = "#E6398C"   # use / translation  — dashed, vivid pink
C_RANDOM = "#6e6e6e"   # baseline           — dotted, recessive
C_NEUTRAL = "#333333"

# Random-ablation controls in the RQ3 damage figures (rd_igt_random /
# rd_mt_random) are a baseline for a SPECIFIC damaged task, not a
# task-neutral quantity like the Fig 5 neuron-overlap random baseline above
# (which stays C_RANDOM) — so they're shaded a darkened version of C_IGT/C_MT
# itself (55% value, same hue), not an unrelated colour, so a reader reads
# "control for the bar next to it" at a glance rather than "a third,
# unrelated condition".
C_RANDOM_IGT = "#006249"   # dark green — random control for damage TO IGT (darkened C_IGT)
C_RANDOM_MT  = "#7E1F4D"   # dark pink  — random control for damage TO MT  (darkened C_MT)

LS_IGT, LS_MT, LS_RANDOM = "-", "--", ":"
MK_IGT, MK_MT = "o", "s"

# Condition / content-type colours — deliberately distinct from C_IGT/C_MT.
# Those two are reserved for TASK identity (green = IGT, pink = MT) wherever
# a figure encodes which task a quantity belongs to; conditions (self vs
# gold) and gloss-content types (gram vs lex) are a different axis and must
# not borrow the task colours, or a reader skimming figures picks up the
# wrong association (e.g. "self" is not "MT").
C_SELF = "#0072B2"   # condition: self-generated signal — blue
C_GOLD = "#E69F00"   # condition: gold signal — orange
C_GRAM = "#D55E00"   # gloss content: grammatical — vermillion
C_LEX  = "#56B4E9"   # gloss content: lexical — sky blue

# Ordinal teal ramp for BPC terciles in Fig 1 (light → dark = high → low
# exposure), ending at C_IGT so the darkest step matches the IGT colour.
RAMP_BLUE = ["#a8ddd0", "#4fb99d", "#009E73"]

LABEL_IGT    = "IGT (analysis)"
LABEL_MT     = "MT (use)"
LABEL_RANDOM = "random"


def apply_plot_style() -> None:
    """Set rcParams once per script. Large type for 2-column reduction; only
    left and bottom spines; no on-figure clutter."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.grid": False,
        "grid.alpha": 0.2,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.5,
        "errorbar.capsize": 4,
        "pdf.fonttype": 42,      # embed TrueType so LaTeX/viewers render text properly
        "ps.fonttype": 42,
    })


def save_fig(fig, out_dir: Path, name: str) -> None:
    """Write <name>.pdf (deliverable) and <name>.png (for eyeballing)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"[fig] → {out_dir / name}.pdf")


# ── Layout ───────────────────────────────────────────────────────────────────
# A figure laid out as one long row of model panels stops being legible once the
# model set grows: at 6 models a `2.7 * n` figure is 16.2in, which LaTeX scales to
# 0.39x at a two-column text width, taking 13pt axis labels down to ~5pt. Cap the
# total width and wrap panels onto more rows instead.

TEXT_WIDTH_IN = 6.3     # one column-pair of a 2-column paper
MAX_PANEL_COLS = 3      # model panels per row before wrapping


def grid_shape(n_panels: int, max_cols: int = MAX_PANEL_COLS) -> tuple[int, int]:
    """
    (n_rows, n_cols) for n_panels, wrapping at max_cols and BALANCED — pick the
    row count first, then spread panels evenly over it. Naively taking
    n_cols = max_cols leaves ragged layouts (4 panels → 3 + 1, with a mostly
    empty second row); balancing gives 2 + 2.
    """
    if n_panels <= 0:
        return 1, 1
    n_rows = -(-n_panels // max_cols)         # ceil
    n_cols = -(-n_panels // n_rows)           # ceil, spread evenly
    return n_rows, n_cols


def fig_width(n_cols: int, per_col: float = 3.1) -> float:
    """
    Total width for n_cols panels, never exceeding the text width. `per_col` is
    generous on purpose: once panels wrap onto several rows the figure should
    still fill the column, otherwise a 2-column layout wastes a third of the
    width and ends up tall and thin.
    """
    return min(TEXT_WIDTH_IN, max(per_col * n_cols, 3.2))


# ═════════════════════════════════════════════════════════════════════════════
# Validation — `python -m polygloss_bench.new_analysis.config`
# ═════════════════════════════════════════════════════════════════════════════

def validate() -> int:
    """Check both model lists against what is on disk. Returns an exit code.

    The two lists use different naming schemes (see the module docstring), and a
    typo makes an analysis silently skip a model rather than fail, so check here.
    """
    problems = 0

    print("MODELS_RQ12 — expects results/bench/<name>/cond_<c>_scores.json for all 8 conditions")
    for m in MODELS_RQ12:
        d = RESULTS_BENCH / m
        conds = sorted(p.stem[len("cond_"):-len("_scores")] for p in d.glob("cond_*_scores.json")) if d.is_dir() else []
        ppl = (d / "ppl_scores.json").exists()
        need = {"b1", "b2", "g1", "g1l", "g1g", "g2", "s1", "s2"}
        missing = sorted(need - set(conds))
        ok = d.is_dir() and not missing and ppl
        if not ok:
            problems += 1
        why = []
        if not d.is_dir():
            why.append("NO results/bench dir")
        if missing:
            why.append(f"missing conds {missing}")
        if d.is_dir() and not ppl:
            why.append("no ppl_scores.json")
        print(f"  {'ok ' if ok else 'XX '} {m:<28} {'; '.join(why)}")

    print("\nMODELS_RQ3 — expects task-neuron/outputs/<name>_k*_<region>/ runs")
    for m in MODELS_RQ3:
        # Match common.discover_k_values exactly: plain Tan runs only, so
        # `_lape`/`_contrastive` dirs are not counted as usable RQ3 runs.
        runs = [d for r in REGIONS for d in TASK_NEURON_OUTPUTS.glob(f"{m}_k*_{r}")]
        runs = sorted(runs)
        scored = [r for r in runs if (r / "scores" / "ablation_per_lang.csv").exists()]
        ks = sorted({r.name.split("_k")[1].split("_")[0].replace("p", ".") for r in scored})
        ok = bool(scored)
        if not ok:
            problems += 1
        print(f"  {'ok ' if ok else 'XX '} {m:<28} "
              f"{len(scored)}/{len(runs)} scored runs" + (f", k={ks}" if ks else ""))

    print(f"\n{'ALL GOOD' if problems == 0 else f'{problems} problem(s) — see XX rows above'}")
    return 1 if problems else 0


if __name__ == "__main__":
    import sys
    sys.exit(validate())
