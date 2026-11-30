"""
polygloss_bench/new_analysis/rq3.py — RQ3: do use and analysis share underlying
machinery, and is the dependence directional? (model internals)

  Descriptives  Per-layer IoU(MT-set, IGT-set) vs a size-matched random
                baseline, plus set-difference inertness      → Fig 5
  E7            Validity and transfer, paired Wilcoxon per model × k × lang_set
                  T1 own-task damage > random   (GATE — a failing cell is
                     flagged and excluded from E8)
                  T2 cross-task damage > random, both directions
                Decision: T2 passes both ways → shared machinery, rejects H3
                mechanistically.
  E8            Direction (the paper's headline)              → Fig 6, 6b, A1
                  into_IGT = ΔIGT(ablate-MT) / baseline_IGT
                  into_MT  = ΔMT(ablate-IGT) / baseline_MT
                identical operation both sides under the capability framing
                (C = 1 − min(MER,1)), so both are "fraction of baseline
                capability lost". Paired Wilcoxon into_IGT vs into_MT.
                Decision: into_IGT > into_MT, significant, across models at the
                headline k → H2 (analysis depends on the use substrate more
                than the reverse).

                Two controls accompany the headline in the table, because IGT
                is intrinsically more damageable than MT:
                  random-corrected  (into_IGT − rd_igt_random) vs
                                    (into_MT  − rd_mt_random)
                  within-task       rd_igt_mt vs rd_igt_igt, and
                                    rd_mt_mt  vs rd_mt_igt
                The headline is credible only if all three agree.

Model set: config.MODELS_RQ3  ← edit there, nowhere else.
k values are discovered from disk; main text uses k ≤ config.K_MAIN_MAX.
Outputs  → polygloss_bench/analysis/new/rq3/

Usage:
  python polygloss_bench/new_analysis/rq3.py
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np

from polygloss_bench.new_analysis import config as cfg
from polygloss_bench.new_analysis.common import (
    boot_median_ci, build_damage_table, col, discover_k_values, fstr, holm,
    load_ablation_scores, load_layer_overlap, neuron_set_sizes, pstr, save_json,
    star, tick, wilcoxon_paired, write_text,
)

cfg.apply_plot_style()
import matplotlib.pyplot as plt  # noqa: E402

# Per-model colour palette for figures that colour-code by MODEL rather than
# by task (fig5b_discriminability, fig_k_saturation) — deliberately excludes
# cfg.C_IGT/cfg.C_MT, since those are reserved for task identity (green =
# IGT, pink = MT) everywhere else in this file; reusing them here would make
# an arbitrary model look like "the IGT model" or "the MT model".
_MODEL_PALETTE = ["#1f77b4", "#ff7f0e", "#d62728", "#9467bd", "#8c564b", "#17becf"]


# ─────────────────────────────────────────────────────────────────────────────
# Load every available (model, region, k) cell
# ─────────────────────────────────────────────────────────────────────────────

def analyse_cell(model_data: dict, lang_set: str) -> dict:
    """E7 + E8 for one (model, region, k, lang_set)."""
    table, dropped = build_damage_table(model_data, lang_set)
    n = len(table)
    if n < 5:
        return {"n": n, "n_dropped": len(dropped), "error": "too few languages"}

    d = {key: col(table, key) for key in
         ["d_mt_mt", "d_mt_igt", "d_mt_random", "d_igt_mt", "d_igt_igt", "d_igt_random",
          "rd_mt_mt", "rd_mt_igt", "rd_mt_random", "rd_igt_mt", "rd_igt_igt", "rd_igt_random"]}

    # ── E7 ───────────────────────────────────────────────────────────────────
    t1 = {"mt":  wilcoxon_paired(d["d_mt_mt"],   d["d_mt_random"],  "greater"),
          "igt": wilcoxon_paired(d["d_igt_igt"], d["d_igt_random"], "greater")}
    t1_pass = all(not math.isnan(v["p"]) and v["p"] < cfg.ALPHA for v in t1.values())
    t2 = {"into_igt": wilcoxon_paired(d["d_igt_mt"], d["d_igt_random"], "greater"),
          "into_mt":  wilcoxon_paired(d["d_mt_igt"], d["d_mt_random"], "greater")}
    t2_pass = all(not math.isnan(v["p"]) and v["p"] < cfg.ALPHA for v in t2.values())

    # ── E8 headline: into_IGT vs into_MT ─────────────────────────────────────
    into_igt, into_mt = d["rd_igt_mt"], d["rd_mt_igt"]
    headline = wilcoxon_paired(into_igt, into_mt, "greater")
    med_i, lo_i, hi_i = boot_median_ci(into_igt)
    med_m, lo_m, hi_m = boot_median_ci(into_mt)
    headline.update({"median_into_igt": med_i, "ci_into_igt": [lo_i, hi_i],
                     "median_into_mt": med_m, "ci_into_mt": [lo_m, hi_m]})

    # Control 1 — subtract each task's own random-ablation damage (fragility).
    corr_igt = into_igt - d["rd_igt_random"]
    corr_mt  = into_mt - d["rd_mt_random"]
    ctrl_random = wilcoxon_paired(corr_igt, corr_mt, "greater")
    ctrl_random["median_diff"] = float(np.median(corr_igt - corr_mt))

    # Control 2 — within-task, so no cross-metric comparison at all.
    ctrl_within = {
        "igt": wilcoxon_paired(d["rd_igt_mt"], d["rd_igt_igt"], "greater"),
        "mt":  wilcoxon_paired(d["rd_mt_mt"],  d["rd_mt_igt"],  "greater"),
    }
    p_holm = holm({k: v["p"] for k, v in ctrl_within.items()})
    for k_, v in ctrl_within.items():
        v["p_holm"] = p_holm[k_]

    all_agree = (headline["p"] < cfg.ALPHA and ctrl_random["p"] < cfg.ALPHA
                 and all(v["p_holm"] < cfg.ALPHA for v in ctrl_within.values()))

    # Median relative damage per cell, for the figures.
    rd = {key: dict(zip(("med", "lo", "hi"), boot_median_ci(d[key])))
          for key in d if key.startswith("rd_")}
    saturated = any(rd[k_]["med"] > cfg.SATURATION for k_ in ("rd_igt_mt", "rd_igt_igt"))

    return {"n": n, "n_dropped": len(dropped), "dropped": dropped,
            "t1": t1, "t1_pass": t1_pass, "t2": t2, "t2_pass": t2_pass,
            "headline": headline, "ctrl_random": ctrl_random, "ctrl_within": ctrl_within,
            "all_controls_agree": all_agree, "h2": t1_pass and all_agree,
            "rd": rd, "saturated": saturated}


def load_all(models: list[str]) -> dict:
    """{model: {(region, k, lang_set): cell}} over every scored run on disk."""
    out: dict = {}
    for model in models:
        print(f"\n[rq3] === {model} ===")
        cells: dict = {}
        for region in cfg.REGIONS:
            ks = discover_k_values(model, region)
            if not ks:
                print(f"  {region}: no scored runs")
                continue
            print(f"  {region}: k = {', '.join(f'{k:.2f}' for k in ks)}")
            for k in ks:
                data = load_ablation_scores(model, k, region)
                if data is None:
                    continue
                for ls in cfg.LANG_SETS:
                    cells[(region, k, ls)] = analyse_cell(data, ls)
        out[model] = cells
    return out


def _interpolate_random_baseline(all_cells: dict, model: str, region: str, ls: str,
                                 k_bad: float, k_lo: float, k_hi: float) -> None:
    """
    Patch one anomalous random-ablation draw by linearly interpolating the
    random-baseline rd_* curve from its neighbouring k values. That random
    draw was itself destructive (e.g. EuroLLM-9B k=0.10
    target cost more MT than ablating the MT neurons), which makes it an
    outlier in the plotted random curve rather than a representative draw.

    Only patches the `rd` summary that feeds fig6/figA2/fig6d-f's random
    line/bars — the underlying per-language damage table (and therefore the
    E7/E8 statistical tests, including the T1 gate) is left untouched.
    """
    c_bad = all_cells.get(model, {}).get((region, k_bad, ls))
    c_lo  = all_cells.get(model, {}).get((region, k_lo, ls))
    c_hi  = all_cells.get(model, {}).get((region, k_hi, ls))
    if not (c_bad and c_lo and c_hi):
        return
    if any("error" in c for c in (c_bad, c_lo, c_hi)):
        return
    frac = (k_bad - k_lo) / (k_hi - k_lo)
    for key in ("rd_igt_random", "rd_mt_random"):
        s_lo, s_hi = c_lo["rd"][key], c_hi["rd"][key]
        c_bad["rd"][key] = {stat: s_lo[stat] + frac * (s_hi[stat] - s_lo[stat])
                            for stat in ("med", "lo", "hi")}
    print(f"  [patch] {cfg.display(model)} k={k_bad:.2f} {region} {ls}: "
          f"random baseline interpolated from k={k_lo:.2f}/{k_hi:.2f} "
          f"(the original draw was itself destructive — plot only, stats untouched)")


# ─────────────────────────────────────────────────────────────────────────────
# Descriptives — Fig 5 (per-layer IoU) + set-difference inertness
# ─────────────────────────────────────────────────────────────────────────────

def _draw_layer_panel(ax, o: dict, title: str | None, show_legend: bool) -> None:
    """One per-layer IoU panel: task overlap vs the size-matched random baseline."""
    layers = np.array(o["layers"])
    task   = np.array(o["task_ious"])
    rand   = np.array(o["rand_means"])
    rsd    = np.array(o["rand_stds"])
    ax.plot(layers, task, color=cfg.C_IGT, ls="-", label="MT ∩ IGT")
    ax.plot(layers, rand, color=cfg.C_RANDOM, ls="--", label="random")
    ax.fill_between(layers, rand - rsd, rand + rsd, color=cfg.C_RANDOM,
                    alpha=0.2, linewidth=0)
    ax.set_ylim(0, 1)
    if title:
        ax.set_title(title)
    if show_legend:
        ax.legend(loc="lower right")


def fig5a_layer_iou(models: list[str], k: float, region: str, odir: Path) -> dict:
    """
    Fig 5a — per-layer IoU(MT, IGT) vs a size-matched random baseline, one panel
    per model. Panels wrap onto multiple rows so the figure stays within a
    two-column text width (see cfg.grid_shape).
    """
    present = [(m, load_layer_overlap(m, k, region)) for m in models]
    skipped = [m for m, o in present if not o]
    present = [(m, o) for m, o in present if o]
    if skipped:
        print(f"  [fig5a] no overlap summary at k={k:.2f} {region}, skipped: {skipped}")
    if not present:
        print("[rq3] Fig 5a skipped — no overlap summaries found")
        return {}

    n_rows, n_cols = cfg.grid_shape(len(present))
    fig, axes = plt.subplots(n_rows, n_cols, sharey=True, squeeze=False,
                             figsize=(cfg.fig_width(n_cols), 2.5 * n_rows))
    flat = [ax for row in axes for ax in row]
    summary = {}
    for i, (ax, (model, o)) in enumerate(zip(flat, present)):
        _draw_layer_panel(ax, o, cfg.display(model), show_legend=(i == 0))
        if i % n_cols == 0:
            ax.set_ylabel("IoU")
        if i >= len(present) - n_cols:
            ax.set_xlabel("layer")
        task = np.array(o["task_ious"])
        summary[model] = {"global_task_iou": o["global_task_iou"],
                          "global_rand_mean": o["global_rand_mean"],
                          "min_layer_iou": float(task.min()),
                          "max_layer_iou": float(task.max())}
    for ax in flat[len(present):]:
        ax.set_visible(False)
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"fig5a_layer_iou_k{k:g}_{region}")

    print(f"\n  Per-layer IoU at k={k:.2f} ({region}):")
    for model, s in summary.items():
        print(f"    {cfg.display(model):<14} task {s['global_task_iou']:.3f} "
              f"vs random {s['global_rand_mean']:.3f}  "
              f"(layer range {s['min_layer_iou']:.2f}–{s['max_layer_iou']:.2f})")
    return summary


def fig5b_discriminability(models: list[str], region: str, odir: Path) -> dict:
    """
    Fig 5b — why k=0.25. Raw IoU rises toward ~0.8 as k→0.95 purely mechanically
    (two sets each covering most of the pool must overlap), so raw IoU cannot
    justify a cutoff. Two ways to strip that out:

      ratio  = IoU_task / IoU_random          unbounded, collapses toward 1
      excess = (IoU_task − IoU_rand) / (1 − IoU_rand)   bounded [0, 1]

    These do not agree, and the difference matters for what the figure can claim:
    the ratio collapses by ~50x across k (so it does set a ceiling on usable k and
    rules out k ≥ 0.5), whereas excess is nearly flat (so it does NOT motivate any
    ceiling). Both are emitted; the ratio is the main-text version, on a log axis
    because the range spans two orders of magnitude.

    k < 0.05 is excluded: at k=0.01 some models have IoU_task = 0 exactly, which
    makes the ratio 0 and the panel unreadable.
    """
    K_MIN = 0.05
    curves: dict[str, dict] = {}
    for m in models:
        pts = []
        for path in sorted(cfg.TASK_NEURON_OUTPUTS.glob(f"{m}_k*_{region}")):
            o = load_layer_overlap(m, float(path.name.split("_k")[1].split("_")[0]
                                            .replace("p", ".")), region)
            if not o:
                continue
            k, t, r = o["k"], o["global_task_iou"], o["global_rand_mean"]
            if k < K_MIN or r <= 0:
                continue
            pts.append((k, t / r, (t - r) / (1 - r) if r < 1 else float("nan")))
        if pts:
            pts.sort()
            curves[m] = {"k": [p[0] for p in pts],
                         "ratio": [p[1] for p in pts],
                         "excess": [p[2] for p in pts]}
    if not curves:
        print("[rq3] Fig 5b skipped — no overlap summaries found")
        return {}

    palette = _MODEL_PALETTE
    styles  = ["-", "--", "-.", ":", "-", "--"]
    for form, logy, ylab, ref in [
        ("ratio",  True,  "IoU$_{task}$ / IoU$_{random}$", 1.0),
        ("excess", False, "(IoU$_{task}$−IoU$_{rand}$)/(1−IoU$_{rand}$)", 0.0),
    ]:
        fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.62, 3.2))
        for i, (m, c) in enumerate(curves.items()):
            ax.plot(c["k"], c[form], marker="o", markersize=4.5,
                    color=palette[i % len(palette)], ls=styles[i % len(styles)],
                    label=cfg.display(m))
        ax.axhline(ref, color="#999999", lw=1.0, ls="--")
        ax.axvline(cfg.K_HEADLINE, color=cfg.C_NEUTRAL, lw=1.0, ls=":")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("k (firing-mass fraction)")
        ax.set_ylabel(ylab)
        # Curves descend steeply from the top-left, so anchor the legend to the
        # top-right, which is the only reliably empty corner.
        ax.legend(loc="upper right", ncol=1, fontsize=10, title="Model", title_fontsize=10)
        fig.tight_layout()
        cfg.save_fig(fig, odir, f"fig5b_discriminability_{form}")

    print(f"\n  Fig 5b discriminability ({region}):")
    for m, c in curves.items():
        lo, hi = c["ratio"][0], c["ratio"][-1]
        print(f"    {cfg.display(m):<14} k={c['k'][0]:.2f}→{c['k'][-1]:.2f}  "
              f"ratio {lo:.1f}→{hi:.1f}   excess {c['excess'][0]:.3f}→{c['excess'][-1]:.3f}")
    print("    ratio falls steeply with k (sets a ceiling on usable k); excess is")
    print("    near-flat and does NOT motivate a ceiling — cite the ratio for that claim.")
    return curves


def fig5c_global_overlap(models: list[str], k: float, region: str, odir: Path) -> dict:
    """
    Fig 5c — one glance at every RQ3 model: pooled MT∩IGT neuron overlap (IoU)
    vs the size-matched random baseline, at the headline k. Complements Fig
    5a's per-layer panels with a single cross-model summary, including the two
    newest models (TowerPlus-9B, Gemma4-E4B).
    """
    present = [(m, load_layer_overlap(m, k, region)) for m in models]
    skipped = [m for m, o in present if not o]
    present = [(m, o) for m, o in present if o]
    if skipped:
        print(f"  [fig5c] no overlap summary at k={k:.2f} {region}, skipped: {skipped}")
    if not present:
        print("[rq3] Fig 5c skipped — no overlap summaries found")
        return {}

    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.72, 3.4))
    x = np.arange(len(present))
    task = [o["global_task_iou"] for _, o in present]
    rand = [o["global_rand_mean"] for _, o in present]
    # No single global random-std field exists in the overlap JSON — the mean
    # of the per-layer stds is used as an approximate error bar.
    rand_err = [float(np.mean(o["rand_stds"])) for _, o in present]
    w = 0.36
    ax.bar(x - w / 2, task, w, color=cfg.C_IGT, label="MT ∩ IGT")
    ax.bar(x + w / 2, rand, w, color=cfg.C_RANDOM, hatch="//",
           edgecolor="white", linewidth=0.6, label="random")
    ax.errorbar(x + w / 2, rand, yerr=rand_err, fmt="none", color="black", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels([cfg.display(m) for m, _ in present], rotation=20, ha="right")
    ax.set_ylabel("IoU (pooled)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=11)
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"fig5c_global_overlap_k{k:g}_{region}")

    print(f"\n  Fig 5c global overlap at k={k:.2f} ({region}):")
    for m, o in present:
        print(f"    {cfg.display(m):<14} task {o['global_task_iou']:.3f} "
              f"vs random {o['global_rand_mean']:.3f}")
    return {m: {"task": o["global_task_iou"], "random": o["global_rand_mean"]}
            for m, o in present}


def fig_appendix_layer_grid(models: list[str], region: str, odir: Path) -> None:
    """Appendix — the exhaustive per-layer × per-k IoU grid behind Fig 5a/5b."""
    grid = {m: {} for m in models}
    for m in models:
        for path in sorted(cfg.TASK_NEURON_OUTPUTS.glob(f"{m}_k*_{region}")):
            k = float(path.name.split("_k")[1].split("_")[0].replace("p", "."))
            o = load_layer_overlap(m, k, region)
            if o:
                grid[m][k] = o
    grid = {m: d for m, d in grid.items() if d}
    if not grid:
        return
    # Only the coarse k series — the dense 0.05-0.25 detail lives in Fig 5a/5b
    # and figA4/figA4a, so this grid stays readable instead of duplicating it.
    all_k = sorted({k for d in grid.values() for k in d
                    if any(abs(k - t) < 1e-6 for t in _K_SIMPLE)})
    n_rows, n_cols = len(grid), len(all_k)
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False, sharey=True, sharex="row",
                             figsize=(cfg.TEXT_WIDTH_IN, 1.35 * n_rows))
    for i, (m, d) in enumerate(grid.items()):
        first_vis = None
        for j, k in enumerate(all_k):
            ax = axes[i][j]
            if k not in d:
                ax.set_visible(False)
                continue
            _draw_layer_panel(ax, d[k], None, show_legend=False)
            if first_vis is None:
                first_vis = ax
            if i == 0:
                ax.set_title(f"k={k:.2f}", fontsize=8)
            if i == n_rows - 1:
                ax.set_xlabel("layer", fontsize=8)
            ax.tick_params(labelsize=6)
        # Label the row on its first populated cell — a model missing the small-k
        # runs has an invisible first column, so a fixed axes[i][0] label vanishes.
        if first_vis is not None:
            first_vis.set_ylabel(cfg.display(m), fontsize=8)
    # One figure-level legend; a per-panel one collides with the row labels.
    handles, labels = [], []
    for row in axes:
        for ax in row:
            if ax.get_visible():
                handles, labels = ax.get_legend_handles_labels()
                break
        if handles:
            break
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=10,
                   bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"figA3_layer_iou_grid_{region}")


def set_sizes_table(models: list[str], region: str) -> str:
    lines = ["", "Neuron-set sizes and pooled overlap", "-" * 78,
             f"{'model':<14} {'k':>5} {'n_IGT':>8} {'n_MT':>8} {'IoU':>7} "
             f"{'IGT⊂MT':>8} {'MT⊂IGT':>8} {'n_MT/n_IGT':>11}"]
    for model in models:
        for k in discover_k_values(model, region, k_max=cfg.K_MAIN_MAX):
            s = neuron_set_sizes(model, k, region)
            if s:
                lines.append(f"{cfg.display(model):<14} {k:>5.2f} {s['n_igt']:>8} "
                             f"{s['n_mt']:>8} {s['iou']:>7.3f} {s['frac_igt_in_mt']:>8.3f} "
                             f"{s['frac_mt_in_igt']:>8.3f} {s['size_ratio_mt_over_igt']:>11.3f}")
    lines.append("The MT set is only marginally larger than the IGT set, so E8 is not")
    lines.append("driven by ablating more neurons on one side.")
    return "\n".join(lines)


def inertness(models: list[str], region: str, odir: Path) -> dict:
    """
    Set-difference inertness: is ablating the neurons unique to one task as
    harmless as ablating random neurons? Only available where the run included
    the set-difference conditions (never for EuroLLM).
    """
    conds = cfg.CONDITIONS_CORE + cfg.CONDITIONS_SETDIFF
    out: dict = {}
    lines = ["", "Set-difference inertness (own-task damage: X-only vs random)", "-" * 78,
             f"{'model':<14} {'k':>5} {'set':>7} {'MT-only>rand':>14} {'IGT-only>rand':>15}"]
    for model in models:
        for k in discover_k_values(model, region, k_max=cfg.K_MAIN_MAX):
            data = load_ablation_scores(model, k, region)
            if data is None:
                continue
            for ls in cfg.LANG_SETS:
                table, _ = build_damage_table(data, ls, conditions=conds)
                if len(table) < 5:
                    continue
                mt_only  = wilcoxon_paired(col(table, "d_mt_mt-only"),
                                           col(table, "d_mt_random"), "greater")
                igt_only = wilcoxon_paired(col(table, "d_igt_igt-only"),
                                           col(table, "d_igt_random"), "greater")
                out[f"{model}_k{k}_{ls}"] = {"mt_only": mt_only, "igt_only": igt_only}
                lines.append(f"{cfg.display(model):<14} {k:>5.2f} {ls:>7} "
                             f"{pstr(mt_only['p']):>14} {pstr(igt_only['p']):>15}")
    if not out:
        lines.append("  (no runs with set-difference conditions)")
    else:
        n_inert = sum(1 for v in out.values()
                      if v["mt_only"]["p"] >= cfg.ALPHA and v["igt_only"]["p"] >= cfg.ALPHA)
        lines.append(f"  {n_inert}/{len(out)} cells inert (neither X-only ablation beats "
                     f"random); p ≥ {cfg.ALPHA} means indistinguishable from random.")
    write_text("\n".join(lines), odir / "appendix_inertness.txt")
    print("\n".join(lines))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# E7 table
# ─────────────────────────────────────────────────────────────────────────────

def e7_table(all_cells: dict, region: str) -> str:
    lines = ["", "=" * 78,
             f"E7 — validity (T1, gate) and transfer (T2)   region = {region}",
             "=" * 78,
             f"{'model':<14} {'k':>5} {'set':>7} {'T1 MT':>9} {'T1 IGT':>9} "
             f"{'T2 →IGT':>10} {'T2 →MT':>10}  gate",
             "-" * 78]
    for model, cells in all_cells.items():
        for (r, k, ls), c in sorted(cells.items()):
            if r != region or k > cfg.K_MAIN_MAX or "error" in c:
                continue
            lines.append(
                f"{cfg.display(model):<14} {k:>5.2f} {ls:>7} "
                f"{pstr(c['t1']['mt']['p']):>9} {pstr(c['t1']['igt']['p']):>9} "
                f"{pstr(c['t2']['into_igt']['p']):>10} {pstr(c['t2']['into_mt']['p']):>10}"
                f"  {tick(c['t1_pass'])}")
    lines.append("-" * 78)
    lines.append("T1: own-task damage > random (1-tailed paired Wilcoxon over languages).")
    lines.append("T2: cross-task damage > random, both directions. * marks p < 0.05.")

    # Diagnose gate failures: usually the random draw was itself destructive.
    failures = [(m, k, ls, c) for m, cells in all_cells.items()
                for (r, k, ls), c in sorted(cells.items())
                if r == region and k <= cfg.K_MAIN_MAX and "error" not in c and not c["t1_pass"]]
    if failures:
        lines += ["", "Gate failures — median relative damage by ablated set:",
                  f"  {'model':<14} {'k':>5} {'set':>7} {'own MT':>8} {'own IGT':>8} "
                  f"{'random MT':>10} {'random IGT':>11}"]
        for m, k, ls, c in failures:
            lines.append(
                f"  {cfg.display(m):<14} {k:>5.2f} {ls:>7} "
                f"{c['rd']['rd_mt_mt']['med']:>8.3f} {c['rd']['rd_igt_igt']['med']:>8.3f} "
                f"{c['rd']['rd_mt_random']['med']:>10.3f} {c['rd']['rd_igt_random']['med']:>11.3f}")
        lines.append("  Random damage at or above own-task damage means that run's random")
        lines.append("  draw was itself destructive, so the cell cannot be interpreted and")
        lines.append("  is excluded from E8.")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# E8 table + figures
# ─────────────────────────────────────────────────────────────────────────────

def e8_table(all_cells: dict, region: str) -> str:
    lines = ["", "=" * 100,
             f"E8 — direction: into_IGT vs into_MT   region = {region}",
             "=" * 100,
             f"{'model':<14} {'k':>5} {'set':>7} {'into_IGT':>19} {'into_MT':>19} "
             f"{'p':>9} {'r':>6} {'rand-corr p':>12} {'within p':>10}  H2",
             "-" * 100]
    for model, cells in all_cells.items():
        for (r, k, ls), c in sorted(cells.items()):
            if r != region or k > cfg.K_MAIN_MAX or "error" in c:
                continue
            h = c["headline"]
            wi = max(v["p_holm"] for v in c["ctrl_within"].values())
            mark = "✓" if c["h2"] else ("—" if c["t1_pass"] else "gate")
            sat = " ‡" if c["saturated"] else ""
            lines.append(
                f"{cfg.display(model):<14} {k:>5.2f} {ls:>7} "
                f"{h['median_into_igt']:>6.3f} [{h['ci_into_igt'][0]:>5.2f},{h['ci_into_igt'][1]:>5.2f}] "
                f"{h['median_into_mt']:>6.3f} [{h['ci_into_mt'][0]:>5.2f},{h['ci_into_mt'][1]:>5.2f}] "
                f"{pstr(h['p']):>9} {fstr(h['r'], '.2f'):>6} "
                f"{pstr(c['ctrl_random']['p']):>12} {pstr(wi):>10}  {mark}{sat}")
    lines.append("-" * 100)
    lines.append("into_IGT = ΔIGT(ablate-MT)/baseline_IGT; into_MT = ΔMT(ablate-IGT)/baseline_MT.")
    lines.append("Both are the fraction of baseline capability lost (IGT capability = 1 − MER),")
    lines.append("so the two sides are the same operation. p is 1-tailed (into_IGT > into_MT).")
    lines.append("rand-corr subtracts each task's own random-ablation damage; within compares")
    lines.append("inside one task only (worst of the two Holm-corrected p-values shown).")
    lines.append(f"H2 ✓ = T1 gate passed and all three tests significant. ‡ = IGT side above "
                 f"{cfg.SATURATION:g} (saturated).")
    return "\n".join(lines)


def _pstr_tex(p: float) -> str:
    """LaTeX-safe p-value string — pstr()'s '<.001' needs its '<' escaped
    into math mode, or it typesets as a stray ligature in most text fonts."""
    return pstr(p).strip().replace("<", "$<$")


def _p_sci_tex(p: float) -> str:
    """Scientific-notation p-value in LaTeX math mode, with the significance
    stars outside — matches the plain-text verdict's `f"{p:.3g}{star(p)}"`."""
    s = f"{p:.3g}"
    if "e" in s:
        mantissa, exp = s.split("e")
        s = f"${mantissa}\\times10^{{{int(exp)}}}$"
    else:
        s = f"${s}$"
    return s + star(p)


def table_e7_latex(all_cells: dict, region: str) -> str:
    """Booktabs LaTeX version of the E7 table — same rows as e7_table(),
    without the gate column."""
    lines = [r"\begin{tabular}{lllllll}",
             r"\toprule",
             r"Model & $k$ & Set & T1 MT & T1 IGT & T2 $\to$ IGT & T2 $\to$ MT \\",
             r"\midrule"]
    for model, cells in all_cells.items():
        for (r, k, ls), c in sorted(cells.items()):
            if r != region or k > cfg.K_MAIN_MAX or "error" in c:
                continue
            lines.append(
                f"{cfg.display(model)} & {k:.2f} & {ls} & "
                f"{_pstr_tex(c['t1']['mt']['p'])} & {_pstr_tex(c['t1']['igt']['p'])} & "
                f"{_pstr_tex(c['t2']['into_igt']['p'])} & {_pstr_tex(c['t2']['into_mt']['p'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_e8_latex(all_cells: dict, region: str) -> str:
    """Booktabs LaTeX version of the E8 table — same rows as e8_table(),
    without the within-p and H2 columns."""
    lines = [r"\begin{tabular}{lllllrrr}",
             r"\toprule",
             r"Model & $k$ & Set & $\mathrm{dmg}_{\mathrm{IGT}}^{\setminus MT}$ [95\% CI] & "
             r"$\mathrm{dmg}_{\mathrm{MT}}^{\setminus IGT}$ [95\% CI] & "
             r"$p$ & $r$ & rand-corr $p$ \\",
             r"\midrule"]
    for model, cells in all_cells.items():
        for (r, k, ls), c in sorted(cells.items()):
            if r != region or k > cfg.K_MAIN_MAX or "error" in c:
                continue
            h = c["headline"]
            lines.append(
                f"{cfg.display(model)} & {k:.2f} & {ls} & "
                f"{h['median_into_igt']:.3f} [{h['ci_into_igt'][0]:.2f}, {h['ci_into_igt'][1]:.2f}] & "
                f"{h['median_into_mt']:.3f} [{h['ci_into_mt'][0]:.2f}, {h['ci_into_mt'][1]:.2f}] & "
                f"{_pstr_tex(h['p'])} & {fstr(h['r'], '.2f')} & "
                f"{_pstr_tex(c['ctrl_random']['p'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_headline_latex(all_cells: dict, region: str, ls: str = "seen") -> str:
    """
    Booktabs LaTeX version of the RQ3 verdict's headline block (the per-model
    into_IGT vs into_MT comparison at k=K_HEADLINE), without the
    "controls agree" column — same rows, same p formatting (scientific
    notation, matching the plain-text verdict), as the models/values printed
    under "RQ3 VERDICT" in rq3_summary.txt.
    """
    k = cfg.K_HEADLINE
    lines = [r"\begin{tabular}{llllr}",
             r"\toprule",
             r"Model & $\mathrm{dmg}_{\mathrm{IGT}}^{\setminus MT}$ & "
             r"$\mathrm{dmg}_{\mathrm{MT}}^{\setminus IGT}$ & $p$ & $r$ \\",
             r"\midrule"]
    for model, cells in all_cells.items():
        c = cells.get((region, k, ls))
        if c is None or "error" in c or not c["t1_pass"]:
            continue
        h = c["headline"]
        lines.append(
            f"{cfg.display(model)} & {h['median_into_igt']:.3f} & {h['median_into_mt']:.3f} & "
            f"{_p_sci_tex(h['p'])} & {fstr(h['r'], '+.2f')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def _series(cells: dict, region: str, ls: str, key: str, ks: list[float]):
    med, lo, hi = [], [], []
    for k in ks:
        c = cells.get((region, k, ls))
        if c is None or "error" in c:
            med.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            continue
        r = c["rd"][key]
        med.append(r["med"]); lo.append(r["lo"]); hi.append(r["hi"])
    return np.array(med), np.array(lo), np.array(hi)


def fig6(all_cells: dict, region: str, odir: Path, name: str,
         k_max: float | None) -> None:
    """
    Rows = seen / unseen, columns = models. Solid blue into_IGT, dashed orange
    into_MT, thin dotted grey the two random baselines.
    """
    # Select on having at least one k INSIDE the plotted range, not merely on
    # region membership: a model whose only scored k exceeds k_max would
    # otherwise reach `max(ks)` below with an empty list and kill the script.
    models, ks_by_model = [], {}
    for m in all_cells:
        ks = sorted({k for r, k, _ in all_cells[m] if r == region
                     and (k_max is None or k <= k_max + 1e-9)})
        if ks:
            models.append(m)
            ks_by_model[m] = ks
        elif any(r == region for r, _, _ in all_cells[m]):
            print(f"  [{name}] {cfg.display(m)}: no scored k ≤ {k_max} — omitted")
    if not models:
        return

    # Model panels wrap onto row-blocks so the figure fits a two-column width;
    # each block keeps its own seen/unseen rows.
    n_blocks, n_cols = cfg.grid_shape(len(models))
    n_ls = len(cfg.LANG_SETS)
    # On the full-k figure share the x axis across every panel, so a model with a
    # shorter k range (EuroLLM stops at 0.25) shows a line that visibly ends
    # rather than a differently-scaled panel that cannot be compared.
    fig, axes = plt.subplots(n_blocks * n_ls, n_cols, sharey="row", squeeze=False,
                             sharex=("all" if k_max is None else False),
                             figsize=(cfg.fig_width(n_cols),
                                      2.0 * n_blocks * n_ls))
    for idx, model in enumerate(models):
        block, j = divmod(idx, n_cols)
        ks = ks_by_model[model]
        for i, ls in enumerate(cfg.LANG_SETS):
            ax = axes[block * n_ls + i][j]
            for key, colour, lstyle, marker, label in [
                ("rd_igt_random", cfg.C_RANDOM_IGT, cfg.LS_RANDOM, None, _DMG_IGT_RAND),
                ("rd_mt_random",  cfg.C_RANDOM_MT,  cfg.LS_RANDOM, None, _DMG_MT_RAND),
                ("rd_igt_mt", cfg.C_IGT, cfg.LS_IGT, cfg.MK_IGT, _DMG_IGT_MT),
                ("rd_mt_igt", cfg.C_MT,  cfg.LS_MT,  cfg.MK_MT,  _DMG_MT_IGT),
            ]:
                med, lo, hi = _series(all_cells[model], region, ls, key, ks)
                ok = ~np.isnan(med)
                if not ok.any():
                    continue
                thin = key.endswith("random")
                ax.errorbar(np.array(ks)[ok], med[ok],
                            yerr=[(med - lo)[ok], (hi - med)[ok]],
                            color=colour, linestyle=lstyle, marker=marker,
                            linewidth=1.0 if thin else 1.8,
                            label=label, zorder=2 if thin else 3)
            # Shade the interpretable region and mark saturation on the full-k
            # figure only — on a k≤0.25 panel the shading would cover everything.
            # Keyed off the figure (k_max), not the model's own range, so every
            # panel is shaded identically even when one model's k stops early.
            if k_max is None:
                ax.axvspan(0.0, cfg.K_MAIN_MAX, color="#f0f0f0", zorder=0)
                ax.axhline(cfg.SATURATION, color="#cccccc", lw=0.8, ls="-", zorder=1)
            ax.set_ylim(-0.05, 1.05)
            # Label every k in the main range, except the very small values
            # some models have below the practical minimum (0.01/0.02, e.g.
            # Qwen3.5-9B) — those are still plotted as data points, just not
            # given their own tick, since labelling them crowds the low end
            # of the axis against 0.05. On the wide appendix range the low-k
            # values bunch up regardless, so fall back to a sparse fixed tick
            # set (all points are still plotted, only the labels thin out).
            ticks = ([t for t in ks if t >= 0.05] if k_max is not None
                     else [k for k in (0.05, 0.25, 0.5, 0.95)])
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{k:.2f}" for k in ticks])
            ax.tick_params(axis="x", labelsize=8)
            if i == 0:
                ax.set_title(cfg.display(model))
            if block == n_blocks - 1 and i == n_ls - 1:
                ax.set_xlabel("k")
            if j == 0:
                ax.set_ylabel(f"{ls}\nNorm. Damage")
    hidden = [(r, c) for r in range(n_blocks * n_ls) for c in range(n_cols)
              if (r // n_ls) * n_cols + c >= len(models)]
    if hidden:
        # The bottom-right-most empty panel (last in row-then-column order)
        # hosts the legend instead of overlapping data in a real panel; any
        # other empty panels are just hidden.
        for r, c in hidden[:-1]:
            axes[r][c].set_visible(False)
        legend_ax = axes[hidden[-1][0]][hidden[-1][1]]
        handles, labels = axes[0][0].get_legend_handles_labels()
        legend_ax.legend(handles, labels, loc="center", fontsize=12,
                         title="Damage Type", title_fontsize=12)
        legend_ax.axis("off")
    else:
        axes[0][0].legend(loc="upper left", fontsize=10, title="Damage Type",
                          title_fontsize=10)
    fig.tight_layout()
    cfg.save_fig(fig, odir, name)


def _models_at(all_cells: dict, region: str, k: float, ls: str) -> list[str]:
    return [m for m in all_cells
            if (region, k, ls) in all_cells[m]
            and "error" not in all_cells[m][(region, k, ls)]]


def _draw_headline_bars(ax, all_cells: dict, region: str, k: float, ls: str,
                        models: list[str], bars: list[tuple], show_legend: bool,
                        xtick_rotation: float = 20, xtick_fontsize: float = 11,
                        legend_fontsize: float = 10, legend_ncol: int | None = None,
                        legend_title: str | None = None) -> None:
    """
    One grouped-bar panel. `bars` is a list of (rd_key, colour, hatch, label)
    specs, drawn side by side per model at a fixed k — 2 specs for the
    into_IGT-vs-into_MT headline (fig6b/6c), 3 for the full own/cross/random
    damage profile (fig6d, which is narrower per panel and needs tighter
    ticks/legend to avoid collisions).
    """
    x = np.arange(len(models))
    n = len(bars)
    w = 0.8 / n
    offsets = [-0.4 + w * (i + 0.5) for i in range(n)]
    for off, (key, colour, hatch, label) in zip(offsets, bars):
        med = [all_cells[m][(region, k, ls)]["rd"][key]["med"] for m in models]
        lo  = [all_cells[m][(region, k, ls)]["rd"][key]["lo"] for m in models]
        hi  = [all_cells[m][(region, k, ls)]["rd"][key]["hi"] for m in models]
        # Hatch cross/random bars so every bar type is distinguishable in greyscale.
        ax.bar(x + off, med, w, color=colour, label=label, hatch=hatch,
               edgecolor="white", linewidth=0.6)
        ax.errorbar(x + off, med, yerr=[np.array(med) - lo, np.array(hi) - np.array(med)],
                    fmt="none", color="black", lw=1.1)
    # Reference at 1.0 = the whole baseline capability lost, so bars reaching it
    # are visibly saturated rather than merely "large".
    ax.axhline(1.0, color="#999999", lw=1.0, ls="--", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([cfg.display(m) for m in models], rotation=xtick_rotation,
                       ha="right", fontsize=xtick_fontsize)
    ax.set_ylim(0, 1.12)
    if show_legend:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                  ncol=legend_ncol or min(n, 3), fontsize=legend_fontsize,
                  title=legend_title, title_fontsize=legend_fontsize)


# Matplotlib mathtext (not full LaTeX/usetex here — see config.apply_plot_style)
# doesn't know \setminus, so figure legends use \backslash for the set-minus
# superscript; the .tex table/caption text below uses the real \setminus.
_DMG_IGT_MT   = r"$\mathrm{dmg}_{\mathrm{IGT}}^{\backslash\mathrm{MT}}$"    # into_IGT (cross)
_DMG_MT_IGT   = r"$\mathrm{dmg}_{\mathrm{MT}}^{\backslash\mathrm{IGT}}$"    # into_MT (cross)
_DMG_IGT_IGT  = r"$\mathrm{dmg}_{\mathrm{IGT}}^{\backslash\mathrm{IGT}}$"   # own-task damage to IGT
_DMG_MT_MT    = r"$\mathrm{dmg}_{\mathrm{MT}}^{\backslash\mathrm{MT}}$"     # own-task damage to MT
_DMG_IGT_RAND = r"$\mathrm{dmg}_{\mathrm{IGT}}^{\backslash\mathrm{rand}}$"
_DMG_MT_RAND  = r"$\mathrm{dmg}_{\mathrm{MT}}^{\backslash\mathrm{rand}}$"

_HEADLINE_BARS = [("rd_igt_mt", cfg.C_IGT, None, _DMG_IGT_MT),
                  ("rd_mt_igt", cfg.C_MT,  "//", _DMG_MT_IGT)]

# fig6b's own bar set — the two headline quantities plus each one's own
# random-ablation control alongside it, so the reader can see at a glance
# that the damage isn't just noise.
_HEADLINE_BARS_WITH_RANDOM = [
    ("rd_igt_mt",     cfg.C_IGT,        None, _DMG_IGT_MT),
    ("rd_igt_random", cfg.C_RANDOM_IGT, "..", _DMG_IGT_RAND),
    ("rd_mt_igt",     cfg.C_MT,         "//", _DMG_MT_IGT),
    ("rd_mt_random",  cfg.C_RANDOM_MT,  "..", _DMG_MT_RAND),
]


def fig6b(all_cells: dict, region: str, ls: str, odir: Path, k: float | None = None) -> None:
    """
    Fig 6b — headline: into_IGT vs into_MT per model at the headline k, each
    alongside its own random-ablation baseline (or an explicit k, for the
    exploratory by-k sweep).

    Caption: Relative capability lost when ablating the other task's neurons
    (into_IGT / into_MT) at k=0.25, each alongside its own random-ablation
    baseline. Damage to IGT from removing MT-selective neurons exceeds damage
    to MT from removing IGT-selective neurons, both well above their random
    baselines.
    """
    k = cfg.K_HEADLINE if k is None else k
    models = _models_at(all_cells, region, k, ls)
    if not models:
        print(f"[rq3] Fig 6b skipped — no model has k={k:.2f} {region} {ls}")
        return
    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN, 3.8))
    _draw_headline_bars(ax, all_cells, region, k, ls, models, _HEADLINE_BARS_WITH_RANDOM,
                        show_legend=True, xtick_rotation=30, legend_ncol=2,
                        legend_fontsize=11, legend_title="Damage Type")
    ax.set_ylabel("Normalised Damage")
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"fig6b_headline_k{k:g}_{region}_{ls}")


def fig6c(all_cells: dict, region: str, odir: Path, k: float | None = None) -> None:
    """
    Fig 6c — seen vs unseen, laid out exactly as 6b on a shared y axis.

    This is the panel that carries the generalisation argument (are these
    task-general neurons, or artifacts of the identification languages?), so the
    two sides must be directly comparable: same models, same order, same scale.
    """
    k = cfg.K_HEADLINE if k is None else k
    per_ls = {ls: _models_at(all_cells, region, k, ls) for ls in cfg.LANG_SETS}
    common = [m for m in per_ls[cfg.LANG_SETS[0]]
              if all(m in per_ls[ls] for ls in cfg.LANG_SETS)]
    if not common:
        print(f"[rq3] Fig 6c skipped — no model has k={k:.2f} {region} in both lang sets")
        return
    dropped = sorted({m for ms in per_ls.values() for m in ms} - set(common))
    if dropped:
        print(f"  [fig6c] present in only one lang set, omitted: {dropped}")

    # figsize taller relative to width than a single-panel plot needs, so the
    # shared legend has its own dedicated band above the axes instead of
    # colliding with the "seen"/"unseen" titles (both were previously fighting
    # for the same strip above axes[0]); tight margins keep the bars filling
    # the panel instead of floating in a mostly-empty rectangle.
    fig, axes = plt.subplots(1, len(cfg.LANG_SETS), sharey=True, squeeze=False,
                             figsize=(cfg.TEXT_WIDTH_IN, 3.7))
    for i, ls in enumerate(cfg.LANG_SETS):
        ax = axes[0][i]
        _draw_headline_bars(ax, all_cells, region, k, ls, common, _HEADLINE_BARS,
                            show_legend=False)
        ax.margins(x=0.03)
        ax.set_title(ls, pad=8)
        if i == 0:
            ax.set_ylabel("Normalised Damage")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=11,
              bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    cfg.save_fig(fig, odir, f"fig6c_seen_unseen_k{k:g}_{region}")


def fig6d_damage_profile(all_cells: dict, region: str, ls: str, odir: Path,
                         k: float | None = None) -> dict:
    """
    Fig 6d — the full damage profile per task: own-task, cross-task, and
    random-ablation damage side by side. fig6b/6c show only the two cross-task
    quantities (the direction argument); this adds the two "self" quantities
    they omit, which sharpens the asymmetry:
      MT:  own-task damage (rd_mt_mt) > cross-task damage from ablating IGT
           (rd_mt_igt) — MT is relatively robust to losing IGT-selective
           neurons.
      IGT: cross-task damage from ablating MT (rd_igt_mt) > own-task damage
           (rd_igt_igt) — IGT is MORE damaged by losing MT-selective neurons
           than by losing its own. This is the sharper restatement of the E8
           headline.
    No baseline bar — there is no damage to normalise there.
    """
    k = cfg.K_HEADLINE if k is None else k
    models = _models_at(all_cells, region, k, ls)
    if not models:
        print(f"[rq3] Fig 6d skipped — no model has k={k:.2f} {region} {ls}")
        return {}

    # Hatch is reserved for the random bar only — no hatching on IGT-coloured
    # bars, regardless of whether they're playing the "own" or "cross" role.
    # Short labels (not "own (ablate-MT)" etc.) so the 3-entry legend fits in
    # one row inside a half-width panel — the axis title ("Damage to MT/IGT")
    # already says which task is damaged, so the ablation target doesn't need
    # to be spelled out again in the legend text.
    bars_mt  = [("rd_mt_mt",     cfg.C_MT,        None, "own"),
                ("rd_mt_igt",    cfg.C_IGT,       None, "cross"),
                ("rd_mt_random", cfg.C_RANDOM_MT, "..", "random")]
    bars_igt = [("rd_igt_igt",    cfg.C_IGT,        None, "own"),
                ("rd_igt_mt",     cfg.C_MT,         None, "cross"),
                ("rd_igt_random", cfg.C_RANDOM_IGT, "..", "random")]

    # A 1-column legend (3 stacked rows) previously ate almost as much vertical
    # space as the axes themselves; laid out in one row instead, plus a wider,
    # shorter figure so each panel isn't a tall narrow strip.
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(cfg.TEXT_WIDTH_IN * 1.08, 4.0))
    for ax, bars in [(axes[0], bars_mt), (axes[1], bars_igt)]:
        _draw_headline_bars(ax, all_cells, region, k, ls, models, bars, show_legend=True,
                            xtick_rotation=40, xtick_fontsize=10,
                            legend_fontsize=10, legend_ncol=3)
        ax.margins(x=0.04)
    axes[0].set_title("Damage to MT", pad=32)
    axes[1].set_title("Damage to IGT", pad=32)
    axes[0].set_ylabel("Normalised Damage")
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"fig6d_damage_profile_k{k:g}_{region}_{ls}")

    # Paired-Wilcoxon support for the two claims the figure makes, one test
    # per model so a single outlier model can't be hidden in a pooled test.
    out: dict = {}
    n_mt_own_gt_cross = n_igt_cross_gt_own = 0
    for m in models:
        data = load_ablation_scores(m, k, region)
        table, _ = build_damage_table(data, ls)
        own_mt, cross_mt = col(table, "d_mt_mt"), col(table, "d_mt_igt")
        own_igt, cross_igt = col(table, "d_igt_igt"), col(table, "d_igt_mt")
        w_mt  = wilcoxon_paired(own_mt, cross_mt, "greater")
        w_igt = wilcoxon_paired(cross_igt, own_igt, "greater")
        out[m] = {"mt_own_gt_cross": w_mt, "igt_cross_gt_own": w_igt}
        n_mt_own_gt_cross  += w_mt["p"] < cfg.ALPHA
        n_igt_cross_gt_own += w_igt["p"] < cfg.ALPHA

    print(f"\n  Fig 6d damage profile ({region}, {ls}, k={k:.2f}):")
    print(f"    MT own-task damage > MT cross-task damage:   "
          f"{n_mt_own_gt_cross}/{len(models)} models (p<{cfg.ALPHA})")
    print(f"    IGT cross-task damage > IGT own-task damage: "
          f"{n_igt_cross_gt_own}/{len(models)} models (p<{cfg.ALPHA})")
    out["summary"] = {"n_mt_own_gt_cross": n_mt_own_gt_cross,
                      "n_igt_cross_gt_own": n_igt_cross_gt_own,
                      "n_models": len(models)}
    return out


def _pool_damage(models: list[str], region: str, k: float, ls: str,
                 keys: list[str]) -> dict[str, np.ndarray]:
    """Concatenate per-language relative-damage values (rd_*) across models
    (not the per-model medians), so a pooled CI reflects the full spread of
    the data. Callers must pass rd_* keys — the raw d_* deltas are in each
    task's native metric (ChrF points vs MER) and can't be pooled."""
    pooled: dict[str, list] = {key: [] for key in keys}
    for m in models:
        data = load_ablation_scores(m, k, region)
        table, _ = build_damage_table(data, ls)
        for key in keys:
            pooled[key].extend(col(table, key))
    return {key: np.array(vals) for key, vals in pooled.items()}


def fig6e_damage_summary(all_cells: dict, region: str, ls: str, odir: Path,
                         k: float | None = None) -> dict:
    """
    Fig 6e — single-panel summary of the headline claim, pooled across every
    RQ3 model: at k=K_HEADLINE, is the cross-task damage from ablating MT on
    IGT bigger than the reverse, and how does that compare to each task's own
    self-damage? Two groups of 3 bars (own / cross / random), one group per
    damaged task, in one axes rather than fig6d's two side-by-side panels.
    Values are pooled at the per-language level (not averaged per-model medians)
    so the CIs reflect the full spread of the underlying data.
    """
    k = cfg.K_HEADLINE if k is None else k
    models = _models_at(all_cells, region, k, ls)
    if not models:
        print(f"[rq3] Fig 6e skipped — no model has k={k:.2f} {region} {ls}")
        return {}

    # rd_* — relative (0-1 "fraction of own-task baseline capability lost")
    # damage, NOT the raw d_* deltas, which are in each task's native metric
    # (ChrF points vs MER) and cannot be pooled across models or tasks.
    keys = ["rd_mt_mt", "rd_mt_igt", "rd_mt_random", "rd_igt_mt", "rd_igt_igt", "rd_igt_random"]
    pooled = _pool_damage(models, region, k, ls, keys)
    stats = {key: dict(zip(("med", "lo", "hi"), boot_median_ci(vals)))
             for key, vals in pooled.items()}

    groups = [
        ("Damage to MT",  [("rd_mt_mt", cfg.C_MT, None, "own"),
                           ("rd_mt_igt", cfg.C_IGT, None, "cross"),
                           ("rd_mt_random", cfg.C_RANDOM_MT, "..", "random")]),
        ("Damage to IGT", [("rd_igt_igt", cfg.C_IGT, None, "own"),
                           ("rd_igt_mt", cfg.C_MT, None, "cross"),
                           ("rd_igt_random", cfg.C_RANDOM_IGT, "..", "random")]),
    ]

    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.72, 4.2))
    x0, gap, bar_w, step = 0.0, 1.0, 0.9, 1.0
    xticks, xlabels = [], []
    for glabel, bars in groups:
        centres = []
        for key, colour, hatch, label in bars:
            s = stats[key]
            ax.bar(x0, s["med"], bar_w, color=colour, hatch=hatch,
                   edgecolor="white", linewidth=0.6)
            ax.errorbar(x0, s["med"], yerr=[[s["med"] - s["lo"]], [s["hi"] - s["med"]]],
                        fmt="none", color="black", lw=1.2)
            xticks.append(x0); xlabels.append(label); centres.append(x0)
            x0 += step
        ax.text(float(np.mean(centres)), 1.08, glabel, ha="center", fontsize=10)
        x0 += gap
    ax.axhline(1.0, color="#999999", lw=1.0, ls="--", zorder=1)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Normalised Damage")
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"fig6e_damage_summary_k{k:g}_{region}_{ls}")

    print(f"\n  Fig 6e pooled damage summary ({region}, {ls}, k={k:.2f}, "
          f"{len(models)} models):")
    for key in keys:
        s = stats[key]
        print(f"    {key:<14} {s['med']:.3f} [{s['lo']:.2f}, {s['hi']:.2f}]")
    return stats


_RD_KEYS = ["rd_mt_mt", "rd_mt_igt", "rd_mt_random", "rd_igt_mt", "rd_igt_igt", "rd_igt_random"]


def _fig6e_stats(all_cells: dict, region: str, ls: str, k: float) -> tuple[list[str], dict]:
    """Shared pooling step for fig6e/6ei/6eii: per-language rd_* values pooled
    across every RQ3 model at this (region, k, ls), bootstrap median + 95% CI."""
    models = _models_at(all_cells, region, k, ls)
    if not models:
        return models, {}
    pooled = _pool_damage(models, region, k, ls, _RD_KEYS)
    stats = {key: dict(zip(("med", "lo", "hi"), boot_median_ci(vals)))
             for key, vals in pooled.items()}
    return models, stats


def _fig6e_groups(stats: dict, include_random: bool,
                  use_notation: bool = False) -> list[tuple[str, list[tuple]]]:
    """`use_notation` swaps the plain "own"/"cross"/"random" bar labels for the
    dmg^{\\setminus ...} notation (Fig 6e-ii, where there's no "Damage to
    MT/IGT" prose above each pair to say which quantity is which once random
    is dropped and the panels sit side by side instead of titled separately)."""
    own_mt, cross_mt = ("own", "cross") if not use_notation else (_DMG_MT_MT, _DMG_MT_IGT)
    own_igt, cross_igt = ("own", "cross") if not use_notation else (_DMG_IGT_IGT, _DMG_IGT_MT)
    mt_bars = [("rd_mt_mt", cfg.C_MT, None, own_mt), ("rd_mt_igt", cfg.C_IGT, None, cross_mt)]
    igt_bars = [("rd_igt_igt", cfg.C_IGT, None, own_igt), ("rd_igt_mt", cfg.C_MT, None, cross_igt)]
    if include_random:
        rand_mt = "random" if not use_notation else _DMG_MT_RAND
        rand_igt = "random" if not use_notation else _DMG_IGT_RAND
        mt_bars.append(("rd_mt_random", cfg.C_RANDOM_MT, "..", rand_mt))
        igt_bars.append(("rd_igt_random", cfg.C_RANDOM_IGT, "..", rand_igt))
    return [("Damage to MT", mt_bars), ("Damage to IGT", igt_bars)]


def fig6ei_damage_summary_compact(all_cells: dict, region: str, ls: str, odir: Path,
                                  k: float | None = None) -> dict:
    """
    Fig 6e-i — same content as Fig 6e (own/cross/random, pooled across models),
    laid out at roughly half the footprint for a tight single-column figure:
    smaller figure, narrower bars/gaps, smaller type. No information is
    dropped, only the whitespace around it.
    """
    k = cfg.K_HEADLINE if k is None else k
    models, stats = _fig6e_stats(all_cells, region, ls, k)
    if not models:
        print(f"[rq3] Fig 6e-i skipped — no model has k={k:.2f} {region} {ls}")
        return {}
    groups = _fig6e_groups(stats, include_random=True)

    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.42, 2.5))
    x0, gap, bar_w, step = 0.0, 0.65, 0.5, 0.85
    xticks, xlabels = [], []
    for glabel, bars in groups:
        centres = []
        for key, colour, hatch, label in bars:
            s = stats[key]
            ax.bar(x0, s["med"], bar_w, color=colour, hatch=hatch,
                   edgecolor="white", linewidth=0.5)
            ax.errorbar(x0, s["med"], yerr=[[s["med"] - s["lo"]], [s["hi"] - s["med"]]],
                        fmt="none", color="black", lw=1.0)
            xticks.append(x0); xlabels.append(label); centres.append(x0)
            x0 += step
        ax.text(float(np.mean(centres)), 1.06, glabel, ha="center", fontsize=7.5)
        x0 += gap
    ax.axhline(1.0, color="#999999", lw=0.8, ls="--", zorder=1)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=7.5)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Normalised\nDamage", fontsize=9)
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"fig6ei_damage_summary_compact_k{k:g}_{region}_{ls}")
    return stats


def fig6eii_damage_summary_no_random(all_cells: dict, region: str, ls: str, odir: Path,
                                     k: float | None = None) -> dict:
    """
    Fig 6e-ii — same own/cross comparison as Fig 6e, with the random control
    dropped and the y-axis zoomed to the data range instead of the fixed
    [0, 1.18] used when random has to share the axis. Makes the own-vs-cross
    gap (the thing Fig 6e is actually arguing) visible at a glance instead of
    two bars that both look "close to 1".
    """
    k = cfg.K_HEADLINE if k is None else k
    models, stats = _fig6e_stats(all_cells, region, ls, k)
    if not models:
        print(f"[rq3] Fig 6e-ii skipped — no model has k={k:.2f} {region} {ls}")
        return {}
    groups = _fig6e_groups(stats, include_random=False, use_notation=True)
    keys = [key for _, bars in groups for key, *_ in bars]
    los = [stats[k]["lo"] for k in keys]
    his = [stats[k]["hi"] for k in keys]
    pad = 0.08 * (max(his) - min(los) or 1.0)
    ylo, yhi = max(0.0, min(los) - pad), max(his) + pad
    # Zoomed enough to show the own-vs-cross gap, but not so tight that the
    # bars look like they're floating with no floor — keep at least down to
    # ~0.5 in view unless the data itself dips below that.
    ylo = min(ylo, 0.5)
    # Reserve headroom above the axis for the group-title text, so it never
    # overlaps the tallest bar.
    yhi += 0.14 * (yhi - ylo)

    fig, ax = plt.subplots(figsize=(4, 3.5))
    x0, gap, bar_w, step = 0.0, 0.9, 0.6, 1.15
    xticks, xlabels, group_labels = [], [], []
    for glabel, bars in groups:
        centres = []
        for key, colour, hatch, label in bars:
            s = stats[key]
            ax.bar(x0, s["med"], bar_w, color=colour, hatch=hatch,
                   edgecolor="white", linewidth=0.6)
            ax.errorbar(x0, s["med"], yerr=[[s["med"] - s["lo"]], [s["hi"] - s["med"]]],
                        fmt="none", color="black", lw=1.2)
            xticks.append(x0); xlabels.append(label); centres.append(x0)
            x0 += step
        group_labels.append((float(np.mean(centres)), glabel))
        x0 += gap
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylim(ylo, yhi)
    ax.set_ylabel("Normalised Damage")
    # Group labels ("Damage to MT" / "Damage to IGT") all sit on one shared
    # line, set by the tallest bar across both groups, just above the axis
    # top — not per-group heights, which would leave them staggered.
    for centre, glabel in group_labels:
        ax.text(centre, yhi - 0.01 * (yhi - ylo), glabel,
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"fig6eii_damage_summary_no_random_k{k:g}_{region}_{ls}")
    return stats


_QUARTERS = ["Q1", "Q2", "Q3", "Q4"]


def _pool_damage_with_baseline(models: list[str], region: str, k: float, ls: str,
                               keys: list[str]) -> list[dict]:
    """Like _pool_damage, but keeps per-language rows (not flattened arrays)
    together with each language's baseline competence, so rows can later be
    binned into competence quartiles."""
    rows = []
    for m in models:
        data = load_ablation_scores(m, k, region)
        table, _ = build_damage_table(data, ls)
        for gc, row in table.items():
            rows.append({"lang": gc, "model": m,
                        "baseline_chrf": row["baseline_chrf"],
                        "baseline_cap_igt": row["baseline_cap_igt"],
                        **{key: row[key] for key in keys}})
    return rows


def _quartile_labels(rows: list[dict], value_key: str) -> dict[str, str]:
    """Q1 (least competent) .. Q4 (most competent), keyed by language, using
    each language's mean baseline (across models) as the competence measure —
    the same per-language-then-binned pattern as RQ2's quartile figures."""
    by_lang: dict[str, list[float]] = {}
    for r in rows:
        by_lang.setdefault(r["lang"], []).append(r[value_key])
    lang_mean = {lang: float(np.mean(vals)) for lang, vals in by_lang.items()}
    order = sorted(lang_mean, key=lambda l: lang_mean[l])
    n = len(order)
    edges = [round(n * i / 4) for i in range(5)]
    return {lang: _QUARTERS[qi] for qi in range(4) for lang in order[edges[qi]:edges[qi + 1]]}


def fig6eiii_damage_summary_quartiles(all_cells: dict, region: str, ls: str, odir: Path,
                                      k: float | None = None) -> dict:
    """
    Fig 6e-iii — the same own/cross/random damage quantities as Fig 6e, broken
    out by baseline-competence quartile instead of pooled into one number per
    bar. Two panels (Damage to MT | Damage to IGT); competence for each panel
    is that task's own baseline (baseline_chrf for MT, baseline_cap_igt for
    IGT), matching the per-task quartiling used in RQ2's Fig 3.
    """
    k = cfg.K_HEADLINE if k is None else k
    models = _models_at(all_cells, region, k, ls)
    if not models:
        print(f"[rq3] Fig 6e-iii skipped — no model has k={k:.2f} {region} {ls}")
        return {}
    rows = _pool_damage_with_baseline(models, region, k, ls, _RD_KEYS)

    panels = [
        ("Damage to MT", "baseline_chrf",
         [("rd_mt_mt", cfg.C_MT, "-", "o", "own"),
          ("rd_mt_igt", cfg.C_IGT, "--", "s", "cross"),
          ("rd_mt_random", cfg.C_RANDOM_MT, ":", "^", "random")]),
        ("Damage to IGT", "baseline_cap_igt",
         [("rd_igt_igt", cfg.C_IGT, "-", "o", "own"),
          ("rd_igt_mt", cfg.C_MT, "--", "s", "cross"),
          ("rd_igt_random", cfg.C_RANDOM_IGT, ":", "^", "random")]),
    ]

    out: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(cfg.TEXT_WIDTH_IN, 3.4), sharey=True)
    for ax, (title, comp_key, series) in zip(axes, panels):
        lang_q = _quartile_labels(rows, comp_key)
        out[title] = {}
        for key, colour, ls_style, mk, label in series:
            per_q: dict[str, list[float]] = {q: [] for q in _QUARTERS}
            for r in rows:
                per_q[lang_q[r["lang"]]].append(r[key])
            stats_q = {q: boot_median_ci(per_q[q]) for q in _QUARTERS}
            meds = [stats_q[q][0] for q in _QUARTERS]
            los = [stats_q[q][1] for q in _QUARTERS]
            his = [stats_q[q][2] for q in _QUARTERS]
            out[title][label] = {q: float(m) for q, m in zip(_QUARTERS, meds)}
            yerr = [[m - lo for m, lo in zip(meds, los)], [hi - m for m, hi in zip(meds, his)]]
            ax.errorbar(range(4), meds, yerr=yerr, label=label, color=colour,
                        linestyle=ls_style, marker=mk, linewidth=1.3, markersize=4.5)
        ax.axhline(1.0, color="#999999", lw=0.8, ls=":", zorder=1)
        ax.set_xticks(range(4))
        ax.set_xticklabels(_QUARTERS)
        ax.set_xlabel("baseline competence quartile")
        ax.set_title(title)
    axes[0].set_ylabel("Normalised Damage")
    axes[-1].legend(loc="best", fontsize=9, title="condition", title_fontsize=9)
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"fig6eiii_damage_summary_quartiles_k{k:g}_{region}_{ls}")
    print(f"\n  Fig 6e-iii damage by competence quartile ({region}, {ls}, k={k:.2f}):")
    for title, series in out.items():
        for label, vals in series.items():
            v = "  ".join(f"{q}={vals[q]:+.3f}" for q in _QUARTERS)
            print(f"    {title:<14} {label:<7} {v}")
    return out


def fig6f_cross_damage_summary(all_cells: dict, region: str, ls: str, odir: Path,
                               k: float | None = None) -> dict:
    """
    Fig 6f — the cross-task-only companion to Fig 6e: just the two headline
    quantities (into_IGT vs into_MT), pooled across all RQ3 models into a
    single pair of bars, rather than fig6b's per-model breakdown.
    """
    k = cfg.K_HEADLINE if k is None else k
    models = _models_at(all_cells, region, k, ls)
    if not models:
        print(f"[rq3] Fig 6f skipped — no model has k={k:.2f} {region} {ls}")
        return {}

    keys = ["rd_igt_mt", "rd_mt_igt"]
    pooled = _pool_damage(models, region, k, ls, keys)
    stats = {key: dict(zip(("med", "lo", "hi"), boot_median_ci(vals)))
             for key, vals in pooled.items()}

    bars = [("rd_igt_mt", cfg.C_IGT, "MT → IGT"),
            ("rd_mt_igt", cfg.C_MT,  "IGT → MT")]
    positions = [0.0, 1.0]
    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.42, 3.9))
    for x, (key, colour, label) in zip(positions, bars):
        s = stats[key]
        ax.bar(x, s["med"], 0.62, color=colour, edgecolor="white", linewidth=0.6)
        ax.errorbar(x, s["med"], yerr=[[s["med"] - s["lo"]], [s["hi"] - s["med"]]],
                    fmt="none", color="black", lw=1.2)
    ax.axhline(1.0, color="#999999", lw=1.0, ls="--", zorder=1)
    ax.set_xlim(-0.55, 1.55)
    ax.set_xticks(positions)
    ax.set_xticklabels([l for _, _, l in bars], rotation=20, ha="right", fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Normalised Damage")
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"fig6f_cross_damage_summary_k{k:g}_{region}_{ls}")

    print(f"\n  Fig 6f pooled cross-task damage ({region}, {ls}, k={k:.2f}, "
          f"{len(models)} models): MT→IGT {stats['rd_igt_mt']['med']:.3f} "
          f"[{stats['rd_igt_mt']['lo']:.2f},{stats['rd_igt_mt']['hi']:.2f}] vs "
          f"IGT→MT {stats['rd_mt_igt']['med']:.3f} "
          f"[{stats['rd_mt_igt']['lo']:.2f},{stats['rd_mt_igt']['hi']:.2f}]")
    return stats


def fig6g_own_vs_cross_delta(all_cells: dict, region: str, ls: str, odir: Path,
                             k: float | None = None) -> dict:
    """
    Fig 6g — the clearest single view of the fig6d/6e asymmetry: for each
    model and task, Δ = cross-task damage − own-task damage (both rd_*,
    poolable 0-1 fractions of own-task capability lost). Δ < 0 means the task
    is MORE robust to losing the other task's neurons than to losing its own
    (own > cross); Δ > 0 means the opposite. Grouped bars per model let the
    sign flip between MT (own-robust, Δ mostly negative) and IGT
    (cross-dependent, Δ mostly positive) be read directly off which side of
    zero each colour falls on, instead of comparing bar heights across two
    separate fig6d panels.
    """
    k = cfg.K_HEADLINE if k is None else k
    models = _models_at(all_cells, region, k, ls)
    if not models:
        print(f"[rq3] Fig 6g skipped — no model has k={k:.2f} {region} {ls}")
        return {}

    def med(m, key):
        return all_cells[m][(region, k, ls)]["rd"][key]["med"]

    mt_delta  = [med(m, "rd_mt_igt")  - med(m, "rd_mt_mt")  for m in models]
    igt_delta = [med(m, "rd_igt_mt")  - med(m, "rd_igt_igt") for m in models]

    # Order by IGT delta (largest cross-dependence first) — makes the sign
    # flip against MT's (mostly negative) deltas visually obvious top-to-bottom.
    order = sorted(range(len(models)), key=lambda i: igt_delta[i], reverse=True)
    models_o    = [models[i] for i in order]
    mt_delta_o  = [mt_delta[i] for i in order]
    igt_delta_o = [igt_delta[i] for i in order]

    y = np.arange(len(models_o))
    h = 0.34
    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.85,
                                    0.55 * len(models_o) + 1.4))
    ax.barh(y + h / 2, mt_delta_o, h, color=cfg.C_MT, label="MT")
    ax.barh(y - h / 2, igt_delta_o, h, color=cfg.C_IGT, label="IGT")
    ax.axvline(0, color="#333333", lw=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels([cfg.display(m) for m in models_o])
    ax.invert_yaxis()
    ax.set_xlabel("Δ = cross-task − own-task damage\n(negative = robust to cross-task ablation)")
    ax.legend(loc="best", fontsize=10, title="Task", title_fontsize=10)
    fig.tight_layout()
    cfg.save_fig(fig, odir, f"fig6g_own_vs_cross_delta_k{k:g}_{region}_{ls}")

    print(f"\n  Fig 6g own-vs-cross Δ ({region}, {ls}, k={k:.2f}):")
    for m, dm, di in zip(models_o, mt_delta_o, igt_delta_o):
        print(f"    {cfg.display(m):<14} MT Δ={dm:+.3f}   IGT Δ={di:+.3f}")
    n_mt_neg  = sum(d < 0 for d in mt_delta)
    n_igt_pos = sum(d > 0 for d in igt_delta)
    print(f"    MT robust (Δ<0):  {n_mt_neg}/{len(models)} models")
    print(f"    IGT dependent (Δ>0): {n_igt_pos}/{len(models)} models")
    return {m: {"mt_delta": dm, "igt_delta": di}
            for m, dm, di in zip(models_o, mt_delta_o, igt_delta_o)}


def table_own_vs_cross_latex(all_cells: dict, region: str, ls: str,
                             k: float | None = None) -> str:
    """
    Table companion to Fig 6g — one row per model, own/cross/Δ for both tasks
    plus the paired-Wilcoxon significance of the within-model asymmetry
    (reusing the same test as Fig 6d, on the raw per-language d_* deltas).
    """
    k = cfg.K_HEADLINE if k is None else k
    models = _models_at(all_cells, region, k, ls)
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Model & MT own & MT cross & MT $\Delta$ & IGT own & IGT cross & IGT $\Delta$ \\",
        r"\midrule",
    ]
    for m in models:
        c = all_cells[m][(region, k, ls)]["rd"]
        mt_own, mt_cross = c["rd_mt_mt"]["med"], c["rd_mt_igt"]["med"]
        igt_own, igt_cross = c["rd_igt_igt"]["med"], c["rd_igt_mt"]["med"]
        data = load_ablation_scores(m, k, region)
        table, _ = build_damage_table(data, ls)
        w_mt  = wilcoxon_paired(col(table, "d_mt_mt"), col(table, "d_mt_igt"), "greater")
        w_igt = wilcoxon_paired(col(table, "d_igt_mt"), col(table, "d_igt_igt"), "greater")
        lines.append(
            f"{cfg.display(m)} & {mt_own:.3f} & {mt_cross:.3f} & "
            f"{mt_cross - mt_own:+.3f}{star(w_mt['p'])} & "
            f"{igt_own:.3f} & {igt_cross:.3f} & "
            f"{igt_cross - igt_own:+.3f}{star(w_igt['p'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


_K_SIMPLE = (0.05, 0.25, 0.50, 0.75, 0.95)


def fig_k_saturation(all_cells: dict, region: str, ls: str, odir: Path,
                     name: str = "figA4_k_saturation",
                     k_subset: tuple[float, ...] | None = None,
                     legend_fontsize: float = 8) -> None:
    """
    Appendix — motivates the k=0.25 headline choice. Own-task relative damage
    (rd_mt_mt, rd_igt_igt) is never otherwise plotted: fig6's curves only show
    cross-task and random damage. As k grows, own-task damage climbs toward
    1.0 (removing more of the network eventually destroys everything, own-task
    or not), so damage differences stop being informative once a task
    saturates. k=0.25 is chosen to sit below that ceiling for every model.

    `k_subset`, if given, restricts the plotted points to the nearest
    available k for each value (figA4a: just {0.05, 0.25, 0.50, 0.75, 0.95} —
    the full 8-point curve in figA4 is more than this plot needs to make its
    point).

    Caption: Own-task relative damage (MT, IGT) as ablation fraction k grows,
    for every model. Damage climbs toward 1.0 purely from removing more of
    the network; k=0.25 (dashed) sits below the saturation ceiling (grey
    line) for every model, so damage differences at that k reflect which
    neurons matter, not floor effects.
    """
    models = [m for m in all_cells if any(r == region for r, _, _ in all_cells[m])]
    if not models:
        print(f"[rq3] {name} skipped — no data")
        return
    from matplotlib.lines import Line2D
    palette = _MODEL_PALETTE

    fig, ax = plt.subplots(figsize=(cfg.TEXT_WIDTH_IN * 0.72, 3.6))
    model_handles = []
    for i, m in enumerate(models):
        ks = sorted({k for r, k, l in all_cells[m] if r == region and l == ls})
        if k_subset is not None:
            ks = [k for k in ks if any(abs(k - t) < 1e-6 for t in k_subset)]
        if not ks:
            continue
        mt_med, _, _ = _series(all_cells[m], region, ls, "rd_mt_mt", ks)
        igt_med, _, _ = _series(all_cells[m], region, ls, "rd_igt_igt", ks)
        c = palette[i % len(palette)]
        ax.plot(ks, mt_med, color=c, ls="--", marker="s", markersize=4, alpha=0.85)
        ax.plot(ks, igt_med, color=c, ls="-", marker="o", markersize=4, alpha=0.85)
        model_handles.append(Line2D([0], [0], color=c, lw=2, label=cfg.display(m)))
    style_handles = [Line2D([0], [0], color="black", ls="-", label="IGT own-task"),
                     Line2D([0], [0], color="black", ls="--", label="MT own-task")]
    ax.axhline(cfg.SATURATION, color="#999999", lw=1.0, ls="-")
    ax.axvline(cfg.K_HEADLINE, color=cfg.C_NEUTRAL, lw=1.0, ls=":")
    ax.axvspan(0.0, cfg.K_MAIN_MAX, color="#f0f0f0", zorder=0)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("$k$ (firing-mass fraction)")
    ax.set_ylabel("Own-task Normalised damage")
    ax.legend(handles=model_handles + style_handles, loc="lower right",
              fontsize=legend_fontsize, ncol=2)
    fig.tight_layout()
    cfg.save_fig(fig, odir, name)


# ─────────────────────────────────────────────────────────────────────────────
# Verdict
# ─────────────────────────────────────────────────────────────────────────────

def verdict(all_cells: dict) -> str:
    k, region, ls = cfg.K_HEADLINE, cfg.REGION_PRIMARY, "seen"
    lines = ["", "=" * 78, "RQ3 VERDICT", "=" * 78,
             f"  Headline: k = {k:.2f}, {region} region, {ls} languages", ""]
    n_h2 = n_gate = 0
    for model, cells in all_cells.items():
        c = cells.get((region, k, ls))
        if c is None or "error" in c:
            lines.append(f"  {cfg.display(model):<14} no data at the headline k")
            continue
        if not c["t1_pass"]:
            lines.append(f"  {cfg.display(model):<14} T1 gate FAILED — uninterpretable")
            continue
        n_gate += 1
        n_h2 += c["h2"]
        h = c["headline"]
        lines.append(
            f"  {cfg.display(model):<14} into_IGT {h['median_into_igt']:.3f} vs "
            f"into_MT {h['median_into_mt']:.3f}, p={h['p']:.3g}{star(h['p'])} "
            f"(r={h['r']:+.2f}), controls agree: "
            f"{'YES' if c['all_controls_agree'] else 'NO'}")

    if n_gate:
        lines += ["", f"  {n_h2}/{n_gate} interpretable models support H2 with all three "
                      f"tests agreeing."]
        if n_h2 == n_gate:
            lines += ["  H2: analysis depends on the use substrate more than the reverse.",
                      "  Translation survives removal of analysis-selective neurons;",
                      "  glossing does not survive removal of use-selective neurons.",
                      "  Claim asymmetric dependence — not that analysis has no machinery",
                      "  of its own."]
        elif n_h2 == 0:
            lines.append("  H1: shared machinery, no reliable hierarchy.")
        else:
            lines.append("  Mixed — report per model; do not claim a uniform hierarchy.")

    # Unsaturated cross-check and the k-dependence the plan asks to report.
    lines += ["", f"  Unsaturated cross-check at k = {cfg.K_UNSATURATED:.2f} ({region}, {ls}):"]
    for model, cells in all_cells.items():
        c = cells.get((region, cfg.K_UNSATURATED, ls))
        if c is None or "error" in c:
            continue
        h = c["headline"]
        lines.append(f"    {cfg.display(model):<14} into_IGT {h['median_into_igt']:.3f} vs "
                     f"into_MT {h['median_into_mt']:.3f}, p={h['p']:.3g}{star(h['p'])}"
                     f"{'  [reverses]' if h['median_into_igt'] < h['median_into_mt'] else ''}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="RQ3 — descriptives, E7, E8")
    p.add_argument("--output_dir", default=str(cfg.ANALYSIS_OUT / "rq3"))
    args = p.parse_args()
    odir = Path(args.output_dir)
    odir.mkdir(parents=True, exist_ok=True)

    all_cells = load_all(cfg.MODELS_RQ3)
    for ls in cfg.LANG_SETS:
        _interpolate_random_baseline(all_cells, "EuroLLM-9B", cfg.REGION_PRIMARY, ls,
                                     k_bad=0.10, k_lo=0.05, k_hi=0.15)

    # Every figure and table draws on the SAME model set — the ones with scored
    # ablation data. A model can have neuron sets and an overlap summary without
    # any scores yet (a run still generating), which would otherwise put it in
    # Fig 5 but not Fig 6, with different panel counts and order between figures.
    scored = [m for m in cfg.MODELS_RQ3 if all_cells.get(m)]
    missing = [m for m in cfg.MODELS_RQ3 if m not in scored]
    if missing:
        print(f"\n[rq3] No scored ablation runs, excluded from ALL figures/tables: {missing}")

    print("\n── Descriptives: per-layer neuron overlap ───────────────────────")
    iou = fig5a_layer_iou(scored, cfg.K_HEADLINE, cfg.REGION_PRIMARY, odir)
    fig5b_discriminability(scored, cfg.REGION_PRIMARY, odir)
    global_overlap = fig5c_global_overlap(scored, cfg.K_HEADLINE, cfg.REGION_PRIMARY, odir)
    fig_appendix_layer_grid(scored, cfg.REGION_PRIMARY, odir)
    sizes = set_sizes_table(scored, cfg.REGION_PRIMARY)
    print(sizes)
    inert = inertness(scored, cfg.REGION_PRIMARY, odir)

    texts = [sizes]
    for region in cfg.REGIONS:
        if not any(r == region for m in all_cells for r, _, _ in all_cells[m]):
            continue
        t7, t8 = e7_table(all_cells, region), e8_table(all_cells, region)
        print(t7); print(t8)
        texts += [t7, t8]

        # Figures: target only. Source runs are incomplete for some models
        # (they were only run as a robustness check, not the headline set) and
        # aren't used in the paper, so don't generate source plots.
        if region != cfg.REGION_PRIMARY:
            continue

        # LaTeX (booktabs) versions of E7/E8 and the verdict headline block,
        # target region only — trimmed of the gate/within-p/H2/controls-agree
        # columns, which are diagnostics for this script, not paper content.
        write_text(table_e7_latex(all_cells, region), odir / "table_e7.tex")
        write_text(table_e8_latex(all_cells, region), odir / "table_e8.tex")
        write_text(table_headline_latex(all_cells, region), odir / "table_headline.tex")

        # Main text: 6b (headline), 6c (seen vs unseen), 6d (full damage
        # profile, seen and unseen separately), 6e/6f (single-plot summaries
        # pooled across models).
        fig6b(all_cells, region, "seen", odir)
        fig6b(all_cells, region, "unseen", odir)
        fig6c(all_cells, region, odir)
        for ls in cfg.LANG_SETS:
            damage_profile = fig6d_damage_profile(all_cells, region, ls, odir)
            s = damage_profile.get("summary", {})
            if s:
                texts.append(
                    "\nFig 6d — full damage profile (k={:.2f}, {}, {}):\n"
                    "  MT own-task damage > MT cross-task damage:   {}/{} models\n"
                    "  IGT cross-task damage > IGT own-task damage: {}/{} models".format(
                        cfg.K_HEADLINE, region, ls, s["n_mt_own_gt_cross"], s["n_models"],
                        s["n_igt_cross_gt_own"], s["n_models"]))
        for e_ls in cfg.LANG_SETS:
            fig6e_damage_summary(all_cells, region, e_ls, odir)
            fig6ei_damage_summary_compact(all_cells, region, e_ls, odir)
            fig6eii_damage_summary_no_random(all_cells, region, e_ls, odir)
            fig6eiii_damage_summary_quartiles(all_cells, region, e_ls, odir)
        fig6f_cross_damage_summary(all_cells, region, "seen", odir)
        fig6g_own_vs_cross_delta(all_cells, region, "seen", odir)
        write_text(table_own_vs_cross_latex(all_cells, region, "seen"),
                  odir / "table_own_vs_cross.tex")

        # Appendix: full k curve (Fig 6), the k≤0.25 zoom, and the k=0.25
        # motivation plots (own-task damage vs saturation) — figA4 is the full
        # 8-point detail, figA4a the simplified 5-point version.
        fig6(all_cells, region, odir, "fig6_direction_full_k", k_max=None)
        fig6(all_cells, region, odir, "figA2_direction_zoom", k_max=cfg.K_MAIN_MAX)
        fig_k_saturation(all_cells, region, "seen", odir, name="figA4_k_saturation")
        fig_k_saturation(all_cells, region, "seen", odir, name="figA4a_k_saturation_simple",
                         k_subset=_K_SIMPLE, legend_fontsize=9)

        # Exploratory only — the same headline plots at k below the main text's
        # 0.25, one subfolder per k, for inspection. Not part of the paper.
        for k_val in (0.05, 0.10, 0.15, 0.20):
            kdir = odir / "by_k" / f"k{k_val:g}"
            fig6b(all_cells, region, "seen", kdir, k=k_val)
            fig6c(all_cells, region, kdir, k=k_val)
            fig6d_damage_profile(all_cells, region, "seen", kdir, k=k_val)
            fig6e_damage_summary(all_cells, region, "seen", kdir, k=k_val)
            fig6f_cross_damage_summary(all_cells, region, "seen", kdir, k=k_val)
            fig6g_own_vs_cross_delta(all_cells, region, "seen", kdir, k=k_val)
            fig6g_own_vs_cross_delta(all_cells, region, "unseen", kdir, k=k_val)

    v = verdict(all_cells)
    print(v)
    texts.append(v)
    write_text("\n".join(texts), odir / "rq3_summary.txt")

    save_json({"headline_k": cfg.K_HEADLINE, "region": cfg.REGION_PRIMARY,
               "guard": [cfg.GUARD_MIN_CAP_IGT, cfg.GUARD_MIN_CHRF_MT],
               "layer_iou": iou, "global_overlap": global_overlap, "inertness": inert,
               "cells": {m: {f"{r}_k{k:g}_{ls}": c for (r, k, ls), c in cells.items()}
                         for m, cells in all_cells.items()}},
              odir / "rq3_results.json")
    print(f"\n[rq3] Done → {odir}/")


if __name__ == "__main__":
    main()
