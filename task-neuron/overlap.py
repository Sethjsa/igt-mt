"""
task-neuron/overlap.py — Stage 3: Neuron set overlap & language-agnosticism analysis.

Per FFN layer, computes:
- Pairwise Task IoU across all selected task sets (MT, IGT, IGT-lex, IGT-gram, Seg, Eng).
- Random baseline: expected IoU from two random sets of the same per-layer sizes.
- Split-half language-agnosticism (pkou Q2): splits the seen languages into disjoint
  halves (10 random splits) using the per-language counts recorded in Stage 1, selects
  neurons independently on each half, and reports split-half IoU vs. random chance.
"""

import json
import random
import sys
from pathlib import Path

import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config, ModelSpec
from record import load_activation_bundle
from select_neurons import (
    select_for_model_task,
    select_contrastive_eng_for_model,
    select_neurons_contrastive_eng,
    select_neurons_cumulative,
)


# ---------------------------------------------------------------------------
# Set-difference helpers
# ---------------------------------------------------------------------------

def compute_set_differences(
    mt_neurons: dict[int, Tensor],
    igt_neurons: dict[int, Tensor],
) -> tuple[dict[int, set], dict[int, set], dict[int, set]]:
    intersection, mt_only, igt_only = {}, {}, {}
    for layer_idx in mt_neurons:
        mt_set  = set(mt_neurons[layer_idx].tolist())
        igt_set = set(igt_neurons[layer_idx].tolist()) if layer_idx in igt_neurons else set()
        intersection[layer_idx] = mt_set & igt_set
        mt_only[layer_idx]      = mt_set - igt_set
        igt_only[layer_idx]     = igt_set - mt_set
    return intersection, mt_only, igt_only


def sets_to_tensors(set_dict: dict[int, set]) -> dict[int, Tensor]:
    return {layer: torch.tensor(sorted(s), dtype=torch.long) for layer, s in set_dict.items()}


def print_set_size_table(
    mt_neurons: dict[int, Tensor],
    igt_neurons: dict[int, Tensor],
    intersection: dict[int, set],
    mt_only: dict[int, set],
    igt_only: dict[int, set],
) -> None:
    print(f"\n  {'Layer':>5}  {'MT-set':>7}  {'IGT-set':>8}  "
          f"{'Intersect':>10}  {'MT-only':>8}  {'IGT-only':>9}")
    print(f"  {'-'*5}  {'-'*7}  {'-'*8}  {'-'*10}  {'-'*8}  {'-'*9}")
    totals = [0, 0, 0, 0, 0]
    for layer in sorted(mt_neurons.keys()):
        mt_n    = len(mt_neurons[layer])
        igt_n   = len(igt_neurons[layer]) if layer in igt_neurons else 0
        int_n   = len(intersection.get(layer, set()))
        mt_o_n  = len(mt_only.get(layer, set()))
        igt_o_n = len(igt_only.get(layer, set()))
        print(f"  {layer:>5}  {mt_n:>7}  {igt_n:>8}  {int_n:>10}  {mt_o_n:>8}  {igt_o_n:>9}")
        for i, v in enumerate([mt_n, igt_n, int_n, mt_o_n, igt_o_n]):
            totals[i] += v
    print(f"  {'TOTAL':>5}  {totals[0]:>7}  {totals[1]:>8}  {totals[2]:>10}  "
          f"{totals[3]:>8}  {totals[4]:>9}")


def activation_rate_summary(
    neuron_sets: dict[int, set],
    a_t: dict[int, Tensor],
    label: str,
) -> None:
    total_in_set, total_all = 0.0, 0.0
    total_neurons_in_set, total_neurons = 0, 0
    for layer in sorted(neuron_sets.keys()):
        if layer not in a_t:
            continue
        vec = a_t[layer].float()
        s = neuron_sets[layer]
        if s:
            in_set_vals = vec[torch.tensor(sorted(s), dtype=torch.long)]
            total_in_set += in_set_vals.sum().item()
            total_neurons_in_set += len(s)
        total_all += vec.sum().item()
        total_neurons += vec.shape[0]
    mean_in_set = total_in_set / total_neurons_in_set if total_neurons_in_set else float("nan")
    mean_all    = total_all    / total_neurons         if total_neurons         else float("nan")
    print(f"  [{label}] mean activation: in-set={mean_in_set:.1f}, overall={mean_all:.1f} "
          f"(ratio={mean_in_set/mean_all:.2f}x)" if mean_all else f"  [{label}] no data")


# ---------------------------------------------------------------------------
# IoU helpers
# ---------------------------------------------------------------------------

def jaccard(set_a: set, set_b: set) -> float:
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def global_jaccard(sets_a: dict[int, Tensor], sets_b: dict[int, Tensor]) -> float:
    """Global IoU over (layer, neuron) pairs across all layers."""
    pa = {(l, int(i)) for l, v in sets_a.items() for i in v.tolist()}
    pb = {(l, int(i)) for l, v in sets_b.items() for i in v.tolist()}
    return jaccard(pa, pb)


def global_containment(sets_a: dict[int, Tensor], sets_b: dict[int, Tensor]) -> float:
    """Fraction of neurons in sets_a that also appear in sets_b: |A ∩ B| / |A|."""
    pa = {(l, int(i)) for l, v in sets_a.items() for i in v.tolist()}
    pb = {(l, int(i)) for l, v in sets_b.items() for i in v.tolist()}
    if not pa:
        return 0.0
    return len(pa & pb) / len(pa)


def random_baseline_iou(
    n_total: int,
    size_a: int,
    size_b: int,
    n_reps: int = 100,
    rng: random.Random | None = None,
) -> tuple[float, float]:
    rng = rng or random.Random(0)
    population = list(range(n_total))
    ious = []
    for _ in range(n_reps):
        sample_a = set(rng.sample(population, min(size_a, n_total)))
        sample_b = set(rng.sample(population, min(size_b, n_total)))
        ious.append(jaccard(sample_a, sample_b))
    mean = sum(ious) / len(ious)
    std = (sum((x - mean) ** 2 for x in ious) / len(ious)) ** 0.5
    return mean, std


# ---------------------------------------------------------------------------
# Split-half language-agnosticism check (addresses Reviewer pkou Q2)
# ---------------------------------------------------------------------------

def _pool_lang_subset_rates(
    per_lang_counts: dict[str, dict[int, Tensor]],
    per_lang_ntok: dict[str, int],
    langs: list[str],
) -> dict[int, Tensor]:
    valid = [gc for gc in langs if gc in per_lang_counts and per_lang_ntok.get(gc, 0) > 0]
    if not valid:
        return {}
    layers = sorted(per_lang_counts[valid[0]].keys())
    tot_tok = sum(per_lang_ntok[gc] for gc in valid)
    rates: dict[int, Tensor] = {}
    for l in layers:
        acc = torch.zeros_like(per_lang_counts[valid[0]][l], dtype=torch.float32)
        for gc in valid:
            acc = acc + per_lang_counts[gc][l].float()
        rates[l] = acc / float(max(1, tot_tok))
    return rates


def _load_lang_families(cfg: Config) -> dict[str, str]:
    """Return {glottocode → language family} from polygloss_bench/data/lang_meta.json."""
    meta_path = cfg.data_dir / "lang_meta.json"
    if not meta_path.exists():
        return {}
    raw = json.loads(meta_path.read_text())
    return {gc: (info.get("family") or "Unknown") for gc, info in raw.items() if isinstance(info, dict)}


def _load_lang_bpc(cfg: Config) -> dict[str, float]:
    """Return {glottocode → src_bpc} from results/bench/{bpc_model}/ppl_scores.json."""
    ppl_path = cfg.results_dir / cfg.bpc_model / "ppl_scores.json"
    if not ppl_path.exists():
        return {}
    raw = json.loads(ppl_path.read_text())
    out: dict[str, float] = {}
    for gc, entry in raw.items():
        if gc.startswith("_") or not isinstance(entry, dict):
            continue
        bpc = entry.get("bpc")
        if bpc is not None:
            out[gc] = float(bpc)
    return out


def _eval_lang_partition(
    bundle: dict,
    base_bundle: dict | None,
    h1: list[str],
    h2: list[str],
    cfg: Config,
) -> tuple[float, float, int]:
    """Select neurons independently on language subsets h1 & h2 and return (iou, chance_iou, avg_sz)."""
    r1 = _pool_lang_subset_rates(bundle["per_lang_counts"], bundle["per_lang_n_tokens"], h1)
    r2 = _pool_lang_subset_rates(bundle["per_lang_counts"], bundle["per_lang_n_tokens"], h2)
    if not r1 or not r2:
        return float("nan"), float("nan"), 0

    if cfg.selection == "contrastive_eng" and base_bundle is not None:
        b1 = _pool_lang_subset_rates(base_bundle["per_lang_counts"], base_bundle["per_lang_n_tokens"], h1)
        b2 = _pool_lang_subset_rates(base_bundle["per_lang_counts"], base_bundle["per_lang_n_tokens"], h2)
        s1 = select_neurons_contrastive_eng(r1, b1, cfg.k, min_rate=cfg.min_task_rate, verbose=False)
        s2 = select_neurons_contrastive_eng(r2, b2, cfg.k, min_rate=cfg.min_task_rate, verbose=False)
    else:
        s1 = {l: select_neurons_cumulative(v, cfg.k) for l, v in r1.items()}
        s2 = {l: select_neurons_cumulative(v, cfg.k) for l, v in r2.items()}

    iou = global_jaccard(s1, s2)
    n_total = sum(v.shape[0] for v in bundle["counts"].values())
    avg_sz = round(0.5 * (sum(len(v) for v in s1.values()) + sum(len(v) for v in s2.values())))
    p_frac = avg_sz / max(1, n_total)
    chance_iou = p_frac / max(1e-12, 2.0 - p_frac)
    return iou, chance_iou, avg_sz


def compute_language_agnosticism(
    spec: ModelSpec,
    cfg: Config,
    n_splits: int = 10,
) -> dict:
    """Measure stability of selected task neurons across disjoint language subsets (pkou Q2).

    Evaluates three complementary partitions on the cached per_lang_counts:
      1. random_split_half        — 10 random 50/50 partitions of seen languages.
      2. family_ie_vs_non_ie      — Indo-European vs. Non-Indo-European seen languages.
      3. exposure_high_vs_low_bpc — high-exposure (low BPC) vs. low-exposure (high BPC) halves.

    Requires v2 activation caches containing per_lang_counts / per_lang_n_tokens.
    """
    tasks = (
        ("b2", "b1", "b1_lex", "b1_gram", "seg", "eng")
        if cfg.selection == "contrastive_eng"
        else ("b2", "b1")
    )
    bundles: dict[str, dict] = {}
    for t in tasks:
        p = cfg.activation_cache_path(spec.short_name, t)
        if p.exists():
            b = load_activation_bundle(p)
            if b["per_lang_counts"]:
                bundles[t] = b

    if not bundles:
        print(f"[overlap] Skipping language-agnosticism for {spec.short_name} "
              "(no per_lang_counts in activation caches)")
        return {}

    families = _load_lang_families(cfg)
    bpc_map = _load_lang_bpc(cfg)
    rng = random.Random(cfg.seed)
    report: dict[str, dict] = {}
    print(f"\n[overlap] Language-agnosticism contrasts — {spec.short_name} "
          f"(selection={cfg.selection}, k={cfg.k}, {n_splits} random + family + BPC splits)")

    for t, b in bundles.items():
        langs = sorted(b["per_lang_counts"].keys())
        if len(langs) < 4:
            continue
        base_task = None
        if cfg.selection == "contrastive_eng":
            base_task = (
                "seg" if (t == "eng" and "seg" in bundles)
                else ("eng" if t != "eng" and "eng" in bundles else None)
            )
            if base_task:
                langs = sorted(set(langs) & set(bundles[base_task]["per_lang_counts"].keys()))
        if len(langs) < 4:
            continue
        base_bundle = bundles[base_task] if base_task else None

        # 1. Random split-half (n_splits random 50/50 partitions)
        ious: list[float] = []
        chances: list[float] = []
        for _ in range(n_splits):
            shuffled = list(langs)
            rng.shuffle(shuffled)
            mid = len(shuffled) // 2
            iou, ch, _ = _eval_lang_partition(b, base_bundle, shuffled[:mid], shuffled[mid:], cfg)
            ious.append(iou)
            chances.append(ch)

        mean_iou = sum(ious) / len(ious)
        std_iou = (sum((x - mean_iou) ** 2 for x in ious) / len(ious)) ** 0.5
        chance_iou = sum(chances) / len(chances)

        entry: dict = {
            "n_langs": len(langs),
            "n_splits": n_splits,
            "mean_split_half_iou": mean_iou,
            "std_split_half_iou": std_iou,
            "chance_iou": chance_iou,
            "enrichment_over_chance": mean_iou / max(1e-12, chance_iou),
        }

        # 2. Structured family contrast: Indo-European vs. Non-Indo-European
        ie_langs = [gc for gc in langs if families.get(gc) == "Indo-European"]
        non_ie_langs = [gc for gc in langs if gc in families and families.get(gc) != "Indo-European"]
        if len(ie_langs) >= 2 and len(non_ie_langs) >= 2:
            fam_iou, fam_ch, _ = _eval_lang_partition(b, base_bundle, ie_langs, non_ie_langs, cfg)
            entry["family_ie_vs_non_ie"] = {
                "n_ie": len(ie_langs),
                "n_non_ie": len(non_ie_langs),
                "iou": fam_iou,
                "chance_iou": fam_ch,
                "enrichment_over_chance": fam_iou / max(1e-12, fam_ch),
            }

        # 3. Structured exposure contrast: high-exposure (low BPC) vs. low-exposure (high BPC)
        with_bpc = sorted((bpc_map[gc], gc) for gc in langs if gc in bpc_map)
        if len(with_bpc) >= 4:
            mid = len(with_bpc) // 2
            high_exp = [gc for _, gc in with_bpc[:mid]]
            low_exp = [gc for _, gc in with_bpc[mid:]]
            bpc_iou, bpc_ch, _ = _eval_lang_partition(b, base_bundle, high_exp, low_exp, cfg)
            entry["exposure_high_vs_low_bpc"] = {
                "n_high_exp": len(high_exp),
                "n_low_exp": len(low_exp),
                "iou": bpc_iou,
                "chance_iou": bpc_ch,
                "enrichment_over_chance": bpc_iou / max(1e-12, bpc_ch),
            }

        report[t] = entry
        fam_str = (
            f" | IE/non-IE={entry['family_ie_vs_non_ie']['iou']:.4f} "
            f"({entry['family_ie_vs_non_ie']['enrichment_over_chance']:.1f}×)"
            if "family_ie_vs_non_ie" in entry else ""
        )
        bpc_str = (
            f" | hi/lo-BPC={entry['exposure_high_vs_low_bpc']['iou']:.4f} "
            f"({entry['exposure_high_vs_low_bpc']['enrichment_over_chance']:.1f}×)"
            if "exposure_high_vs_low_bpc" in entry else ""
        )
        print(
            f"  task={t:8s} ({len(langs):2d} langs): rand={mean_iou:.4f}±{std_iou:.4f} "
            f"({entry['enrichment_over_chance']:.1f}×){fam_str}{bpc_str}"
        )

    out_dir = cfg.run_output_dir(spec.short_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"language_agnosticism_k{cfg.k_str()}_{cfg.token_region}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[overlap] Saved language-agnosticism report → {out_path}")
    return report


# ---------------------------------------------------------------------------
# Main overlap computation
# ---------------------------------------------------------------------------

def compute_overlap(
    spec: ModelSpec,
    cfg: Config,
    overwrite: bool = False,
) -> dict:
    """Compute per-layer & pairwise IoU between task neuron sets for one model."""
    out_dir = cfg.run_output_dir(spec.short_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    ks = cfg.k_str()
    summary_path = out_dir / f"overlap_k{ks}_{cfg.token_region}.json"

    if summary_path.exists() and not overwrite:
        print(f"[overlap] Loading cached overlap from {summary_path}")
        return json.loads(summary_path.read_text())

    if cfg.selection == "contrastive_eng":
        all_sets = select_contrastive_eng_for_model(spec, cfg, overwrite=False)
        mt_neurons  = all_sets["b2"]
        igt_neurons = all_sets["b1"]
    else:
        mt_neurons  = select_for_model_task(spec, "b2", cfg, overwrite=False)
        igt_neurons = select_for_model_task(spec, "b1", cfg, overwrite=False)
        all_sets = {"b2": mt_neurons, "b1": igt_neurons}

    act_path = cfg.activation_cache_path(spec.short_name, "b2")
    a_t = load_activation_bundle(act_path)["counts"]

    print(f"\n[overlap] {spec.short_name} | k={cfg.k} | token_region={cfg.token_region} | sel={cfg.selection}")
    rng = random.Random(cfg.seed)
    layers = sorted(mt_neurons.keys())
    task_ious, rand_means, rand_stds = [], [], []

    for layer_idx in layers:
        mt_set  = set(mt_neurons[layer_idx].tolist())
        igt_set = set(igt_neurons[layer_idx].tolist())
        n_total = a_t[layer_idx].shape[0]
        tiou = jaccard(mt_set, igt_set)
        rm, rs = random_baseline_iou(n_total, len(mt_set), len(igt_set), rng=rng)
        task_ious.append(tiou)
        rand_means.append(rm)
        rand_stds.append(rs)

    global_task_iou  = global_jaccard(mt_neurons, igt_neurons)
    mean_layer_iou   = sum(task_ious) / len(task_ious)
    global_rand_mean = sum(rand_means) / len(rand_means)
    print(f"  MT↔IGT global IoU: {global_task_iou:.4f} | mean-layer IoU: {mean_layer_iou:.4f} "
          f"| rand IoU: {global_rand_mean:.4f}")

    # Pairwise global IoU & containment matrices across all available tasks
    task_keys = sorted(all_sets.keys())
    pairwise_iou: dict[str, dict[str, float]] = {}
    pairwise_containment: dict[str, dict[str, float]] = {}
    if len(task_keys) > 2:
        print("\n[overlap] Pairwise global IoU matrix:")
        header = "  " + f"{'':10s}" + "".join(f"{t:>10s}" for t in task_keys)
        print(header)
        for t1 in task_keys:
            pairwise_iou[t1] = {}
            pairwise_containment[t1] = {}
            row_str = f"  {t1:10s}"
            for t2 in task_keys:
                v = global_jaccard(all_sets[t1], all_sets[t2])
                c = global_containment(all_sets[t1], all_sets[t2])
                pairwise_iou[t1][t2] = v
                pairwise_containment[t1][t2] = c
                row_str += f"{v:10.4f}"
            print(row_str)

    # Named task-contrast overlaps (key hypotheses: MT↔lex vs MT↔gram vs MT↔seg vs MT↔eng)
    task_contrasts: dict[str, float] = {}
    for label, a, b in [
        ("mt_vs_igt",      "b2",      "b1"),
        ("mt_vs_igt_lex",  "b2",      "b1_lex"),
        ("mt_vs_igt_gram", "b2",      "b1_gram"),
        ("mt_vs_seg",      "b2",      "seg"),
        ("mt_vs_eng",      "b2",      "eng"),
        ("igt_lex_vs_gram","b1_lex",  "b1_gram"),
        ("igt_gram_vs_seg","b1_gram", "seg"),
        ("igt_lex_vs_seg", "b1_lex",  "seg"),
        ("igt_vs_eng",     "b1",      "eng"),
    ]:
        if a in all_sets and b in all_sets:
            task_contrasts[label] = global_jaccard(all_sets[a], all_sets[b])
    if task_contrasts:
        print("\n[overlap] Key task-contrast IoUs:")
        for k_name, v in task_contrasts.items():
            print(f"    {k_name:18s}: {v:.4f}")

    intersection, mt_only, igt_only = compute_set_differences(mt_neurons, igt_neurons)
    print(f"\n[overlap] Set-difference totals — {spec.short_name}: "
          f"MT={sum(len(v) for v in mt_neurons.values())}, "
          f"IGT={sum(len(v) for v in igt_neurons.values())}, "
          f"∩={sum(len(s) for s in intersection.values())}")

    summary = {
        "model":                spec.short_name,
        "k":                    cfg.k,
        "token_region":         cfg.token_region,
        "selection":            cfg.selection,
        "layers":               layers,
        "task_ious":            task_ious,
        "rand_means":           rand_means,
        "rand_stds":            rand_stds,
        "global_task_iou":      global_task_iou,
        "mean_layer_iou":       mean_layer_iou,
        "global_rand_mean":     global_rand_mean,
        "pairwise_iou":         pairwise_iou,
        "pairwise_containment": pairwise_containment,
        "task_contrasts":       task_contrasts,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[overlap] Saved summary → {summary_path}")

    _plot_overlap(summary, out_dir, ks)
    compute_language_agnosticism(spec, cfg)
    return summary


def _plot_overlap(summary: dict, out_dir: Path, ks: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[overlap] matplotlib not available — skipping plot")
        return

    layers     = summary["layers"]
    task_ious  = summary["task_ious"]
    rand_means = summary["rand_means"]
    rand_stds  = summary["rand_stds"]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(layers, task_ious, label="MT/IGT task IoU", color="steelblue", linewidth=1.8)
    ax.plot(layers, rand_means, label="Random baseline", color="gray", linewidth=1.2, linestyle="--")
    ax.fill_between(
        layers,
        [m - s for m, s in zip(rand_means, rand_stds)],
        [m + s for m, s in zip(rand_means, rand_stds)],
        color="gray", alpha=0.2,
    )
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Jaccard similarity (IoU)")
    ax.set_title(f"{summary['model']} — MT/IGT neuron overlap "
                 f"(sel={summary.get('selection','tan')}, k={summary['k']}, region={summary['token_region']})")
    ax.legend()
    ax.set_ylim(bottom=0)

    plot_path = out_dir / f"iou_plot_k{ks}_{summary['token_region']}.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[overlap] Saved plot → {plot_path}")


def run_overlap(cfg: Config, overwrite: bool = False) -> None:
    for spec in cfg.models:
        compute_overlap(spec, cfg, overwrite=overwrite)
