"""
task-neuron/overlap.py — Stage 3: Neuron set overlap analysis.

Per FFN layer, computes:
- Task IoU: Jaccard similarity between the MT neuron set and the IGT neuron set.
- Random baseline: expected IoU from two random sets of the same per-layer sizes,
  averaged over 100 draws.

Produces a per-layer IoU plot per model with both lines on the same axes.
The meaningful signal is the gap between the two lines. Where they coincide, the
tasks share no more neurons than chance; separation indicates genuine (non-)sharing.

Outputs: a PNG plot and a JSON summary per model.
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
from select_neurons import select_for_model_task


# ---------------------------------------------------------------------------
# Set-difference helpers
# ---------------------------------------------------------------------------

def compute_set_differences(
    mt_neurons: dict[int, Tensor],
    igt_neurons: dict[int, Tensor],
) -> tuple[dict[int, set], dict[int, set], dict[int, set]]:
    """Derive intersection, MT-only, and IGT-only neuron sets per layer.

    Returns (intersection, mt_only, igt_only) as plain Python set dicts so they
    can be used directly in set arithmetic or converted back to tensors.
    """
    intersection, mt_only, igt_only = {}, {}, {}
    for layer_idx in mt_neurons:
        mt_set  = set(mt_neurons[layer_idx].tolist())
        igt_set = set(igt_neurons[layer_idx].tolist()) if layer_idx in igt_neurons else set()
        intersection[layer_idx] = mt_set & igt_set
        mt_only[layer_idx]      = mt_set - igt_set
        igt_only[layer_idx]     = igt_set - mt_set
    return intersection, mt_only, igt_only


def sets_to_tensors(
    set_dict: dict[int, set],
) -> dict[int, Tensor]:
    """Convert a {layer → set} dict to {layer → LongTensor}."""
    return {layer: torch.tensor(sorted(s), dtype=torch.long) for layer, s in set_dict.items()}


def print_set_size_table(
    mt_neurons: dict[int, Tensor],
    igt_neurons: dict[int, Tensor],
    intersection: dict[int, set],
    mt_only: dict[int, set],
    igt_only: dict[int, set],
) -> None:
    """Print a per-layer set-size table plus summed totals."""
    print(f"\n  {'Layer':>5}  {'MT-set':>7}  {'IGT-set':>8}  "
          f"{'Intersect':>10}  {'MT-only':>8}  {'IGT-only':>9}")
    print(f"  {'-'*5}  {'-'*7}  {'-'*8}  {'-'*10}  {'-'*8}  {'-'*9}")
    totals = [0, 0, 0, 0, 0]
    for layer in sorted(mt_neurons.keys()):
        mt_n   = len(mt_neurons[layer])
        igt_n  = len(igt_neurons[layer]) if layer in igt_neurons else 0
        int_n  = len(intersection.get(layer, set()))
        mt_o_n = len(mt_only.get(layer, set()))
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
    """Print mean activation frequency of neurons in neuron_sets vs the overall layer mean."""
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


def random_baseline_iou(
    n_total: int,
    size_a: int,
    size_b: int,
    n_reps: int = 100,
    rng: random.Random | None = None,
) -> tuple[float, float]:
    """Mean and std of IoU between two random sets of given sizes drawn from [0, n_total)."""
    rng = rng or random.Random(0)
    population = list(range(n_total))
    ious = []
    for _ in range(n_reps):
        sample_a = set(rng.sample(population, size_a))
        sample_b = set(rng.sample(population, size_b))
        ious.append(jaccard(sample_a, sample_b))
    mean = sum(ious) / len(ious)
    std = (sum((x - mean) ** 2 for x in ious) / len(ious)) ** 0.5
    return mean, std


def compute_overlap(
    spec: ModelSpec,
    cfg: Config,
    overwrite: bool = False,
) -> dict:
    """Compute per-layer IoU between MT and IGT neuron sets for one model."""
    out_dir = cfg.run_output_dir(spec.short_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    k_str = f"{cfg.k:.2f}".replace(".", "p")
    summary_path = out_dir / f"overlap_k{k_str}_{cfg.token_region}.json"

    if summary_path.exists() and not overwrite:
        print(f"[overlap] Loading cached overlap from {summary_path}")
        return json.loads(summary_path.read_text())

    mt_neurons  = select_for_model_task(spec, "b2", cfg, overwrite=False)
    igt_neurons = select_for_model_task(spec, "b1", cfg, overwrite=False)

    # Infer intermediate_size from activation cache shape
    act_path = cfg.activation_cache_path(spec.short_name, "b2")
    a_t: dict[int, Tensor] = torch.load(act_path, weights_only=True)

    print(f"\n[overlap] {spec.short_name} | k={cfg.k} | token_region={cfg.token_region}")
    print(f"  {'Layer':>5}  {'MT size':>8}  {'IGT size':>9}  {'Task IoU':>10}  {'Rand IoU':>10}  {'±':>6}")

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
        print(f"  {layer_idx:>5}  {len(mt_set):>8}  {len(igt_set):>9}  "
              f"{tiou:>10.4f}  {rm:>10.4f}  {rs:>6.4f}")

    global_task_iou  = sum(task_ious) / len(task_ious)
    global_rand_mean = sum(rand_means) / len(rand_means)
    print(f"\n  Mean task IoU: {global_task_iou:.4f}  |  Mean random IoU: {global_rand_mean:.4f}")

    # Set-difference table and activation-rate summaries
    intersection, mt_only, igt_only = compute_set_differences(mt_neurons, igt_neurons)
    print(f"\n[overlap] Set-difference table — {spec.short_name} | k={cfg.k} | {cfg.token_region}")
    print_set_size_table(mt_neurons, igt_neurons, intersection, mt_only, igt_only)
    print("\n[overlap] Activation rate summaries (mean firing count — reveals activity confound):")
    activation_rate_summary({l: set(mt_neurons[l].tolist()) for l in mt_neurons}, a_t, "MT-set")
    activation_rate_summary({l: set(igt_neurons[l].tolist()) for l in igt_neurons}, a_t, "IGT-set")
    activation_rate_summary(intersection, a_t, "intersection")
    activation_rate_summary(mt_only,      a_t, "mt_only")
    activation_rate_summary(igt_only,     a_t, "igt_only")

    summary = {
        "model":        spec.short_name,
        "k":            cfg.k,
        "token_region": cfg.token_region,
        "layers":       layers,
        "task_ious":    task_ious,
        "rand_means":   rand_means,
        "rand_stds":    rand_stds,
        "global_task_iou":  global_task_iou,
        "global_rand_mean": global_rand_mean,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[overlap] Saved summary → {summary_path}")

    _plot_overlap(summary, out_dir, k_str)
    return summary


def _plot_overlap(summary: dict, out_dir: Path, k_str: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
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
                 f"(k={summary['k']}, region={summary['token_region']})")
    ax.legend()
    ax.set_ylim(bottom=0)

    plot_path = out_dir / f"iou_plot_k{k_str}_{summary['token_region']}.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[overlap] Saved plot → {plot_path}")


def run_overlap(cfg: Config, overwrite: bool = False) -> None:
    for spec in cfg.models:
        compute_overlap(spec, cfg, overwrite=overwrite)
