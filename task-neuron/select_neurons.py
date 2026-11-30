"""
task-neuron/select.py — Stage 2: Neuron selection by cumulative activation mass.

Per FFN layer, select the minimal set of highest-firing neurons whose cumulative
activation sum covers fraction k of the layer's total. This is the coverage criterion
from Tan et al. 2024 §3.1, Eq. 1 (adapted: original uses k=0.95 for sparse training,
we default to k=0.5 so MT/IGT sets are small enough to be meaningfully distinctive).

Output: per-layer neuron index sets saved as JSON, one file per model × task.
"""

import json
import sys
from pathlib import Path
import os
import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Model cache: set HF_HOME in your environment (default ~/.cache/huggingface).
print(f"HF_HOME: {os.environ.get('HF_HOME', '<default>')}")

_token_path = Path(__file__).resolve().parent.parent / "token"
if _token_path.exists():
    os.environ["HF_TOKEN"] = _token_path.read_text().strip()
    print(f"[generate] HF token loaded from {_token_path}")

from config import Config, ModelSpec


def select_neurons_cumulative(a_t_layer: Tensor, k: float) -> Tensor:
    """Indices of neurons covering fraction k of total activation mass.

    Neurons are ranked by frequency (highest first). We take the fewest that
    together account for k * sum(a_t_layer) of total activations.
    """
    total = a_t_layer.float().sum()
    if total == 0:
        return torch.empty(0, dtype=torch.long)
    sorted_vals, sorted_idx = torch.sort(a_t_layer.float(), descending=True)
    cumsum = torch.cumsum(sorted_vals, dim=0)
    # First index where cumulative sum meets the target mass
    meets = (cumsum >= total * k).nonzero()
    cutoff = meets[0, 0].item() + 1 if len(meets) else len(sorted_idx)
    return sorted_idx[:cutoff]


def select_for_model_task(
    spec: ModelSpec,
    task: str,
    cfg: Config,
    overwrite: bool = False,
) -> dict[int, Tensor]:
    """Load cached a_t, select neurons, cache result, return {layer_idx → index tensor}.

    Dispatches to LAPE joint-selection when cfg.selection == 'lape'; otherwise
    applies the Tan et al. cumulative-mass criterion per layer.
    """
    if cfg.selection == "lape":
        mt_neurons, igt_neurons = _select_lape_for_model(spec, cfg, overwrite=overwrite)
        return mt_neurons if task == "b2" else igt_neurons

    out_path = cfg.neuron_cache_path(spec.short_name, task)
    if out_path.exists() and not overwrite:
        print(f"[select] Loading cached neurons from {out_path}")
        raw = json.loads(out_path.read_text())
        return {int(k): torch.tensor(v, dtype=torch.long) for k, v in raw.items()}

    act_path = cfg.activation_cache_path(spec.short_name, task)
    assert act_path.exists(), (
        f"Activation cache not found: {act_path}\n"
        "Run Stage 1 (record) first."
    )
    a_t: dict[int, Tensor] = torch.load(act_path, weights_only=True)

    print(f"\n[select] {spec.short_name} | task={task} | k={cfg.k}")
    print(f"  {'Layer':>5}  {'Set size':>9}  {'Total neurons':>14}  {'Coverage':>10}")

    selected: dict[int, Tensor] = {}
    for layer_idx in sorted(a_t.keys()):
        vec = a_t[layer_idx]
        indices = select_neurons_cumulative(vec, cfg.k)
        selected[layer_idx] = indices
        total_neurons = vec.shape[0]
        pct = 100 * len(indices) / total_neurons if total_neurons else 0
        print(f"  {layer_idx:>5}  {len(indices):>9}  {total_neurons:>14}  {pct:>9.1f}%")

    # Serialise index tensors to JSON (int lists)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_out = {str(i): v.tolist() for i, v in selected.items()}
    out_path.write_text(json.dumps(json_out))
    print(f"[select] Saved neuron sets → {out_path}")

    return selected


def select_neurons_contrastive(
    mt_neurons: dict[int, Tensor],
    igt_neurons: dict[int, Tensor],
    a_mt: dict[int, Tensor],
    a_igt: dict[int, Tensor],
    mt_only_counts: dict[int, int],
    igt_only_counts: dict[int, int],
) -> tuple[dict[int, Tensor], dict[int, Tensor]]:
    """Select contrastive (task-preferential) neuron sets per layer.

    Complementary to the Tan et al. cumulative-mass criterion. The pool per layer
    is the union of the Tan MT-set and IGT-set, so activity filtering is inherited
    from Tan's selection and both analyses operate on the same neuron pool — no
    separate threshold. Within that pool, neurons are ranked by a_MT(i) − a_IGT(i):
    top-k → mt_pref (MT-preferential), bottom-k → igt_pref (IGT-preferential).
    k per layer is set equal to the mt_only / igt_only set-difference sizes for
    size-comparable subsets. In the spirit of skill-neuron selection (Wang et al.
    2022) and contrastive activation addition (Rimsky et al. 2024).

    Args:
        mt_neurons / igt_neurons: Tan neuron sets (define the pool).
        a_mt / a_igt: full per-layer activation frequency vectors for ranking.
        mt_only_counts / igt_only_counts: target set sizes per layer.

    Returns:
        (mt_pref, igt_pref) — per-layer LongTensors of neuron indices.
    """
    mt_pref:  dict[int, Tensor] = {}
    igt_pref: dict[int, Tensor] = {}

    for layer in sorted(mt_neurons.keys()):
        mt_set  = set(mt_neurons[layer].tolist())
        igt_set = set(igt_neurons[layer].tolist()) if layer in igt_neurons else set()
        pool = torch.tensor(sorted(mt_set | igt_set), dtype=torch.long)

        if len(pool) == 0:
            mt_pref[layer]  = torch.empty(0, dtype=torch.long)
            igt_pref[layer] = torch.empty(0, dtype=torch.long)
            continue

        mt_vec  = a_mt[layer].float()
        igt_vec = a_igt[layer].float() if layer in a_igt else torch.zeros_like(mt_vec)
        diff = mt_vec - igt_vec   # positive → MT-preferential; negative → IGT-preferential
        pool_diff = diff[pool]    # scores for pool neurons only

        # MT-preferential: top-k by (a_mt − a_igt)
        k_mt = min(mt_only_counts.get(layer, 0), len(pool))
        if k_mt > 0:
            top_pos = pool_diff.topk(k_mt).indices
            mt_pref[layer] = pool[top_pos]
        else:
            mt_pref[layer] = torch.empty(0, dtype=torch.long)

        # IGT-preferential: bottom-k by (a_mt − a_igt) = top-k by (a_igt − a_mt)
        k_igt = min(igt_only_counts.get(layer, 0), len(pool))
        if k_igt > 0:
            bot_pos = (-pool_diff).topk(k_igt).indices
            igt_pref[layer] = pool[bot_pos]
        else:
            igt_pref[layer] = torch.empty(0, dtype=torch.long)

    return mt_pref, igt_pref


def run_select(cfg: Config, overwrite: bool = False) -> None:
    for spec in cfg.models:
        if cfg.selection == "lape":
            _select_lape_for_model(spec, cfg, overwrite=overwrite)
        else:
            for task in ("b1", "b2"):
                select_for_model_task(spec, task, cfg, overwrite=overwrite)


# ---------------------------------------------------------------------------
# LAPE neuron selection (Tang et al. 2024, arXiv 2402.16438)
# ---------------------------------------------------------------------------

def select_neurons_lape(
    a_mt:  dict[int, Tensor],
    a_igt: dict[int, Tensor],
    k: float,
    gate_pct: int = 95,
) -> tuple[dict[int, Tensor], dict[int, Tensor]]:
    """Select task-specialised neurons using the LAPE criterion.

    Global selection (not per-layer): the lowest-entropy k fraction of all
    neurons across all layers, after an activity gate that excludes near-dead
    neurons. Returns (mt_set, igt_set) as {layer_idx → LongTensor of indices}.
    A neuron can appear in BOTH sets (if it exceeds the activity bar for both tasks).

    Faithfully reimplements Tang et al. 2024 (arXiv 2402.16438) §3, following the
    reference code in Language-Specific-Neurons/identify.py:

      1. Activation probability: p_t[i] = a_t[i] / N_total. Because N_total is
         the same constant for both tasks (identical ID items and token region),
         raw counts are directly proportional and the L1-normalisation
           q_t = p_t / (p_MT + p_IGT) = a_t / (a_MT + a_IGT)
         is exact without storing N_total.
      2. Entropy H = -Σ q_t log q_t over tasks (low H = task-specialised).
         Dead neurons (sum == 0) are assigned H = 0 (uniform default) then
         excluded by the gate.
      3. Activity gate (filter_rate): threshold V = gate_pct-th percentile of ALL
         task activation values pooled across [layers × neurons × tasks], i.e.
         kthvalue(round(2N * gate_pct/100)) of cat([a_MT, a_IGT]).  Neurons where
         NO task exceeds V are excluded (entropy set to +inf).
      4. From gated neurons, select n = round(k × N_total) with lowest H.
      5. Assignment (activation_bar_ratio, same rate as filter_rate → same threshold
         V): assign each selected neuron to task t if a_t > V.  A neuron where
         both tasks exceed V appears in BOTH sets; neither-exceeds edge case falls
         back to argmax.

    Args:
        a_mt / a_igt: cached activation-frequency tensors {layer → IntTensor[D]}.
        k:            global fraction of all neurons to select (LAPE default ≈ 0.01).
        gate_pct:     percentile for both filter_rate and activation_bar_ratio (default 95).
    """
    layers = sorted(a_mt.keys())

    # ── Build flat tensors across all layers ───────────────────────────────
    layer_ids_list:  list[Tensor] = []
    neuron_ids_list: list[Tensor] = []
    mt_list:         list[Tensor] = []
    igt_list:        list[Tensor] = []

    for layer in layers:
        mt_vec  = a_mt[layer].float()
        igt_vec = a_igt[layer].float() if layer in a_igt else torch.zeros_like(mt_vec)
        n = mt_vec.shape[0]
        layer_ids_list.append(torch.full((n,), layer, dtype=torch.long))
        neuron_ids_list.append(torch.arange(n, dtype=torch.long))
        mt_list.append(mt_vec)
        igt_list.append(igt_vec)

    layer_ids_t  = torch.cat(layer_ids_list)   # [N]
    neuron_ids_t = torch.cat(neuron_ids_list)   # [N]
    mt_t         = torch.cat(mt_list)           # [N]
    igt_t        = torch.cat(igt_list)          # [N]
    N = mt_t.shape[0]

    sum_t = mt_t + igt_t                        # [N]
    valid = sum_t > 0                           # [N] — exclude dead neurons

    # ── Entropy computation ────────────────────────────────────────────────
    # L1-normalise over tasks then compute Shannon entropy, matching reference:
    #   normed = activation_probs / activation_probs.sum(dim=-1, keepdim=True)
    #   normed[isnan] = 0
    #   entropy = -sum(normed * log(normed))  (0*log0 → 0)
    eps = 1e-10
    q_mt  = torch.where(valid, mt_t / sum_t.clamp(min=eps), torch.full_like(mt_t, 0.5))
    q_igt = 1.0 - q_mt
    h_mt  = torch.where(q_mt  > eps, -q_mt  * torch.log(q_mt.clamp(min=eps)),  torch.zeros_like(q_mt))
    h_igt = torch.where(q_igt > eps, -q_igt * torch.log(q_igt.clamp(min=eps)), torch.zeros_like(q_igt))
    entropy = h_mt + h_igt                      # [N], range [0, log(2)]

    # ── Activity gate (filter_rate) ────────────────────────────────────────
    # Reference: flattened_probs = activation_probs.flatten()  → shape [layer × inter × lang]
    # With 2 tasks: cat([a_MT, a_IGT]) gives [2N] values — the same flat pool.
    # threshold = kthvalue(round(2N * gate_pct/100))
    # Gate: keep neuron if at least one task exceeds threshold.
    all_counts_flat = torch.cat([mt_t, igt_t])   # [2N]
    k_idx = round(len(all_counts_flat) * gate_pct / 100)
    k_idx = max(1, min(k_idx, len(all_counts_flat)))
    threshold = float(all_counts_flat.kthvalue(k_idx).values.item())

    top_position = (mt_t > threshold).int() + (igt_t > threshold).int()  # [N]
    gated_mask   = (top_position > 0) & valid                             # [N]
    n_gated      = int(gated_mask.sum().item())
    n_select     = max(1, round(k * N))

    print(f"[lape]   Total neurons   : {N}  (×2 tasks = {2*N} pooled for threshold)")
    print(f"[lape]   Activity gate   : count > {threshold:.1f} (p{gate_pct} of all task counts)"
          f" → {n_gated} neurons pass")
    print(f"[lape]   k={k:.4f} × {N} = {n_select} to select")
    if n_gated < n_select:
        print(f"[lape]   WARNING: only {n_gated} gated neurons available; "
              f"reducing n_select to {n_gated}")
        n_select = n_gated

    # ── Select lowest-entropy gated neurons ────────────────────────────────
    # Non-gated neurons get entropy = +inf so topk(largest=False) skips them.
    sortable_entropy = torch.where(gated_mask, entropy, torch.full_like(entropy, float("inf")))
    _, top_idx = torch.topk(sortable_entropy, n_select, largest=False)

    selected_layers  = layer_ids_t[top_idx]   # [n_select]
    selected_neurons = neuron_ids_t[top_idx]  # [n_select]
    sel_mt   = mt_t[top_idx]                  # [n_select]
    sel_igt  = igt_t[top_idx]                 # [n_select]

    # ── Task assignment (activation_bar_ratio = same threshold V) ──────────
    # Reference: activation_bar = flattened_probs.kthvalue(round(N * activation_bar_ratio))
    # Since activation_bar_ratio == filter_rate (both 0.95, same flattened_probs),
    # activation_bar == threshold computed above.
    # Assign neuron to task t if a_t > threshold; neuron can be in BOTH sets.
    in_mt  = sel_mt  > threshold  # [n_select]
    in_igt = sel_igt > threshold  # [n_select]

    # Fallback: gate guarantees at least one True per neuron, but floating-point
    # ties (count == threshold exactly, not strictly >) can leave neither True.
    neither = ~in_mt & ~in_igt
    if neither.any():
        in_mt  = in_mt  | (neither & (sel_mt >= sel_igt))
        in_igt = in_igt | (neither & (sel_mt <  sel_igt))

    # ── Per-layer assignment ───────────────────────────────────────────────
    mt_by_layer:  dict[int, list[int]] = {l: [] for l in layers}
    igt_by_layer: dict[int, list[int]] = {l: [] for l in layers}

    for j in range(n_select):
        layer  = int(selected_layers[j].item())
        neuron = int(selected_neurons[j].item())
        if in_mt[j].item():
            mt_by_layer[layer].append(neuron)
        if in_igt[j].item():   # not elif — neuron can be in both sets
            igt_by_layer[layer].append(neuron)

    # ── Per-layer distribution report ─────────────────────────────────────
    print(f"\n[lape]   Per-layer neuron distribution (MT / IGT / Both):")
    print(f"  {'Layer':>5}  {'MT':>6}  {'IGT':>6}  {'Both':>6}")
    mt_tensors:  dict[int, Tensor] = {}
    igt_tensors: dict[int, Tensor] = {}
    for layer in layers:
        mt_l  = torch.tensor(sorted(mt_by_layer[layer]),  dtype=torch.long)
        igt_l = torch.tensor(sorted(igt_by_layer[layer]), dtype=torch.long)
        mt_tensors[layer]  = mt_l
        igt_tensors[layer] = igt_l
        both = len(set(mt_by_layer[layer]) & set(igt_by_layer[layer]))
        if len(mt_l) + len(igt_l) > 0:
            print(f"  {layer:>5}  {len(mt_l):>6}  {len(igt_l):>6}  {both:>6}")

    mt_total   = sum(len(v) for v in mt_tensors.values())
    igt_total  = sum(len(v) for v in igt_tensors.values())
    both_total = sum(len(set(mt_by_layer[l]) & set(igt_by_layer[l])) for l in layers)
    print(f"  {'TOTAL':>5}  {mt_total:>6}  {igt_total:>6}  {both_total:>6}"
          f"  (of {n_select} entropy-selected neurons)")

    return mt_tensors, igt_tensors


def _select_lape_for_model(
    spec: ModelSpec,
    cfg: Config,
    overwrite: bool = False,
) -> tuple[dict[int, Tensor], dict[int, Tensor]]:
    """Run LAPE selection for one model (joint MT+IGT computation), cache both sets.

    Returns (mt_neurons, igt_neurons). Both are {layer_idx → LongTensor}.
    Subsequent calls to select_for_model_task with selection='lape' load from cache.
    """
    mt_path  = cfg.neuron_cache_path(spec.short_name, "b2")
    igt_path = cfg.neuron_cache_path(spec.short_name, "b1")

    if mt_path.exists() and igt_path.exists() and not overwrite:
        print(f"[lape] Loading cached LAPE sets for {spec.short_name} (k={cfg.k})")
        mt_raw  = json.loads(mt_path.read_text())
        igt_raw = json.loads(igt_path.read_text())
        return (
            {int(k): torch.tensor(v, dtype=torch.long) for k, v in mt_raw.items()},
            {int(k): torch.tensor(v, dtype=torch.long) for k, v in igt_raw.items()},
        )

    a_mt_path  = cfg.activation_cache_path(spec.short_name, "b2")
    a_igt_path = cfg.activation_cache_path(spec.short_name, "b1")
    assert a_mt_path.exists(),  (
        f"Activation cache missing: {a_mt_path}\nRun Stage 1 (record) first."
    )
    assert a_igt_path.exists(), (
        f"Activation cache missing: {a_igt_path}\nRun Stage 1 (record) first."
    )

    a_mt  = torch.load(a_mt_path,  weights_only=True)
    a_igt = torch.load(a_igt_path, weights_only=True)

    print(f"\n[lape] === {spec.short_name} | k={cfg.k} | gate_pct={cfg.gate_pct} "
          f"| region={cfg.token_region} ===")
    mt_neurons, igt_neurons = select_neurons_lape(a_mt, a_igt, cfg.k, cfg.gate_pct)

    mt_path.parent.mkdir(parents=True, exist_ok=True)
    mt_path.write_text(json.dumps({str(l): v.tolist() for l, v in mt_neurons.items()}))
    igt_path.write_text(json.dumps({str(l): v.tolist() for l, v in igt_neurons.items()}))
    print(f"[lape] Saved LAPE MT  set → {mt_path}")
    print(f"[lape] Saved LAPE IGT set → {igt_path}")

    return mt_neurons, igt_neurons
