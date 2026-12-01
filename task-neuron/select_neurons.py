"""
task-neuron/select_neurons.py — Stage 2: Task-neuron selection.

Supports four selection regimes:
  1. "tan"             — per-layer cumulative activation mass (Tan et al. 2024).
  2. "contrastive"     — Tan union pool ranked by p_MT - p_IGT (probability-normalized,
                         fixing the raw-count length bias between MT and IGT).
  3. "lape"            — Language/Task-Specific Neuron entropy selection (Tang et al. 2024),
                         probability-normalized by exact token counts N_t.
  4. "contrastive_eng" — Eng-subtracted contrastive global top-k selection:
                           MT:       top-k by (p_MT       - p_Eng)
                           IGT:      top-k by (p_IGT      - p_Eng)
                           IGT-lex:  top-k by (p_IGT_lex  - p_Eng)  [if cached]
                           IGT-gram: top-k by (p_IGT_gram - p_Eng)  [if cached]
                           Seg:      top-k by (p_Seg      - p_Eng)
                           Eng:      top-k by (p_Eng      - p_Seg)  [English-specific control]
                         Guarantees exact equal neuron budgets n = round(k * N_total)
                         across all tasks and all models, while subtracting out both
                         always-on backbone neurons and generic English-generation neurons.
"""

import json
import os
import sys
from pathlib import Path

import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

print(f"HF_HOME: {os.environ.get('HF_HOME', '<default>')}")

_token_path = Path(__file__).resolve().parent.parent / "token"
if _token_path.exists():
    os.environ["HF_TOKEN"] = _token_path.read_text().strip()
    print(f"[select] HF token loaded from {_token_path}")

from config import Config, ModelSpec
from record import load_activation_bundle, load_activation_rates


# ---------------------------------------------------------------------------
# 1. Tan et al. (2024) cumulative activation mass
# ---------------------------------------------------------------------------

def select_neurons_cumulative(a_t_layer: Tensor, k: float) -> Tensor:
    """Indices of neurons covering fraction k of total activation mass."""
    total = a_t_layer.float().sum()
    if total == 0:
        return torch.empty(0, dtype=torch.long)
    sorted_vals, sorted_idx = torch.sort(a_t_layer.float(), descending=True)
    cumsum = torch.cumsum(sorted_vals, dim=0)
    meets = (cumsum >= total * k).nonzero()
    cutoff = meets[0, 0].item() + 1 if len(meets) else len(sorted_idx)
    return sorted_idx[:cutoff]


def select_for_model_task(
    spec: ModelSpec,
    task: str,
    cfg: Config,
    overwrite: bool = False,
) -> dict[int, Tensor]:
    """Load cached activations, select neurons, cache result, return {layer_idx → index tensor}."""
    if cfg.selection == "lape":
        mt_neurons, igt_neurons = _select_lape_for_model(spec, cfg, overwrite=overwrite)
        return mt_neurons if task == "b2" else igt_neurons
    if cfg.selection == "contrastive_eng":
        sets = select_contrastive_eng_for_model(spec, cfg, overwrite=overwrite)
        if task not in sets:
            raise KeyError(f"Task {task!r} not in contrastive_eng sets: {sorted(sets.keys())}")
        return sets[task]

    out_path = cfg.neuron_cache_path(spec.short_name, task)
    if out_path.exists() and not overwrite:
        print(f"[select] Loading cached neurons from {out_path}")
        raw = json.loads(out_path.read_text())
        return {int(k): torch.tensor(v, dtype=torch.long) for k, v in raw.items()}

    act_path = cfg.activation_cache_path(spec.short_name, task)
    assert act_path.exists(), (
        f"Activation cache not found: {act_path}\nRun Stage 1 (record) first."
    )
    a_t = load_activation_bundle(act_path)["counts"]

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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({str(i): v.tolist() for i, v in selected.items()}))
    print(f"[select] Saved neuron sets → {out_path}")
    return selected


# ---------------------------------------------------------------------------
# 2. Contrastive Eng-subtracted global top-k selection (NEW)
# ---------------------------------------------------------------------------

def select_neurons_contrastive_eng(
    p_task: dict[int, Tensor],
    p_baseline: dict[int, Tensor],
    k: float,
    min_rate: float = 0.05,
    label: str = "",
    verbose: bool = True,
) -> dict[int, Tensor]:
    """Select global top-k fraction of neurons ranked by (p_task - p_baseline).

    Args:
        p_task:     {layer_idx → FloatTensor[D]} firing probabilities in [0, 1].
        p_baseline: {layer_idx → FloatTensor[D]} control firing probabilities in [0, 1].
        k:          global fraction of all FFN neurons to select (e.g. 0.01 = 1%).
        min_rate:   minimum p_task firing rate gate (excludes dead/noise neurons).

    Returns:
        {layer_idx → sorted LongTensor of selected neuron indices}.
    """
    layers = sorted(p_task.keys())
    layer_ids_list: list[Tensor] = []
    neuron_ids_list: list[Tensor] = []
    t_list: list[Tensor] = []
    b_list: list[Tensor] = []

    for layer in layers:
        tv = p_task[layer].float()
        bv = p_baseline[layer].float() if layer in p_baseline else torch.zeros_like(tv)
        d = tv.shape[0]
        layer_ids_list.append(torch.full((d,), layer, dtype=torch.long))
        neuron_ids_list.append(torch.arange(d, dtype=torch.long))
        t_list.append(tv)
        b_list.append(bv)

    layer_ids = torch.cat(layer_ids_list)
    neuron_ids = torch.cat(neuron_ids_list)
    t_all = torch.cat(t_list)
    b_all = torch.cat(b_list)
    n_total = t_all.shape[0]
    n_select = max(1, min(n_total, round(k * n_total)))

    diff = t_all - b_all
    gate = t_all >= min_rate
    if int(gate.sum().item()) < n_select:
        gate = t_all > 0
    if int(gate.sum().item()) < n_select:
        gate = torch.ones_like(t_all, dtype=torch.bool)

    scores = torch.where(gate, diff, torch.full_like(diff, float("-inf")))
    _, top_idx = torch.topk(scores, n_select, largest=True)

    sel_layers = layer_ids[top_idx]
    sel_neurons = neuron_ids[top_idx]

    by_layer: dict[int, list[int]] = {l: [] for l in layers}
    for j in range(n_select):
        by_layer[int(sel_layers[j].item())].append(int(sel_neurons[j].item()))

    result = {l: torch.tensor(sorted(by_layer[l]), dtype=torch.long) for l in layers}
    if verbose:
        mean_t = float(t_all[top_idx].mean().item())
        mean_b = float(b_all[top_idx].mean().item())
        mean_d = float(diff[top_idx].mean().item())
        min_d = float(diff[top_idx].min().item())
        max_d = float(diff[top_idx].max().item())
        tag = f" [{label}]" if label else ""
        print(f"[ceng]{tag} selected {n_select:,}/{n_total:,} ({100*n_select/n_total:.2f}%) | "
              f"mean p_task={mean_t:.3f}, mean p_base={mean_b:.3f}, "
              f"Δp={mean_d:+.3f} (range [{min_d:+.3f}, {max_d:+.3f}])")
    return result


def select_contrastive_eng_for_model(
    spec: ModelSpec,
    cfg: Config,
    overwrite: bool = False,
) -> dict[str, dict[int, Tensor]]:
    """Select (or load cached) Eng-subtracted contrastive neuron sets for one model.

    Returns dict mapping task key → {layer_idx → LongTensor}:
      - "b2":      p_b2      - p_eng
      - "b1":      p_b1      - p_eng
      - "b1_lex":  p_b1_lex  - p_eng  (if a_t_*_b1_lex cached)
      - "b1_gram": p_b1_gram - p_eng  (if a_t_*_b1_gram cached)
      - "seg":     p_seg     - p_eng  (if a_t_*_seg cached)
      - "eng":     p_eng     - p_seg  (or raw p_eng if seg not cached)
    """
    required = ["b2", "b1", "eng"]
    optional = ["b1_lex", "b1_gram", "seg"]
    available_tasks = list(required) + [
        t for t in optional if cfg.activation_cache_path(spec.short_name, t).exists()
    ]

    # Check if all available tasks already have cached neuron JSONs
    all_cached = all(cfg.neuron_cache_path(spec.short_name, t).exists() for t in available_tasks)
    if all_cached and not overwrite:
        print(f"[ceng] Loading cached contrastive_eng sets for {spec.short_name} (k={cfg.k})")
        loaded: dict[str, dict[int, Tensor]] = {}
        for t in available_tasks:
            raw = json.loads(cfg.neuron_cache_path(spec.short_name, t).read_text())
            loaded[t] = {int(l): torch.tensor(v, dtype=torch.long) for l, v in raw.items()}
        return loaded

    # Load probability vectors
    rates: dict[str, dict[int, Tensor]] = {}
    ntoks: dict[str, int] = {}
    for t in available_tasks:
        p = cfg.activation_cache_path(spec.short_name, t)
        assert p.exists(), f"Activation cache missing: {p}\nRun Stage 1 (record) first."
        rates[t], ntoks[t] = load_activation_rates(p)

    print(f"\n[ceng] === {spec.short_name} | k={cfg.k} | region={cfg.token_region} "
          f"| min_rate={cfg.min_task_rate} ===")
    print(f"[ceng]   token counts: " + ", ".join(f"{t}={ntoks[t]:,}" for t in available_tasks))

    selected: dict[str, dict[int, Tensor]] = {}
    for t in available_tasks:
        if t == "eng":
            if "seg" in rates:
                base = rates["seg"]
                lbl = "eng - seg"
            else:
                base = {l: torch.zeros_like(v) for l, v in rates["eng"].items()}
                lbl = "eng (raw)"
        else:
            base = rates["eng"]
            lbl = f"{t} - eng"

        ns = select_neurons_contrastive_eng(
            rates[t], base, cfg.k, min_rate=cfg.min_task_rate, label=lbl,
        )
        selected[t] = ns
        out_path = cfg.neuron_cache_path(spec.short_name, t)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({str(l): v.tolist() for l, v in ns.items()}))

    print(f"[ceng] Saved {len(selected)} neuron sets for {spec.short_name}")
    return selected


# ---------------------------------------------------------------------------
# 3. Contrastive (within Tan union pool) — FIXED probability normalization
# ---------------------------------------------------------------------------

def select_neurons_contrastive(
    mt_neurons: dict[int, Tensor],
    igt_neurons: dict[int, Tensor],
    a_mt: dict[int, Tensor],
    a_igt: dict[int, Tensor],
    mt_only_counts: dict[int, int],
    igt_only_counts: dict[int, int],
    n_tok_mt: int = 0,
    n_tok_igt: int = 0,
) -> tuple[dict[int, Tensor], dict[int, Tensor]]:
    """Select contrastive (task-preferential) neuron sets per layer.

    Normalizes counts to firing probabilities p_t = a_t / n_tok_t before
    subtracting so sequence-length differences between MT and IGT (26–35% longer
    for IGT in target region) do not skew (p_MT - p_IGT) negative.
    """
    mt_pref:  dict[int, Tensor] = {}
    igt_pref: dict[int, Tensor] = {}

    denom_mt = float(n_tok_mt) if n_tok_mt > 0 else float(max(
        (int(v.max().item()) for v in a_mt.values()), default=1
    ) or 1)
    denom_igt = float(n_tok_igt) if n_tok_igt > 0 else float(max(
        (int(v.max().item()) for v in a_igt.values()), default=1
    ) or 1)

    for layer in sorted(mt_neurons.keys()):
        mt_set  = set(mt_neurons[layer].tolist())
        igt_set = set(igt_neurons[layer].tolist()) if layer in igt_neurons else set()
        pool = torch.tensor(sorted(mt_set | igt_set), dtype=torch.long)

        if len(pool) == 0:
            mt_pref[layer]  = torch.empty(0, dtype=torch.long)
            igt_pref[layer] = torch.empty(0, dtype=torch.long)
            continue

        mt_vec  = a_mt[layer].float() / denom_mt
        igt_vec = (a_igt[layer].float() / denom_igt) if layer in a_igt else torch.zeros_like(mt_vec)
        diff = mt_vec - igt_vec
        pool_diff = diff[pool]

        k_mt = min(mt_only_counts.get(layer, 0), len(pool))
        if k_mt > 0:
            top_pos = pool_diff.topk(k_mt).indices
            mt_pref[layer] = pool[top_pos]
        else:
            mt_pref[layer] = torch.empty(0, dtype=torch.long)

        k_igt = min(igt_only_counts.get(layer, 0), len(pool))
        if k_igt > 0:
            bot_pos = (-pool_diff).topk(k_igt).indices
            igt_pref[layer] = pool[bot_pos]
        else:
            igt_pref[layer] = torch.empty(0, dtype=torch.long)

    return mt_pref, igt_pref


# ---------------------------------------------------------------------------
# 4. LAPE neuron selection (Tang et al. 2024) — FIXED probability normalization
# ---------------------------------------------------------------------------

def select_neurons_lape(
    a_mt:  dict[int, Tensor],
    a_igt: dict[int, Tensor],
    k: float,
    gate_pct: int = 95,
    n_tok_mt: int = 0,
    n_tok_igt: int = 0,
) -> tuple[dict[int, Tensor], dict[int, Tensor]]:
    """Select task-specialised neurons using LAPE on normalized firing probabilities."""
    layers = sorted(a_mt.keys())

    denom_mt = float(n_tok_mt) if n_tok_mt > 0 else float(max(
        (int(v.max().item()) for v in a_mt.values()), default=1
    ) or 1)
    denom_igt = float(n_tok_igt) if n_tok_igt > 0 else float(max(
        (int(v.max().item()) for v in a_igt.values()), default=1
    ) or 1)

    layer_ids_list:  list[Tensor] = []
    neuron_ids_list: list[Tensor] = []
    mt_list:         list[Tensor] = []
    igt_list:        list[Tensor] = []

    for layer in layers:
        mt_vec  = a_mt[layer].float() / denom_mt
        igt_vec = (a_igt[layer].float() / denom_igt) if layer in a_igt else torch.zeros_like(mt_vec)
        n = mt_vec.shape[0]
        layer_ids_list.append(torch.full((n,), layer, dtype=torch.long))
        neuron_ids_list.append(torch.arange(n, dtype=torch.long))
        mt_list.append(mt_vec)
        igt_list.append(igt_vec)

    layer_ids_t  = torch.cat(layer_ids_list)
    neuron_ids_t = torch.cat(neuron_ids_list)
    mt_t         = torch.cat(mt_list)
    igt_t        = torch.cat(igt_list)
    N = mt_t.shape[0]

    sum_t = mt_t + igt_t
    valid = sum_t > 0

    eps = 1e-10
    q_mt  = torch.where(valid, mt_t / sum_t.clamp(min=eps), torch.full_like(mt_t, 0.5))
    q_igt = 1.0 - q_mt
    h_mt  = torch.where(q_mt  > eps, -q_mt  * torch.log(q_mt.clamp(min=eps)),  torch.zeros_like(q_mt))
    h_igt = torch.where(q_igt > eps, -q_igt * torch.log(q_igt.clamp(min=eps)), torch.zeros_like(q_igt))
    entropy = h_mt + h_igt

    all_probs_flat = torch.cat([mt_t, igt_t])
    k_idx = max(1, min(round(len(all_probs_flat) * gate_pct / 100), len(all_probs_flat)))
    threshold = float(all_probs_flat.kthvalue(k_idx).values.item())

    top_position = (mt_t > threshold).int() + (igt_t > threshold).int()
    gated_mask   = (top_position > 0) & valid
    n_gated      = int(gated_mask.sum().item())
    n_select     = max(1, round(k * N))

    print(f"[lape]   Total neurons   : {N}  (denom_mt={denom_mt:.0f}, denom_igt={denom_igt:.0f})")
    print(f"[lape]   Activity gate   : p > {threshold:.4f} (p{gate_pct}) → {n_gated} neurons pass")
    print(f"[lape]   k={k:.4f} × {N} = {n_select} to select")
    if n_gated < n_select:
        print(f"[lape]   WARNING: only {n_gated} gated neurons available; reducing n_select")
        n_select = n_gated

    sortable_entropy = torch.where(gated_mask, entropy, torch.full_like(entropy, float("inf")))
    _, top_idx = torch.topk(sortable_entropy, n_select, largest=False)

    selected_layers  = layer_ids_t[top_idx]
    selected_neurons = neuron_ids_t[top_idx]
    sel_mt   = mt_t[top_idx]
    sel_igt  = igt_t[top_idx]

    in_mt  = sel_mt  > threshold
    in_igt = sel_igt > threshold

    neither = ~in_mt & ~in_igt
    if neither.any():
        in_mt  = in_mt  | (neither & (sel_mt >= sel_igt))
        in_igt = in_igt | (neither & (sel_mt <  sel_igt))

    mt_by_layer:  dict[int, list[int]] = {l: [] for l in layers}
    igt_by_layer: dict[int, list[int]] = {l: [] for l in layers}

    for j in range(n_select):
        layer  = int(selected_layers[j].item())
        neuron = int(selected_neurons[j].item())
        if in_mt[j].item():
            mt_by_layer[layer].append(neuron)
        if in_igt[j].item():
            igt_by_layer[layer].append(neuron)

    mt_tensors:  dict[int, Tensor] = {}
    igt_tensors: dict[int, Tensor] = {}
    for layer in layers:
        mt_tensors[layer]  = torch.tensor(sorted(mt_by_layer[layer]),  dtype=torch.long)
        igt_tensors[layer] = torch.tensor(sorted(igt_by_layer[layer]), dtype=torch.long)

    mt_total   = sum(len(v) for v in mt_tensors.values())
    igt_total  = sum(len(v) for v in igt_tensors.values())
    both_total = sum(len(set(mt_by_layer[l]) & set(igt_by_layer[l])) for l in layers)
    print(f"[lape]   TOTAL: MT={mt_total}, IGT={igt_total}, Both={both_total} (of {n_select})")
    return mt_tensors, igt_tensors


def _select_lape_for_model(
    spec: ModelSpec,
    cfg: Config,
    overwrite: bool = False,
) -> tuple[dict[int, Tensor], dict[int, Tensor]]:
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
    assert a_mt_path.exists(),  f"Activation cache missing: {a_mt_path}"
    assert a_igt_path.exists(), f"Activation cache missing: {a_igt_path}"

    b_mt  = load_activation_bundle(a_mt_path)
    b_igt = load_activation_bundle(a_igt_path)

    print(f"\n[lape] === {spec.short_name} | k={cfg.k} | gate_pct={cfg.gate_pct} "
          f"| region={cfg.token_region} ===")
    mt_neurons, igt_neurons = select_neurons_lape(
        b_mt["counts"], b_igt["counts"], cfg.k, cfg.gate_pct,
        n_tok_mt=b_mt["n_tokens"], n_tok_igt=b_igt["n_tokens"],
    )

    mt_path.parent.mkdir(parents=True, exist_ok=True)
    mt_path.write_text(json.dumps({str(l): v.tolist() for l, v in mt_neurons.items()}))
    igt_path.write_text(json.dumps({str(l): v.tolist() for l, v in igt_neurons.items()}))
    print(f"[lape] Saved LAPE MT  set → {mt_path}")
    print(f"[lape] Saved LAPE IGT set → {igt_path}")
    return mt_neurons, igt_neurons


def run_select(cfg: Config, overwrite: bool = False) -> None:
    for spec in cfg.models:
        if cfg.selection == "lape":
            _select_lape_for_model(spec, cfg, overwrite=overwrite)
        elif cfg.selection == "contrastive_eng":
            select_contrastive_eng_for_model(spec, cfg, overwrite=overwrite)
        else:
            for task in ("b1", "b2"):
                select_for_model_task(spec, task, cfg, overwrite=overwrite)
