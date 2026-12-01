"""
task-neuron/hooks.py — Forward hook factories for activation recording and ablation.

Recording hook (gate_proj):
  Taps the output of gate_proj, applies SiLU, and stores the result.
  Activation of neuron i = SiLU(gate_proj(x))[i], as per Tan et al. 2024 §3.1.

Ablation hook (down_proj pre-hook):
  Zeros selected neuron channels in the gated product (SiLU(gate) * up) before
  it enters down_proj. Zeroing here zeros that neuron's entire contribution to
  the layer output.
"""

from contextlib import contextmanager
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module


# ---------------------------------------------------------------------------
# Recording — gate_proj forward hook
# ---------------------------------------------------------------------------

def _make_gate_hook(layer_idx: int, store: dict[int, Tensor]) -> Callable:
    """Return a forward hook that applies SiLU to gate_proj output and stores it.

    Architecture note (pkou Q1): Qwen3, Qwen3.5, Llama-3.1, and EuroLLM use
    SwiGLU (SiLU gate); Gemma-4 uses GeGLU (gelu_pytorch_tanh gate). Because
    both SiLU(x) and GELU(x) satisfy f(x) > 0 iff x > 0 for all finite x, the
    binary firing predicate (act > 0) used in record.py is identical across all
    five architectures.
    """
    def hook(module: Module, inp: tuple, output: Tensor) -> None:
        # output: [batch, seq, intermediate_size] — raw (pre-activation) gate values
        store[layer_idx] = F.silu(output).detach().cpu()
    return hook


def get_layers(model: Module):
    """Return the decoder layer list regardless of model nesting depth.

    Standard models (Qwen3, Llama, EuroLLM): model.model.layers
    Qwen3.5 VLM wrapper: model.model.language_model.layers
    """
    m = model.model
    if hasattr(m, "layers"):
        return m.layers
    if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
        return m.language_model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(m).__name__}")


@contextmanager
def gate_recording_hooks(model: Module, store: dict[int, Tensor]):
    """Context manager: register gate_proj recording hooks on all layers.

    On exit the hooks are removed and `store` contains per-layer SiLU activations
    from the most recent forward pass.
    """
    handles = []
    for i, layer in enumerate(get_layers(model)):
        h = layer.mlp.gate_proj.register_forward_hook(_make_gate_hook(i, store))
        handles.append(h)
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextmanager
def gate_counting_hooks(model: Module, masks_holder: dict[str, dict[str, Tensor]], counts_out: dict[str, dict[int, Tensor]]):
    """Fast GPU-side firing-count hooks for Stage 1 activation recording.

    Computes `(output[0, mask, :] > 0).sum(dim=0)` directly on GPU for every
    named mask in `masks_holder["masks"]`, returning tiny int32 `[D]` vectors
    to CPU instead of copying the full `[1, seq, D]` float tensor (~400x less
    PCIe traffic). Mathematically identical to `(SiLU(x) > 0)` and `(GELU(x) > 0)`
    because both satisfy `f(x) > 0 iff x > 0` for all finite `x`.

    Usage:
        holder = {"masks": {}}
        out = {}
        with gate_counting_hooks(model, holder, out):
            for inp in inputs:
                holder["masks"] = {"main": region_mask_gpu, ...}
                out.clear()
                model(input_ids)
                # out["main"][layer_idx] is a CPU int32 [D] vector
    """
    def _make_count_hook(layer_idx: int) -> Callable:
        def hook(module: Module, inp: tuple, output: Tensor) -> None:
            # output: [1, seq, intermediate_size] on GPU (raw pre-activation gate_proj)
            active_masks = masks_holder.get("masks")
            if not active_masks:
                return
            pos_out = output[0]
            dev = pos_out.device
            for name, m in active_masks.items():
                if m is None:
                    continue
                m_dev = m if m.device == dev else m.to(dev, non_blocking=True)
                fired = (pos_out[m_dev] > 0).sum(dim=0, dtype=torch.int32).cpu()
                counts_out.setdefault(name, {})[layer_idx] = fired
        return hook

    handles = []
    for i, layer in enumerate(get_layers(model)):
        h = layer.mlp.gate_proj.register_forward_hook(_make_count_hook(i))
        handles.append(h)
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# Ablation — down_proj forward_pre_hook
# ---------------------------------------------------------------------------

def _make_ablation_pre_hook(neuron_indices: Tensor) -> Callable:
    """Return a forward_pre_hook that zeros the specified channels of down_proj's input.

    down_proj receives: SiLU(gate_proj(x)) * up_proj(x)  [shape: batch, seq, intermediate_size]
    Zeroing channel i removes neuron i's contribution to the layer output entirely.
    """
    def hook(module: Module, args: tuple) -> tuple:
        x = args[0]
        # Clone to avoid in-place modification of the computation graph during generation.
        x = x.clone()
        x[..., neuron_indices] = 0.0
        return (x,) + args[1:]
    return hook


@contextmanager
def ablation_hooks(model: Module, layer_neurons: dict[int, Tensor]):
    """Context manager: zero selected MLP channels during generation.

    Uses exact in-place column zeroing of `down_proj.weight[:, indices]`
    (mathematically identical to zeroing the input channels of `down_proj`:
    `(x * m) @ W^T + b == x @ (W * m)^T + b`), eliminating per-token Python
    hook overhead and `[B, seq, D]` clones during autoregressive decoding.
    Restores the saved columns on exit. Falls back to a forward_pre_hook if
    a layer does not expose a dense 2D `down_proj.weight`.

    Args:
        layer_neurons: {layer_idx → LongTensor of neuron indices to zero}
    """
    layers = get_layers(model)
    saved: list[tuple[Tensor, Tensor, Tensor]] = []
    handles = []
    try:
        for layer_idx, indices in layer_neurons.items():
            if len(indices) == 0:
                continue
            down_proj = layers[layer_idx].mlp.down_proj
            w = getattr(down_proj, "weight", None)
            if isinstance(w, Tensor) and w.ndim == 2:
                idx = indices.to(device=w.device, dtype=torch.long)
                orig_cols = w.data[:, idx].clone()
                w.data[:, idx] = 0
                saved.append((w.data, idx, orig_cols))
            else:
                h = down_proj.register_forward_pre_hook(
                    _make_ablation_pre_hook(indices.to(next(model.parameters()).device))
                )
                handles.append(h)
        yield
    finally:
        for w_data, idx, orig_cols in saved:
            w_data[:, idx] = orig_cols
        for h in handles:
            h.remove()
