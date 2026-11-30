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
    """Return a forward hook that applies SiLU to gate_proj output and stores it."""
    def hook(module: Module, inp: tuple, output: Tensor) -> None:
        # output: [batch, seq, intermediate_size] — raw (pre-SiLU) gate values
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
    """Context manager: register down_proj pre-hooks for neuron ablation.

    Args:
        layer_neurons: {layer_idx → LongTensor of neuron indices to zero}
    """
    handles = []
    layers = get_layers(model)
    for layer_idx, indices in layer_neurons.items():
        layer = layers[layer_idx]
        h = layer.mlp.down_proj.register_forward_pre_hook(
            _make_ablation_pre_hook(indices.to(next(model.parameters()).device))
        )
        handles.append(h)
    try:
        yield
    finally:
        for h in handles:
            h.remove()
