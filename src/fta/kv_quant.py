"""Simulated KV-cache quantization (Track A variants mistral7b-kv8, -kv4, -kv2, -kv4-keys).

Follows Xu, Kumarappan and Zhou, "Alignment Collapse Under KV Cache Quantization" (arXiv 2606.09864) as released at
github.com/Adarsh321123/kv-quantization-alignment (MIT licence; read at commit 88a5f9f, core/quantization.py).
We use their "section 4" deployment preset, the one behind their headline numbers: forward hooks on every layer's
key and value projection apply quantize-then-dequantize with an asymmetric (affine min/max) scale per token.

Reimplemented, not copied. tests/test_kv_quant.py checks it against their `quantize_tensor` when the repository is
in third_party/. One deliberate difference: the arithmetic is done in float32 and cast back, so 16-bit model
weights do not add rounding error of their own to the quantizer.
"""
from __future__ import annotations

import torch

SCHEME = "per_token_asymmetric"


def quantize_per_token(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantize-dequantize with one affine scale per token (min and max over the last dimension)."""
    if bits >= 16:
        return x
    qmax = 2 ** bits - 1
    xf = x.float()
    x_min, x_max = xf.amin(dim=-1, keepdim=True), xf.amax(dim=-1, keepdim=True)
    scale = torch.clamp((x_max - x_min) / qmax, min=1e-8)
    zero = torch.clamp(torch.round(-x_min / scale), 0, qmax)
    q = torch.clamp(torch.round(xf / scale + zero), 0, qmax)
    return ((q - zero) * scale).to(x.dtype)


def attach(model: torch.nn.Module, bits: int, keys: bool = True, values: bool = True) -> list:
    """Hook every k_proj and/or v_proj so its output is quantized as it is produced, which is what enters the
    cache. Returns the hook handles; call .remove() on each to undo."""
    def hook(_module, _inputs, output):
        return quantize_per_token(output, bits)

    handles = []
    for name, module in model.named_modules():
        if (keys and name.endswith("k_proj")) or (values and name.endswith("v_proj")):
            handles.append(module.register_forward_hook(hook))
    if not handles:
        raise RuntimeError("no k_proj / v_proj modules found to hook")
    return handles
