"""KV-cache quantizer: basic properties, hook placement, and agreement with the authors' implementation."""
import importlib.util
import sys

import pytest
import torch

from fta import kv_quant
from fta.config import REPO


def test_levels_identity_and_error_shrinks_with_bits():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 64)
    assert kv_quant.quantize_per_token(x, 16) is x
    errs = []
    for bits in (2, 4, 8):
        q = kv_quant.quantize_per_token(x, bits)
        assert q.shape == x.shape and q.dtype == x.dtype
        assert max(len(torch.unique(q[b, t])) for b in range(2) for t in range(5)) <= 2 ** bits   # per-token levels
        errs.append(float((q - x).abs().mean()))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.02


def test_each_token_uses_its_own_scale():
    x = torch.zeros(1, 2, 8)
    x[0, 0] = torch.linspace(-1, 1, 8)
    x[0, 1] = torch.linspace(-100, 100, 8)
    q = kv_quant.quantize_per_token(x, 4)
    assert float((q[0, 0] - x[0, 0]).abs().max()) < 0.1          # the small token is not crushed by the large one
    assert float(q[0, 0].min()) == pytest.approx(-1.0, abs=0.07) and float(q[0, 1].max()) == pytest.approx(100.0, abs=7)


def test_half_precision_input_stays_half_precision():
    x = torch.randn(1, 3, 32).half()
    q = kv_quant.quantize_per_token(x, 4)
    assert q.dtype == torch.float16 and torch.isfinite(q).all()


class _Attn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj = (torch.nn.Linear(16, 16) for _ in range(3))


def test_hooks_go_on_keys_and_values_only():
    torch.manual_seed(0)
    model = torch.nn.ModuleDict({"layers": torch.nn.ModuleList([_Attn(), _Attn()])})
    x = torch.randn(1, 4, 16)
    ref = [(a.q_proj(x), a.k_proj(x), a.v_proj(x)) for a in model["layers"]]
    handles = kv_quant.attach(model, 2)
    assert len(handles) == 4
    for a, (q0, k0, v0) in zip(model["layers"], ref, strict=True):
        assert torch.equal(a.q_proj(x), q0) and not torch.equal(a.k_proj(x), k0) and not torch.equal(a.v_proj(x), v0)
    for h in handles:
        h.remove()
    assert torch.equal(model["layers"][0].k_proj(x), ref[0][1])
    keys_only = kv_quant.attach(model, 2, keys=True, values=False)
    assert len(keys_only) == 2 and torch.equal(model["layers"][0].v_proj(x), ref[0][2])


def test_matches_authors_code():
    src = REPO / "third_party" / "kv-quantization-alignment" / "core" / "quantization.py"
    if not src.exists():
        pytest.skip("third_party/kv-quantization-alignment not cloned")
    spec = importlib.util.spec_from_file_location("kvq_ref", src)
    ref = importlib.util.module_from_spec(spec)
    sys.modules["kvq_ref"] = ref
    spec.loader.exec_module(ref)
    torch.manual_seed(1)
    x = torch.randn(3, 7, 128) * 3
    for bits in (2, 4, 8):
        theirs = ref.quantize_tensor(x, bits=bits, symmetric=False, granularity="per_token")   # their section 4 preset
        assert torch.allclose(kv_quant.quantize_per_token(x, bits), theirs, atol=1e-5), bits
    assert ref.PRESET_SECTION4.symmetric is False and ref.PRESET_SECTION4.granularity == "per_token"
