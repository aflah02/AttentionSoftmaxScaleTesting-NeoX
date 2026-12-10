"""Exercise FP8 dot-product attention separately from the NeoX training recipe."""

import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling

from megatron.model.transformer_engine import _set_te_softmax_scale


def test_fp8_attention_scale():
    torch.manual_seed(321)
    heads, dim = 4, 64
    # TE 1.12 with cuDNN 9.1 exposes the fused FP8 kernel for T3HD with a padding mask.
    packed = torch.randn(256, 3, heads, dim, device="cuda", dtype=torch.bfloat16)
    lengths = torch.tensor([0, 128, 256], device="cuda", dtype=torch.int32)
    dy = torch.randn(256, heads * dim, device="cuda", dtype=torch.bfloat16)

    def run(scale_at_init=None, neox_scale=None):
        layer = te.DotProductAttention(num_attention_heads=heads, kv_channels=dim,
                                       attention_dropout=0.0, qkv_format="thd",
                                       attn_mask_type="padding", softmax_scale=scale_at_init)
        if neox_scale is not None:
            _set_te_softmax_scale(layer, neox_scale)
        qkv = packed.detach().requires_grad_()
        recipe = DelayedScaling(fp8_dpa=True)
        with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
            out = layer(*qkv.unbind(dim=1), cu_seqlens_q=lengths, cu_seqlens_kv=lengths,
                        max_seqlen_q=128, max_seqlen_kv=128)
        assert layer.fp8 and layer.fp8_meta["recipe"].fp8_dpa
        (grad,) = torch.autograd.grad(out, qkv, dy)
        return out.detach().float(), grad.detach().float()

    actual = run(neox_scale=1.0)
    expected = run(scale_at_init=1.0)
    default = run()
    for name, value, ref, control in zip(("output", "qkv_gradient"), actual, expected, default):
        error = ((value - ref).norm() / ref.norm()).item()
        separation = ((value - control).norm() / control.norm()).item()
        print(f"{name} relative_l2_to_constructor={error:.6g} relative_l2_to_default={separation:.6g}")
        assert error < 0.01 and separation > 0.1
