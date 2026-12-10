"""Compare NeoX BF16 attention layers with independent FP32 projections and softmax."""

import os

import deepspeed
import torch
import torch.distributed as dist
import torch.nn.functional as F
from deepspeed.runtime.activation_checkpointing import checkpointing

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelSelfAttention
from megatron.model.transformer_engine import TEMultiheadAttention
from megatron.neox_arguments import NeoXArgs


HEADS, DIM, LENGTH = 4, 64, 32
WIDTH = HEADS * DIM


def mask(length):
    return torch.ones(1, 1, length, length, device="cuda", dtype=torch.bool).triu(1)


def reference(x, wqkv, wo, kv_heads, scale, segments):
    mixed = F.linear(x, wqkv)
    if kv_heads == HEADS:
        q, k, v = mixed.unflatten(-1, (HEADS, 3 * DIM)).chunk(3, dim=-1)
    else:
        q, k, v = (
            t.unflatten(-1, (heads, DIM))
            for t, heads in zip(mixed.split([WIDTH, kv_heads * DIM, kv_heads * DIM], -1),
                                [HEADS, kv_heads, kv_heads])
        )
    q = q.permute(1, 2, 0, 3)
    k, v = (t.repeat_interleave(HEADS // kv_heads, dim=2).permute(1, 2, 0, 3)
            for t in (k, v))
    contexts = []
    for start, end in zip(segments, segments[1:]):
        scores = (q[:, :, start:end] @ k[:, :, start:end].transpose(-2, -1)) * scale
        probs = scores.masked_fill(mask(end - start), -torch.inf).softmax(-1)
        contexts.append(probs @ v[:, :, start:end])
    context = torch.cat(contexts, dim=2).permute(2, 0, 1, 3).flatten(2)
    return F.linear(context, wo)


def relative(actual, expected):
    return ((actual.float() - expected).norm() / expected.norm()).item()


def case(backend, kv_heads, scale, layer_scaling=False):
    label = f"{backend=} {kv_heads=} {scale=} {layer_scaling=}"
    torch.manual_seed(231)
    args = NeoXArgs(
        global_num_gpus=1, num_layers=3, hidden_size=WIDTH, num_attention_heads=HEADS,
        num_kv_heads=kv_heads, seq_length=LENGTH, max_position_embeddings=LENGTH,
        precision="bfloat16", pos_emb="none", norm="layernorm", attention_dropout=0.0,
        train_micro_batch_size_per_gpu=1, use_bias_in_attn_linear="none",
        attention_config=[[[("global" if backend == "te" else backend)], "all"]],
        te_mha=backend == "te", apply_query_key_layer_scaling=layer_scaling,
        attention_softmax_scale=scale, use_cpu_initialization=True,
    )
    kind = TEMultiheadAttention if backend == "te" else ParallelSelfAttention
    init = torch.nn.init.xavier_uniform_
    layer = kind(args, gpt2_attention_mask_func, init, init, layer_number=2).cuda().bfloat16()
    if backend == "te":
        wqkv, wo = layer.qkv.weight, layer.proj.weight
    else:
        wqkv, wo = layer.query_key_value.weight, layer.dense.weight
    # Fix the weights and upstream gradient for comparisons across scales.
    torch.manual_seed(422)
    with torch.no_grad():
        for w in (wqkv, wo):
            w.copy_(torch.randn_like(w, dtype=torch.float32) * WIDTH**-0.5)
    x = torch.randn(LENGTH, 1, WIDTH, device="cuda", dtype=torch.bfloat16).requires_grad_()
    dy = torch.randn_like(x)
    params = (x, wqkv, wo)
    ref_params = [p.detach().float().requires_grad_() for p in params]
    effective = DIM**-0.5 if scale is None else scale
    for segments in ([(0, LENGTH), (0, 9, LENGTH)] if backend == "flash" else [(0, LENGTH)]):
        kw = {}
        if len(segments) > 2:
            kw = dict(cu_seqlens=torch.tensor(segments, device="cuda", dtype=torch.int32),
                      num_documents=torch.tensor(2), max_seqlen=torch.tensor(LENGTH - 9))
        actual = layer(x, mask(LENGTH), **kw)[0]
        expected = reference(*ref_params, kv_heads, effective, segments)
        output_error = relative(actual, expected)
        grads = torch.autograd.grad(actual, params, dy)
        expected_grads = torch.autograd.grad(expected, ref_params, dy.float())
        grad_error = max(relative(a, b) for a, b in zip(grads, expected_grads))
        assert output_error < 0.025 and grad_error < 0.04, (label, segments, output_error, grad_error)
        if effective != DIM**-0.5:
            with torch.no_grad():
                default = reference(*ref_params, kv_heads, DIM**-0.5, segments)
                assert relative(actual, default) > 0.07, (label, "insensitive to scale")
        print(f"PASS {label} {segments=} output_rel_l2={output_error:.6f} "
              f"max_grad_rel_l2={grad_error:.6f}", flush=True)
    if backend != "te":
        layer.eval()
        layer.use_cache = True
        with torch.no_grad():
            (_, prefix), _ = layer(x[:-1], mask(LENGTH - 1))
            (last, extended), _ = layer(x[-1:], mask(LENGTH)[..., -1:, :], layer_past=prefix)
            torch.testing.assert_close(extended[:, :-1], prefix, atol=0, rtol=0)
            expected = reference(*ref_params, kv_heads, effective, (0, LENGTH))
            error = relative(last, expected[-1:])
            assert error < 0.025, (label, "cached decode", error)
            print(f"PASS {label} cached_decode_rel_l2={error:.6f}", flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cuda.matmul.allow_tf32 = False
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    mpu.initialize_model_parallel(1)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(231)
    try:
        for backend in ("global", "flash", "te"):
            for scale in (None, DIM**-0.5, 1 / 12, 1.0):
                case(backend, HEADS, scale)
            if backend != "te":
                case(backend, 2, 1 / 12, layer_scaling=True)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
