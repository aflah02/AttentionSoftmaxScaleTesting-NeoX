"""Train a small NeoX model, then compare native resume and HF export on fixed tokens."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import deepspeed
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
from transformers import GPTNeoXForCausalLM

from megatron import mpu
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.model import GPT2ModelPipe
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_hf


BASE = dict(
    global_num_gpus=1, model_parallel_size=1, pipe_parallel_size=0,
    train_micro_batch_size_per_gpu=1, use_cpu_initialization=True,
    hidden_size=64, num_layers=2, num_attention_heads=4, seq_length=12,
    max_position_embeddings=12, pos_emb="rotary", rotary_pct=1.0, norm="layernorm",
    init_method="normal", output_layer_init_method="normal", init_method_std=0.08,
    hidden_dropout=0.0, attention_dropout=0.0, tokenizer_type="CharLevelTokenizer",
    no_save_rng=True, no_load_rng=True,
)
CUSTOM = dict(BASE, attention_softmax_scale=1.0)


def model(config, topology):
    args = NeoXArgs(**config)
    args.build_tokenizer()
    torch.manual_seed(117)
    net = GPT2ModelPipe(args, topology=topology).to_sequential().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    engine = deepspeed.initialize(model=net, optimizer=optimizer, dist_init_required=False,
                                  config={"train_batch_size": 1, "steps_per_print": 100})[0]
    return args, engine


@torch.no_grad()
def logits(engine, batch):
    engine.eval()
    return engine.module(batch).float()


def exercise(root, topology):
    args, engine = model(CUSTOM, topology)
    ids = torch.tensor([[11, 45, 38, 97, 55, 8, 24, 12, 19, 72, 35, 90]], device="cuda")
    batch = (ids, torch.arange(ids.size(1), device="cuda")[None],
             torch.ones(1, 1, 12, 12, device="cuda", dtype=torch.bool).triu(1))
    before = next(engine.parameters()).detach().clone()
    for step in range(1, 3):
        scores = engine(batch)
        loss = F.cross_entropy(scores[0, :-1], ids[0, 1:])
        assert torch.isfinite(loss)
        engine.backward(loss)
        engine.step()
        print(f"TRAIN step={step} loss={loss.item():.8f}", flush=True)
    assert engine.global_steps == 2 and not torch.equal(before, next(engine.parameters()))
    original = logits(engine, batch)
    args.save = str(root / "native")
    save_ds_checkpoint(2, engine, args)
    tag = Path(args.save) / "global_step2"
    state = torch.load(tag / "mp_rank_00_model_states.pt", map_location="cpu", weights_only=False)
    print("CHECKPOINT fixed args:", state["args"], flush=True)
    findings = []
    default_logits = None
    for name, config in (("matching", CUSTOM), ("omitted", BASE),
                         ("different", dict(BASE, attention_softmax_scale=0.5))):
        load_args, restored = model(config, topology)
        load_args.load = args.save
        try:
            iteration = load_checkpoint(load_args, restored, None, None, iteration=2)
        except (ValueError, AssertionError) as exc:
            if name == "matching" or "attention_softmax_scale" not in str(exc):
                raise
            print(f"PASS resume with {name} scale rejected: {exc}", flush=True)
            continue
        assert iteration == restored.global_steps == 2
        actual = logits(restored, batch)
        delta = (actual - original).abs().max().item()
        print(f"RESUME {name} step={iteration} max_logit_delta={delta:.9g}", flush=True)
        if name == "matching":
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
        else:
            if delta > 1e-5:
                findings.append("resume silently changed the attention scale and logits")
            if name == "omitted":
                default_logits = actual

    for name, config in (("matching", CUSTOM), ("omitted", BASE)):
        cfg = root / f"{name}.yml"
        cfg.write_text(yaml.safe_dump(config))
        target = root / f"hf-{name}"
        try:
            convert_neox_to_hf.main(["--config_file", str(cfg), "--input_dir", str(tag),
                                     "--output_dir", str(target), "--architecture", "neox",
                                     "--precision", "fp32", "--no_save_tokenizer"])
        except (ValueError, AssertionError, NotImplementedError) as exc:
            if "attention_softmax_scale" not in str(exc):
                raise
            assert not target.exists()
            print(f"PASS HF export {name} config rejected: {exc}", flush=True)
            continue
        hf = GPTNeoXForCausalLM.from_pretrained(target).cuda().eval()
        with torch.no_grad():
            exported = hf(ids).logits
        delta = (exported - original).abs().max().item()
        print(f"EXPORT {name} max_logit_delta={delta:.9g}", flush=True)
        if name == "matching":
            findings.append("HF export accepted an explicit non-default scale")
        elif delta > 1e-5:
            findings.append("HF export with omitted scale silently changed logits")
            if default_logits is not None:
                torch.testing.assert_close(exported, default_logits, atol=2e-5, rtol=2e-5)
                print(f"EXPORT max_delta_from_default_native="
                      f"{(exported - default_logits).abs().max().item():.9g}", flush=True)
    # Recreate a checkpoint from before this field was persisted.
    state["args"].pop("attention_softmax_scale", None)
    torch.save(state, tag / "mp_rank_00_model_states.pt")
    legacy_args, restored = model(CUSTOM, topology)
    legacy_args.load = args.save
    assert load_checkpoint(legacy_args, restored, None, None, iteration=2) == 2
    torch.testing.assert_close(logits(restored, batch), original, rtol=0, atol=0)
    print("PASS legacy checkpoint with original YAML reproduced all logits", flush=True)
    assert not findings, findings


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cuda.matmul.allow_tf32 = False
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(117)
    try:
        with TemporaryDirectory() as scratch:
            exercise(Path(scratch), topology)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
