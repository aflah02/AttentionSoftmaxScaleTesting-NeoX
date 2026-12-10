"""Run three WikiText-2 updates through deepy.py and check the trainer's loss log."""

import io
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


def train(profile, out):
    repo = Path(__file__).resolve().parents[2]
    source = repo / "logs/inter_document_attention_1b_smoke/data"
    ranks = {"training-flash": 2, "training-fp8": 1, "base-fp8": 1}[profile]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = dict(
        num_gpus=ranks, model_parallel_size=ranks, pipe_parallel_size=1, master_port=port,
        num_layers=2, hidden_size=256, num_attention_heads=4, seq_length=128,
        max_position_embeddings=128, pos_emb="rotary", rotary_pct=0.5, norm="layernorm",
        attention_softmax_scale=1.0, attention_dropout=0.0, hidden_dropout=0.0,
        precision="bfloat16", fp32_allreduce=True, data_types={"grad_accum_dtype": "fp32"},
        train_micro_batch_size_per_gpu=2, gradient_accumulation_steps=1,
        optimizer={"type": "cpu_torch_adam", "params": {"lr": 0.00025}},
        train_iters=3, lr_decay_iters=3, eval_iters=0, eval_interval=1000, log_interval=1,
        num_workers=0, tokenizer_type="GPT2BPETokenizer", vocab_file="data/gpt2-vocab.json",
        merge_file="data/gpt2-merges.txt", data_path="data/wikitext2_raw_text_document",
        data_impl="mmap", dataset_impl="gpt2", pack_impl="packed", split="90,5,5",
        use_wandb=False, seed=1234, checkpoint_activations=False,
    )
    if profile == "training-flash":
        config.update(attention_config=[[["flash"], "all"]], num_kv_heads=2)
    else:
        config.update(te_fp8_mha=True)
    if profile == "base-fp8":
        del config["attention_softmax_scale"]
    config_path = out / f"{profile}.yml"
    config_path.write_text(yaml.safe_dump(config))
    with TemporaryDirectory() as temp:
        work = Path(temp)
        # NeoX builds a data helper and writes sample indices alongside the dataset.
        if profile == "base-fp8":
            base = subprocess.check_output(["git", "merge-base", "HEAD", "upstream/main"],
                                           cwd=repo, text=True).strip()
            archive = subprocess.check_output(["git", "archive", base, "megatron", "deepy.py", "train.py"],
                                              cwd=repo)
            with tarfile.open(fileobj=io.BytesIO(archive)) as contents:
                contents.extractall(work, filter="data")
            print(f"Base source {base}", flush=True)
        else:
            shutil.copytree(repo / "megatron", work / "megatron",
                            ignore=shutil.ignore_patterns("__pycache__", "*.so"))
            for entry in ("deepy.py", "train.py"):
                shutil.copy2(repo / entry, work / entry)
        data = work / "data"
        data.mkdir()
        for entry in ("gpt2-vocab.json", "gpt2-merges.txt",
                      "wikitext2_raw/wikitext2_raw_text_document.bin",
                      "wikitext2_raw/wikitext2_raw_text_document.idx"):
            shutil.copy2(source / entry, data / Path(entry).name)
        env = dict(os.environ, WANDB_MODE="disabled", WANDB_LOCAL="1",
                   GIT_DIR=str(repo / ".git"), GIT_WORK_TREE=str(repo),
                   PATH=os.pathsep.join([str(Path(sys.executable).parent),
                                         str(Path(sys.base_prefix) / "bin"), os.environ["PATH"]]),
                   PYTHONPATH=os.pathsep.join([str(work), os.environ["PYTHONPATH"]]))
        log_path = out / f"{profile}-output.log"
        with log_path.open("w") as log:
            subprocess.run([sys.executable, "deepy.py", "train.py", str(config_path)],
                           cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    steps = re.findall(r"iteration\s+(\d+)/\s*3\s*\|[^\n]*?lm_loss:\s*(\S+)\s*\|"
                       r"\s*number of skipped iterations:\s*(\d+)\s*\|\s*number of nan iterations:\s*(\d+)",
                       log_path.read_text())
    assert [step for step, *_ in steps] == ["1", "2", "3"], steps
    for step, loss, skipped, nan in steps:
        assert math.isfinite(float(loss)) and skipped == nan == "0", (step, loss, skipped, nan)
        print(f"PASS step={step} loss={loss} skipped={skipped} nan={nan}")


if __name__ == "__main__":
    train(sys.argv[1], Path(sys.argv[2]).resolve())
