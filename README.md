# Attention softmax scale in GPT-NeoX

Tested `aflah02:attention_softmax_scale` at `c05ac81` against its merge base `1a84247`. The option replaces the usual `1 / sqrt(head_dim)` multiplier on attention scores. [Tested commit](runs/c05ac81/commit.txt) · [Merge base](runs/c05ac81/base.txt)

## Checkpoint guard verification

With the checkpoint guard applied, a two-layer H100 model trained at scale 1.0 recorded that value in its native checkpoint. Loading at step 2 with the original configuration reproduced every logit exactly. Both an omitted scale (effective 0.25) and an explicit 0.5 stopped resume with an error reporting the saved and requested values. A legacy checkpoint with the field removed still loaded with the original YAML and reproduced the same logits. [H100 run](runs/checkpoint-guard/checkpoint.log) · [Tested changes](runs/checkpoint-guard/tested.patch)

The HF converter rejected the non-default scale both when the YAML specified 1.0 and when it omitted the field. CPU tests cover sequential and pipeline exports, layer-only checkpoints, and equivalence between the omitted and explicit standard default. [CPU report](runs/checkpoint-guard/cpu.xml) · [GPU unit report](runs/checkpoint-guard/unit-gpu.xml)

## Original checkpoint and export finding at `c05ac81`

A two-layer FP32 model trained with `attention_softmax_scale=1.0` completed two AdamW updates. The checkpoint recorded the layer and head counts, but omitted the attention scale from its fixed arguments. I loaded the same weights at step 2 and evaluated the same 12 tokens in each case. For this model the default scale is 0.25. The measurements below use the repository's pinned DeeperSpeed `0c91f204` and Transformers `4.51.3`. [Checkpoint probe](checkpoint.py) · [Pinned run](runs/c05ac81-pinned/checkpoint.log) · [Versions](runs/c05ac81-pinned/environment.txt)

| Operation | Observed result |
| --- | --- |
| Resume with the original scale | Every logit matched the trained model exactly. |
| Resume with the setting omitted | NeoX accepted the checkpoint. The largest absolute logit difference was **1.55154252**. |
| Export to Hugging Face with the original YAML | The converter rejected scale 1.0 and identified 0.25 as the supported value. |
| Export with the setting omitted from the YAML | Conversion succeeded. The largest absolute logit difference from the trained model was **1.55154192**. The export matched native default-scale logits within **0.00000120**. |

The checkpoint group's exit code is 1 because its final assertion catches the two silent changes. The older test environment reproduced both. Retain the training YAML when resuming a custom-scale model. The converter checks the scale supplied in its input YAML. [Earlier environment](runs/c05ac81/checkpoint.log) · [Checkpoint save and load](../../megatron/checkpointing.py) · [HF converter](../../tools/ckpts/convert_neox_to_hf.py)

## Attention and training results

| Check | Result |
| --- | --- |
| Branch unit tests | All 26 passed in the CUDA environment, including the Transformer Engine scale test. Both CPU environments passed the 24 feature tests selected there and both existing HF pipeline conversion tests. [GPU report](runs/c05ac81/unit-gpu.xml) · [CPU report](runs/c05ac81/cpu.xml) · [Pinned CPU report](runs/c05ac81-pinned/cpu.xml) |
| BF16 forward and backward on H100 | All 19 comparisons passed against independently computed FP32 projections, causal softmax and output projection. They cover global attention, FlashAttention and the NeoX Transformer Engine MHA wrapper. Maximum relative L2 errors were **0.811%** for outputs and **2.034%** for gradients of the input and both projection weights. [Numerical results](runs/c05ac81/attention.log) · [Reference calculation](attention.py) |
| Packed sequences and cached decoding | Five of the 19 comparisons used two packed documents with separate causal masks in the reference. Ten further single-token decode checks passed for native global and FlashAttention, with exact preservation of the cached prefix and at most **1.528%** relative L2 error on the new token. [GPU log](runs/c05ac81/attention.log) |
| Two-GPU BF16 FlashAttention training | TP=2 and GQA with scale 1.0 completed three WikiText-2 updates. Losses were **10.89137**, **10.67267** and **10.54017**, with zero skipped or NaN iterations. [Training YAML](runs/c05ac81/training-flash.yml) · [Trainer output](runs/c05ac81/training-flash-output.log) |
| Transformer Engine FP8 kernel | On the fused FP8 kernel, NeoX's scale helper at 1.0 exactly matched the output and Q/K/V gradients of TE's public constructor at 1.0. Both differed from the default-scale control. This comparison used packed Q/K/V with a padding mask. TE 1.12 and cuDNN 9.1 offered that kernel for head dimension 64. The installed backend reported no causal FP8 kernel for the dimensions and lengths queried. [FP8 test](test_fp8.py) · [Kernel log](runs/c05ac81/fp8-kernel.log) · [Layout query](runs/c05ac81/fp8-layouts.log) |
| One-GPU Transformer Engine FP8 training | With `te_fp8_mha=true`, both the branch and its merge base stopped before the first optimizer step. `TEDelayedScaling.get_context()` tried to read a missing `tp_group`. The merge-base control used the same config with the new option omitted. End-to-end FP8 scaling remains unverified. [Branch output](runs/c05ac81/training-fp8-output.log) · [Merge-base output](runs/c05ac81/base-fp8-output.log) · [Base source revision](runs/c05ac81/base-fp8.log) |

The numerical comparisons used a 64-dimensional head with the setting omitted, its explicit default of 0.125, and custom values of 1/12 and 1.0. The global and FlashAttention groups also exercised two KV heads with query-key layer scaling enabled. Each custom-scale case had to differ from the default-scale reference on the same inputs and weights. [Probe](attention.py)

## Reproduce

From the tested branch, use a NeoX environment with pytest, CUDA, FlashAttention and Transformer Engine. The CPU profile also works with a CPU-only PyTorch installation. The training profiles read the GPT-2 vocabulary and WikiText-2 mmap fixture from the adjacent `inter_document_attention_1b_smoke/data` directory. Each launch uses a temporary copy for generated indices and build products. [Package versions](runs/c05ac81/environment.txt) · [Training harness](train.py)

```bash
bash logs/attention_softmax_scale_testing/run.sh cpu
bash logs/attention_softmax_scale_testing/run.sh unit-gpu attention fp8-kernel checkpoint
bash logs/attention_softmax_scale_testing/run.sh training-flash training-fp8
bash logs/attention_softmax_scale_testing/run.sh base-fp8
```

Each invocation creates a directory under `runs/` with logs and per-group exit codes. The pytest groups also write JUnit XML. Omitting the group names runs all branch groups. The optional `base-fp8` control reads the merge-base source using `git archive`. The FlashAttention training group uses two GPUs. Each other GPU group uses one. [Runner](run.sh)

On the test host the CPU interpreter and CUDA packages live in separate environments. These commands reproduce that setup using the installed libraries and CUDA compiler.

```bash
export NEOX_TEST_PYTHON=/NS/venvs/work/afkhan/gpt_neox_test/bin/python
export NEOX_GPU_SITE=/NS/venvs/work/afkhan/neox_te_rope_pct_env/lib/python3.11/site-packages
export CUDA_HOME=$(mktemp -d)
ln -s /tmp/cuda_nvcc-linux-x86_64-12.1.105-archive/bin "$CUDA_HOME/bin"
ln -s "$NEOX_GPU_SITE/nvidia/cuda_nvrtc/lib" "$CUDA_HOME/lib64"
mkdir "$CUDA_HOME/runtime"
ln -s "$NEOX_GPU_SITE/nvidia/cuda_runtime/lib/libcudart.so.12" "$CUDA_HOME/runtime/libcudart.so"
ln -s "$NEOX_GPU_SITE/nvidia/cuda_nvrtc/lib/libnvrtc.so.12" "$CUDA_HOME/runtime/libnvrtc.so"
export LD_LIBRARY_PATH="$CUDA_HOME/runtime:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDNN_HOME="$NEOX_GPU_SITE/nvidia/cudnn"
export TRITON_CACHE_DIR="$CUDA_HOME/triton"
bash logs/attention_softmax_scale_testing/run.sh
```

For the pinned rerun, the same interpreter and CUDA libraries were used with the DeeperSpeed source at `0c91f204` and Transformers `4.51.3` ahead of the existing packages on the Python search path. In an environment with the repository requirements installed directly, run `bash logs/attention_softmax_scale_testing/run.sh cpu checkpoint`. [Requirements](../../requirements/requirements.txt) · [Resolved package paths](runs/c05ac81-pinned/environment.txt)
