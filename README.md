# Attention softmax scale in GPT-NeoX

As of December 10, 2026, `aflah02:attention_softmax_scale` is at **`1f16368`** and upstream PR #1609 is open as a draft. The branch adds `attention_softmax_scale` to override the usual `1 / sqrt(head_dim)` multiplier. New checkpoints record the scale so NeoX can reject incompatible resumes and Hugging Face exports. [Branch revision](https://github.com/aflah02/gpt-neox/commit/1f1636833cc2d6b3d8c19086a607d062cf39c2a8) · [Upstream PR #1609](https://github.com/EleutherAI/gpt-neox/pull/1609)

## Verification for `1f16368`

- All **21 attention-scale cases passed on H100**. The suite compares native attention and FlashAttention against an independent causal softmax calculation, exercises FlashAttention during training, evaluation and packed-sequence processing, and checks the NeoX Transformer Engine wrapper against TE's public constructor. [H100 unit results](runs/minimal-tests/after.log)
- The **CPU run passed 22 cases**, including the pipeline converter tests. FlashAttention was skipped with CUDA disabled, and the CPU runner deselected both Transformer Engine cases. [CPU results](runs/minimal-tests/cpu.log)
- Consolidating 36 cases to 21 raised branch coverage from 32/38 to **38/38** and line coverage from 44/50 to **50/50** across the six functions that handle scaling, validation, resume and export. [Coverage by function](runs/minimal-tests/coverage.md)
- **End-to-end FP8 training remains unverified.** On both `c05ac81` and its merge base, Transformer Engine stopped before the first optimizer step while reading a missing `tp_group`. [Branch output](runs/c05ac81/training-fp8-output.log) · [Merge-base output](runs/c05ac81/base-fp8-output.log)

The checkpoint and consolidated unit runs took place before the changes were committed as `1f16368`, so their revision files show the parent, `c05ac81`. [Checkpoint run revision](runs/checkpoint-guard/commit.txt) · [Checkpoint patch](runs/checkpoint-guard/tested.patch) · [Unit run revision](runs/minimal-tests/commit.txt)

### Checkpoint resume and Hugging Face export

A two-layer H100 model trained at scale **1.0** saved that value in its checkpoint. With 64 hidden units and four heads, its head dimension is 16 and its default scale is **0.25**. Resuming at step 2 with 1.0 reproduced every logit exactly. NeoX rejected both an omitted scale (effective 0.25) and an explicit 0.5. Both errors reported the saved and requested values. Legacy checkpoints lack this field, so they still rely on the original training configuration. The legacy test reproduced every logit with that configuration. [H100 checkpoint run](runs/checkpoint-guard/checkpoint.log)

The GPT-NeoX, Llama and Mistral export targets use `1 / sqrt(head_dim)`. The converter checks both the YAML and the saved checkpoint scale. In the H100 probe, it rejected 1.0 whether the YAML specified or omitted it. The unit suite also checks sequential and pipeline checkpoint layouts and explicitly setting the YAML scale to the supported default. [Export probe](runs/checkpoint-guard/checkpoint.log) · [Converter tests](runs/minimal-tests/cpu.log)

## Before the fix at `c05ac81`

A two-layer FP32 model trained with `attention_softmax_scale=1.0` completed two AdamW updates. The checkpoint recorded the layer and head counts, but omitted the attention scale from its fixed arguments. I loaded the same weights at step 2 and evaluated the same 12 tokens in each case. For this model the default scale is 0.25. The measurements below use the repository's pinned DeeperSpeed `0c91f204` and Transformers `4.51.3`. [Checkpoint probe](checkpoint.py) · [Pinned run](runs/c05ac81-pinned/checkpoint.log) · [Versions](runs/c05ac81-pinned/environment.txt)

| Operation | Observed result |
| --- | --- |
| Resume with the original scale | Every logit matched the trained model exactly. |
| Resume with the setting omitted | NeoX accepted the checkpoint. The largest absolute logit difference was **1.55154252**. |
| Export to Hugging Face with the original YAML | The converter rejected scale 1.0 and identified 0.25 as the supported value. |
| Export with the setting omitted from the YAML | Conversion succeeded. The largest absolute logit difference from the trained model was **1.55154192**. The export matched native default-scale logits within **0.00000120**. |

At this revision the converter checked only the scale supplied in the YAML. The checkpoint probe exited with code 1 because it detected both silent changes. A second environment reproduced them. [Earlier environment](runs/c05ac81/checkpoint.log) · [Converter at `c05ac81`](https://github.com/aflah02/gpt-neox/blob/c05ac81151b0f052b2a1a8d6b83e078611f98526/tools/ckpts/convert_neox_to_hf.py)

## Attention and training results at `c05ac81`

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

Run these commands from the root of the NeoX checkout at `1f16368`. The runner expects this testing repository under `logs/attention_softmax_scale_testing` and reads the NeoX `upstream/main` ref to identify the merge base. A fresh checkout needs this clone step.

```bash
git clone https://github.com/aflah02/AttentionSoftmaxScaleTesting-NeoX.git logs/attention_softmax_scale_testing
```

Use a NeoX environment with pytest, CUDA, FlashAttention and Transformer Engine. The CPU profile also works with a CPU-only PyTorch installation. The training profiles read the GPT-2 vocabulary and WikiText-2 mmap fixture from the adjacent `inter_document_attention_1b_smoke/data` directory. Each launch uses a temporary copy for generated indices and build products. [Package versions](runs/c05ac81/environment.txt) · [Training harness](train.py)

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

For the pinned rerun, the same interpreter and CUDA libraries were used with the DeeperSpeed source at `0c91f204` and Transformers `4.51.3` ahead of the existing packages on the Python search path. In an environment with the repository requirements installed directly, run `bash logs/attention_softmax_scale_testing/run.sh cpu checkpoint`. [NeoX requirements](https://github.com/aflah02/gpt-neox/blob/1f1636833cc2d6b3d8c19086a607d062cf39c2a8/requirements/requirements.txt) · [Resolved package paths](runs/c05ac81-pinned/environment.txt)
