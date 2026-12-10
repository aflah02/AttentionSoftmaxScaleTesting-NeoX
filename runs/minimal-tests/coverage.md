# Attention softmax scale test coverage

The [original H100 run](before.log) passed 36 cases. The [consolidated H100 run](after.log) passed 21, including native attention, FlashAttention with ordinary and packed inputs, and the NeoX Transformer Engine wrapper.

| Production function | Branches covered before | Branches covered after |
| --- | ---: | ---: |
| `_get_attention_scaling` | 7/12 | 12/12 |
| `_set_te_softmax_scale` | 5/6 | 6/6 |
| `_validate_attention_softmax_scale` | 6/6 | 6/6 |
| `_checkpoint_attention_softmax_scale` | 4/4 | 4/4 |
| `check_checkpoint_args` | 6/6 | 6/6 |
| `_check_hf_attention_scale` | 4/4 | 4/4 |
| **Total** | **32/38** | **38/38** |

Line coverage across these six functions rose from 44/50 to 50/50. Both measurements used the same five production modules and counted branches with coverage.py. [Original coverage](before-coverage.json) · [Consolidated coverage](after-coverage.json)

The CPU run also included the pipeline converter tests. It passed 22 cases, skipped FlashAttention because CUDA was disabled, and deselected the two Transformer Engine cases. [CPU run](cpu.log)
