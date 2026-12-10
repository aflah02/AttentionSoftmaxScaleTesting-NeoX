#!/usr/bin/env bash
set -euo pipefail

suite=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$suite/../.." && pwd)
cd "$repo"
mkdir -p "$suite/runs"
out=${RESULTS_DIR:-$(mktemp -d "$suite/runs/run-XXXXXXXX")}
mkdir -p "$out"
out=$(cd "$out" && pwd)
python=${NEOX_TEST_PYTHON:-python}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 WANDB_MODE=disabled
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
git rev-parse HEAD > "$out/commit.txt"
git merge-base HEAD upstream/main > "$out/base.txt"
pytest_args=(-m pytest -c tests/pytest.ini --rootdir=. -p no:cacheprovider --tb=short -v -rA)
gpu_path="$repo${NEOX_GPU_SITE:+:$NEOX_GPU_SITE}${PYTHONPATH:+:$PYTHONPATH}"
failed=0
run() {
    local name=$1 code=0
    shift
    "$@" > "$out/$name.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$out/$name.exit"
    printf '%s exit=%d (%s/%s.log)\n' "$name" "$code" "$out" "$name"
    if ((code)); then failed=1; fi
}
if (($# == 0)); then set -- cpu unit-gpu attention fp8-kernel checkpoint training-flash training-fp8; fi
for group in "$@"; do
    case "$group" in
        cpu)
            run cpu env CUDA_VISIBLE_DEVICES= "$python" "${pytest_args[@]}" \
                -k 'not test_te_softmax_scale' tests/unit/test_attention_softmax_scale.py tests/unit/test_convert_neox_to_hf_pipeline.py \
                --junitxml="$out/cpu.xml" ;;
        unit-gpu)
            run unit-gpu env PYTHONPATH="$gpu_path" "$python" "${pytest_args[@]}" \
                tests/unit/test_attention_softmax_scale.py --junitxml="$out/unit-gpu.xml" ;;
        fp8-kernel)
            run fp8-kernel env PYTHONPATH="$gpu_path" NVTE_FLASH_ATTN=0 NVTE_UNFUSED_ATTN=0 "$python" "${pytest_args[@]}" \
                -s "$suite/test_fp8.py" --junitxml="$out/fp8-kernel.xml" ;;
        attention|checkpoint)
            run "$group" env PYTHONPATH="$gpu_path" "$python" -m torch.distributed.run \
                --standalone --nproc-per-node=1 "$suite/$group.py" ;;
        training-flash|training-fp8|base-fp8)
            run "$group" env PYTHONPATH="$gpu_path" "$python" "$suite/train.py" "$group" "$out" ;;
        *) echo "Unknown group $group" >&2; exit 2 ;;
    esac
done
exit "$failed"
