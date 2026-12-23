#!/bin/bash
# Offline WildChat test path. Calibration and training use guarded, model-specific jobs.
set -euo pipefail
cd /opt/moe/project
if [[ "${1:-check}" != check ]]; then
    echo 'For guarded WildChat calibration use python3 -B -m moe_am.wc_run launch --family deepseek --task calibrate (or --family qwen).' >&2
    exit 2
fi
image=$(python3 -B -c 'from moe_am.spec import BASE_IMAGE; print(BASE_IMAGE)')
models=$(realpath /opt/moe/project/models)
python3 -B -m moe_am.wc_data
python3 -B -m moe_am.wc_dali_build verify >/dev/null
dali=$(python3 -B -c 'from moe_am.aligned_dali import WORK; print(WORK)')
promoe=${PROMOE_SOURCE:-/opt/moe/data/execution/wc_author_v2/promoe-022f8b22dc11c5fdfbbcee831f6628c14bccf6dd}
test -f "$promoe/src/cpp_worker/predictor.cpp" || { echo 'Set PROMOE_SOURCE to the pinned ProMoE checkout.' >&2; exit 1; }
test -f "$dali/llama-shared/libllama.so" || { echo 'Restore DALI worker dependencies first.' >&2; exit 1; }
pythonpath=/opt/moe/project:/opt/moe/data/runtime_deps:/dali/kernel:/dali/source
run_on_cpu() {
    docker run --rm --network none --read-only --tmpfs /tmp:rw,exec,nosuid,nodev,size=1024m --cpus 2 --memory 4g --memory-swap 4g \
        -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES='' -e PYTHONDONTWRITEBYTECODE=1 \
        -e OMP_NUM_THREADS=2 -e HF_HUB_OFFLINE=1 -e HF_HOME=/tmp/hf -e HOME=/tmp \
        -e PYTHONPATH="$pythonpath" -e PROMOE_SOURCE=/promoe \
        -e LD_LIBRARY_PATH=/dali-cuda12:/dali-cuda12/stubs:/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib:/usr/local/lib/python3.12/site-packages/torch/lib \
        -v "$promoe:/promoe:ro" -v "$dali:/dali:ro" -v /usr/local/cuda-12.8/targets/x86_64-linux/lib:/dali-cuda12:ro \
        -v /opt/moe/project:/opt/moe/project:ro -v /opt/moe/data:/opt/moe/data:ro \
        -v "$models:$models:ro" \
        -w /opt/moe/project --entrypoint python "$image" "$@"
}
run_on_cpu -B -m unittest \
    tests.test_wc_data tests.test_wc_d1_finish tests.test_wc_dashboard tests.test_wc_queue_d1 tests.test_wc_report tests.test_wc_run_v2 tests.test_wc_timing \
    tests.test_aligned_promoe_source tests.test_aligned_promoe_native tests.test_aligned_promoe_runtime tests.test_wc_promoe \
    tests.test_aligned_fate tests.test_aligned_mixtral tests.test_wc_dali tests.test_aligned_dali \
    tests.test_aligned_finemoe tests.test_wc_finemoe \
    tests.test_wc_dali_linear tests.test_aligned_promoe_train tests.test_aligned_dali_assets

# Use the same isolated Transformers installation that FineMoE loads on GPU.
pythonpath=$(python3 -B -c 'from moe_am.wc_finemoe import environment; print(environment("qwen")["PYTHONPATH"])')
run_on_cpu -B -m unittest tests.test_wc_finemoe tests.test_wc_finemoe_deepseek tests.test_wc_finemoe_qwen
