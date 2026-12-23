#!/bin/bash
set -eu
out=/opt/moe/data/results/deepseek_retrace_key_ablation160_v1
mkdir -p "$out"
exec docker run --rm --name "retrace-key160-$$" --network none --cpus 2 --cpu-shares 128 --memory 4g --memory-swap 4g --pids-limit 256 --blkio-weight 100 --device-read-bps /dev/disk/by-label/MOE_DATA:134217728 --device-write-bps /dev/disk/by-label/MOE_DATA:33554432 --device-read-bps /dev/disk/by-label/MOE_SYSTEM:134217728 --device-write-bps /dev/disk/by-label/MOE_SYSTEM:33554432 -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/opt/moe/project:/opt/moe/data/runtime_deps -e MPLCONFIGDIR=/tmp/mpl -e PYTHONDONTWRITEBYTECODE=1 -w /opt/moe/project -v /opt/moe/project:/opt/moe/project:ro -v /opt/moe/data:/opt/moe/data:ro -v "$out:$out:rw" -v /opt/moe/project/models:/opt/moe/project/models:ro sha256:fcccc358405a9f491d42fdfd9f86f02cacf83e12f535b4f16dab9cd2fbeb72cb nice -n 15 python3 -B -u "$@"
