#!/bin/bash
# Qwen4 35B-A3B - tensor split on 4x Tesla M10, vision projector on K2200, 128k context.
# Best known config: tensor mode, ub 512, q8_0 KV, flash attention, 37 W power cap (service).

cd "$HOME/llama-maxwell/build-v110/bin" || exit 1

M=/mnt/llama-stick/llama-maxwell/model/sha256-daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5
MM=/mnt/llama-stick/llama-maxwell/model/sha256-fa3362663e3f003bf4b5af85b263beab3f9ca2deb1375b4237445cba3e159b2e

export GGML_CUDA_MMVQ_WIDE=1
export LLAMA_QWEN4EXP_HC_FOLD=1
export GGML_SCHED_SPLIT_INPUTS_CAP=1
export GGML_CUDA_ALLREDUCE=internal   # NCCL is flaky on Maxwell; generic path is stable

exec ./llama-server \
    -m "$M" --mmproj "$MM" \
    -mmdev CUDA0 \
    -dev CUDA1,CUDA2,CUDA3,CUDA4 \
    -sm tensor -fa on -ngl 99 \
    -c 81920 -ub 512 -ctk q8_0 -ctv q8_0 \
    -t 12 -np 1 \
    --host 0.0.0.0 --port 8080
