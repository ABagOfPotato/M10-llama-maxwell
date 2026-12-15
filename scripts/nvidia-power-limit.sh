#!/bin/bash
# nvidia-power-limit.sh - set power limits (TDP) per GPU model, clamped to each GPU's supported range.
# Runs at boot via nvidia-power-limit.service (as root).

TARGET_M10=37
TARGET_RTX2060=148

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi not found - NVIDIA driver not installed?"
    exit 0
fi
if ! nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi cannot communicate with the driver - skipping"
    exit 0
fi

rc=0
for idx in $(nvidia-smi --query-gpu=index --format=csv,noheader,nounits); do
    name=$(nvidia-smi -i "$idx" --query-gpu=name --format=csv,noheader)
    min_w=$(nvidia-smi -i "$idx" --query-gpu=power.min_limit --format=csv,noheader,nounits)
    max_w=$(nvidia-smi -i "$idx" --query-gpu=power.max_limit --format=csv,noheader,nounits)

    case "$name" in
        *"Tesla M10"*) target=$TARGET_M10 ;;
        *"RTX 2060"*)  target=$TARGET_RTX2060 ;;
        *) echo "GPU $idx ($name): no configured target, leaving power limit unchanged"; continue ;;
    esac

    # Skip GPUs that do not expose a power limit (reported as [N/A])
    if ! [[ "$min_w" =~ ^[0-9]+(\.[0-9]+)?$ && "$max_w" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        echo "GPU $idx ($name): no power limit support, skipping"
        continue
    fi

    # Clamp the target into the supported range -> nearest valid value
    value=$(awk -v t="$target" -v lo="$min_w" -v hi="$max_w" 'BEGIN {
        if (t < lo) t = lo;
        else if (t > hi) t = hi;
        printf "%.1f", t;
    }')

    if nvidia-smi -i "$idx" -pl "$value" >/dev/null; then
        echo "GPU $idx ($name): power limit -> ${value}W (supported ${min_w}-${max_w}W, requested ${target}W)"
    else
        echo "GPU $idx ($name): FAILED to set power limit (requested ${target}W, supported ${min_w}-${max_w}W)"
        rc=1
    fi
done
exit $rc

