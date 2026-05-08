#!/usr/bin/env bash
# training/run_safe.sh
# Safe MLX LoRA training wrapper. Enforces memory safety mitigations before launch.
# Must be source-reviewed before any training run.
#
# Rationale (PITFALLS.md #3 — MLX Memory Spike / Kernel Panic):
#   MLX unified memory grows unboundedly during long LoRA runs (>60 iterations in
#   documented cases), triggering an IOGPUMemory kernel panic and hard reboot.
#   This script enforces --grad-checkpoint and --max-seq-length 512 (both hardcoded,
#   never optional) to keep memory growth bounded for LSL training workloads.
#
# Usage: ./training/run_safe.sh [additional mlx_lm.lora args]
# Example:
#   ./training/run_safe.sh \
#     --model Qwen/Qwen2.5-Coder-1.5B \
#     --train \
#     --data ./data/training \
#     --batch-size 1 \
#     --lora-rank 8 \
#     --iters 1000 \
#     --adapter-path ./checkpoints/adapter_r8
set -euo pipefail

# --- Memory check ---
# Require at least 4 GB of free unified memory before launch.
# LSL scripts fit within 512 tokens; training budget is approximately:
#   float16 model weights: ~3 GB + KV cache + gradients + MLX metal cache
# 4 GB free = minimal headroom; close other apps before running.
FREE_GB=$(python3 -c "
import subprocess, re
r = subprocess.run(['vm_stat'], capture_output=True, text=True)
for line in r.stdout.splitlines():
    if 'Pages free' in line:
        pages = int(re.sub(r'[^0-9]', '', line.split(':')[1]))
        print(f'{pages * 4096 / 1024**3:.1f}')
        break
")
echo "Free unified memory: ${FREE_GB} GB"
THRESHOLD=4
if python3 -c "exit(0 if float('${FREE_GB}') >= ${THRESHOLD} else 1)"; then
    echo "Memory check: OK (>= ${THRESHOLD} GB free)"
else
    echo "ERROR: Less than ${THRESHOLD} GB free. Close other apps and retry." >&2
    exit 1
fi

# --- Enforce required safety flags ---
# --grad-checkpoint: prevents IOGPUMemory kernel panic on runs > 60 iterations
# --max-seq-length 512: caps per-sample memory growth; LSL scripts rarely exceed this
#
# Both flags are HARDCODED and intentionally not configurable via $@ override.
# If you need a different sequence length, edit this file and document the reason.
exec mlx_lm.lora \
    --grad-checkpoint \
    --max-seq-length 512 \
    "$@"
