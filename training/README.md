# training/

LoRA fine-tuning scripts and safe launch wrapper for lsl-coder.

**`run_safe.sh` scaffolded in:** Phase 1. Full training runs in Phase 3.

## Files

- `run_safe.sh` — Safe MLX training wrapper. Enforces `--grad-checkpoint` and `--max-seq-length 512` (mitigates IOGPUMemory kernel panic; see PITFALLS.md #3). Checks free unified memory before launch.

## Usage

```bash
# Dry-run check (no actual training)
./training/run_safe.sh --help

# LoRA fine-tune (Phase 3)
./training/run_safe.sh \
  --model Qwen/Qwen2.5-Coder-1.5B \
  --train \
  --data ./data/training \
  --batch-size 1 \
  --num-layers 8 \
  --lora-rank 8 \
  --iters 1000 \
  --adapter-path ./checkpoints/adapter_r8
```

## Colab Fallback

If local MLX training proves too slow, see `requirements-colab.txt` for the TRL/PEFT/bitsandbytes stack and upload training data to Google Drive before starting a Colab session.
