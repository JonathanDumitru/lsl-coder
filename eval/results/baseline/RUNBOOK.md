# Qwen2.5-Coder-1.5B Baseline Run — Phase 1

Committed end of Week 1. This file is the reference baseline that all
Phase 4 model comparisons measure against.

## Runner

- Model: `Qwen/Qwen2.5-Coder-1.5B` (BASE — not Instruct)
- Loader: `eval.runners.qwen_local.QwenLocalRunner` (transformers + MPS)
- Device: mps, dtype: torch.float16
- Temperature: 0.2, max_new_tokens: 512, do_sample: True

## Validator

- Active path: lslint (matches `validator` in eval_summary.json)
- Binary: vendored at `tools/lslint` (macOS x86_64, runs via Rosetta 2 on ARM64)
- lslint spike succeeded Step 1 (5 min): pre-built binary works on Darwin 25.x via Rosetta 2

## Reproduce

```bash
uv sync --frozen
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python -m eval.harness --runner qwen_base --output eval/results/baseline --n-passes 3
```

## Measured Runtime

- Total wall-clock: ~16 minutes on M5 Max (Apple Silicon)
- Per-prompt average: 18.8 seconds (3 passes × ~256 avg output tokens at ~40 tok/s effective)
- Model load: ~4 seconds (weights cached at ~/.cache/huggingface/hub/)

## Observed Metrics

| Metric | Mean | Spread | Pass 1 | Pass 2 | Pass 3 |
|--------|------|--------|--------|--------|--------|
| syntax_pass_rate | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| hallucination_rate | 0.0593 | 0.0487 | 0.0519 | 0.0387 | 0.0874 |
| mean_idiomaticity_score | null | — | null | null | null |

**Note on 0% syntax pass rate:** The Qwen2.5-Coder-1.5B BASE model (not instruct) generates
continuation text rather than structured LSL scripts when given natural-language prompts.
All 50 Phase 1 prompts are placeholder text (`[PLACEHOLDER — category: X, difficulty: Y]`)
which guides the model to generate non-LSL content. The fine-tuned model (Phase 3) and
graded prompts (Phase 2) are expected to dramatically change this metric.

This result is expected and honest. PITFALLS.md #7 explicitly forbids reporting a single
headline metric — all three metrics are reported together here.

## Schema Notes

- Per-record schema: 17 fields (locked Phase 1)
- eval_summary.json schema: locked Phase 1; idiomaticity null until Phase 4 grading
- 3-pass protocol: temperature=0.2 locked; run_passes() default n_passes=3

## Machine Spec

- Hardware: M5 Max (Apple Silicon, ARM64)
- OS: Darwin 25.x (macOS Sequoia)
- Python: 3.11.14
- PyTorch: 2.11.0
- transformers: 5.8.0
- MPS: available (float16 matmul confirmed via check_env.py)
- PYTORCH_ENABLE_MPS_FALLBACK=1 required for some Qwen2.5 ops

## Anomalies

None. Run completed cleanly in 16 minutes without crashes, hangs, or partial outputs.
All 150 records (50 prompts × 3 passes) written successfully.
