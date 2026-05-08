# eval/

Evaluation harness for lsl-coder: 50-prompt held-out set, validators, runners, and aggregator.

**Fully implemented in:** Phase 1 (Plans 01-04). Baseline run committed end of Phase 1 (Plan 04).

## Directory Layout

```
eval/
├── RUBRIC.md               # Idiomaticity rubric 0-3 with worked examples (Phase 1)
├── prompts/
│   └── prompts.jsonl       # 50 held-out evaluation prompts — SEALED after Phase 1
├── validators/
│   ├── lsl_syntax.py       # lslint wrapper + regex fallback
│   ├── hallucination_detector.py
│   ├── function_list.json  # Canonical ll* function list (Phase 2 wiki scraper overwrites)
│   └── RUNBOOK.md          # Documents which validator path is active
├── runners/
│   ├── base.py             # BaseRunner ABC
│   ├── qwen_local.py       # Real Qwen2.5-Coder-1.5B runner (MPS/CPU)
│   ├── openai_runner.py    # GPT-4 runner (mock by default; --live in Phase 4)
│   └── anthropic_runner.py # Claude runner (mock by default; --live in Phase 4)
├── results/
│   └── baseline/           # run_1.jsonl, run_2.jsonl, run_3.jsonl + eval_summary.json
└── aggregator.py           # Produces eval_summary.json from per-pass JSONL records
```

## Running Evals

```bash
# Smoke test (no model weights needed)
uv run pytest -m "not slow" --tb=short

# Full eval run (loads Qwen — ~19 min on M1)
uv run pytest -m slow --tb=short
```
