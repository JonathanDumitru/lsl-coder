# lsl-coder: A Domain-Specialist LSL Code Model

> **Week 1 scaffold — results publishing in Week 4 (approximately June 2026).**
> This repo is built publicly from day 1 as a documented methodology artifact.

## What This Is

lsl-coder fine-tunes a small (1.5B parameter) code model on Linden Scripting Language (LSL) — the proprietary scripting language used in Second Life — with the thesis that a domain-specialist model trained on curated, idiomatic LSL can outperform large general-purpose models on this narrow task. The moat is 19 years of hands-on LSL domain expertise used to source, filter, and grade the training data.

The model is not trying to be a general code model. It is trying to be the best LSL code model.

## Why It Should Work

The methodology follows an eval-first discipline:

1. A 50-prompt held-out evaluation set is sealed before any training data is generated (no contamination by construction).
2. Training data uses reverse-direction synthesis: real idiomatic LSL scripts are described in natural language by Claude, producing NL-to-LSL pairs grounded in authentic, community-written code — not AI-generated LSL.
3. The fine-tune target is Qwen2.5-Coder-1.5B (base, not instruct) via LoRA on Apple Silicon (mlx-lm), with a Colab Pro fallback.
4. Evaluation covers three metrics: syntax pass rate (automated via lslint), hallucination rate (automated function-list check), and idiomaticity (human rubric, 0-3 scale).

This combination — curated data from a domain expert, eval-first design, and transparent methodology — is the argument for why a 1.5B specialist beats a 70B generalist on this narrow task.

## Honest Risks

- LSL public corpus under permissive licenses may be smaller than expected (GPL-2.0 exclusion removes major candidates)
- Functional correctness (compiles and runs in-world in Second Life) is not automated in v1; it is sampled manually
- Timeline is 4 weeks; scope is fixed, not flexible
- The fine-tuned model may not outperform the base model if training data quality is poor — negative results will be documented

## Current Status

| Week | Deliverable | Status |
|------|-------------|--------|
| 1 (current) | Scaffold + eval harness + Qwen base baseline | In progress |
| 2 | Data pipeline (scrape + mine + synthesize ~3-5k pairs) | Pending |
| 3 | LoRA fine-tune (mlx-lm local + Colab fallback) | Pending |
| 4 | Final eval + HF Hub publication | Pending |

**Qwen2.5-Coder-1.5B baseline (no fine-tuning):**
*To be committed end of Week 1*

- Syntax pass rate: [TBD]%
- Hallucination rate: [TBD]%
- Idiomaticity score: pending human grading (Week 4)

## Methodology

The evaluation set is sealed before training begins. 50 prompts spanning 10 LSL task categories (5 prompts each: chat listeners, HUD attachments, vehicle physics, particle systems, HTTP requests, sensors, listen filters, text display, inventory givers, timer state machines) are held out and never seen during training.

Each eval run uses 3 passes at temperature 0.2, reporting mean and spread (max-min) per metric. This variance reporting keeps the methodology honest — a single-pass number is misleading for stochastic generation.

Comparison models: Qwen2.5-Coder-1.5B base (real, local), GPT-4 (mocked in Phases 1-3, real in Phase 4), Claude (mocked in Phases 1-3, real in Phase 4).

The idiomaticity rubric (0-3 scale, 4 anchors) is committed in `eval/RUBRIC.md` before any grading runs. One worked example per anchor calibrates the rater.

## Run Locally

*Instructions will be added after HF Hub publication in Week 4.*

## License

MIT — see LICENSE file.

Qwen2.5-Coder-1.5B base model: Apache 2.0 (Qwen license).
