# model_cards/

HuggingFace model card templates and final model card for lsl-coder.

**Populated in:** Phase 4 (final eval + publication).

## Purpose

This directory holds the model card that will be published to HuggingFace Hub alongside the fine-tuned adapter. The template (including mandatory sections) is drafted in Phase 1 so the evaluation methodology is locked before any results exist.

## Required Sections (template — filled in Phase 4)

1. **Model Description** — what it is, what it does, architecture
2. **Intended Uses** — LSL code generation for Second Life scripting tasks
3. **Limitations** — eval is 50 prompts; functional correctness not automated; LSL version scope
4. **Eval Methodology** — 3 metrics (syntax pass rate, hallucination rate, idiomaticity); 3 passes at temperature 0.2; 50-prompt held-out set sealed before training
5. **Results** — comparison table: lsl-coder vs. Qwen base vs. GPT-4 vs. Claude on all 3 metrics
6. **Dataset Provenance** — source repos, licenses, count, dedup method, Claude synthesis version
7. **Negative Results** — configs that failed, training runs that degraded quality, documented honestly
8. **License** — MIT for the adapter; Apache 2.0 for the Qwen2.5-Coder-1.5B base

## Naming Convention

Model card file: `lsl-coder-qwen2.5-1.5b-lora.md` (Phase 4).
