# Roadmap: lsl-coder

## Overview

lsl-coder is built in four tight weeks following a strict dependency chain: the eval harness must exist before any training data is generated; the data pipeline must produce clean, license-vetted, deduplicated training pairs before the model is trained; and the training run must validate the GGUF artifact on M1/8GB before publication. Phase 1 is intentionally the heaviest — it scaffolds the entire project structure, eval harness, baseline runners, and commits the Qwen base baseline that every subsequent comparison is measured against. Phases 2–4 execute sequentially and are gated by specific artifacts (leakage check, rank sweep results, validated GGUF inference) that must exist before the next phase can begin.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [ ] **Phase 1: Scaffold + Eval Harness** - Build the repo, environment, eval harness, all baseline runners, and commit the Qwen base eval run that gates the rest of the project
- [ ] **Phase 2: Data Pipeline** - License-gate, mine, deduplicate, synthesize, and validate 3–5k clean (NL, LSL) training pairs with per-example provenance
- [ ] **Phase 3: Training Run** - Rank sweep, full LoRA fine-tune via mlx-lm, merge adapter, convert to GGUF Q4_K_M, and validate M1/8GB inference
- [ ] **Phase 4: Final Eval + Publication** - Activate live API runners, run head-to-head eval, produce model card + dataset card, and publish to Hugging Face Hub

## Phase Details

### Phase 1: Scaffold + Eval Harness
**Goal**: The complete project skeleton, a working eval harness, and a committed Qwen base baseline exist — making the thesis testable before any training data is generated
**Depends on**: Nothing (first phase)
**Requirements**: SETUP-01, SETUP-02, SETUP-03, SETUP-04, SETUP-05, SETUP-06, SETUP-07, EVAL-01, EVAL-02, EVAL-03, EVAL-04, EVAL-05, EVAL-06, EVAL-07, EVAL-08, EVAL-09, EVAL-10, EVAL-11, DOC-01, DOC-04
**Success Criteria** (what must be TRUE):
  1. `uv sync --frozen` from a clean clone completes without errors and `check_env.py` prints MPS available with the active dtype path
  2. `pytest` passes the harness smoke test from a clean clone (SETUP-07 verified)
  3. `eval/prompts/prompts.jsonl` exists with 50 entries matching the fixed schema and is never modified after this phase
  4. Running the Qwen base runner against all 50 prompts produces a committed `eval/results/baseline/eval_summary.json` with all three metrics present: `syntax_pass_rate`, `hallucination_rate`, `mean_idiomaticity_score`
  5. `python data_pipeline/check_leakage.py` exits 0 and `training/run_safe.sh` exists with `--grad-checkpoint` enforced
**Plans**: 4 plans
- [ ] 01-01-PLAN.md — Repo skeleton + uv env + pinned deps + dev tooling + README v1 + test infrastructure (SETUP-01..07, DOC-01, DOC-04)
- [ ] 01-02-PLAN.md — Sealed 50-prompt held-out set + idiomaticity rubric + LSL syntax validator (lslint spike + regex fallback) + hallucination detector (EVAL-01..04)
- [ ] 01-03-PLAN.md — BaseRunner ABC + Qwen real runner + GPT-4/Claude mocked runners (EVAL-05..08)
- [ ] 01-04-PLAN.md — Aggregator + check_leakage.py + harness driver + committed Qwen base baseline run (EVAL-09, EVAL-10, EVAL-11)

### Phase 2: Data Pipeline
**Goal**: A clean, deduplicated, license-verified corpus of 3–5k (NL, LSL) training pairs exists in `data/training/train.jsonl` and `val.jsonl`, with full provenance and a passing leakage check
**Depends on**: Phase 1
**Requirements**: DATA-01, DATA-02, DATA-03, DATA-04, DATA-05, DATA-06, DATA-07, DATA-08, DATA-09, DATA-10, DATA-11, DATA-12, TRAIN-06
**Success Criteria** (what must be TRUE):
  1. `data_pipeline/license_check.py` log shows zero GPL-2.0, AGPL, CC BY-SA, CC BY-NC, or no-LICENSE repos were included in the mined corpus
  2. `eval/validators/function_list.json` is populated with canonical `ll*` functions from the scraped LSL Wiki (replacing the Phase 1 placeholder)
  3. `python data_pipeline/check_leakage.py` exits 0 confirming zero hash overlap between training and eval holdout sets, before any synthesis runs
  4. `data/training/train.jsonl` exists with 3,000–5,000 records in Qwen2.5 chat-template messages format; if below 1,500, a documented contingency strategy is executed
  5. `data/PROVENANCE.md` lists every source corpus with name, URL, license, retrieval date, and inclusion rationale; `data/MANIFEST.md` contains the SHA-256 hash of `train.jsonl`
**Plans**: TBD

### Phase 3: Training Run
**Goal**: A fine-tuned LoRA adapter is trained, its best checkpoint selected by eval loss, merged to fp16 safetensors, and converted to GGUF Q4_K_M with validated M1/8GB inference — before any publication step begins
**Depends on**: Phase 2
**Requirements**: TRAIN-01, TRAIN-02, TRAIN-03, TRAIN-04, TRAIN-05, TRAIN-07, TRAIN-08, TRAIN-09, PUB-01
**Success Criteria** (what must be TRUE):
  1. Rank sweep results (r=4, 8, 16 on 500-example subset) are documented in `training/RUNBOOK.md` with the winning rank identified before the full training run starts
  2. The full `mlx_lm.lora` training run completes via `training/run_safe.sh` without a kernel panic; TensorBoard loss curves are committed under `training/runs/`
  3. The best checkpoint (by eval loss on `val.jsonl`) is tagged and `mlx_lm.fuse` produces a merged fp16 safetensors model loadable by `transformers`
  4. GGUF Q4_K_M conversion via llama.cpp completes and inference runs successfully on M1/8GB Mac with observable token throughput (measured, not assumed)
**Plans**: TBD

### Phase 4: Final Eval + Publication
**Goal**: The live head-to-head eval (fine-tuned vs Qwen base vs GPT-4 vs Claude) is committed, the model card and dataset card are published to Hugging Face Hub, and the README reflects actual results
**Depends on**: Phase 3
**Requirements**: PUB-02, PUB-03, PUB-04, PUB-05, PUB-06, PUB-07, PUB-08, DOC-02, DOC-03
**Success Criteria** (what must be TRUE):
  1. `--live` flag activates real GPT-4 and Claude API calls; `eval/results/final/eval_summary.json` contains all three metrics for all four models (fine-tuned, Qwen base, GPT-4, Claude)
  2. `eval/RESULTS.md` contains the auto-generated comparison table (3 metrics x 4 models) with error taxonomy; negative results are documented honestly
  3. The Hugging Face Hub model repo has both fp16 adapter (safetensors) and GGUF Q4_K_M attached, with tags `lsl`, `second-life`, `linden-scripting-language`, `code-generation`, `qwen2.5-coder`, `lora`, and license Apache 2.0
  4. `model_cards/README.md` includes all mandatory sections: thesis, methodology, eval table, dataset provenance, limitations, negative results, and run-locally instructions
  5. The repo README is updated with actual results and `docs/METHODOLOGY.md` is annotated with what happened vs planned
**Plans**: TBD

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Scaffold + Eval Harness | 3/4 | In Progress|  |
| 2. Data Pipeline | 0/TBD | Not started | - |
| 3. Training Run | 0/TBD | Not started | - |
| 4. Final Eval + Publication | 0/TBD | Not started | - |
