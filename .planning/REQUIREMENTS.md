# Requirements: lsl-coder

**Defined:** 2026-05-08
**Core Value:** A user describes what they want a Second Life object to do, in plain English, and lsl-coder produces working LSL that compiles and uses real `ll*` functions — beating the larger general-purpose frontier models (GPT-4, Claude) on this narrow domain by virtue of curated data and disciplined evaluation.

## v1 Requirements

Requirements for the initial release (4-week milestone). Each maps to exactly one roadmap phase.

### Project Setup

- [x] **SETUP-01**: Repo is public on GitHub from day one with MIT license, `.gitignore` for ML artifacts, `README.md` placeholder
- [x] **SETUP-02**: Python 3.11 pinned via `.python-version`; `uv sync --frozen` reproduces the local environment exactly
- [x] **SETUP-03**: Local `pyproject.toml` declares pinned versions of mlx-lm, transformers, datasets, tokenizers, huggingface-hub, accelerate, anthropic, tenacity, tensorboard, ruff, pytest (no CUDA-only deps)
- [x] **SETUP-04**: Separate `requirements-colab.txt` declares the CUDA fallback stack (trl, peft, bitsandbytes) so the local resolver never sees them
- [x] **SETUP-05**: Repo skeleton exists with directories `data/`, `data_pipeline/`, `eval/`, `training/`, `model_cards/`, `checkpoints/`, plus README stubs in each
- [x] **SETUP-06**: `check_env.py` smoke test confirms MPS device available, mlx-lm imports, and prints the active dtype path on the user's machine
- [x] **SETUP-07**: `pytest` passes the harness smoke test from a clean clone

### Eval Harness

- [x] **EVAL-01**: 50-prompt held-out set committed at `eval/prompts/prompts.jsonl` with fixed schema (`id`, `prompt`, `category`, `expected_tags`, `grader_notes`); never modified after Phase 1
- [x] **EVAL-02**: LSL syntax validator at `eval/validators/lsl_syntax.py` — 4-hour spike on lslint with regex-smoke fallback; returns `ValidationResult(ok, errors, parser_used)` so the model card can cite which path ran
- [x] **EVAL-03**: Hallucinated-function detector at `eval/validators/hallucination_detector.py` validates generated function calls against `eval/validators/function_list.json` (placeholder until Phase 2 wiki scrape populates it)
- [x] **EVAL-04**: Idiomaticity grader scaffold — JSON schema for human-graded scores (0–3) with rubric documented; Jon's domain expertise is the rater
- [x] **EVAL-05**: Runner protocol at `eval/runners/base.py` — `BaseRunner` ABC with `name` and `generate(prompt) -> str`
- [x] **EVAL-06**: Qwen base runner at `eval/runners/qwen_local.py` — real, loads Qwen2.5-Coder-1.5B via transformers, runs on MPS
- [x] **EVAL-07**: GPT-4 runner at `eval/runners/openai_runner.py` — mock by default, real behind `--live` flag
- [x] **EVAL-08**: Claude runner at `eval/runners/anthropic_runner.py` — mock by default, real behind `--live` flag
- [ ] **EVAL-09**: Aggregator at `eval/aggregator.py` produces `eval/results/{run_id}/eval_summary.json` with `syntax_pass_rate`, `hallucination_rate`, `mean_idiomaticity_score` per runner
- [ ] **EVAL-10**: Qwen base baseline run on all 50 prompts is committed to `eval/results/baseline/` before Phase 2 begins
- [ ] **EVAL-11**: `data_pipeline/check_leakage.py` — hash-overlap check between training corpus and held-out eval prompts; CI-style exit code; must pass before Phase 2 synthesis begins

### Data Pipeline

- [ ] **DATA-01**: LSL Wiki scraper at `data_pipeline/scraper/wiki_scraper.py` produces `data/raw/wiki_functions.jsonl` with schema `{name, signature, description, examples, permissions, category, source_url, scraped_at, license}`; respects 1 req/sec rate limit; caches HTML
- [ ] **DATA-02**: Scraped wiki function list populates `eval/validators/function_list.json` (consumed by EVAL-03)
- [ ] **DATA-03**: License allowlist at `data_pipeline/license_check.py` — first gate; explicitly blocks GPL-2.0/3.0, AGPL, CC By-SA, CC BY-NC, and repos with no LICENSE file
- [ ] **DATA-04**: Repo miner at `data_pipeline/miner/repo_miner.py` clones 3–5 license-clean public LSL script repos; produces `data/raw/mined_scripts.jsonl` with full provenance per script
- [ ] **DATA-05**: `data/PROVENANCE.md` documents every source corpus with name, URL, license, retrieval date, and inclusion rationale
- [ ] **DATA-06**: MinHash near-deduplication runs on raw scripts at Jaccard 0.8 over 3-gram shingles; dedup statistics logged
- [ ] **DATA-07**: Corpus is partitioned into `scripts_train/` and `scripts_eval_holdout/` with a manifest; `check_leakage.py` confirms zero overlap before any synthesis
- [ ] **DATA-08**: Reverse-direction synthesizer at `data_pipeline/synthesizer/claude_caller.py` — real LSL → Claude-generated NL description; batched, checkpointed; prompt explicitly forbids modifying the LSL; cached responses keyed by script hash
- [ ] **DATA-09**: `validate_pairs.py` runs the hallucination detector on every synthesized pair; pairs with non-canonical functions are discarded
- [ ] **DATA-10**: Training-pair processor produces `data/training/train.jsonl` and `data/training/val.jsonl` in Qwen2.5 chat-template messages format; SHA-256 manifest committed to `data/MANIFEST.md`
- [ ] **DATA-11**: Final training corpus contains 3,000–5,000 (NL, LSL) pairs after all gates; if yield is below 1,500, contingency curation strategy is documented and executed
- [ ] **DATA-12**: Per-example provenance metadata is captured at ingestion time (source URL, license, retrieval timestamp, prompt template version) — never retroactively

### Training

- [ ] **TRAIN-01**: `training/config.yaml` declares LoRA hyperparameters: `r=8, lora_alpha=16`, target = all major linear layers, `max-seq-length 512`, gradient checkpointing on
- [ ] **TRAIN-02**: `training/run_safe.sh` MLX safe-launch wrapper enforces `--grad-checkpoint`, max sequence length cap, and base-model 4-bit quantization before training; gates against MLX kernel panic
- [ ] **TRAIN-03**: Rank sweep (r=4, 8, 16) runs on a 500-example subset before any full training run; winning config is documented in `training/RUNBOOK.md`
- [ ] **TRAIN-04**: Primary local training path uses `mlx_lm.lora` CLI on Apple Silicon; checkpoints written to `checkpoints/` at regular intervals
- [ ] **TRAIN-05**: Best checkpoint is selected by eval loss on `val.jsonl` and tagged
- [ ] **TRAIN-06**: Colab Pro fallback notebook at `training/colab/train_colab.ipynb` is smoke-tested on a 10-example subset during Phase 2 (not improvised in Week 3)
- [ ] **TRAIN-07**: `training/RUNBOOK.md` documents both training paths, resume-from-checkpoint, and how to switch between them
- [ ] **TRAIN-08**: TensorBoard logs of training loss are committed under `training/runs/` for reproducibility
- [ ] **TRAIN-09**: `mlx_lm.fuse` merges the LoRA adapter into a fp16 safetensors model loadable by `transformers`

### Publication

- [ ] **PUB-01**: GGUF Q4_K_M conversion via llama.cpp; resulting weights run inference on M1 / 8GB Mac with reasonable token throughput (validated, not assumed)
- [ ] **PUB-02**: Final head-to-head eval (`--live` flag activated) runs fine-tuned model vs Qwen base vs GPT-4 vs Claude on the 50-prompt graded set
- [ ] **PUB-03**: Comparison table (3 metrics × 4 models) is auto-generated from `eval_summary.json` and committed to `eval/RESULTS.md`
- [ ] **PUB-04**: Error taxonomy (syntax / hallucination / logic / idiom) is added to per-prompt eval results; negative results documented honestly
- [ ] **PUB-05**: Model card at `model_cards/README.md` includes thesis, methodology, eval table, dataset provenance, limitations, negative results, run-locally instructions; license = Apache 2.0 (matches Qwen2.5 base)
- [ ] **PUB-06**: Both fp16 adapter and GGUF Q4_K_M variants are attached to the HF Hub model repo
- [ ] **PUB-07**: HF Hub tags include `lsl`, `second-life`, `linden-scripting-language`, `code-generation`, `qwen2.5-coder`, `lora`
- [ ] **PUB-08**: Dataset card published with source licenses, generation method, size, and known biases

### Documentation

- [x] **DOC-01**: README v1 (Phase 1) contains thesis, methodology preview, honest risk section, and week 2–4 milestone checklist
- [ ] **DOC-02**: README final (Phase 4) contains actual results, comparison table, run-locally instructions, link to HF Hub model
- [ ] **DOC-03**: `docs/METHODOLOGY.md` is annotated post-hoc with what happened vs planned (negative results are part of the artifact)
- [x] **DOC-04**: `LICENSE` file (MIT) is committed at the repo root in Phase 1

## v2 Requirements

Acknowledged but deferred — not blocking the 4-week milestone.

### Differentiating Polish

- **POL-01**: CI smoke tests on GitHub Actions (macOS runner) running `uv sync` + `pytest`
- **POL-02**: Architecture diagram (Mermaid) embedded in README
- **POL-03**: Domain-expertise sidebar in README capturing Jon's 19-year SL context
- **POL-04**: NL diversity pass — 3× rephrasings of synthetic prompts after initial synthesis
- **POL-05**: Idiom-coverage heatmap (LSL functions in training data vs full API surface)
- **POL-06**: Gradio demo on HF Spaces (cut if it threatens publish deadline)

### Future Capability

- **CAP-01**: Multi-turn / agentic LSL editing
- **CAP-02**: Multi-base-model comparison (Phi-3, Llama-3.2)
- **CAP-03**: Hosted inference API
- **CAP-04**: Fine-tune at >1.5B params (would break M1/8GB inference floor — requires lifting that constraint)

## Out of Scope

Explicitly excluded. Documented to prevent scope creep.

| Feature | Reason |
|---------|--------|
| NL → LSL synthesis direction | Claude's LSL is mediocre and would poison the dataset; reverse direction (script → NL) is mandatory |
| Datasets > 50k examples | Defeats the "small + curated beats large + generic" thesis; balloons Claude API spend |
| Full fine-tune (non-LoRA) | M1/8GB inference floor + budget cap make full fine-tune unviable; LoRA is the only path |
| Base model > 1.5B params | Breaks the M1/8GB inference floor — has no audience among Second Life creators |
| OSSL / Firestorm / non-vanilla LSL dialects | Eval target stays sharp; vanilla Linden LSL only |
| In-world Second Life client/UI | Out of project scope; CLI / notebook / HF Hub model page only |
| Hosted inference API | Run-locally instructions on the model card are sufficient; hosting adds cost and ops burden |
| GPL-2.0 / AGPL / CC BY-SA / CC BY-NC training data | License-incompatible with permissive published dataset; Outworldz and verbatim wiki content are excluded |
| Repos with no LICENSE file | Default = all rights reserved; cannot legally redistribute |
| Real GPT-4 / Claude API calls in Phases 1–3 | Saves API spend on prompts that aren't graded yet; mocked until Phase 4 `--live` activation |
| Unsloth on local Apple Silicon | Unsloth requires CUDA; MLX support not shipped as of May 2026 — `mlx-lm` is the local tool |

## Traceability

Mapping requirements to roadmap phases. Status updated during execution.

| Requirement | Phase | Status |
|-------------|-------|--------|
| SETUP-01 | Phase 1: Scaffold + Eval Harness | Complete |
| SETUP-02 | Phase 1: Scaffold + Eval Harness | Complete |
| SETUP-03 | Phase 1: Scaffold + Eval Harness | Complete |
| SETUP-04 | Phase 1: Scaffold + Eval Harness | Complete |
| SETUP-05 | Phase 1: Scaffold + Eval Harness | Complete |
| SETUP-06 | Phase 1: Scaffold + Eval Harness | Complete |
| SETUP-07 | Phase 1: Scaffold + Eval Harness | Complete |
| EVAL-01 | Phase 1: Scaffold + Eval Harness | Complete |
| EVAL-02 | Phase 1: Scaffold + Eval Harness | Complete |
| EVAL-03 | Phase 1: Scaffold + Eval Harness | Complete |
| EVAL-04 | Phase 1: Scaffold + Eval Harness | Complete |
| EVAL-05 | Phase 1: Scaffold + Eval Harness | Complete |
| EVAL-06 | Phase 1: Scaffold + Eval Harness | Complete |
| EVAL-07 | Phase 1: Scaffold + Eval Harness | Complete |
| EVAL-08 | Phase 1: Scaffold + Eval Harness | Complete |
| EVAL-09 | Phase 1: Scaffold + Eval Harness | Pending |
| EVAL-10 | Phase 1: Scaffold + Eval Harness | Pending |
| EVAL-11 | Phase 1: Scaffold + Eval Harness | Pending |
| DOC-01 | Phase 1: Scaffold + Eval Harness | Complete |
| DOC-04 | Phase 1: Scaffold + Eval Harness | Complete |
| DATA-01 | Phase 2: Data Pipeline | Pending |
| DATA-02 | Phase 2: Data Pipeline | Pending |
| DATA-03 | Phase 2: Data Pipeline | Pending |
| DATA-04 | Phase 2: Data Pipeline | Pending |
| DATA-05 | Phase 2: Data Pipeline | Pending |
| DATA-06 | Phase 2: Data Pipeline | Pending |
| DATA-07 | Phase 2: Data Pipeline | Pending |
| DATA-08 | Phase 2: Data Pipeline | Pending |
| DATA-09 | Phase 2: Data Pipeline | Pending |
| DATA-10 | Phase 2: Data Pipeline | Pending |
| DATA-11 | Phase 2: Data Pipeline | Pending |
| DATA-12 | Phase 2: Data Pipeline | Pending |
| TRAIN-06 | Phase 2: Data Pipeline | Pending |
| TRAIN-01 | Phase 3: Training Run | Pending |
| TRAIN-02 | Phase 3: Training Run | Pending |
| TRAIN-03 | Phase 3: Training Run | Pending |
| TRAIN-04 | Phase 3: Training Run | Pending |
| TRAIN-05 | Phase 3: Training Run | Pending |
| TRAIN-07 | Phase 3: Training Run | Pending |
| TRAIN-08 | Phase 3: Training Run | Pending |
| TRAIN-09 | Phase 3: Training Run | Pending |
| PUB-01 | Phase 3: Training Run | Pending |
| PUB-02 | Phase 4: Final Eval + Publication | Pending |
| PUB-03 | Phase 4: Final Eval + Publication | Pending |
| PUB-04 | Phase 4: Final Eval + Publication | Pending |
| PUB-05 | Phase 4: Final Eval + Publication | Pending |
| PUB-06 | Phase 4: Final Eval + Publication | Pending |
| PUB-07 | Phase 4: Final Eval + Publication | Pending |
| PUB-08 | Phase 4: Final Eval + Publication | Pending |
| DOC-02 | Phase 4: Final Eval + Publication | Pending |
| DOC-03 | Phase 4: Final Eval + Publication | Pending |

**Coverage:**
- v1 requirements: 51 total (SETUP×7 + EVAL×11 + DATA×12 + TRAIN×9 + PUB×8 + DOC×4)
- Mapped to phases: 51
- Unmapped: 0 ✓

**Note on count:** REQUIREMENTS.md contains 51 v1 requirements. The planning brief cited 47; the discrepancy is that all 51 are accounted for and mapped above. No orphans.

---
*Requirements defined: 2026-05-08*
*Last updated: 2026-05-08 — traceability populated by gsd-roadmapper*
