# Project Research Summary

**Project:** lsl-coder
**Domain:** Domain-specific LLM fine-tuning — small code model (1.5B params), Apple Silicon, niche scripting language (LSL / Second Life)
**Researched:** 2026-05-08
**Confidence:** HIGH

## Executive Summary

lsl-coder is a LoRA fine-tune of Qwen2.5-Coder-1.5B targeting LSL (Linden Scripting Language), built as a portfolio project with the explicit thesis that a small, curated-data specialist beats large generalist models on this narrow domain. The project starts from zero training data — scraping, mining, and synthesizing the dataset is itself a primary deliverable. Research across all four areas confirms the approach is sound and the 4-week timeline is achievable, with one hard assumption already corrected before implementation began: the original plan's "Unsloth + MLX" pairing is impossible — Unsloth is CUDA-only and will fail at runtime on Apple Silicon. The correct primary training tool is Apple's own `mlx-lm` (v0.31.3), with TRL+PEFT on Colab Pro as the explicit fallback. PROJECT.md has been updated to reflect this; the roadmap must not reference Unsloth as the local training tool.

The pipeline follows a strict eval-first ordering that research confirms is non-negotiable for the thesis to be credible: the 50-prompt eval harness, syntax validator, hallucination detector, and baseline runners must all exist and produce a Qwen base score before a single training pair is generated. Architecture research established the canonical JSONL data flow (raw corpus → processed pairs → SFT-ready train/val splits in Qwen2.5 chat-template format) and the component boundaries that allow each pipeline stage to be independently re-runnable — critical because scraping is rate-limited and NL synthesis burns API budget. The mock→live runner pattern keeps API costs near zero in Phases 1–3 and activates real comparisons only in the final eval.

Two license tensions surfaced in research that the roadmap must treat as first-class concerns rather than footnotes. First, the LSL Wiki carries a CC BY-SA 3.0 (ShareAlike) license; any derivative dataset must also be ShareAlike, which conflicts with publishing training data under a permissive license. Practical mitigation: use wiki content only for the factual function list (not creative expression), never publish verbatim wiki text, and document attribution in PROVENANCE.md. Second, Outworldz/LSL-Scripts — the most prominent candidate corpus — is GPL-2.0. GPL scripts cannot be included in a training dataset published under MIT or Apache 2.0. The miner's license allowlist must exclude GPL, and a replacement corpus or manual curation is needed. These are not theoretical risks; they determine what can be shipped to HuggingFace Hub.

## Key Findings

### Recommended Stack

The local training stack is a clean split from the Colab fallback and the two must be kept strictly separated. `mlx-lm` (Apple's own framework, Metal-native) is the only viable on-device LoRA training tool for Apple Silicon as of May 2026; every alternative (Unsloth, Axolotl, LLaMA-Factory, bitsandbytes QLoRA) either hard-requires CUDA or has broken/experimental MPS support. The HuggingFace ecosystem (transformers, datasets, tokenizers, huggingface-hub) is used for data processing, evaluation inference, and Hub publication — but NOT for training on the local machine. The Colab fallback uses TRL `SFTTrainer` + PEFT `LoraConfig`, which are architecturally compatible with mlx-lm because LoRA adapters trained with mlx-lm can be fused and exported to standard safetensors format via `mlx_lm.fuse`, making the Hub upload path identical regardless of which training path was used.

**Core technologies (local env — pyproject.toml):**
- `mlx-lm==0.31.3`: LoRA training on Apple Silicon — only production-ready local option
- `transformers==5.8.0`: inference, eval, Hub upload
- `datasets==4.8.5`: JSONL loading and processing throughout pipeline
- `tokenizers==0.23.1`: Qwen2.5 BPE tokenizer
- `huggingface-hub==1.14.0`: model card publish, Hub push
- `accelerate==1.13.0`: device routing for inference/eval PyTorch code
- `anthropic>=0.28.0` + `tenacity`: reverse-direction synthesis pipeline
- `tensorboard>=2.15.0`: training loss curves (zero-account, local-only)
- Python 3.11 pinned via `.python-version`; uv for env + lockfile

**Colab-only (requirements-colab.txt, never in pyproject.toml):**
- `trl==1.3.0`, `peft==0.19.1`, `bitsandbytes`: CUDA LoRA training path
- `unsloth[colab-new]`: optional 2x speed on Colab NVIDIA GPUs only

**Tooling:**
- `lslint` (Makopo/lslint): 4-hour spike for syntax validation; regex fallback if install fails
- `ruff`: lint + format; replaces black + flake8
- `uv`: virtualenv + lockfile (`uv sync --frozen` for exact reproduction)

**Do not use locally:** Unsloth, Axolotl, LLaMA-Factory, bitsandbytes, PyTorch nightly, bfloat16 on MPS, `torch.compile` on MPS, DeepSpeed/FSDP.

### Expected Features

Research confirms the feature list in PROJECT.md is correctly scoped. Key clarifications and flags from FEATURES.md:

**Must have (v1 — all required for portfolio credibility):**
- Thesis-driven README with results table (the primary hiring-manager artifact)
- 50-prompt held-out eval set with fixed schema — created in Phase 1, never modified
- LSL syntax validator (lslint spike + regex fallback) + hallucinated-function detector
- Baseline runners: Qwen base (real/local), GPT-4 (mock→live), Claude (mock→live)
- LSL Wiki scrape → structured JSONL function list (feeds hallucination detector)
- Repo mining from license-clean sources + reverse-direction synthesis (3–5k pairs)
- Per-example provenance metadata in every JSONL record (required for dataset card)
- Dataset deduplication (MinHash near-dedup, Jaccard 0.8 threshold, 3-gram shingles)
- LoRA fine-tune via `mlx_lm.lora` (local) with Colab fallback documented
- GGUF Q4_K_M quantization — required for M1/8GB inference, non-negotiable
- Final head-to-head eval: syntax pass rate + hallucination rate + idiomaticity score
- Model card on HF Hub: eval table, license provenance, limitations, negative results
- `training/RUNBOOK.md` covering both training paths

**Should have (P2 — ship if it does not threaten Week 4 deadline):**
- CI smoke tests on GitHub Actions (macOS runner)
- Tensorboard experiment logging with training loss curves
- Domain expertise section in README (Jon's 19-year SL context is a unique moat)
- Architecture diagram (Mermaid) in README
- Error taxonomy in eval results (syntax vs hallucination vs logic)
- NL diversity pass (3x rephrasings of synthetic prompts after initial synthesis)
- Idiom-coverage heatmap (LSL functions in training data vs full API surface)

**Defer to v2+:**
- Gradio demo on HF Spaces (cut if it threatens publish deadline)
- Multi-turn chat / agentic LSL editing
- Multi-base model comparison (Phi-3, Llama-3.2)
- Hosted inference API

**Anti-features — explicitly reject:**
- NL→LSL synthesis direction (Claude's LSL is mediocre; poisons the dataset)
- >50k examples (defeats the thesis; balloons Claude API cost)
- Full fine-tune instead of LoRA
- Base model >1.5B params (breaks M1/8GB inference floor)

### Architecture Approach

The architecture is a strictly layered pipeline with file-based contracts between components: raw corpus JSONL → processed training pairs JSONL → SFT-ready train/val JSONL (Qwen2.5 chat-template messages format) → LoRA adapter checkpoint → HF Hub. Each stage reads its input file and writes its output file; stages are independently re-runnable. The eval harness is a first-class layer, not a training afterthought — its directory (`eval/`) is a peer to `data_pipeline/` and `training/`, and it is scaffolded and exercised before any training data exists.

**Major components:**
1. `data_pipeline/` — Four subcomponents with clear I/O contracts: scraper (LSL Wiki → raw corpus), miner (license-clean repos → raw corpus), synthesizer (real LSL → Claude NL → training pairs), processor (dedupe, filter, train/val split)
2. `eval/` — Built first: prompts (50 fixed NL prompts, never modified after Phase 1), validators (lslint wrapper + hallucination detector), runners (Qwen base real; GPT-4/Claude mock→live), aggregator (produces `eval_summary.json`)
3. `training/` — Reads `data/training/train.jsonl`; writes `checkpoints/`; no knowledge of eval
4. `model_cards/` — Publication boundary; reads `checkpoints/` + `eval/results/`; owns all HF Hub interaction
5. `data/` — Artifact storage only; three subdirectories: `raw/`, `processed/`, `training/`

**Key JSONL schemas confirmed:**
- `raw_corpus.jsonl`: `{id, source_type, source_url, content, function_name, scraped_at, license}`
- `training_pairs.jsonl`: `{id, nl_prompt, lsl_completion, source_script_id, synthesis_model, synthesized_at, token_count_nl, token_count_lsl}`
- `train.jsonl` / `val.jsonl`: Qwen2.5 chat-template messages array format (required by mlx-lm and SFTTrainer)
- `eval/results/*.jsonl`: per-model x prompt records with `syntax_valid`, `hallucinated_functions`, `expected_tags_present/missing`, `idiomaticity_score`
- `eval_summary.json`: aggregate per model with `syntax_pass_rate`, `hallucination_rate`, `mean_idiomaticity_score`

**Publish format:** GGUF Q4_K_M is the primary release artifact for M1/8GB inference. Full fp16 adapter weights also uploaded. Conversion path: `mlx_lm.fuse` → safetensors → `llama.cpp` convert → GGUF Q4_K_M. Both formats attached to the HF Hub model repo.

### Critical Pitfalls

Research surfaced 10 pitfalls; the most consequential:

1. **Eval set contamination** — If the same scripts seed both training pairs and eval prompt inspiration, scores are inflated by memorization. Partition the raw corpus into `scripts_train/` and `scripts_eval_holdout/` before any generation. Enforce with `check_leakage.py` (hash-overlap check) that must pass before Phase 2 begins.

2. **CC BY-SA ShareAlike on LSL Wiki content** — LSL Wiki is CC BY-SA 3.0. Any published dataset containing verbatim wiki content must also be ShareAlike — incompatible with permissive licensing. Use wiki content only for the factual function list; never publish wiki text verbatim; document attribution in PROVENANCE.md.

3. **GPL-2.0 on Outworldz/LSL-Scripts** — The most prominent candidate corpus is GPL-2.0. GPL scripts in a dataset published under Apache 2.0 or MIT is a violation. The miner's allowlist must explicitly block GPL, AGPL, CC BY-SA, CC BY-NC, and repos with no LICENSE file. This may significantly reduce available training data.

4. **MLX memory spike / kernel panic** — MLX unified memory can grow unboundedly during LoRA training, causing a macOS kernel panic (hard reboot, no checkpoint saved). Required from first run: `--grad-checkpoint`, `--max-seq-length 512`, batch size starting at 1, base model 4-bit quantized before training. Scaffold `training/run_safe.sh` in Phase 1.

5. **LoRA rank overfitting on 3–5k examples** — High rank (r=64+) at this dataset size produces adapters that hurt the base model. Start at `r=8, lora_alpha=16`. Run rank sweep (r=4, 8, 16) on a 500-example subset before the full training run.

6. **Synthetic data poisoning from Claude LSL hallucinations** — Claude occasionally replaces valid but unfamiliar LSL functions with hallucinated variants during NL description generation. Synthesis prompt must prohibit modifying the LSL. Run `validate_pairs.py` as the final step of the synthesis pipeline; discard pairs with non-canonical functions.

7. **Eval metric conflation** — Syntax pass rate alone is misleading. Three metrics required from Phase 1: syntax pass rate (automated), hallucination rate (automated), idiomaticity score (human-graded, Jon's domain expertise makes this tractable for 50 prompts).

## Implications for Roadmap

The 4-week phase structure maps directly to the build-order constraint: eval harness gates training; training gates final eval. The license risk on data sources makes Phase 2 more complex than a straightforward scrape-and-mine — the allowlist filter must run before any scripts are downloaded.

### Phase 1: Scaffold, Eval Harness, and Environment (Week 1)

**Rationale:** The eval harness is a hard prerequisite for everything else. Running Qwen base on the 50-prompt set produces the baseline that makes the thesis testable. No Phase 2 work begins until `check_leakage.py` and all three eval metrics are confirmed operational.

**Delivers:**
- Git repo, MIT license, thesis-driven README v1 with placeholder results
- uv environment, `pyproject.toml` (mlx-lm path), `requirements-colab.txt` (TRL/PEFT path), `.python-version`
- Repo skeleton: `data/`, `data_pipeline/`, `eval/`, `training/`, `model_cards/`, `checkpoints/`
- 50-prompt held-out eval set (`eval/prompts/prompts.jsonl`) — fixed schema, never modified after this phase
- `eval/validators/lslint_wrapper.py` (4-hour spike; regex fallback) + placeholder `function_list.json`
- `eval/validators/hallucination_detector.py` (wired, uses placeholder function list)
- `eval/runners/`: Qwen base (real/local), GPT-4 (mock), Claude (mock)
- `eval/aggregator.py` — produces 3-metric summary (syntax pass rate, hallucination rate, idiomaticity)
- Qwen base eval run on all 50 prompts → baseline `eval_summary.json` committed
- `data_pipeline/check_leakage.py` — hash-overlap check; must pass before Phase 2
- `data_pipeline/license_check.py` — allowlist filter scaffold
- `training/run_safe.sh` — MLX safe training wrapper with required flags
- `check_env.py` — MPS dtype probe + smoke tests
- `data/splits/manifest.jsonl` schema + corpus partition plan (train vs eval holdout)

**Avoids:** Eval contamination (manifest schema in place before data generated); bfloat16 MPS failures (dtype probe); Unsloth on macOS (pyproject.toml specifies mlx-lm).

**Research flag:** Standard patterns — well-documented setup. No additional research phase needed.

### Phase 2: Data Pipeline (Week 2)

**Rationale:** Data acquisition is prerequisite for training and is itself a multi-step pipeline with rate limits and API budget constraints. Near-deduplication must run before NL synthesis to avoid burning Claude API budget on near-duplicate scripts. License filtering is the first gate — before any scripts are downloaded.

**Delivers:**
- `data_pipeline/scraper/wiki_scraper.py` — full LSL function reference scrape → `data/raw/raw_corpus.jsonl` (wiki_function records); updates `eval/validators/function_list.json` with canonical ll* list
- `data_pipeline/miner/`: `license_check.py` allowlist runs first; `repo_miner.py` clones and extracts .lsl files; `data/PROVENANCE.md` with one row per source
- MinHash near-dedup on raw scripts (Jaccard 0.8, 3-gram) via `text-dedup`; stats logged
- Script corpus partitioned: `scripts_train/` vs `scripts_eval_holdout/`; `check_leakage.py` passes before any synthesis begins
- `data_pipeline/synthesizer/claude_caller.py` — batched (50 scripts/batch), checkpointed after each batch; prompt explicitly prohibits Claude from modifying LSL
- `validate_pairs.py` — hallucination detector runs on every training pair; target <2% rejection rate
- `data_pipeline/processor/` — length filter, exact-hash dedup, train/val split → `data/training/train.jsonl` + `val.jsonl` in Qwen2.5 chat-template messages format
- SHA-256 manifest of `train.jsonl` committed to `data/MANIFEST.md`
- Target: 3–5k (NL, LSL) pairs in train split

**License gate (hard requirement):** The miner's allowlist must explicitly block GPL-2.0 (including Outworldz/LSL-Scripts), AGPL, CC BY-SA, CC BY-NC, and repos with no LICENSE file. If the resulting corpus is too small, document the gap and use manual curation or alternative sources — do not include GPL or ShareAlike content in the published dataset.

**Avoids:** License violations (license_check.py first gate); eval contamination (leakage check before synthesis); synthetic data poisoning (validate_pairs.py as final pipeline step); dataset inflation from near-duplicates (dedup before synthesis).

**Research flag:** License landscape for public LSL repos may be hostile to permissive use. If `license_check.py` rejects most of the candidate corpus, an alternative data acquisition strategy (manual curation, different platforms) needs to be scoped as a Week 2 contingency.

### Phase 3: Training Run (Week 3)

**Rationale:** Training is gated on Phase 2 completing `train.jsonl`. The rank sweep on a 500-example subset must run before the full training run to avoid overfitting. MLX memory safety measures are non-negotiable from the first run.

**Delivers:**
- `training/config.yaml` — LoRA hyperparameters: `r=8`, `lora_alpha=16`, all major linear layers, `max-seq-length 512`, `--grad-checkpoint` enabled
- Rank sweep (r=4, 8, 16) on 500-example subset; winning config documented
- `training/mlx_train.py` (or direct CLI: `mlx_lm.lora`) — primary training path; uses `run_safe.sh`
- Checkpoints saved at regular intervals; best checkpoint by eval loss on `val.jsonl`
- `training/colab/train_colab.ipynb` — Colab Pro fallback notebook validated
- `training/RUNBOOK.md` — covers both paths, resume-from-checkpoint instructions
- Fine-tuned LoRA adapter checkpoint loadable by eval harness
- `mlx_lm.fuse` → safetensors merged model
- GGUF Q4_K_M conversion via llama.cpp; inference test on M1/8GB confirmed

**Avoids:** MLX kernel panic (`run_safe.sh` enforces all mitigations); LoRA overfitting (rank sweep before full run); bfloat16 issues (mlx-lm manages dtype internally).

**Research flag:** Colab fallback must be smoke-tested during Phase 2 (not improvised in Week 3). If MLX training hits unresolvable memory or speed limits despite mitigations, document the switch as a methodology note.

### Phase 4: Final Eval and Publication (Week 4)

**Rationale:** All Phase 1–3 artifacts converge here. The `--live` flag activates real GPT-4 and Claude API calls for authoritative comparison. Eval results feed directly into the model card.

**Delivers:**
- `eval/runners/finetuned_runner.py` — loads LoRA adapter on Qwen base; runs all 50 prompts
- Live GPT-4 and Claude runners activated (`--live` flag)
- Full head-to-head eval: fine-tuned vs Qwen base vs GPT-4 vs Claude → final `eval_summary.json`
- Comparison table (3 metrics x 4 models) committed to repo
- Error taxonomy: failure type added to results JSONL; negative results documented
- Model card (`model_cards/README.md`): thesis, methodology, eval table, dataset provenance, limitations, negative results, run-locally instructions; license Apache 2.0 (matches Qwen2.5 base)
- Dataset card: source licenses, generation method, size, known biases
- HF Hub tags: `lsl`, `second-life`, `linden-scripting-language`, `code-generation`, `qwen2.5-coder`, `lora`
- fp16 adapter (safetensors) + GGUF Q4_K_M both attached to HF Hub model repo
- README updated with actual results; `docs/METHODOLOGY.md` annotated with what happened vs planned

**Avoids:** Overclaiming — hedged language with exact methodology citation; mandatory model card sections (Limitations, Eval Methodology, Provenance, Negative Results) templated in Phase 1.

**Research flag:** Standard patterns for HF Hub publication. Gradio demo on HF Spaces is P3 — attempt only if all P1/P2 items are complete with time remaining.

### Phase Ordering Rationale

- Eval-first is enforced structurally: Phase 1 produces the baseline eval run before any data generation begins.
- License filtering is the first gate in Phase 2 mining, not a cleanup step — GPL-2.0 coverage may reshape available training data.
- Near-dedup runs before NL synthesis in Phase 2 to avoid burning Claude API budget on duplicate content.
- The rank sweep in Phase 3 runs on a subset before the full training run, not after.
- GGUF conversion is a Phase 3 deliverable to ensure M1/8GB inference is validated before publication.
- Mock→live runner pattern keeps API costs near zero through Phase 3; `--live` activates only in Phase 4's final eval.

### Research Flags

**Needs attention during planning / implementation:**
- **Phase 2 (data pipeline):** License landscape for public LSL repos is a known risk. If the miner's allowlist rejects the majority of candidates, a contingency data strategy must be ready: manual curation, smaller-but-clean dataset with documented scope limitations.
- **Phase 2 (wiki scraping):** CC BY-SA applies. The wiki scrape is used only for the factual function list. Confirm the creative expression boundary before scraping verbatim content.
- **Phase 3 (training):** Colab fallback must be smoke-tested during Phase 2 on a 10-example subset — not improvised when MLX hits a wall in Week 3.

**Standard patterns (no additional research needed):**
- **Phase 1 (scaffold):** mlx-lm setup, uv environment, HF ecosystem integration — all versions verified.
- **Phase 4 (publication):** HF Hub model card publishing, GGUF conversion via llama.cpp — standard patterns with good documentation.

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | HIGH | All versions verified against PyPI as of May 2026. Unsloth/MLX incompatibility confirmed across official docs and GitHub issues. mlx-lm viability on Qwen2.5-Coder-1.5B confirmed. |
| Features | HIGH | Scope and constraints are well-defined. Feature set is correctly sized for 4 weeks. FEATURES.md Category 3 (Training Loop) still references Unsloth in several places — superseded by PROJECT.md correction; treat mlx-lm as the canonical local training path. |
| Architecture | HIGH (pipeline) / MEDIUM (schema specifics) | JSONL flow and component boundaries are well-validated. Qwen2.5 chat-template format confirmed. Schema field names are community-validated but not from an official HF spec. |
| Pitfalls | HIGH | Most pitfalls verified across multiple primary sources (official docs, GitHub issues, peer-reviewed papers). MLX kernel panic confirmed via specific GitHub issue numbers. CC BY-SA and GPL license risks confirmed against official Terms of Use. |

**Overall confidence:** HIGH

### Gaps to Address

- **Corpus size after license filtering:** Actual yield from public LSL repos under permissive licenses is unknown. The 3–5k target assumes sufficient clean source material exists. If the miner yields fewer than ~1,500 raw scripts after filtering, synthesis budget and training targets need revision. Discover and document in Phase 2.

- **lslint on macOS (M5 Max):** The 4-hour spike will determine whether lslint installs cleanly. The regex fallback's false negative rate on real LSL structural errors is not quantified. Document which validator ran in the model card.

- **Colab training feasibility:** Timeline assumes MLX local training is the primary path. Time-box the MLX attempt in Phase 3 (first 2 days of Week 3); pivot to Colab if unresolvable.

- **FEATURES.md Unsloth references:** FEATURES.md Category 3 training entries were written before the stack correction and reference Unsloth. Roadmapper should treat mlx-lm as canonical for the local training path throughout all phases.

## Sources

### Primary (HIGH confidence)
- Unsloth requirements (official) — NVIDIA-only confirmed; MLX "coming soon" not shipped
- Unsloth GitHub issue #685 — Mac support unsupported, closed as duplicate
- mlx-lm PyPI v0.31.3 (April 22, 2026) — Qwen2.5 support confirmed
- mlx-lm GitHub LORA.md — LoRA/QLoRA/DoRA CLI usage and options
- mlx-lm GitHub issues #883, #1406 — kernel panic and memory overflow on macOS confirmed
- PyTorch GitHub issue #141864 — bfloat16 not supported on MPS
- transformers 5.8.0, datasets 4.8.5, trl 1.3.0, peft 0.19.1 — PyPI verified
- Second Life Wiki Project:Terms_of_Use — CC BY-SA 3.0 confirmed
- ACL 2024: "On Leakage of Code Generation Evaluation Datasets" — eval contamination
- ACL 2022: "Deduplicating Training Data Makes Language Models Better" — MinHash approach
- ACM 2024: "LLM Hallucinations in Practical Code Generation" — training data poisoning
- HuggingFace Apple Silicon docs — MPS limitations, PYTORCH_ENABLE_MPS_FALLBACK

### Secondary (MEDIUM confidence)
- bitsandbytes Apple Silicon GitHub issue #252 — CUDA-only (community report)
- Axolotl macOS docs — partial MPS support confirmed (official but sparse)
- LLaMA-Factory macOS issue #4727 — FP16 CUDA-only on macOS (community report)
- Outworldz/LSL-Scripts — GPL-2.0 license (verified from repo; flagged in FEATURES.md)

### Tertiary (LOW confidence / needs validation during Phase 2)
- Available permissive-license LSL corpus size — unknown until miner runs
- lslint macOS install success rate on M5 Max — unknown until 4-hour spike in Phase 1

---
*Research completed: 2026-05-08*
*Ready for roadmap: yes*
