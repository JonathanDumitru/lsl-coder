# Pitfalls Research

**Domain:** Domain-specific LLM fine-tuning — small code model (1.5B) on niche scripting language (LSL), Apple Silicon, solo portfolio project
**Researched:** 2026-05-08
**Confidence:** HIGH (most pitfalls verified across multiple sources; Apple Silicon specifics confirmed against live docs and GitHub issues)

---

## Critical Pitfalls

### Pitfall 1: Eval Set Contamination via Shared Synthetic Generation

**What goes wrong:**
The 50-prompt eval set and the training pairs are both generated from the same pool of real LSL scripts. If the scripts used to produce NL→LSL training pairs overlap with the scripts the eval prompts were inspired by, the model's eval scores are inflated by memorization, not generalization. This is the single most common cause of "great eval, useless model" outcomes in small fine-tuning projects.

**Why it happens:**
The data pipeline is built sequentially: scrape scripts → synthesize pairs → split into train/eval. Without an explicit holdout partition enforced before any generation step, the eval prompts get written after the practitioner has already seen the scripts, causing unconscious inspiration leakage even when the overlap is not literal.

**How to avoid:**
Before any data generation begins, partition the raw script corpus into two non-overlapping sets: `scripts_train/` and `scripts_eval_holdout/`. Lock the eval holdout — treat it as a sealed envelope. The 50-prompt eval set must reference only prompts derived from or inspired by `scripts_eval_holdout/`, and training pairs must be generated only from `scripts_train/`. Enforce this with a manifest file (`data/splits/manifest.jsonl`) that records the source script hash for every training pair and every eval prompt. Run a hash-overlap check as a CI step:

```bash
python data_pipeline/check_leakage.py \
  --train data/splits/train_manifest.jsonl \
  --eval  eval/eval_manifest.jsonl
# Exits non-zero if any source_script_hash appears in both
```

**Warning signs:**
- Fine-tuned model's syntax pass rate on the eval set is dramatically higher than on a random sample of novel prompts written ad hoc after training.
- Training loss drops fast but eval loss plateaus or inverts (the model is reciting, not generalizing).
- Any eval prompt that contains a variable name, constant value, or unusual idiom that also appears verbatim in a training example.

**Phase to address:** Phase 1 (scaffold) — the manifest schema and leakage check script must be in place before Phase 2 generates a single training pair.

---

### Pitfall 2: Unsloth Does Not Train on macOS — Triton Dependency

**What goes wrong:**
Unsloth (the primary fast-LoRA path in the project plan) depends on Triton for its custom CUDA kernels. Triton does not run on macOS/Apple Silicon. Attempting `pip install unsloth` on macOS and running training fails silently or with confusing import errors, not a clear "not supported" message. This can consume days of debugging before the root cause is identified.

**Why it happens:**
Unsloth's documentation prominently features speed benchmarks and easy-install instructions, and the docs site does mention Mac support "coming soon" for MLX training — but the current stable release (as of 2026-05) is NVIDIA-only for actual gradient training. The "Unsloth Studio" Mac app only supports GGUF inference and data recipes, not LoRA fine-tuning.

**How to avoid:**
Use `mlx-lm` as the primary training path on Apple Silicon, not Unsloth. The correct command is:

```bash
pip install mlx-lm
mlx_lm.lora \
  --model Qwen/Qwen2.5-Coder-1.5B \
  --data data/splits/ \
  --train \
  --iters 1000 \
  --batch-size 4 \
  --lora-layers 16 \
  --grad-checkpoint
```

Document Colab Pro (with Unsloth + CUDA) as the explicit fallback if MLX proves limiting. Do not attempt to make Unsloth work on MPS — it is architecturally incompatible.

**Warning signs:**
- `ImportError: No module named 'triton'` or `RuntimeError: Triton is not available` on import.
- Training appears to start but uses CPU-only (watch `sudo powermetrics --samplers gpu_power` — GPU utilization should be non-zero during training on MLX).
- pip install completes but `from unsloth import FastLanguageModel` raises an error.

**Phase to address:** Phase 1 (scaffold) — the pyproject.toml/requirements must specify `mlx-lm` as the Apple Silicon training dep and document the Colab fallback explicitly.

---

### Pitfall 3: MLX Memory Spike Causing Kernel Panic / System Reboot

**What goes wrong:**
MLX uses unified memory (CPU+GPU share the same pool). During fine-tuning, Metal command buffers grow without explicit cleanup. On long training runs (>60 iterations in documented cases), memory grows from ~15 GB to 200+ GB, triggering a macOS kernel panic (`IOGPUMemory.cpp` crash) — a hard reboot, no checkpoint saved, training lost.

**Why it happens:**
MLX's lazy evaluation model defers array deallocation. When combined with gradient accumulation and long sequence lengths, the resident metal cache grows unboundedly. macOS's memory_pressure daemon does not evict GPU-resident buffers fast enough before the kernel OOM-kills the process.

**How to avoid:**
Set hard limits before starting any training run. Specific mitigations in order of effectiveness:

1. Enable gradient checkpointing: `--grad-checkpoint` flag in `mlx_lm.lora`
2. Cap sequence length: `--max-seq-length 512` (LSL scripts rarely exceed this)
3. Use 4-bit quantization on the base model: `mlx_lm.convert --hf-path Qwen/Qwen2.5-Coder-1.5B -q` before training
4. Set batch size to 1 initially; increase only after confirming stable memory profile
5. Close all other GPU-resident applications (browser, etc.) before running training
6. Monitor with `sudo powermetrics --samplers gpu_power,thermal -i 1000` in a separate terminal

Add a shell script `training/run_safe.sh` that enforces these flags and aborts if free unified memory is below 20 GB before launch.

**Warning signs:**
- Activity Monitor shows "Memory Pressure" in red within first 5 minutes of training.
- `vm_stat` shows high `Pages wired down` growth rate.
- Training iteration time increases monotonically (memory paging to swap).
- System fans ramp to maximum during first epoch.

**Phase to address:** Phase 3 (training) — but the safe training script wrapper must be scaffolded in Phase 1 so it's not improvised mid-run.

---

### Pitfall 4: Hallucinated `ll*` Functions in Training Data Poisoning the Model

**What goes wrong:**
When Claude generates NL descriptions from real LSL scripts (the reverse-direction synthesis step), Claude occasionally "corrects" the LSL it sees — replacing valid but unusual `ll*` function names with hallucinated variants (e.g., `llSetPrimitiveParams` → `llSetPrimParams`, or inventing `llGetAgentInfo2` which does not exist). These hallucinated functions then become training signal. The fine-tuned model learns to generate them, and the hallucinated-function detector correctly flags them — but now from the model's own outputs, making it look like an inference problem when it was a data problem.

**Why it happens:**
The synthesis prompt asks Claude to describe what a script does, not to transcribe or validate the LSL. Claude's LSL knowledge is mediocre. When Claude encounters idioms it doesn't recognize, it "fills in" plausible-sounding alternatives. Because the NL description is the generated artifact (not the LSL), the LSL in the training pair is still the original — but if any part of the synthesis pipeline also includes Claude-generated LSL snippets, those are unreliable.

**How to avoid:**
The synthesis prompt must explicitly instruct: "Do not modify, correct, or paraphrase the LSL code. Your output is ONLY a natural language description of what this script does." Additionally, run the hallucinated-function detector on every script in `scripts_train/` before generating pairs — if the source script itself contains non-canonical functions (e.g., from OpenSim/OSSL), exclude it. Post-generation, run the detector on the LSL field of every training pair and discard any pair where the LSL contains a function not in the canonical `ll_functions.json` list scraped from the wiki.

```bash
python data_pipeline/validate_pairs.py \
  --pairs data/splits/train.jsonl \
  --function-list data/ll_functions.json \
  --output data/splits/train_validated.jsonl
# Logs discarded pairs to data/splits/rejected_pairs.jsonl
```

**Warning signs:**
- Post-generation audit: more than 1-2% of training pairs fail the function validator.
- The rejected_pairs log shows a pattern of specific functions being hallucinated (identifies Claude's LSL blind spots).
- Eval hallucination rate does not improve after fine-tuning (model learned the hallucinations from training data).

**Phase to address:** Phase 2 (data pipeline) — the validator must run as the final step of the generation pipeline, before any training pair is committed to the train split.

---

### Pitfall 5: License Confusion on Scraped LSL Scripts — Redistributing Non-Clean Data

**What goes wrong:**
The mined LSL scripts from public GitHub repos carry their own licenses, which are not all permissive. Common issues:
- Many Second Life community scripts are posted with no license (copyright retained by default — not public domain).
- Some repos use GPL; distributing your dataset as MIT is a license violation if it contains GPL-licensed scripts verbatim.
- The Second Life Wiki is CC BY-SA 3.0 — the ShareAlike clause means any derivative dataset must also be CC BY-SA, which is incompatible with publishing training data under a more permissive license.
- Scripts in-world (shared in-world in Second Life) have an additional layer of Linden Lab ToS constraints separate from copyright.

**Why it happens:**
Practitioners scrape GitHub with `topic:lsl` and assume public = open. The GitHub API returns repositories without surfacing per-file license information, and many LSL repos have no LICENSE file at all.

**How to avoid:**
- For GitHub mining: only include scripts from repos with an explicit permissive license file (MIT, Apache 2.0, BSD, CC0, or unlicense). Write a filter that rejects repos with no LICENSE file or with GPL/AGPL/CC BY-SA. Document the accepted licenses in `data/PROVENANCE.md`.
- For the LSL Wiki: the CC BY-SA 3.0 attribution and ShareAlike requirements must be met. Do not include verbatim wiki content in the published dataset — use it only for the canonical function list (which is factual, not creative expression, and thus has weaker copyright protection). Include attribution in `data/PROVENANCE.md` regardless.
- Never publish the training dataset itself on HuggingFace without a clearly documented license that is compatible with all source licenses. A conservative approach: publish only the NL descriptions (Claude-generated, which Anthropic's ToU covers), not the raw LSL scripts. Reference the source repos for reproducibility.
- Add a `data_pipeline/license_check.py` script that validates each source repo's license against an allowlist before mining.

**Warning signs:**
- Any source repo with no LICENSE file in the root directory.
- Any repo with a LICENSE containing "GPL", "AGPL", "CC BY-SA", "CC BY-NC", or "All rights reserved".
- Dataset card on HuggingFace receives a copyright complaint or takedown notice.

**Phase to address:** Phase 2 (data pipeline) — license filtering must be the first gate in the mining pipeline, before any scripts are downloaded.

---

### Pitfall 6: LoRA Rank Too High for 3–5k Examples — Overfitting Without Signal

**What goes wrong:**
With only 3–5k training examples, a high LoRA rank (r=64 or r=128) introduces more trainable parameters than the dataset can reliably fit. The adapter overfits the training distribution and generalizes poorly — often worse than the base model on novel prompts. Loss curves look healthy (training loss decreases), but eval loss diverges or flatlines, and qualitative outputs are repetitive.

**Why it happens:**
Practitioners copy LoRA configs from tutorials designed for 50k–500k example datasets, or assume "more rank = better quality." For small, domain-specific datasets the opposite is true: lower rank forces the adapter to learn only the most salient domain patterns.

**How to avoid:**
Start with `r=8, lora_alpha=16` (alpha = 2× rank). Apply to all major linear layers (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) — removing target modules degrades quality more than reducing rank. Use a cosine learning rate schedule with warmup. Run 3 epochs maximum; use eval loss to trigger early stopping. Do a rank sweep (r=4, 8, 16) on a 500-example subset before committing to a full run:

```bash
for rank in 4 8 16; do
  mlx_lm.lora --model ... --lora-rank $rank \
    --data data/splits/subset/ --iters 200 \
    --adapter-path adapters/sweep_r${rank}
done
python eval/compare_sweep.py adapters/sweep_r*/
```

**Warning signs:**
- Training loss reaches < 0.1 but eval prompts produce repetitive or copied-from-training outputs.
- Eval syntax pass rate is lower than the Qwen base model (adapter hurt the model).
- Loss curve: training loss much lower than validation loss after epoch 1 (classic overfit signature).

**Phase to address:** Phase 3 (training) — the rank sweep must happen before the full training run, not after.

---

### Pitfall 7: Syntax Pass ≠ Useful — Eval Metric Conflation

**What goes wrong:**
A model that generates syntactically valid LSL but calls `llSay(0, "Hello")` for every prompt — regardless of what was asked — achieves a high syntax pass rate while being completely useless. Reporting only "syntax pass rate" in the README or model card overclaims the model's capability and is misleading to readers.

**Why it happens:**
Syntax validation is the easiest automated metric to implement (pipe through lslint or a regex validator) and produces a satisfying number. Practitioners stop there because functional correctness requires a Second Life runtime, which is not easily automated.

**How to avoid:**
Define three distinct metrics for the eval harness from Phase 1:

1. **Syntax pass rate** — does lslint (or regex smoke check) pass? (Binary, automated)
2. **Hallucination rate** — what fraction of generated `ll*` function calls are not in the canonical function list? (Automated via function detector)
3. **Idiomaticity score** — graded human rubric: 0 (wrong approach), 1 (works but anti-idiomatic), 2 (idiomatic LSL). Jon's 19-year domain expertise makes this tractable for a 50-prompt set.

Report all three in every eval run. Never headline a single number. The head-to-head comparison (fine-tuned vs. base vs. GPT-4 vs. Claude) must show all three metrics side by side. Document that functional correctness (compiles and runs in Second Life) is not automated but can be sampled manually.

**Warning signs:**
- Eval summary CSV has only one column (syntax_pass).
- Model generates valid LSL that ignores the NL prompt's intent (always outputs state_entry boilerplate regardless of task).
- Hallucination rate not tracked separately from syntax — a function can be syntactically placed correctly but be a hallucinated name.

**Phase to address:** Phase 1 (scaffold) — the eval harness schema must include all three metrics before the first eval runner is written.

---

### Pitfall 8: bfloat16 Silent Failures on MPS Fallback Path

**What goes wrong:**
PyTorch's MPS backend does not support bfloat16 on M1 chips and has historical bugs with float16 precision. If the training code defaults to `torch_dtype=torch.bfloat16` (the standard for CUDA training) and falls back to MPS, PyTorch silently casts to float32 (increasing memory use 2×) or raises a cryptic error mid-run. MLX handles this differently — it has its own dtype system separate from PyTorch.

**Why it happens:**
Code copied from CUDA-centric tutorials uses `torch_dtype=torch.bfloat16` as a hardcoded default. When run on MPS, the behavior depends on the PyTorch version and macOS version, and is inconsistent across releases.

**How to avoid:**
Since the primary training path is `mlx-lm` (not PyTorch directly), this risk is substantially reduced — MLX manages dtype internally and defaults to float16 for M2+ chips correctly. However, for any PyTorch code in the eval harness or data pipeline, explicitly detect the device and set dtype accordingly:

```python
import torch
device = "mps" if torch.backends.mps.is_available() else "cpu"
# Never assume bfloat16 on MPS
dtype = torch.float16 if device == "mps" else torch.bfloat16
```

Pin PyTorch to a version known to work on the target macOS version. Document the exact version in `pyproject.toml` with a comment explaining the pin reason.

**Warning signs:**
- `RuntimeError: MPS does not support bfloat16` mid-run.
- Model loads but inference produces NaN or all-zeros outputs.
- Memory usage doubles unexpectedly at model load time (silent float32 upcast).
- `torch.backends.mps.is_built()` returns True but `torch.backends.mps.is_available()` returns False (driver mismatch).

**Phase to address:** Phase 1 (scaffold) — the environment setup script must include a dtype-probe test that verifies MPS dtype behavior before any training code is written.

---

### Pitfall 9: Model Card Overclaiming — "Beats GPT-4 on LSL"

**What goes wrong:**
The headline claim is "a specialized small model beats larger general models on this narrow domain." This is a reasonable hypothesis — but publishing a model card that states this as established fact before rigorous eval creates a portfolio liability. If the eval harness had a contaminated eval set (Pitfall 1), the comparison is invalid. If the 50-prompt set is too easy, the comparison is cherry-picked. Reviewers (employers, collaborators) will scrutinize the methodology.

**Why it happens:**
The positive result is exciting and the practitioner wants to lead with it. The uncertainty about methodology is underplayed to make the artifact seem more impressive.

**How to avoid:**
The model card must document:
- Exact eval set: 50 prompts, graded on 3 metrics (syntax, hallucination rate, idiomaticity), with methodology section
- Baseline comparison: Qwen2.5-Coder base, GPT-4 (specify model version and date), Claude (specify version and date)
- Limitations section: "Eval is 50 prompts; functional correctness in a live Second Life environment was not tested at scale"
- Dataset provenance: which repos mined, which licenses, how many examples, dedup method
- Negative results section: what didn't work (failed configs, training runs that degraded quality)

Use hedged language: "Our eval shows the fine-tuned model reduces hallucination rate from X% to Y% relative to the base model on our 50-prompt LSL test set" — not "beats GPT-4."

**Warning signs:**
- Model card has no "Limitations" or "Eval Methodology" section.
- Comparative claim appears in the model card title or first paragraph without a methodology citation.
- Dataset card has no license or provenance information.

**Phase to address:** Phase 4 (eval + publish) — draft model card template in Phase 1 with mandatory sections marked as TODOs, so the template exists before results are known.

---

### Pitfall 10: Near-Duplicate LSL Scripts Inflating Dataset Quality

**What goes wrong:**
The LSL GitHub ecosystem has a long tail of forked and copy-pasted scripts. A greeting script with `llSay(0, "Hello Avatar!")` exists in hundreds of variants that differ only in the greeting string. If these are not deduplicated, the dataset is dominated by "hello world" variants, the model overfits to that pattern, and the 3–5k example budget is wasted on effectively one script with cosmetic variation.

**Why it happens:**
The mining pipeline scrapes by `topic:lsl` and collects everything. Near-duplicate detection is treated as optional cleanup rather than a required pipeline step.

**How to avoid:**
Run MinHash near-deduplication (`text-dedup` or `dataskew`) on the raw script corpus before the NL generation step, using a Jaccard similarity threshold of 0.8 on 3-gram shingles of the LSL source. Target: no two training examples should be >80% similar. Inspect the dedup stats — if >30% of scripts are removed as near-duplicates, the source corpus is lower quality than assumed.

```bash
pip install text-dedup
python -m text_dedup.minhash \
  --path data/raw_scripts/ \
  --output data/deduped_scripts/ \
  --column "content" \
  --threshold 0.8 \
  --ngram 3
```

**Warning signs:**
- Frequent appearance of identical variable names (`avatar_key`, `channel`) across many training examples.
- More than 20% of training pairs have near-identical NL descriptions (the NL synthesizer generates identical descriptions for semantically identical scripts).
- Dataset statistics: low vocabulary diversity in the LSL field (high token repetition ratio).

**Phase to address:** Phase 2 (data pipeline) — dedup runs after mining and before NL generation, as step 2 in the pipeline.

---

## Technical Debt Patterns

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|----------|-------------------|----------------|-----------------|
| Skip near-dedup, train on raw scripts | Saves ~2 hrs pipeline work | Dataset dominated by copy-paste variants; model memorizes common boilerplate | Never — dedup takes 30 min with text-dedup at this scale |
| Use lslint regex fallback instead of full parser | Saves 4-hr spike on lslint install | Syntax validation misses structural errors (nested state blocks, event signature mismatches) | Acceptable for Phase 1 scaffold; must be revisited in Phase 3 |
| Use same scripts for train and eval split | Saves partition management overhead | Inflated eval metrics; model comparisons are not credible | Never |
| Skip hallucination rate; report only syntax pass | Simpler eval harness | Overclaims model quality; misses the primary failure mode of fine-tuned code models | Never — hallucination rate is the primary differentiating metric |
| Use Claude to generate LSL scripts directly (not reverse-direction) | Simpler pipeline | Claude's LSL is mediocre; dataset will be biased toward non-idiomatic patterns; defeats the thesis | Never for training data; acceptable only for sanity-checking descriptions |
| Pin to latest PyTorch without testing MPS | No version pinning overhead | MPS behavior changes across PyTorch releases; silent dtype bugs | Never — pin and test |
| Train without gradient checkpointing on MLX | Slightly faster iteration time | Kernel panic risk on runs > 60 iterations | Never on long runs; acceptable only for 10-iteration smoke tests |

---

## Integration Gotchas

| Integration | Common Mistake | Correct Approach |
|-------------|----------------|------------------|
| MLX-LM + Qwen2.5-Coder | Loading the instruct variant instead of base for fine-tuning | Use `Qwen/Qwen2.5-Coder-1.5B` (base), not `-Instruct`; the instruct variant's chat template can conflict with custom SFT format |
| Claude API (synthetic generation) | Using `claude-3-haiku` to save cost on NL description generation | Use `claude-3-5-sonnet` or better; haiku's LSL comprehension is significantly worse and produces more hallucinated function references in descriptions; the $30–60 budget accommodates Sonnet |
| HuggingFace Hub push | Pushing adapters without merging and without model card | Merge adapter into base before Hub push; include model card with mandatory sections; set `license: apache-2.0` to match Qwen2.5 base license |
| lslint on macOS | Brew install fails or binary not found in PATH | Time-box to 4 hrs as specified; fall back to regex validator; document the fallback prominently so users know the syntax check strength |
| GitHub API scraping | Hitting rate limits without authentication | Use a GitHub personal access token (read-only scope); authenticated rate limit is 5000 req/hr vs 60 req/hr unauthenticated |

---

## Performance Traps

| Trap | Symptoms | Prevention | When It Breaks |
|------|----------|------------|----------------|
| Long sequence length with MLX LoRA | Memory growth >100 GB, kernel panic | Cap `--max-seq-length 512`; LSL scripts rarely need more | Any training run without explicit seq length cap |
| Batch size > 4 on 1.5B model with MLX | Memory spike at first gradient step | Start at batch_size=1; increase only after stable run at lower size | Immediately on underpowered configs |
| Generating NL descriptions for all 5k scripts in a single API call batch | Claude API timeout or partial response loss | Chunk to 50 scripts per batch; checkpoint progress to JSONL after each batch | Any batch > ~200 scripts |
| Running eval harness on all 50 prompts with live GPT-4/Claude | $50+ API cost per eval run | Use mocked runners in Phases 1-3; activate live only in Phase 4 final eval | Every eval run without mock mode |

---

## "Looks Done But Isn't" Checklist

- [ ] **Eval harness:** Has a runner script AND summary aggregator AND reports all three metrics (syntax, hallucination rate, idiomaticity) — verify by running `python eval/run_eval.py --model qwen-base --dry-run` produces a 3-column summary CSV
- [ ] **Training split:** Manifest file exists and leakage check script runs clean — verify `python data_pipeline/check_leakage.py` exits 0
- [ ] **Dataset provenance:** `data/PROVENANCE.md` exists with one row per source repo listing: URL, license, script count, date scraped — verify before any Hub push
- [ ] **MLX training:** Gradient checkpointing flag present in the training command — verify `run_safe.sh` contains `--grad-checkpoint`
- [ ] **Hallucinated-function detector:** Validator runs against the canonical function list AND is wired into the post-generation validation step — verify `python data_pipeline/validate_pairs.py --help` works
- [ ] **Model card:** Contains Limitations section, Eval Methodology section, Dataset Provenance section, and Negative Results section — verify template has all four as required fields before Phase 4
- [ ] **License check:** `data_pipeline/license_check.py` has been run and output log shows zero rejected-but-included repos

---

## Recovery Strategies

| Pitfall | Recovery Cost | Recovery Steps |
|---------|---------------|----------------|
| Eval contamination discovered post-training | HIGH | Rebuild eval set from scratch using only scripts excluded from training; re-run all baselines on new eval set; document the issue in the repo as a methodology note |
| MLX kernel panic mid-training, no checkpoint | MEDIUM | Restart with `--grad-checkpoint`, seq length cap, batch size 1; if MLX-LM supports adapter checkpointing (it does, every N iters), configure checkpoint interval before next run |
| Training data contains non-canonical functions | MEDIUM | Re-run `validate_pairs.py`, discard bad pairs, regenerate NL for replacement scripts; if > 20% rejected, re-audit the source corpus |
| License violation discovered post-Hub upload | HIGH | Remove dataset from Hub immediately; audit source repos; republish with only clean-licensed content; add attribution; contact original authors if required by license |
| LoRA adapter hurts base model (negative transfer) | MEDIUM | Reduce rank to 4, reduce learning rate 10×, reduce epochs to 1, re-run; if still negative, suspect data quality issue rather than hyperparameter issue |
| Unsloth-on-macOS wasted debugging time | LOW | Switch to `mlx-lm`; document the switch in the repo as a methodology note (negative result = portfolio value) |

---

## Pitfall-to-Phase Mapping

| Pitfall | Prevention Phase | Verification |
|---------|------------------|--------------|
| Eval contamination | Phase 1 (scaffold) | `check_leakage.py` exits 0 before Phase 2 begins |
| Unsloth MPS incompatibility | Phase 1 (scaffold) | `pyproject.toml` specifies `mlx-lm`; smoke train test passes in Phase 1 |
| MLX memory spike / kernel panic | Phase 1 (scaffold) + Phase 3 (training) | `run_safe.sh` exists in Phase 1; first Phase 3 run uses batch=1 with checkpoint enabled |
| Hallucinated ll* in training pairs | Phase 2 (data pipeline) | `validate_pairs.py` runs as final pipeline step; rejection log < 2% |
| License confusion on scraped data | Phase 2 (data pipeline) | `license_check.py` runs as first mining step; PROVENANCE.md committed |
| LoRA rank too high | Phase 3 (training) | Rank sweep on 500-example subset before full run |
| Syntax pass conflated with usefulness | Phase 1 (scaffold) | Eval harness schema has 3 metric columns from inception |
| bfloat16 MPS silent failure | Phase 1 (scaffold) | `check_env.py` dtype probe passes |
| Model card overclaiming | Phase 4 (eval + publish) | Model card template with mandatory sections exists before Phase 4 |
| Near-duplicate dataset inflation | Phase 2 (data pipeline) | Dedup runs before NL generation; dedup stats logged |

---

## Sources

- Unsloth requirements page (official): confirms Triton dependency, Mac MLX "coming soon" — https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements
- PyTorch GitHub issue #141864: bfloat16 not supported on MPS — https://github.com/pytorch/pytorch/issues/141864
- mlx-lm GitHub issue #1406: memory overflow during LoRA fine-tuning on M3 Max — https://github.com/ml-explore/mlx/issues/1406
- mlx-lm GitHub issue #883: macOS kernel panic / IOGPUMemory crash — https://github.com/ml-explore/mlx-lm/issues/883
- Unsloth LoRA hyperparameters guide (official docs) — https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide
- "On Leakage of Code Generation Evaluation Datasets" (ACL 2024) — https://aclanthology.org/2024.findings-emnlp.772.pdf
- "LLM Hallucinations in Practical Code Generation" (ACM 2024) — https://dl.acm.org/doi/abs/10.1145/3728894
- "Deduplicating Training Data Makes Language Models Better" (ACL 2022) — https://aclanthology.org/2022.acl-long.577.pdf
- text-dedup library (MinHash+LSH): https://github.com/ChenghaoMou/text-dedup
- "An Empirical Analysis of ML Model and Dataset Documentation, Supply Chain, and Licensing Challenges on Hugging Face" (arXiv 2025) — https://arxiv.org/html/2502.04484v2
- Second Life Wiki Terms of Use: CC BY-SA 3.0 license confirmed — https://wiki.secondlife.com/wiki/Project:Terms_of_Use
- MLX memory safety article and crash post-mortems: https://medium.com/@michael.hannecke/how-my-local-coding-agent-crashed-my-mac-and-what-i-learned-about-mlx-memory-management-e0cbad01553c

---
*Pitfalls research for: lsl-coder — domain-specific LoRA fine-tuning, Apple Silicon, niche scripting language*
*Researched: 2026-05-08*
