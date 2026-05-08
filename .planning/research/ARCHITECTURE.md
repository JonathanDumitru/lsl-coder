# Architecture Research

**Domain:** Domain-specific LLM fine-tuning (code model, LSL language)
**Researched:** 2026-05-08
**Confidence:** HIGH (pipeline structure), MEDIUM (schema specifics — validated against Qwen2.5 chat template docs and community practice)

## Standard Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                       DATA PIPELINE LAYER                           │
├────────────────┬────────────────────┬───────────────────────────────┤
│  data_pipeline/│  data_pipeline/    │  data_pipeline/               │
│  scraper/      │  miner/            │  synthesizer/                 │
│                │                    │                               │
│  LSL Wiki HTML │  License-clean     │  Real script → Claude NL →    │
│  → raw_corpus  │  .lsl repos →      │  (NL, LSL) training pair      │
│  .jsonl        │  raw_corpus.jsonl  │  → training_pairs.jsonl       │
└───────┬────────┴─────────┬──────────┴──────────────┬────────────────┘
        │                  │                          │
        ▼                  ▼                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         data/                                       │
│  raw/              processed/           training/                   │
│  raw_corpus.jsonl  training_pairs.jsonl train.jsonl                 │
│  (scrape+mine)     (deduped, filtered)  val.jsonl                   │
└─────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       EVAL HARNESS LAYER  ← BUILT FIRST             │
├────────────────┬────────────────────┬───────────────────────────────┤
│  eval/         │  eval/             │  eval/                        │
│  prompts/      │  validators/       │  runners/                     │
│  50 fixed NL   │  lslint wrapper    │  qwen_base_runner.py          │
│  prompts +     │  hallucination     │  gpt4_runner.py (mock→live)   │
│  expected tags │  detector          │  claude_runner.py (mock→live) │
│                │  regex smoke check │  finetuned_runner.py          │
└───────┬────────┴─────────┬──────────┴──────────────┬────────────────┘
        │                  │                          │
        ▼                  ▼                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│              eval/results/  eval/aggregator.py                      │
│  eval_result.jsonl (one record per model × prompt run)              │
│  eval_summary.json (aggregate: syntax_pass_rate, halluc_rate, etc.) │
└─────────────────────────────────────────────────────────────────────┘
        │
        ▼  (harness gates training — no training run without green harness)
┌─────────────────────────────────────────────────────────────────────┐
│                       TRAINING LAYER                                │
├─────────────────────────────────────────────────────────────────────┤
│  training/                                                          │
│  train.py          Unsloth + LoRA SFT on train.jsonl                │
│  mlx_train.py      MLX fallback for Apple Silicon                   │
│  config.yaml       LoRA hyperparameters (r, alpha, target_modules)  │
│  colab/            Colab Pro notebook fallback                      │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    model checkpoints                                 │
│  checkpoints/lsl-coder-v{N}/   adapter_model.safetensors            │
│                                adapter_config.json                  │
│                                tokenizer.*                          │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ checkpoint fed back to eval harness
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    PUBLICATION LAYER                                 │
├─────────────────────────────────────────────────────────────────────┤
│  model_cards/                                                       │
│  README.md         HF model card (methodology, eval table, usage)   │
│  push_to_hub.py    Upload adapter + tokenizer + card to HF Hub      │
└─────────────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| Component | Owns | Does NOT Own | Interface |
|-----------|------|--------------|-----------|
| `data_pipeline/scraper/` | Fetching and parsing LSL Wiki HTML into structured function records | Deduplication, training format conversion | Writes `data/raw/raw_corpus.jsonl` |
| `data_pipeline/miner/` | Cloning license-clean repos, extracting `.lsl` files, tagging source | Script validation, NL generation | Writes `data/raw/raw_corpus.jsonl` (appends or merges) |
| `data_pipeline/synthesizer/` | Calling Claude API: real LSL → NL description → (NL, LSL) pair | Model training, eval | Writes `data/processed/training_pairs.jsonl` |
| `data_pipeline/processor/` | Deduplication, length filtering, train/val split | Raw acquisition | Reads `raw/`, writes `data/training/train.jsonl` + `val.jsonl` |
| `eval/validators/` | Syntax checking (lslint or regex), hallucination detection | Model execution, result aggregation | Called by runners; returns validation result records |
| `eval/runners/` | Executing a model on a prompt set, collecting raw outputs | Validation logic, aggregation | Reads `eval/prompts/`, calls validators, writes `eval/results/` |
| `eval/aggregator.py` | Rolling up per-run results into summary metrics | Raw execution | Reads `eval/results/`, writes `eval_summary.json` |
| `training/` | LoRA SFT loop, checkpoint saving | Data preparation, eval | Reads `data/training/`, writes `checkpoints/` |
| `model_cards/` | HF model card content and Hub upload script | Training, eval | Reads `checkpoints/` + `eval/results/`, pushes to HF Hub |

---

## Build Order

This is the hard constraint the project enforces: **eval harness before any training run.**

```
Phase 1 (Week 1) — Scaffold + Eval Harness
  1. Repo skeleton, uv environment, pinned deps
  2. eval/prompts/  — 50 fixed NL prompts with expected_tags
  3. eval/validators/lslint_wrapper.py  — 4hr spike, regex fallback
  4. eval/validators/hallucination_detector.py  — requires function list
  5. eval/runners/qwen_base_runner.py  — REAL (local Qwen2.5-Coder-1.5B base)
  6. eval/runners/gpt4_runner.py  — MOCKED (returns canned response)
  7. eval/runners/claude_runner.py  — MOCKED (returns canned response)
  8. eval/aggregator.py  — summarizes any result set
  9. data_pipeline/scraper/ — SPEC ONLY (function list needed for halluc detector)

  Gate: harness runs end-to-end on Qwen base, produces eval_summary.json

Phase 2 (Week 2) — Data Pipeline
  10. data_pipeline/scraper/  — execute scrape, produce raw_corpus.jsonl
  11. data_pipeline/miner/    — mine 3-5 repos, append to raw_corpus.jsonl
  12. data_pipeline/synthesizer/ — reverse synthesis, produce training_pairs.jsonl
  13. data_pipeline/processor/ — dedupe, filter, split → train.jsonl + val.jsonl

  Gate: ~3-5k (NL, LSL) pairs in train.jsonl; val.jsonl held out

Phase 3 (Week 3) — Training Run
  14. training/config.yaml     — LoRA hyperparameters
  15. training/train.py        — Unsloth SFT loop
  16. training/mlx_train.py    — MLX fallback (parallel effort)
  17. checkpoints/ populated

  Gate: fine-tuned checkpoint can be loaded and queried

Phase 4 (Week 4) — Final Eval + Publication
  18. eval/runners/finetuned_runner.py  — runs checkpoint on 50-prompt set
  19. Update gpt4_runner.py + claude_runner.py with --live flag
  20. Run full head-to-head eval, produce final eval_summary.json
  21. model_cards/README.md     — write model card with results table
  22. model_cards/push_to_hub.py — upload to HF Hub
```

**Why this order:**
- The hallucination detector needs the scraped function list (step 10), but that function list is needed in Week 1 for the harness to be real. Resolution: scrape the function list as a SPEC in Phase 1 (small targeted scrape, not full corpus), then expand in Phase 2.
- Mock runners in Phase 1 prove harness shape without burning API budget.
- Training cannot begin until `train.jsonl` exists (Phase 2 completes).
- Final eval activates `--live` API runners, making Phase 4 results authoritative.

---

## Recommended Directory Layout

```
lsl-coder/
├── data/
│   ├── raw/
│   │   └── raw_corpus.jsonl        # output of scraper + miner (merged)
│   ├── processed/
│   │   └── training_pairs.jsonl    # output of synthesizer
│   └── training/
│       ├── train.jsonl             # 90% split, SFT-ready
│       └── val.jsonl               # 10% split, held out
│
├── data_pipeline/
│   ├── scraper/
│   │   ├── wiki_scraper.py         # fetches LSL Wiki function reference
│   │   └── parser.py               # HTML → raw_corpus record
│   ├── miner/
│   │   ├── repo_miner.py           # clones repos, extracts .lsl files
│   │   └── license_checker.py      # filters by license
│   ├── synthesizer/
│   │   ├── claude_caller.py        # LSL → NL via Claude API
│   │   └── pair_builder.py         # assembles (NL, LSL) training pair
│   └── processor/
│       ├── deduplicator.py
│       ├── length_filter.py
│       └── splitter.py             # train/val split
│
├── eval/
│   ├── prompts/
│   │   ├── prompts.jsonl           # 50 fixed NL prompts
│   │   └── schema.md               # prompt record schema documentation
│   ├── validators/
│   │   ├── lslint_wrapper.py       # calls lslint binary; regex fallback
│   │   ├── hallucination_detector.py # checks ll* calls vs known function list
│   │   └── function_list.json      # scraped LSL ll* function names
│   ├── runners/
│   │   ├── base_runner.py          # abstract interface all runners implement
│   │   ├── qwen_base_runner.py     # local Qwen2.5-Coder-1.5B (always real)
│   │   ├── finetuned_runner.py     # loads LoRA checkpoint (Phase 4)
│   │   ├── gpt4_runner.py          # mock by default; --live activates API
│   │   └── claude_runner.py        # mock by default; --live activates API
│   ├── results/
│   │   └── {model}_{timestamp}.jsonl  # per-run raw eval_result records
│   └── aggregator.py               # reads results/, writes eval_summary.json
│
├── training/
│   ├── train.py                    # Unsloth LoRA SFT loop
│   ├── mlx_train.py                # MLX fallback (Apple Silicon)
│   ├── config.yaml                 # LoRA + training hyperparameters
│   └── colab/
│       └── train_colab.ipynb       # Colab Pro fallback notebook
│
├── checkpoints/
│   └── lsl-coder-v{N}/             # adapter weights + tokenizer snapshot
│
├── model_cards/
│   ├── README.md                   # HF model card (template + filled results)
│   └── push_to_hub.py              # uploads checkpoint + card to HF Hub
│
├── pyproject.toml                  # uv-managed, Python 3.11
├── uv.lock
└── README.md                       # project thesis, methodology, milestone checklist
```

**Structure rationale:**
- `data/` is pure artifact storage — no code lives here. Three subdirectories reflect the three processing stages (raw, processed, training-ready).
- `data_pipeline/` owns all data acquisition and transformation code. Its four subfolders map to four distinct responsibilities with clear input/output contracts.
- `eval/` is a first-class citizen, not a subfolder of training. This enforces the eval-first discipline structurally.
- `eval/runners/` uses a base class interface so any runner can be swapped for benchmarking without touching aggregation logic.
- `training/` is narrow: it reads from `data/training/` and writes to `checkpoints/`. It has no knowledge of eval.
- `model_cards/` is the publication boundary. It reads from `checkpoints/` and `eval/results/` and owns all HF Hub interaction.

---

## Intermediate File Schemas

### 1. `data/raw/raw_corpus.jsonl`

One record per source artifact (wiki function page OR mined script).

```json
{
  "id": "wiki_llSay",
  "source_type": "wiki_function",
  "source_url": "https://wiki.secondlife.com/wiki/LlSay",
  "content": "llSay(integer channel, string message) — Broadcasts message on channel.\nThrottled: no more than 200 calls per 10s.\nExample:\nllSay(0, \"Hello World\");",
  "function_name": "llSay",
  "scraped_at": "2026-05-08T14:00:00Z",
  "license": null
}
```

```json
{
  "id": "mined_abc123",
  "source_type": "mined_script",
  "source_url": "https://github.com/user/repo/blob/main/door.lsl",
  "content": "default {\n    state_entry() {\n        llSay(0, \"Door open\");\n    }\n}",
  "function_name": null,
  "scraped_at": "2026-05-08T14:05:00Z",
  "license": "MIT"
}
```

**Key:** `source_type` distinguishes wiki function records (used for the function list and hallucination detector) from mined scripts (used as raw LSL for synthesis).

---

### 2. `data/processed/training_pairs.jsonl`

One record per (NL, LSL) pair produced by the synthesizer.

```json
{
  "id": "pair_abc123",
  "nl_prompt": "Write a script that says hello on the public channel when touched.",
  "lsl_completion": "default {\n    touch_start(integer num_detected) {\n        llSay(0, \"Hello!\");\n    }\n}",
  "source_script_id": "mined_abc123",
  "synthesis_model": "claude-3-5-sonnet-20241022",
  "synthesized_at": "2026-05-08T15:00:00Z",
  "token_count_nl": 14,
  "token_count_lsl": 38
}
```

---

### 3. `data/training/train.jsonl` and `val.jsonl`

SFT-ready format using Qwen2.5 chat template (messages array). This is what Unsloth/TRL's `SFTTrainer` consumes directly.

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are an expert LSL (Linden Scripting Language) programmer for Second Life. Write idiomatic, syntactically valid LSL scripts using real ll* functions."
    },
    {
      "role": "user",
      "content": "Write a script that says hello on the public channel when touched."
    },
    {
      "role": "assistant",
      "content": "default {\n    touch_start(integer num_detected) {\n        llSay(0, \"Hello!\");\n    }\n}"
    }
  ],
  "pair_id": "pair_abc123"
}
```

**Why this format:** Qwen2.5 uses the ChatML template (`<|im_start|>system`, `<|im_start|>user`, `<|im_start|>assistant`). `apply_chat_template` on this messages array produces the correct token sequence. `SFTTrainer` with `dataset_text_field` set to the formatted string, or using `DataCollatorForSeq2Seq` with masking, handles loss computation correctly.

---

### 4. `eval/prompts/prompts.jsonl`

Fixed, never-modified after Phase 1. This is the held-out benchmark set.

```json
{
  "prompt_id": "p001",
  "nl_prompt": "Write an LSL script that opens a door (rotates a prim 90 degrees) when an avatar touches it and closes it when touched again.",
  "expected_tags": ["llSetLocalRot", "touch_start", "state"],
  "difficulty": "medium",
  "category": "interaction"
}
```

**Fields:** `expected_tags` are ll* functions or LSL constructs that a correct answer should contain — used by the hallucination detector and the aggregator for idiomaticity scoring.

---

### 5. `eval/results/{model}_{timestamp}.jsonl`

One record per model × prompt execution.

```json
{
  "run_id": "qwen_base_20260508_140000",
  "prompt_id": "p001",
  "model": "qwen_base",
  "nl_prompt": "Write an LSL script that opens a door...",
  "generated_lsl": "default {\n    touch_start(integer num_detected) {\n        ...\n    }\n}",
  "syntax_valid": true,
  "hallucinated_functions": [],
  "expected_tags_present": ["touch_start"],
  "expected_tags_missing": ["llSetLocalRot", "state"],
  "idiomaticity_score": 0.33,
  "latency_ms": 1240,
  "evaluated_at": "2026-05-08T14:00:01Z"
}
```

---

### 6. `eval_summary.json`

Aggregate written by `aggregator.py` after a full run.

```json
{
  "run_id": "qwen_base_20260508_140000",
  "model": "qwen_base",
  "n_prompts": 50,
  "syntax_pass_rate": 0.72,
  "hallucination_rate": 0.18,
  "mean_idiomaticity_score": 0.51,
  "mean_latency_ms": 1340,
  "evaluated_at": "2026-05-08T14:02:00Z"
}
```

---

## Architectural Patterns

### Pattern 1: Eval-First Gating

**What:** The eval harness (prompts, validators, runners, aggregator) is fully scaffolded before any training data is collected and before any training run executes. The first real model run is the Qwen base on the 50-prompt set, establishing a baseline against which every subsequent checkpoint is compared.

**When to use:** Always for portfolio/thesis projects where the narrative is "fine-tuning improves on domain X." Without a pre-training baseline, the claim is unverifiable.

**Trade-offs:** Adds ~2 days of up-front work. Pays off by making every training iteration produce a comparable, citable number rather than subjective impressions.

---

### Pattern 2: Mock → Live Runner Interface

**What:** All external API runners (GPT-4, Claude) implement the same abstract interface as local runners. In Phase 1–3 they return canned mock responses. A `--live` flag activates real API calls in Phase 4.

**When to use:** When API cost is a constraint during development, but final results need real comparisons.

**Trade-offs:** Requires a clean interface contract. The mock responses should be realistic enough to exercise the validators and aggregator, but don't need to test accuracy.

```python
class BaseRunner:
    def run(self, prompt: str) -> str:
        raise NotImplementedError

class GPT4Runner(BaseRunner):
    def run(self, prompt: str) -> str:
        if not self.live:
            return MOCK_LSL_RESPONSE
        return openai_client.chat.completions.create(...)
```

---

### Pattern 3: Source-Typed Corpus Records

**What:** Every record in `raw_corpus.jsonl` carries a `source_type` field (`wiki_function` vs `mined_script`). Downstream processors branch on this field rather than running separate pipelines for wiki and mined data.

**When to use:** When a single corpus file merges multiple source types that require different handling downstream.

**Trade-offs:** Slightly more complex processor logic. Avoids maintaining two separate corpus files that would need synchronized deduplication.

---

### Pattern 4: Adapter-Only Checkpoint

**What:** The checkpoint directory stores only the LoRA adapter weights (`adapter_model.safetensors`, `adapter_config.json`) plus the tokenizer — not the full base model. The base model is always loaded from HuggingFace Hub at runtime.

**When to use:** Always for LoRA fine-tuning. Adapter is ~50MB vs ~3GB for the full 1.5B model.

**Trade-offs:** Requires internet access or a local base model cache at inference time. Acceptable for this project; HF Hub release only publishes the adapter anyway.

---

## Data Flow

### Full Pipeline Flow

```
LSL Wiki HTML
    → data_pipeline/scraper/wiki_scraper.py
    → data/raw/raw_corpus.jsonl  (source_type: wiki_function)

.lsl files from GitHub repos
    → data_pipeline/miner/repo_miner.py
    → data/raw/raw_corpus.jsonl  (source_type: mined_script, appended)

raw_corpus.jsonl [mined_script records only]
    → data_pipeline/synthesizer/claude_caller.py
    → data/processed/training_pairs.jsonl  (NL, LSL pairs)

training_pairs.jsonl
    → data_pipeline/processor/  (dedupe, filter, split)
    → data/training/train.jsonl
    → data/training/val.jsonl

train.jsonl
    → training/train.py  (Unsloth + LoRA SFT)
    → checkpoints/lsl-coder-v{N}/

checkpoints/lsl-coder-v{N}/
    → eval/runners/finetuned_runner.py
    → eval/results/finetuned_{timestamp}.jsonl
    → aggregator.py
    → eval_summary.json

eval_summary.json  +  checkpoints/lsl-coder-v{N}/
    → model_cards/push_to_hub.py
    → HuggingFace Hub
```

### Validator Subsystem Flow

```
generated_lsl (string)
    → lslint_wrapper.py
        ↓ lslint binary installed?  YES → parse lslint output
        ↓                           NO  → regex smoke check (brackets, event handlers)
    → {"syntax_valid": bool, "errors": [...]}

    → hallucination_detector.py
        ↓ extract all llFunction() calls from generated_lsl
        ↓ check each against function_list.json
    → {"hallucinated_functions": [...]}
```

---

## Anti-Patterns

### Anti-Pattern 1: Training Before Eval Harness Exists

**What people do:** Run the training loop immediately once data is ready, then write evals afterward to "confirm it worked."

**Why it's wrong:** Without a pre-training baseline, there is no evidence fine-tuning helped. Post-hoc evals are easily cherry-picked. The thesis of the project ("fine-tuning beats base + frontier models on narrow domain") is untestable.

**Do this instead:** Complete the harness through Phase 1. Run Qwen base on all 50 prompts. Record the baseline `eval_summary.json`. Only then start data collection.

---

### Anti-Pattern 2: Monolithic Data Script

**What people do:** Write one `prepare_data.py` that scrapes, mines, synthesizes, deduplicates, and splits in sequence.

**Why it's wrong:** Any stage failure requires re-running everything. Scraping is slow and rate-limited. Synthesis burns API budget. A monolith makes partial reruns impossible.

**Do this instead:** Each stage reads its input file and writes its output file. Stages are independently re-runnable. This is the pipeline's resume capability.

---

### Anti-Pattern 3: NL → LSL Synthesis Direction (via Claude)

**What people do:** Prompt Claude: "Write an LSL script that does X" and collect the output as training data.

**Why it's wrong:** Claude's LSL is mediocre — it hallucinates functions, uses outdated idioms, and misses Second Life-specific patterns. This would poison the dataset with exactly the failure modes the project is trying to fix.

**Do this instead:** Real script → Claude NL description. The LSL side of every pair comes from real, human-authored scripts. Claude only generates the natural language description, which it can do reliably.

---

### Anti-Pattern 4: Committing Large Model Artifacts to Git

**What people do:** Save checkpoint directories to the repository.

**Why it's wrong:** LoRA adapters are ~50MB, base-merged models are gigabytes. Git history becomes unusable.

**Do this instead:** `.gitignore` covers `checkpoints/` and `data/`. Publish via `push_to_hub.py` to HF Hub. Document the checkpoint name in `model_cards/README.md`.

---

## User-Facing Interface

The project has two user-facing surfaces:

1. **CLI (primary for development):** All runners are invoked via command-line scripts. `python eval/runners/qwen_base_runner.py --prompts eval/prompts/prompts.jsonl --output eval/results/`. The `--live` flag on API runners is the only runtime toggle.

2. **Hugging Face Model Page (primary for portfolio):** The HF Hub model card (`model_cards/README.md`) is the public artifact. It contains the thesis, methodology, eval results table, dataset provenance, and copy-paste inference instructions. This is what a recruiter or researcher reads.

There is no web UI, inference API, or interactive notebook for v1. Colab notebook exists only as a training fallback, not as a user interface.

---

## Integration Points

### External Services

| Service | Integration Pattern | Notes |
|---------|---------------------|-------|
| LSL Wiki (wiki.secondlife.com) | HTTP GET + BeautifulSoup HTML parse | Rate-limit politely (1 req/s). Pages are stable MediaWiki markup. |
| GitHub (source repos) | `git clone` or GitHub API for file listing | Filter by license field in repo metadata before cloning. |
| Claude API (synthesis) | `anthropic` Python SDK, batch calls | Budget cap: ~$30–60. Use `claude-3-5-haiku` for cost if `sonnet` burns budget. |
| OpenAI API (live eval) | `openai` Python SDK | Mock in Phases 1–3. Live only in Phase 4. |
| Hugging Face Hub | `huggingface_hub` Python SDK, `push_to_hub()` | Adapter + tokenizer only. Model card via `ModelCard` class. |

### Internal Boundaries

| Boundary | Communication | Contract |
|----------|---------------|----------|
| `data_pipeline/` → `data/` | File I/O (JSONL) | Scraper/miner write `raw/raw_corpus.jsonl`; synthesizer reads it; processor reads `processed/`, writes `training/` |
| `eval/runners/` → `eval/validators/` | Direct function call | Runner calls `validate(lsl_string)` → returns dict with `syntax_valid`, `hallucinated_functions` |
| `eval/runners/` → `eval/aggregator.py` | File I/O (JSONL) | Runner writes `results/{model}_{ts}.jsonl`; aggregator reads it |
| `training/` → `checkpoints/` | File I/O (HF format) | `save_pretrained()` writes adapter; `from_pretrained()` loads it in runners |
| `eval/` → `model_cards/` | File I/O (JSON) | Aggregator writes `eval_summary.json`; model card template reads it for results table |

---

## Sources

- [LLM Fine-Tuning Pipeline Architecture — SaM Solutions](https://sam-solutions.com/blog/llm-fine-tuning-architecture/)
- [Seven Stage Fine-Tuning Pipeline — Medium](https://medium.com/@noorfatimaafzalbutt/seven-stage-fine-tuning-pipeline-for-llm-ba16532cce65)
- [Eval Harness Engineering — DILR.ai](https://www.dilr.ai/blog/evaluation-harness-engineering)
- [Fine-tuning a Code LLM on Single GPU — Hugging Face Cookbook](https://huggingface.co/learn/cookbook/fine_tuning_code_llm_on_single_gpu)
- [Qwen2.5-Coder Fine-tuning Dataset Format — HF Discussion](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/discussions/19)
- [Data Formats for LLM Fine-Tuning — apxml](https://apxml.com/courses/synthetic-data-llm-pretrain-finetune/chapter-4-llm-fine-tuning-synthetic-data-enhancement/structuring-data-fine-tuning-frameworks)
- [Model Cards — Hugging Face Docs](https://huggingface.co/docs/hub/model-cards)
- [Unsloth Fine-tuning Guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide)
- [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)

---
*Architecture research for: domain-specific code LLM fine-tuning (LSL / lsl-coder)*
*Researched: 2026-05-08*
