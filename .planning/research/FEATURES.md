# Feature Research

**Domain:** Fine-tuned small code model — niche language (LSL), solo portfolio project
**Researched:** 2026-05-08
**Confidence:** HIGH (project scope, constraints, and portfolio norms are well-understood; LSL tooling is verified)

---

## Feature Landscape

Features are grouped by the six pipeline categories in the brief. Within each category, they are classified as Table Stakes, Differentiators, or Anti-Features. Week estimates assume a 4-week timeline with Week 1 as scaffold, Weeks 2–3 as data/train, Week 4 as eval/publish.

---

### Category 1: Data Pipeline

#### Table Stakes

| Feature | Why Expected | Complexity | Week | Notes |
|---------|--------------|------------|------|-------|
| LSL Wiki function reference scrape → structured JSONL | Without a ground-truth function list, hallucination detection has no reference set; the scrape also seeds the dataset | MED | 2 | Use `requests` + `BeautifulSoup`; target `lslwiki.digiworldz.com` or the official `wiki.secondlife.com` function pages; output schema: `{name, signature, description, category}` |
| Mine 3–5 license-clean public LSL repos | Provides real-world idiomatic scripts; basis for reverse-direction synthesis | MED | 2 | Confirmed candidates: `Outworldz/LSL-Scripts` (GPL-2.0 noted — verify redistribution terms), `OS-Development/LSL-Integrity`; track per-repo license in `data/sources.jsonl` |
| Reverse-direction synthesis: LSL script → Claude NL description → (NL, LSL) pair | Real scripts encode real idioms; avoids poisoning dataset with Claude-generated LSL | MED | 2–3 | Claude API spend: $30–60 estimated; batch via Anthropic SDK; store raw Claude response + parsed pair; flag any pairs where Claude output includes generated LSL (reject those) |
| Per-example provenance metadata in JSONL | Required for dataset card; required for license-gated redistribution decisions | LOW | 2 | Schema: `{source_repo, source_file, source_license, generation_method, date_scraped}` stored in every training example |
| Dataset deduplication and quality filter | Duplicate or degenerate examples inflate metrics without adding information | LOW | 2–3 | Exact-hash dedup on LSL field; length filter (reject < 5 tokens or > 2048 tokens); minimal regex sanity on LSL structure (`state` / `default` presence) |

#### Differentiators

| Feature | Value Proposition | Complexity | Week | Notes |
|---------|-------------------|------------|------|-------|
| NL diversity pass on synthetic prompts | Multiple phrasings of the same intent improve generalization; hiring managers recognize this discipline | MED | 3 | After initial synthesis, run a second Claude prompt: "Rephrase this description 3 ways"; adds ~3x coverage at marginal cost |
| Idiom-coverage heatmap over scraped functions | Visualizes which LSL functions are represented in training data vs the full API surface | MED | 4 | Cross-reference `data/sources.jsonl` provenance with the scraped function list; surface as a table in the methodology writeup |

#### Anti-Features

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| > 50k examples | "More data = better model" intuition | Defeats the explicit thesis ("small + curated beats large + generic"); balloons Claude API cost; makes quality review impossible | Hold to 3–5k; document the decision prominently |
| Crawling the Second Life Marketplace or user forums | More diverse real-world scripts | License ambiguity (Marketplace ToS, user content); very noisy signal-to-noise ratio | Stick to identified public MIT/BSD repos; note the tradeoff in the dataset card |
| NL → LSL direction for synthesis | Seems like the direct path | Claude's LSL generation quality is poor; would introduce non-idiomatic patterns into training data as ground truth | Use script → NL direction exclusively; document why in methodology |

---

### Category 2: Eval Harness

#### Table Stakes

| Feature | Why Expected | Complexity | Week | Notes |
|---------|--------------|------------|------|-------|
| 50-prompt held-out graded set with fixed schema | Without a fixed held-out set created before training, there is no way to claim improvement over baseline | MED | 1 | Schema: `{id, prompt_nl, difficulty, tags, expected_functions[]}`. Prompts must be written before any training run (eval-first discipline). Do not update the set after Week 1. |
| LSL syntax validator | "Syntax pass rate" is the most legible metric for hiring managers and LSL devs alike | MED | 1 | 4hr spike on `lslint` (Makopo/lslint on GitHub — confirmed active, macOS installable via source build); regex smoke fallback if lslint install fails on M5 Max. Fallback: check for `default {`, balanced braces, `ll` function call patterns. |
| Hallucinated-function detector | Hallucination rate is the second key metric; differentiates from surface-level syntax checking | LOW | 1 | Load scraped function list; parse model output for `ll*()` calls; check each against the list; emit per-example hallucination flag and aggregate rate. Dependency: LSL Wiki scrape must be complete first. |
| Baseline runners: Qwen2.5-Coder base (real), GPT-4 (mock), Claude (mock) | Without baselines, there is no way to demonstrate improvement; the comparison is the portfolio claim | MED | 1 | Use a common `Runner` interface: `run(prompt) → str`. Base runner: `transformers.pipeline` local inference. Mock runners: return static example outputs tagged `[MOCK]`. `--live` flag activates real API runners in Week 4. |
| Runner protocol: single entry point, output to JSONL, aggregate to summary CSV | Reproducibility; one command to reproduce any evaluation run | LOW | 1 | `python eval/run_eval.py --model [name] --prompt-set eval/prompts.jsonl --out eval/results/` |
| Summary aggregator: per-model syntax rate, hallucination rate, idiomaticity score | Produces the comparison table that is the project's main artifact | LOW | 1–4 | Idiomaticity: human-graded 1–3 scale on a 10-prompt sample each run (low effort, honest signal) |

#### Differentiators

| Feature | Value Proposition | Complexity | Week | Notes |
|---------|-------------------|------------|------|-------|
| Difficulty-stratified prompt set (easy / medium / hard) | Reveals whether fine-tuning helps most on simple or complex tasks — a real finding either way | LOW | 1 | Tag each prompt at creation time: easy = single event handler, medium = multi-function script, hard = state machine or external communication |
| Error taxonomy: syntax vs hallucination vs logic | Going beyond pass/fail to "what kind of failure" signals analytical depth | MED | 4 | Manual review of failures; add `error_type` field to results JSONL; summarize in model card |
| Negative result section in eval report | Shows intellectual honesty; what the model still gets wrong | LOW | 4 | If fine-tuned model does NOT beat baselines on certain difficulty tiers, document it — this is signal not noise |

#### Anti-Features

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| Automated semantic correctness checking (does the script do what the prompt asked?) | Seems like the right eval | Requires Second Life runtime execution or an LSL interpreter — neither is tractable in 4 weeks and < $100 | Syntax validity + hallucination rate + human idiomaticity scoring is sufficient and honest |
| LLM-as-judge for all 50 prompts | Automated quality scoring at scale | Adds API cost, introduces LLM-of-LLMs circularity, and the judge (Claude/GPT) may not know LSL idioms | Human spot-check on 10-prompt sample; document the limitation explicitly |

---

### Category 3: Training Loop

#### Table Stakes

| Feature | Why Expected | Complexity | Week | Notes |
|---------|--------------|------------|------|-------|
| LoRA fine-tune on Qwen2.5-Coder-1.5B via Unsloth | Core deliverable of the project | HIGH | 3 | Key LoRA config decisions: `r=16`, `lora_alpha=32`, target all linear layers (not just attention — research shows this produces better adaptation), `lora_dropout=0.05`. Document config in `training/config.yaml`. |
| Checkpoint saving at meaningful intervals | Allows recovery from training failures; allows comparison of intermediate checkpoints | LOW | 3 | Save every 50–100 steps; keep last 3 checkpoints; upload best checkpoint to HF Hub |
| Colab Pro fallback runbook | MPS routing may fail for certain LoRA configs; hiring managers check that you anticipated hardware risk | MED | 3 | Document in `training/RUNBOOK.md`: how to export data to Google Drive, mount in Colab, install Unsloth, point at the same config file. Test that the runbook works before it is needed. |
| Eval-during-train on held-out subset | Lets you catch overfitting early; produces loss curves that appear in the methodology writeup | MED | 3 | Use 10% of the 50-prompt eval set (5 prompts) for in-train eval; log eval loss to W&B; full eval only runs post-training |

#### Differentiators

| Feature | Value Proposition | Complexity | Week | Notes |
|---------|-------------------|------------|------|-------|
| W&B (Weights & Biases) experiment logging | Industry-standard tooling; produces shareable training curves; signals engineering maturity | LOW | 3 | `report_to="wandb"` in `TrainingArguments`; log custom metrics: syntax pass rate at eval checkpoints. Free tier is sufficient. |
| Documented LoRA hyperparameter rationale | Explains why r=16 not r=4; why all linear layers not just q/v. Shows you understand what you're tuning, not just copying defaults | LOW | 3 | One section in `training/METHODOLOGY.md`; cite the Hu et al. LoRA paper and Databricks efficient fine-tuning guide for r/alpha reasoning |
| MLX path documented (Apple Silicon native) | Shows awareness of the full Apple Silicon toolchain; relevant for a growing number of practitioners | MED | 3 | Document MLX-LM training command as an alternative if Unsloth/MPS proves unstable; note tradeoffs (MLX is faster on M-series but less ecosystem support) |

#### Anti-Features

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| Full fine-tune (not LoRA) | "More parameters tuned = better" intuition | Requires 10–40x the GPU memory; impossible on 1.5B model within local hardware constraints; defeats the efficiency thesis | LoRA with well-chosen rank; document why in methodology |
| > 1.5B parameter base model | "Bigger model = better outputs" intuition | Breaks MPS local training; adds cloud cost; defeats "small specialized model wins" thesis | Hold to Qwen2.5-Coder-1.5B; note that Qwen2.5-Coder-7B is the obvious next experiment if the thesis holds |
| Multiple base model comparisons (Phi-3, Llama, Qwen) | "Which base model is best for LSL?" is an interesting question | Doubles or triples training time; fragments eval interpretation; out of scope for 4 weeks | Choose Qwen2.5-Coder-1.5B and defend the choice in methodology; defer multi-base comparison to a follow-on |

---

### Category 4: Documentation and Portfolio Polish

#### Table Stakes

| Feature | Why Expected | Complexity | Week | Notes |
|---------|--------------|------------|------|-------|
| Thesis-driven README | Hiring managers spend < 2 minutes on a repo; the README must state the claim, the method, and the result in that order | MED | 1 | Structure: (1) one-sentence thesis, (2) what makes this hard, (3) approach, (4) results table, (5) how to run. Write v1 in Week 1 with placeholder results; fill in Week 4. |
| Methodology writeup (`docs/METHODOLOGY.md`) | Shows you understand *why* you made each decision, not just that you made it | MED | 1+4 | Draft in Week 1 (decisions and rationale); annotate in Week 4 (what happened vs what was planned). Dead ends and surprises belong here. |
| Honest risk / limitations section | Distinguishes portfolio-grade work from student projects; LSL devs will immediately know if you are overclaiming | LOW | 4 | Topics: eval can't test semantic correctness; training set may have license edge cases; model not tested in-world; known failure modes from error taxonomy |
| Week-by-week milestone log | Shows consistent forward progress; commit history should corroborate it | LOW | 1–4 | Update `PROGRESS.md` weekly; include what was planned, what was done, and what changed. This is a portfolio artifact not a private journal. |

#### Differentiators

| Feature | Value Proposition | Complexity | Week | Notes |
|---------|-------------------|------------|------|-------|
| Domain expertise section in README | "I have 19 years in Second Life and know what LSL idioms look like" is a moat no other portfolio project can copy | LOW | 1 | 2–3 paragraphs: what LSL is, why frontier models fail at it, what idiomatic LSL looks like vs what Claude generates. Concrete examples are compelling. |
| Architecture diagram (data flow) | Helps hiring managers visualize the end-to-end pipeline in seconds; valued signal per research | MED | 4 | Mermaid diagram in README: scrape → mine → synthesize → deduplicate → train → eval → publish. Keep it simple. |
| Negative results documented openly | Unusual intellectual honesty; directly addresses the "research-only mindset" critique | LOW | 4 | If fine-tuned model underperforms on certain task types, write it up. "The model struggles with state machines" is a finding, not a failure. |
| Commit history that tells a story | Hiring managers check commit history for polish signals | LOW | 1–4 | Meaningful commit messages; no giant "add everything" commits; PRs or branches for major phases signal engineering habits |

#### Anti-Features

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| Blog post / Medium writeup as primary documentation | Seems like good outreach | Adds scope; blog posts are not versioned with the code; hiring managers want to see docs in the repo | Write `docs/METHODOLOGY.md` in the repo; optionally link to a blog post later |
| Glossy marketing README with no methodology | Looks professional to non-ML readers | ML hiring managers specifically look for methodology depth and honest limitations; a marketing README signals shallow understanding | Lead with thesis and method, not with "this is amazing" |

---

### Category 5: Reproducibility

#### Table Stakes

| Feature | Why Expected | Complexity | Week | Notes |
|---------|--------------|------------|------|-------|
| `uv` lockfile committed to repo (`uv.lock`) | Without a lockfile, "pip install -r requirements.txt" will silently diverge on different machines | LOW | 1 | `uv lock` generates a cross-platform lockfile; commit it; document `uv sync --locked` as the setup command in README |
| Pinned Python version (3.11 via `.python-version`) | Torch / Unsloth behavior can differ across Python minors | LOW | 1 | Add `.python-version` file with `3.11`; document in README setup section |
| `data_pipeline/` scripts are idempotent and deterministic | Anyone cloning the repo should get the same dataset from the same sources | MED | 2 | Scrape with seed URLs and deterministic sort; cache raw responses in `data/raw/` (gitignored); re-running produces identical `data/processed/` |
| Smoke test suite (`tests/test_smoke.py`) | Catches environment regressions before a 2-hour training run starts | LOW | 1–2 | Tests: (1) import all major deps successfully, (2) tokenizer loads on Qwen2.5-Coder-1.5B, (3) LSL function list loads, (4) eval runner produces valid JSONL on one mock prompt |
| `training/RUNBOOK.md` (local + Colab paths) | Reproducibility requires not just code but the narrative of how to run it | LOW | 3 | Cover: environment setup, how to launch training, how to resume from checkpoint, how to run eval after training |

#### Differentiators

| Feature | Value Proposition | Complexity | Week | Notes |
|---------|-------------------|------------|------|-------|
| CI smoke tests on GitHub Actions (macOS runner) | Shows the project works on a fresh machine; signals engineering maturity | MED | 2 | Free tier GitHub Actions; run `pytest tests/test_smoke.py` on push; exclude actual training from CI (too slow/large) |
| Dataset version pinning (hash-based) | Reproducibility extends to data, not just code | LOW | 2 | SHA-256 hash of `data/processed/train.jsonl` logged to `data/MANIFEST.md` with date; any re-generation must produce a matching hash or document why it differs |

#### Anti-Features

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| Docker container for the full training environment | "Maximum reproducibility" | On Apple Silicon with MPS, Docker cannot pass through the GPU; adds significant setup complexity with no benefit for a local-first project | `uv` + lockfile + `.python-version` + runbook is sufficient; note Docker limitation explicitly |
| Conda / Poetry instead of uv | Familiar to some practitioners | uv is faster, simpler, and the modern standard (2024–2025); switching mid-project adds risk | Commit to uv from day one |

---

### Category 6: Publication

#### Table Stakes

| Feature | Why Expected | Complexity | Week | Notes |
|---------|--------------|------------|------|-------|
| Model published to Hugging Face Hub | Without a HF Hub release, there is no publicly accessible artifact; the project exists only on GitHub | LOW | 4 | Use `push_to_hub=True` in Trainer or manual `model.push_to_hub("username/lsl-coder")`; include LoRA adapter weights; tag as `lsl`, `second-life`, `code-generation` |
| Model card (`model_cards/lsl-coder.md`) | HF Hub surfaces the model card as the primary documentation; required for discoverability and trust | MED | 4 | Required fields: model description, intended uses, out-of-scope uses, training data (with license provenance), evaluation results (the comparison table), known limitations, how to run. Follow the HF annotated model card template. |
| Dataset card published alongside dataset | If publishing the dataset, a dataset card is required for HF Hub indexing | MED | 4 | Fields: dataset description, source licenses, generation method, size, known biases, how to use. Note: publish only examples from license-clear sources; document the filter. |
| Clear run-locally instructions in README and model card | Hiring managers and LSL devs will not use the model if they cannot figure out how to run it in 5 minutes | LOW | 4 | Minimal example: `from transformers import pipeline; pipe = pipeline("text-generation", model="username/lsl-coder"); print(pipe("Write an LSL script that..."))` |

#### Differentiators

| Feature | Value Proposition | Complexity | Week | Notes |
|---------|-------------------|------------|------|-------|
| Gradio demo on HF Spaces (optional, time-permitting) | Free hosting; makes the model immediately tryable without Python setup; hiring managers value demo links | MED | 4 | Simple two-panel UI: NL prompt in, LSL code out. If time runs short, skip — model card + run-locally is sufficient. Do not sacrifice eval quality for a demo. |
| Eval results table in model card (not just in README) | Model card is the artifact that persists on HF Hub; results must live there | LOW | 4 | Copy the comparison table (lsl-coder vs Qwen base vs GPT-4 vs Claude) into the model card with methodology footnotes |
| HF Hub tags for discoverability | `lsl`, `second-life`, `linden-scripting-language`, `code-generation`, `qwen2.5-coder`, `lora`, `unsloth` | LOW | 4 | Done in model card metadata YAML; 15-minute task; significant discoverability impact within the HF community |

#### Anti-Features

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| Hosted inference API (Replicate, Modal, Render) | "Users can try it without Python" | Out of scope per PROJECT.md; adds cost, maintenance burden, and surface area; not required for portfolio credibility | HF Spaces Gradio demo is free and sufficient if a live demo is desired |
| Multi-turn chat interface | "More useful for LSL devs" | Out of scope per PROJECT.md; fundamentally different system design; dilutes the thesis | Single-shot NL → LSL; document that multi-turn is the natural v2 |
| PyPI package release | Seems professional | No user base to justify it; adds versioning and maintenance overhead | GitHub repo + HF Hub is the correct distribution channel for a model artifact |

---

## Feature Dependencies

```
[LSL Wiki Scrape → JSONL]
    └──required by──> [Hallucinated-function Detector]
    └──required by──> [Idiom-coverage Heatmap]
    └──feeds──> [Dataset Deduplication & Quality Filter]

[LSL Repo Mining]
    └──feeds──> [Reverse-direction Synthesis]
    └──feeds──> [Dataset Deduplication & Quality Filter]

[Reverse-direction Synthesis]
    └──requires──> [LSL Repo Mining]
    └──feeds──> [Dataset Deduplication & Quality Filter]

[Dataset Deduplication & Quality Filter]
    └──produces──> [Training Examples JSONL]
    └──produces──> [Provenance Metadata]

[50-prompt Graded Eval Set] ←─ must exist before Week 2 starts
    └──required by──> [Baseline Runners]
    └──required by──> [Eval-during-train]
    └──required by──> [Final Eval & Comparison Table]

[LSL Syntax Validator]
    └──required by──> [Baseline Runners] (to score outputs)
    └──required by──> [Final Eval & Comparison Table]

[Hallucinated-function Detector]
    └──requires──> [LSL Wiki Scrape → JSONL]
    └──required by──> [Final Eval & Comparison Table]

[Baseline Runners] (Qwen base + mocked GPT-4/Claude)
    └──required by──> [Final Eval & Comparison Table]

[Training Examples JSONL]
    └──required by──> [LoRA Fine-tune]

[LoRA Fine-tune]
    └──required by──> [Final Eval & Comparison Table]
    └──required by──> [Model Published to HF Hub]

[Final Eval & Comparison Table]
    └──required by──> [Model Card]
    └──required by──> [Honest Limitations Section]

[uv Lockfile + Pinned Python]
    └──required by──> [Smoke Tests]
    └──required by──> [CI on GitHub Actions]
    └──underpins all other categories]
```

### Dependency Notes

- **Eval harness before training:** The 50-prompt graded set, syntax validator, hallucination detector, and baseline runners must all exist before the first LoRA training run. This is a hard sequencing constraint, not a preference.
- **LSL Wiki scrape before hallucination detector:** The detector needs the canonical function list as its reference set. The scrape is a Week 2 task; the detector scaffold should be wired in Week 1 with a placeholder list.
- **Provenance metadata throughout data pipeline:** License tracking must be recorded per-example at ingestion time, not added retroactively. Adding it later is error-prone and often incomplete.
- **Dataset card requires provenance metadata:** Cannot write an accurate dataset card without per-source license information already captured in the JSONL.
- **Gradio demo is an optional terminal leaf:** It has no downstream dependencies and can be cut without affecting any other feature. It should be the last thing attempted in Week 4 if time remains.

---

## MVP Definition

### Launch With (v1) — All Required for Portfolio Credibility

- [ ] Thesis-driven README with results table — the artifact that hiring managers read first
- [ ] uv lockfile + pinned Python + smoke tests — reproducibility table stakes
- [ ] LSL Wiki scrape → JSONL — required for hallucination detection and dataset provenance
- [ ] Mine 3–5 license-clean repos + reverse-direction synthesis → 3–5k examples — the training data
- [ ] Per-example provenance metadata — required for dataset card and honest license handling
- [ ] Dataset deduplication and quality filter — data quality is the thesis
- [ ] 50-prompt graded held-out eval set with fixed schema — no training without this
- [ ] LSL syntax validator (lslint or regex fallback) — primary eval metric
- [ ] Hallucinated-function detector — secondary eval metric; the differentiating signal
- [ ] Baseline runners: Qwen base (real), GPT-4 (mock→live), Claude (mock→live)
- [ ] LoRA fine-tune on Qwen2.5-Coder-1.5B via Unsloth — the model
- [ ] Final eval: comparison table, syntax rate, hallucination rate, idiomaticity — the result
- [ ] Model card on HF Hub with eval results and license provenance — the public artifact
- [ ] `training/RUNBOOK.md` covering local + Colab paths — reproducibility
- [ ] Honest limitations section — distinguishes portfolio-grade from student-grade work

### Add After Validation (v1.x)

- [ ] W&B experiment logging — add if it does not meaningfully delay Week 3 training; skip if it adds friction
- [ ] CI smoke tests on GitHub Actions — add in Week 2 if setup is < 2 hours; defer if not
- [ ] NL diversity pass on synthetic prompts — add if synthesis budget allows after initial 3–5k
- [ ] Idiom-coverage heatmap — add in Week 4 if analysis time allows; high-value documentation artifact
- [ ] Architecture diagram (Mermaid) in README — add in Week 4; low effort, high communication value
- [ ] Error taxonomy in eval report — add when reviewing Week 4 failures; low effort given the eval JSONL already exists

### Future Consideration (v2+)

- [ ] Gradio demo on HF Spaces — defer until v1 artifacts are fully published and stable
- [ ] Difficulty-stratified eval analysis blog post — defer; write v2 artifact after repo is public
- [ ] Multi-base model comparison (Phi-3, Llama-3.2) — natural follow-on experiment to test base model sensitivity
- [ ] MLX-native training path — document the path in v1 runbook; full MLX pipeline is a v2 experiment

---

## Feature Prioritization Matrix

| Feature | Portfolio Value | Implementation Cost | Priority |
|---------|----------------|---------------------|----------|
| Thesis-driven README | HIGH | LOW | P1 |
| 50-prompt graded eval set | HIGH | MED | P1 |
| LSL syntax validator | HIGH | MED | P1 |
| Hallucinated-function detector | HIGH | LOW | P1 |
| Baseline runners (mock + real) | HIGH | MED | P1 |
| Reverse-direction synthesis pipeline | HIGH | MED | P1 |
| LoRA fine-tune (Unsloth) | HIGH | HIGH | P1 |
| Model card + HF Hub publish | HIGH | MED | P1 |
| uv lockfile + smoke tests | MED | LOW | P1 |
| Provenance metadata per example | MED | LOW | P1 |
| Runbook (local + Colab) | MED | LOW | P1 |
| W&B experiment logging | MED | LOW | P2 |
| CI on GitHub Actions | MED | MED | P2 |
| NL diversity pass | MED | MED | P2 |
| Domain expertise section in README | HIGH | LOW | P2 |
| Negative results documented | HIGH | LOW | P2 |
| Architecture diagram | MED | LOW | P2 |
| Error taxonomy | MED | LOW | P2 |
| Idiom-coverage heatmap | MED | MED | P3 |
| Gradio demo on HF Spaces | LOW | MED | P3 |
| Dataset card published | MED | LOW | P1 |

**Priority key:**
- P1: Must ship in the 4-week window
- P2: Ship if it does not threaten the Week 4 publish deadline
- P3: Ship only after all P1 and P2 are done; cut if time is short

---

## Competitor / Comparable Project Analysis

There are no direct competitors (no other fine-tuned LSL model exists publicly as of research date). Comparison is against the reference class of niche-domain fine-tuning portfolio projects on HF Hub.

| Criterion | Typical niche fine-tune portfolio | lsl-coder target |
|-----------|-----------------------------------|------------------|
| Eval discipline | Often absent or post-hoc | Eval harness scaffolded before first training run |
| Baseline comparison | Usually skipped | Head-to-head vs Qwen base + GPT-4 + Claude |
| Hallucination detection | Rarely addressed | Domain-specific function-level checker |
| Data provenance | Often undocumented | Per-example license tracking in JSONL |
| Negative results | Almost never published | Explicit section in methodology and model card |
| Demo | Gradio with no methodology | Methodology-first; demo is optional |
| Reproducibility | requirements.txt, no lockfile | uv lockfile, smoke tests, runbook |

---

## Sources

- [Makopo/lslint — LSL syntax validator, GitHub](https://github.com/Makopo/lslint) — confirmed active, macOS buildable
- [Outworldz/LSL-Scripts — license-clean LSL script corpus](https://github.com/Outworldz/LSL-Scripts)
- [Hugging Face Model Card Guidebook](https://huggingface.co/docs/hub/en/model-card-guidebook)
- [Hugging Face Dataset Cards](https://huggingface.co/docs/hub/datasets-cards)
- [Hugging Face Annotated Model Card Template](https://huggingface.co/docs/hub/model-card-annotated)
- [How to Fine-tune Open LLMs in 2025 — philschmid.de](https://www.philschmid.de/fine-tune-llms-in-2025)
- [Databricks: Efficient Fine-Tuning with LoRA](https://www.databricks.com/blog/efficient-fine-tuning-lora-guide-llms) — r/alpha rationale
- [W&B: Enhanced LLM Fine-tuning](https://wandb.ai/site/solutions/llm-fine-tuning/) — logging integration
- [Detecting Hallucinations via AST Analysis — arXiv](https://arxiv.org/html/2601.19106v1) — validation approach for generated code
- [ML Engineer Portfolio Projects That Will Get You Hired — interviewnode.com](https://www.interviewnode.com/post/ml-engineer-portfolio-projects-that-will-get-you-hired-in-2025)
- [Synthetic Data Generation Strategies — scale.com](https://scale.com/blog/synthetic-data-fine-tuning-llms)
- [uv Locking Environments — astral.sh](https://docs.astral.sh/uv/pip/compile/)

---

*Feature research for: lsl-coder fine-tuning portfolio project*
*Researched: 2026-05-08*
