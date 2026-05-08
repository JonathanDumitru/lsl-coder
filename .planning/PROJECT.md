# lsl-coder

## What This Is

lsl-coder is a fine-tuned small code model (Qwen2.5-Coder-1.5B base) that generates idiomatic, syntactically valid LSL (Linden Scripting Language) scripts for Second Life from natural-language descriptions. It is a learning + portfolio project by Jon (User Group LLC, 19 years in Second Life) being built openly from day one as a public, MIT-licensed repo with documented methodology, eval-first discipline, and an honest treatment of negative results.

## Core Value

A user describes what they want a Second Life object to do, in plain English, and lsl-coder produces working LSL that compiles and uses real `ll*` functions — beating the larger general-purpose frontier models (GPT-4, Claude) on this narrow domain by virtue of curated data and disciplined evaluation.

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] Public GitHub repo, MIT licensed, with a thesis-driven README, methodology, honest risk section, and week 2–4 milestone checklist
- [ ] Reproducible Python environment (uv-managed, Python 3.11). Local `pyproject.toml`: torch (MPS), transformers, datasets, tokenizers, mlx, mlx-lm, accelerate, anthropic, openai, httpx, pytest, ruff. Separate `requirements-colab.txt`: trl, peft, bitsandbytes (CUDA-only deps isolated)
- [ ] Repo skeleton: `data/`, `training/`, `eval/`, `data_pipeline/`, `model_cards/`
- [ ] Specification (not yet executed) for scraping the LSL Wiki function reference into a structured JSONL
- [ ] Specification (not yet executed) for mining 3–5 license-clean public LSL script repos
- [ ] Specification (not yet executed) for reverse-direction synthetic data generation: real LSL script → Claude-generated NL description → (NL, LSL) training pair
- [ ] Eval harness: 50-prompt placeholder held-out set with fixed schema, runner protocol, summary aggregator
- [ ] LSL syntax validator (4hr timeboxed spike on a real parser like lslint; regex smoke check fallback otherwise)
- [ ] Hallucinated-function detector that validates generated function calls against the scraped LSL Wiki function list
- [ ] Baseline runners for Qwen2.5-Coder base (real, local), GPT-4 (mocked in week 1), Claude (mocked in week 1) — interfaces wired so a single `--live` flag activates real APIs in Phase 4
- [ ] LoRA fine-tune on 3–5k curated examples via `mlx_lm.lora` CLI on Apple Silicon (primary path), with documented Colab Pro fallback using TRL + PEFT if local training is too slow or memory-bound
- [ ] Final eval: head-to-head head-to-head of fine-tuned model vs Qwen base, GPT-4, Claude on the 50-prompt graded set; report syntax pass rate, hallucination rate, idiomaticity (graded)
- [ ] GGUF quantization (Q4_K_M target) of the merged fine-tuned model — must run inference on M1/8GB via llama.cpp/Ollama/LM Studio with reasonable token throughput
- [ ] Model card published to Hugging Face Hub, license clearly marked, dataset provenance documented, both fp16 weights and GGUF variant attached

### Out of Scope

- Multi-turn chat / agentic LSL editing — out of scope. Focus is single-shot NL → LSL generation.
- Targeting > 1.5B params — out of scope. The published artifact must run on the lowest-bar Apple Silicon Mac (M1, 8GB unified memory); bigger models break that floor and also defeat the "small specialized model wins on narrow domain" thesis.
- Generating LSL alternatives (OSSL, Firestorm extensions) — out of scope. Vanilla Linden LSL only, to keep the eval target sharp.
- Building a Second Life client or in-world UI for the model — out of scope. CLI / notebook interface only for v1.
- Datasets > 50k examples — out of scope. Quality over quantity; 3–5k curated examples is the explicit thesis.
- Hosting an inference API — out of scope. Hugging Face Hub model release + run-locally instructions are sufficient.

## Context

- **Domain expertise:** Jon has 19 years in Second Life and deep LSL knowledge — including idioms, common anti-patterns, and intent-vs-implementation gaps that frontier models miss. This is the project's primary moat.
- **Learning track:** Currently working through Karpathy's *Zero to Hero* and IBM's GenAI courses on Coursera. The project is intentionally a vehicle for applying that curriculum end-to-end.
- **Hardware floor:** Published artifact must run inference on the lowest-bar Apple Silicon Mac — **M1, 8GB unified memory**. Most Second Life creators are on modest hardware; a model that needs a workstation has no audience. Training happens on Jon's larger machine (or Colab Pro fallback), but the shipped weights must fit and run on M1/8GB. This forces GGUF quantization (Q4_K_M target) for the public release.
- **No existing data:** The project starts from zero training data. Data acquisition (scrape + mine + synthesize) is itself a deliverable, not an input.
- **Eval-first discipline:** The harness must be scaffolded *before* the first training run. Without that, training metrics are vibes; with it, every run produces evidence.
- **Public from day one:** Portfolio value comes from documented methodology — including dead ends and negative results — not just from a successful final model.
- **Reverse-direction synthesis:** Cheaper and higher-quality than asking Claude to write LSL from scratch (Claude's LSL is mediocre and would poison the dataset). Real script → NL description preserves real-world LSL idioms.

## Constraints

- **Tech stack — Python 3.11, uv, torch (MPS), transformers, datasets, tokenizers, mlx, mlx-lm** for local; **trl, peft, bitsandbytes** isolated to a separate Colab-only requirements file — Pinned for reproducibility. Unsloth is *not* in the local stack: it requires CUDA and does not support Apple Silicon training as of May 2026. Apple's `mlx-lm` v0.31+ is the LoRA tool for on-device training.
- **Hardware floor — inference on M1, 8GB unified memory** — The shipped artifact must run on the lowest-bar Apple Silicon Mac. This caps base model size at ~1.5B params and mandates GGUF quantization (Q4_K_M) for the public release. Training may use any available machine (M5 Max preferred, Colab Pro fallback acceptable); inference reproducibility on M1/8GB is the hard line.
- **Timeline — 4 weeks (week 1 scaffold, weeks 2–4 data/train/eval)** — Time-boxed on purpose. Slip on training quality is acceptable; slip on shipping a public artifact is not.
- **Budget — minimal, < $100 total cloud + API spend** — Claude API spend on synthetic generation estimated at $30–60. Cloud fallback only if needed. No hosted inference.
- **Dataset size — 3–5k examples, not 50k** — Explicit constraint, not a default. Tests the "small + curated beats large + generic" hypothesis.
- **License — MIT for code, dataset license per source** — Code is MIT. Mined scripts retain their source license; redistribution gated on license clarity.
- **Eval discipline — eval harness scaffolded before any training run** — Hard prerequisite. No training before validators + runner protocol + 50-prompt placeholder set are in place.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Base model: Qwen2.5-Coder-1.5B | Strong code base at the smallest size that fits on-device with headroom for LoRA. Apache 2.0 license. | — Pending |
| Synthetic data direction: script → NL (not NL → script) | Real scripts encode real idioms. Asking Claude to write LSL from scratch would poison the dataset with non-idiomatic code. | — Pending |
| Training framework: `mlx-lm` (local, Apple Silicon) + TRL/PEFT (Colab fallback) | Unsloth was the original assumption but does not support Apple Silicon training as of May 2026 (CUDA-only). Apple's `mlx-lm` v0.31+ is the first-class on-device LoRA tool, with `mlx_lm.lora` CLI covering LoRA/QLoRA/DoRA. TRL+PEFT keeps the Colab fallback path on the standard HF rails. | — Pending |
| Eval-first: harness before training | Without a harness, training metrics are vibes. With it, every run produces evidence. | — Pending |
| Mocked GPT-4/Claude runners in week 1 | Saves API spend on a 50-prompt set that isn't graded yet; proves harness shape; activates with `--live` flag in Phase 4. | — Pending |
| Public repo from day one, MIT | Portfolio value comes from documented methodology. Dead ends and negative results are part of the artifact. | — Pending |
| Coarse 4-phase roadmap matching weeks 1–4 | One phase per week is a useful forcing function and matches Jon's stated framing. | — Pending |
| LSL parser: 4hr spike on lslint, regex smoke fallback | Real parser is high-value but high-risk install on macOS. Time-box prevents week 1 slip. | — Pending |
| Hardware floor: M1 / 8GB for inference; GGUF Q4_K_M as primary release format | Most Second Life creators run modest hardware. A model that needs a workstation has no audience. Q4_K_M of a 1.5B model fits comfortably in 8GB with room for KV cache. | — Pending |

---
*Last updated: 2026-05-08 after stack research correction (Unsloth → mlx-lm; Unsloth has no Apple Silicon training support as of May 2026)*
