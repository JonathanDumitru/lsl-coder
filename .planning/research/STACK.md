# Stack Research

**Domain:** LLM fine-tuning — small code model, Apple Silicon, domain-specific (LSL/Second Life)
**Researched:** 2026-05-08
**Confidence:** HIGH (all versions verified against PyPI as of May 2026)

---

## Critical Pre-Decision: The Unsloth/MLX Compatibility Problem

> **The project brief assumes "Unsloth + MLX preferred." This assumption is wrong as of May 2026 and must be resolved before Week 1 begins.**

Unsloth's training backend **does not support Apple Silicon**. It requires NVIDIA CUDA (≥7.0 compute capability), with AMD/Intel GPU support added recently. MLX training is listed as "coming soon" on unsloth.ai but is not shipped. Running `pip install unsloth` on macOS and attempting training raises `"No NVIDIA GPU found. Unsloth currently only supports GPUs."` (GitHub issue #685, confirmed closed as duplicate; unsloth.ai docs state MLX training "coming very soon" but not available as of May 2026).

**Consequence:** The project needs TWO distinct training stacks, not one, and they are not interchangeable:

| Path | When | Tool | Notes |
|------|------|------|-------|
| **Primary (local/M5 Max)** | All dev-loop iterations, fast experiments | `mlx-lm` (Apple's own) | Native Metal, first-class Apple Silicon |
| **Fallback (Colab Pro)** | Full training run if local proves too slow | TRL + PEFT + Accelerate | Standard HuggingFace stack, CUDA |

This is a harder split than "Unsloth + MLX." The upside: `mlx-lm` is purpose-built for Apple Silicon and handles Qwen2.5 models natively.

---

## Recommended Stack

### Core Technologies

| Technology | Pinned Version | Purpose | Why Recommended |
|------------|---------------|---------|-----------------|
| Python | 3.11.x | Runtime | Project spec; all HF libs support 3.10+; 3.11 is tested and stable on macOS with MPS; avoid 3.12+ until ecosystem fully catches up |
| uv | latest (0.6.x) | Env + dep management | Project spec; dramatically faster than pip+venv; native lockfile support for reproducibility |
| PyTorch | 2.6.0 (MPS path) | Tensor compute | Stable MPS support landed in 2.4+; 2.6.0 is the last stable before 2.7 nightly traps; bfloat16 on MPS is still slow — use float16 or float32 |
| mlx | 0.31.2 | Apple Silicon compute | Apple's own framework; unified memory, Metal-native; **the right training backend for M5 Max** |
| mlx-lm | 0.31.3 | LoRA fine-tuning on Apple Silicon | Official Apple ML Explore package; supports Qwen2.5 models natively; LoRA, QLoRA, DoRA, full fine-tune |
| transformers | 5.8.0 | Model loading, tokenization, inference | Required for HF Hub integration, dataset processing, eval; PyTorch 2.4+ required |
| datasets | 4.8.5 | Dataset loading and processing | JSONL, HF Hub, streaming; the standard for building training sets |
| tokenizers | 0.23.1 | Fast Rust tokenizer | Qwen2.5 uses BPE; required by transformers; Rust binary, no macOS issues |
| huggingface-hub | 1.14.0 | Model + dataset upload/download | Model card publishing, repo creation, upload pipeline |

### Training Path A: Local / Apple Silicon (Primary)

| Technology | Pinned Version | Purpose | Why |
|------------|---------------|---------|-----|
| mlx-lm | 0.31.3 | LoRA training on M5 Max | `mlx_lm.lora` CLI; supports Qwen2.5-Coder-1.5B; SFT out of the box; uses unified memory (no VRAM limit) |
| mlx | 0.31.2 | MLX compute backend | Direct dependency of mlx-lm; Metal-accelerated |

**Install (Path A — local):**
```bash
pip install mlx-lm==0.31.3
# mlx 0.31.2 is a transitive dep; will install automatically
```

**Basic training invocation:**
```bash
mlx_lm.lora \
  --model Qwen/Qwen2.5-Coder-1.5B \
  --train \
  --data ./data/train \
  --batch-size 4 \
  --num-layers 8 \
  --iters 1000 \
  --val-batches 25 \
  --learning-rate 1e-4 \
  --lora-rank 8 \
  --save-every 100
```

Data format: JSONL with `{"prompt": "...", "completion": "..."}` or chat-format `{"messages": [...]}`.

### Training Path B: Colab Pro / CUDA (Fallback)

| Technology | Pinned Version | Purpose | Why |
|------------|---------------|---------|-----|
| trl | 1.3.0 | SFTTrainer, training loop | Standard HF training wrapper; SFTTrainer is the right abstraction for instruction fine-tuning |
| peft | 0.19.1 | LoraConfig, adapter management | The canonical LoRA implementation; integrates with SFTTrainer |
| accelerate | 1.13.0 | Device management, mixed precision | Required by TRL; handles CUDA device routing on Colab |
| bitsandbytes | 0.43.x | 4-bit QLoRA (Colab only) | QLoRA requires bitsandbytes; **CUDA-only, do NOT install in local env** |

> **Note on Unsloth (Colab):** Unsloth *can* be used on Colab's NVIDIA T4/A100. It wraps TRL+PEFT with custom CUDA kernels for 2x speed. Add it to the Colab-specific requirements if desired: `pip install "unsloth[colab-new]"`. But don't make it a local dependency — it installs on macOS and then fails at runtime.

### Data + Eval + Observability

| Library | Pinned Version | Purpose | When to Use |
|---------|---------------|---------|-------------|
| datasets | 4.8.5 | Load/write JSONL, HF datasets | All data pipeline work; `load_dataset("json", data_files=...)` pattern |
| lm-eval | 0.4.x (lm-evaluation-harness) | Standard LLM benchmarking | Run HumanEval / MBPP as sanity checks against base model; **not** your primary LSL eval |
| bigcode-evaluation-harness | latest from GitHub | Code model eval framework | Custom task support; add LSL eval as a custom task; more appropriate than lm-eval for code |
| anthropic | 0.28.x | Claude API for synthetic data | Script → NL description pipeline; use `claude-3-haiku` for cost, `claude-sonnet` for quality |
| tenacity | latest | Retry logic for API calls | Required for Claude API synthetic data pipeline; handle rate limits gracefully |
| tensorboard | 2.x | Training loss curves | Local, zero-config, no external account; sufficient for a solo project |

### Development Tools

| Tool | Purpose | Notes |
|------|---------|-------|
| uv | Virtualenv + lockfile | `uv sync --frozen` for exact reproduction; pin with `uv.lock` |
| ruff | Linting + formatting | Replaces black + flake8; single tool, fast |
| jupyter / nbformat | Notebook eval runner | eval harness can run in a notebook for the 50-prompt graded set |
| lslint | LSL syntax validator | 4hr spike recommended; install via Homebrew or build from source; regex fallback if install fails |
| huggingface-cli | Model card push | `huggingface-cli upload` for final model card publish |

---

## Installation

### Local (Apple Silicon — Path A)

```bash
# Create and activate env
uv venv --python 3.11
source .venv/bin/activate

# Core ML stack (local/MPS path)
uv pip install mlx-lm==0.31.3

# HF ecosystem (dataset building, eval, upload)
uv pip install \
  transformers==5.8.0 \
  datasets==4.8.5 \
  tokenizers==0.23.1 \
  huggingface-hub==1.14.0 \
  accelerate==1.13.0

# Data pipeline
uv pip install \
  anthropic \
  tenacity

# Eval
uv pip install tensorboard
# Optional: lm-eval for standard benchmarks
uv pip install lm-eval

# Dev tools
uv pip install --dev ruff jupyter

# IMPORTANT: Set MPS fallback env var for any PyTorch-based tools
# Add to .env or shell profile:
# export PYTORCH_ENABLE_MPS_FALLBACK=1
```

### Colab Pro (Path B — CUDA fallback)

```bash
# Install in Colab cell (do NOT put in local pyproject.toml)
!pip install trl==1.3.0 peft==0.19.1 accelerate==1.13.0 bitsandbytes

# Optional Unsloth acceleration (Colab only):
!pip install "unsloth[colab-new]"
```

### pyproject.toml structure (uv-managed)

```toml
[project]
name = "lsl-coder"
version = "0.1.0"
requires-python = ">=3.11,<3.12"
dependencies = [
    "mlx-lm==0.31.3",
    "transformers==5.8.0",
    "datasets==4.8.5",
    "tokenizers==0.23.1",
    "huggingface-hub==1.14.0",
    "accelerate==1.13.0",
    "anthropic>=0.28.0",
    "tenacity>=8.0.0",
    "tensorboard>=2.15.0",
]

[tool.uv]
dev-dependencies = [
    "ruff",
    "jupyter",
    "lm-eval",
]
```

> **Do NOT add** `trl`, `peft`, `bitsandbytes`, or `unsloth` to `pyproject.toml`. They belong in a separate Colab requirements file (`requirements-colab.txt`) to keep the local env clean and reproducible.

---

## Alternatives Considered

| Our Choice | Alternative | Why Not |
|------------|-------------|---------|
| mlx-lm (local training) | Unsloth (local) | Unsloth doesn't support Apple Silicon/MPS as of May 2026 — would fail at runtime |
| mlx-lm (local training) | TRL+PEFT+MPS | MPS has numerous unsupported ops for training; bfloat16 is 10x slower on MPS; mlx-lm avoids all this by using MLX natively |
| mlx-lm (local training) | Axolotl on macOS | Axolotl macOS support is partial; QLoRA/bitsandbytes unavailable; not worth the config complexity for a solo project |
| tensorboard | Weights & Biases | W&B is great but overkill for solo/portfolio; adds external account dependency; tensorboard ships with TensorFlow and is zero-config |
| tensorboard | trackio | trackio is HuggingFace's WandB alternative; newer, less community docs, no meaningful advantage for local solo work |
| custom LSL eval harness | standard HumanEval only | HumanEval doesn't test LSL; a custom 50-prompt graded set directly measures the thesis claim |
| Python 3.11 | Python 3.12+ | 3.12 dropped some implicit imports that MLX and older HF libs relied on; 3.11 is the sweet spot — supported by all libs, stable on macOS |
| anthropic SDK | OpenAI SDK | GPT-4 LSL quality is mediocre per project brief; Claude Haiku/Sonnet is the synthetic data generator of choice |

---

## What NOT to Use

| Avoid | Why | Use Instead |
|-------|-----|-------------|
| **Unsloth (local/macOS)** | Raises "No NVIDIA GPU found" at training time; MLX support is "coming soon" but not shipped as of May 2026; will break the dev loop | `mlx-lm` for local training |
| **Axolotl on macOS** | Partial MPS support; no QLoRA/bitsandbytes; complex config for minimal gain on Apple Silicon; community reports numerous issues | `mlx-lm` (simple CLI) or TRL on Colab |
| **LLaMA-Factory on macOS** | FP16 mixed precision requires CUDA; training on MPS throws errors; community confirms it doesn't work for training on M-series Macs | `mlx-lm` |
| **bitsandbytes (local)** | CUDA-only library; even the WIP MPS backend (`mps-bitsandbytes`) is experimental and not production-ready; will install but fail at runtime on MPS | MLX native quantization via `mlx-lm` |
| **PyTorch nightly** | Nightly builds on macOS have broken MPS repeatedly; pin to 2.6.0 stable | PyTorch 2.6.0 stable |
| **torch.compile on MPS** | MPS compiler support is early-stage in PyTorch 2.5/2.6; will silently fall back to CPU or crash; don't use `@torch.compile` in MPS training scripts | Avoid; MLX has its own JIT |
| **bfloat16 on MPS** | MPS bfloat16 routes through unoptimized code paths — up to 10x slower than float16; use float16 or float32 for MPS paths | float16 (MPS) or bfloat16 (CUDA Colab) |
| **DeepSpeed / FSDP** | CUDA/distributed only; does nothing useful on a single Apple Silicon device | Not needed at 1.5B params on 128GB unified memory |
| **lighteval** | HuggingFace's new harness is still maturing; less community adoption, fewer code-specific tasks than lm-eval or bigcode-eval-harness | lm-eval + custom harness |
| **GPT-4 for synthetic LSL data** | Per project brief, GPT-4's LSL output is mediocre and would poison the dataset with non-idiomatic code | Real script → Claude NL description pipeline |

---

## Stack Patterns by Training Path

**If training locally on M5 Max (default path):**
- Use `mlx-lm==0.31.3` for LoRA training
- Use `mlx_lm.lora` CLI — no Python training script needed for initial runs
- Data must be JSONL in mlx-lm format (prompt/completion or messages)
- Eval: run inference via `mlx_lm.generate` or load adapter with transformers for eval harness
- Observability: `mlx_lm.lora` prints loss/tokens-per-second; pipe to tensorboard via callbacks or manual logging

**If training on Colab Pro (fallback):**
- Use TRL `SFTTrainer` + PEFT `LoraConfig`
- Use `bitsandbytes` for QLoRA (4-bit) to fit in T4/A100 headroom
- `report_to="tensorboard"` or `report_to="wandb"` in `TrainingArguments`
- Optionally add `unsloth[colab-new]` for 2x throughput

**For the eval harness (both paths):**
- Run inference locally (mlx-lm or transformers with CPU/MPS)
- Feed to custom Python runner: load 50 prompts → generate → validate with lslint → score
- `lm-eval` for baseline HumanEval/MBPP comparisons (sanity only, not the thesis eval)

---

## Version Compatibility Matrix

| Package | Version | Compatible With | Notes |
|---------|---------|-----------------|-------|
| mlx-lm 0.31.3 | mlx 0.31.2 | Requires Python >=3.8; works with 3.11 | mlx 0.31.2 requires Python >=3.10; 3.11 is in the intersection |
| transformers 5.8.0 | Python >=3.10, PyTorch 2.4+ | Use for inference/eval/upload; not needed for mlx-lm training path |
| datasets 4.8.5 | Python >=3.10 | Compatible with transformers 5.x |
| trl 1.3.0 (Colab) | peft 0.19.1, accelerate 1.13.0, transformers 5.x | CUDA required for SFTTrainer with bitsandbytes |
| peft 0.19.1 (Colab) | transformers 5.x, accelerate 1.13.0 | LoRA adapters produced on Colab are compatible with transformers for local inference |
| tokenizers 0.23.1 | Python >=3.10 | Rust binary; no macOS issues |
| Python 3.11 | All above | All HF ecosystem libs support 3.11; MLX >=3.10 |

> **Adapter portability:** LoRA adapters trained with `mlx-lm` can be fused and exported to standard HF format via `mlx_lm.fuse`. This produces a regular safetensors model loadable with `transformers`. This is the path to HuggingFace Hub upload regardless of which training path is used.

---

## Apple Silicon Viability Per Library

| Library | Apple Silicon Status | Notes |
|---------|---------------------|-------|
| mlx-lm | NATIVE — purpose-built | First-class Metal support; this is the right tool |
| mlx | NATIVE — purpose-built | Apple's own framework |
| transformers | PARTIAL — MPS | Works for inference; training on MPS has known op gaps; use for inference/eval only locally |
| datasets | FULL | CPU-only library; works everywhere |
| tokenizers | FULL | Rust binary; works everywhere |
| huggingface-hub | FULL | Network I/O library; works everywhere |
| accelerate | PARTIAL — MPS | Supports MPS backend but limited vs CUDA; set `PYTORCH_ENABLE_MPS_FALLBACK=1` |
| trl | PARTIAL — MPS | Works on MPS for basic SFT but bitsandbytes QLoRA doesn't; training at scale → use Colab |
| peft | PARTIAL — MPS | LoRA works; QLoRA (bitsandbytes) doesn't |
| bitsandbytes | NOT SUPPORTED | CUDA-only; experimental MPS fork exists but not production-ready |
| unsloth | NOT SUPPORTED | CUDA-only as of May 2026; MLX support "coming soon" |
| axolotl | PARTIAL/BROKEN | Partial MPS support; QLoRA unavailable; complex install for limited payoff |
| llama-factory | BROKEN | FP16 training requires CUDA; macOS users report training failures |
| tensorboard | FULL | CPU/browser only; works everywhere |

---

## Observability Recommendation

For a solo portfolio project, **tensorboard is the right choice.**

- Zero external accounts
- TRL integrates with `report_to="tensorboard"` natively
- mlx-lm training logs loss/tokens-per-second to stdout; a thin wrapper can write TFEvents
- Browser UI at `localhost:6006` is sufficient for comparing 2-3 training runs

**Upgrade to W&B only if:** you need run comparison across many hyperparameter sweeps, team sharing, or artifact tracking. For 3-5k examples over a 4-week project, that's not needed.

---

## Eval Stack Recommendation

LSL is a proprietary domain — standard code benchmarks (HumanEval, MBPP) are irrelevant to the thesis claim. The right eval architecture:

1. **Custom harness (primary):** 50-prompt graded set, custom Python runner, lslint for syntax pass rate, hallucination detector vs scraped LSL Wiki function list. This directly measures the thesis.

2. **lm-eval (secondary, sanity):** Run HumanEval/MBPP against the base model and fine-tuned model as a regression check — ensures fine-tuning didn't destroy general code capability.

3. **bigcode-evaluation-harness (optional):** Provides the infrastructure to register a custom task (LSL) alongside standard benchmarks. Worth using if the project scales or wants a proper benchmark contribution.

**Do NOT use lighteval** — it's newer, less documented for code tasks, and offers no advantage here.

---

## Sources

- [Unsloth Requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements) — Confirmed NVIDIA-only; MLX "coming soon" (HIGH confidence)
- [Unsloth GitHub Issue #685](https://github.com/unslothai/unsloth/issues/685) — Mac support confirmed unsupported, closed as duplicate (HIGH confidence)
- [mlx-lm PyPI](https://pypi.org/project/mlx-lm/) — Version 0.31.3, released April 22, 2026 (HIGH confidence)
- [mlx PyPI](https://pypi.org/project/mlx/) — Version 0.31.2, requires Python >=3.10 (HIGH confidence)
- [transformers PyPI](https://pypi.org/project/transformers/) — Version 5.8.0, May 5, 2026 (HIGH confidence)
- [datasets PyPI](https://pypi.org/project/datasets/) — Version 4.8.5, April 27, 2026 (HIGH confidence)
- [trl PyPI](https://pypi.org/project/trl/) — Version 1.3.0, April 26, 2026 (HIGH confidence)
- [peft PyPI](https://pypi.org/project/peft/) — Version 0.19.1, April 16, 2026 (HIGH confidence)
- [accelerate PyPI](https://pypi.org/project/accelerate/) — Version 1.13.0, March 4, 2026 (HIGH confidence)
- [tokenizers PyPI](https://pypi.org/project/tokenizers/) — Version 0.23.1, April 27, 2026 (HIGH confidence)
- [huggingface-hub PyPI](https://pypi.org/project/huggingface-hub/) — Version 1.14.0, May 6, 2026 (HIGH confidence)
- [torch PyPI](https://pypi.org/project/torch/) — Version 2.11.0 latest; pin to 2.6.0 for MPS stability (HIGH confidence)
- [HuggingFace Apple Silicon docs](https://huggingface.co/docs/transformers/en/perf_train_special) — MPS limitations, PYTORCH_ENABLE_MPS_FALLBACK (HIGH confidence)
- [Axolotl macOS docs](https://docs.axolotl.ai/docs/mac.html) — Partial MPS, no QLoRA (MEDIUM confidence)
- [bitsandbytes Apple Silicon issue](https://github.com/bitsandbytes-foundation/bitsandbytes/issues/252) — CUDA-only confirmed (HIGH confidence)
- [mlx-lm LoRA docs](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) — LoRA/QLoRA/DoRA support, CLI usage (HIGH confidence)
- [LLaMA-Factory macOS issue #4727](https://github.com/hiyouga/LLaMA-Factory/issues/4727) — FP16 CUDA-only error on macOS (MEDIUM confidence)
- [PyTorch MPS bfloat16 slowness](https://tunguz.github.io/PyTorch_Hardware_2025/) — bfloat16 up to 10x slower on MPS (MEDIUM confidence)
- [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) — Standard benchmarking framework (HIGH confidence)
- [bigcode-evaluation-harness](https://github.com/bigcode-project/bigcode-evaluation-harness) — Code model eval, custom task support (HIGH confidence)

---

*Stack research for: lsl-coder (LSL fine-tuning, Apple Silicon, portfolio)*
*Researched: 2026-05-08*
