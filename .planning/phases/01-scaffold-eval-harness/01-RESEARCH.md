# Phase 1: Scaffold + Eval Harness — Research

**Researched:** 2026-05-08
**Domain:** Python project scaffolding (uv), LSL syntax validation (lslint), Qwen2.5-Coder-1.5B inference (MPS/transformers), eval harness ABC design, JSONL schema, leakage detection, MLX safe-training wrapper, README portfolio framing
**Confidence:** HIGH (stack verified against live PyPI and official docs), MEDIUM (lslint macOS ARM64 binary availability), LOW (50-prompt runtime on M1/8GB — estimated from community benchmarks)

---

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

- **50-prompt held-out set:** 10 categories x 5 prompts. Categories: `chat_listener`, `hud_attachment`, `vehicle_physics`, `particle_system`, `http_request`, `sensor`, `listen_filter`, `text_display`, `inventory_giver`, `timer_state`. Schema sealed in Phase 1; exact prompt text filled in Phase 2.
- **Prompt schema:** `{id, prompt, category, expected_tags, grader_notes}` where `expected_tags` is a list of LSL function names or idioms a good answer should contain.
- **Idiomaticity rubric:** 0-3 scale with 4 anchors. Anchor 0 = broken/non-idiomatic; Anchor 1 = works but un-idiomatic; Anchor 2 = correct and mostly idiomatic; Anchor 3 = SL-veteran idiomatic. One worked example per anchor committed in `eval/RUBRIC.md`. No grading runs in Phase 1.
- **Repo visibility:** Public on GitHub from first push. MIT license in commit 1.
- **Baseline protocol:** 3 passes, temperature 0.2. Aggregator reports mean +/- (max-min) per metric per runner. Results stored at `eval/results/baseline/run_{1,2,3}.jsonl` + `eval/results/baseline/eval_summary.json`.
- **Mocked runners:** GPT-4/Claude runners loop 3 times (protocol parity). Canned responses are deterministic.
- **Two-environment split:** `pyproject.toml` (mlx-lm, no CUDA) + `requirements-colab.txt` (trl/peft/bitsandbytes).

### Claude's Discretion

- Exact lslint install path on macOS (Homebrew, cargo, source, pre-built binary) — pick whatever installs cleanly inside the 4-hour spike; document in `eval/validators/RUNBOOK.md`.
- Regex fallback specifics — minimum: balanced braces + at least one event handler + no obvious tokenizer errors.
- `pyproject.toml` exact version pins — use what `STACK.md` recommends; pin to patch version.
- `tenacity` retry policy for mocked/real API runners — 3 retries, exponential backoff.
- Test runner config (pytest, ruff) — reasonable defaults.

### Deferred Ideas (OUT OF SCOPE)

- Inter-rater reliability check (second grader).
- Pairwise comparison grading mode.
- CI smoke tests on GitHub Actions (macOS runner) — POL-01, deferred.
- Architecture diagram (Mermaid) in README — POL-02, deferred.
</user_constraints>

---

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| SETUP-01 | Public GitHub repo, MIT license, `.gitignore` for ML artifacts, README placeholder | Git init + license text; gitignore patterns for `checkpoints/`, `data/`, `*.safetensors` |
| SETUP-02 | Python 3.11 via `.python-version`; `uv sync --frozen` reproduces env | uv lockfile mechanics; `.python-version` file format |
| SETUP-03 | Local `pyproject.toml` with pinned mlx-lm, transformers, datasets, tokenizers, huggingface-hub, accelerate, anthropic, tenacity, tensorboard, ruff, pytest -- no CUDA deps | Verified versions from STACK.md; uv `[dependency-groups]` for dev |
| SETUP-04 | Separate `requirements-colab.txt` for CUDA stack (trl, peft, bitsandbytes) | Isolation pattern; never imported in local env |
| SETUP-05 | Repo skeleton: `data/`, `data_pipeline/`, `eval/`, `training/`, `model_cards/`, `checkpoints/` with README stubs | Directory layout from ARCHITECTURE.md |
| SETUP-06 | `check_env.py` smoke test: MPS available, mlx-lm imports, active dtype path | MPS detection idiom; float16 vs bfloat16 on MPS; mlx import check |
| SETUP-07 | `pytest` passes harness smoke test from clean clone | `conftest.py` pattern; testpaths config; what to test in smoke |
| EVAL-01 | 50-prompt held-out set at `eval/prompts/prompts.jsonl` with sealed schema | Schema fields: `{id, prompt, category, expected_tags, grader_notes}` |
| EVAL-02 | LSL syntax validator `eval/validators/lsl_syntax.py` -- 4-hr spike on lslint, regex fallback; returns `ValidationResult(ok, errors, parser_used)` | lslint build path on macOS; regex spec; return type dataclass |
| EVAL-03 | Hallucination detector at `eval/validators/hallucination_detector.py` vs `function_list.json` | Detection algorithm: regex extract `ll[A-Z][a-zA-Z]+\(` then set difference |
| EVAL-04 | Idiomaticity grader scaffold -- JSON schema for human-graded 0-3 scores; rubric in `eval/RUBRIC.md` | Schema field: `idiomaticity_score: int or null` in result records |
| EVAL-05 | `BaseRunner` ABC at `eval/runners/base.py` with `name` and `generate(prompt) -> str` | ABC design; sync vs async; `--live` flag pattern |
| EVAL-06 | Qwen base runner at `eval/runners/qwen_local.py` -- real, loads Qwen2.5-Coder-1.5B via transformers on MPS | Loading idiom; dtype; device_map; generation params; memory footprint |
| EVAL-07 | GPT-4 runner at `eval/runners/openai_runner.py` -- mock by default, real behind `--live` | Mock pattern; tenacity retry; openai SDK |
| EVAL-08 | Claude runner at `eval/runners/anthropic_runner.py` -- mock by default, real behind `--live` | Mock pattern; tenacity retry; anthropic SDK |
| EVAL-09 | Aggregator at `eval/aggregator.py` produces `eval_summary.json` with 3 metrics per runner | Aggregator schema; mean +/- (max-min) formula; per-prompt + summary records |
| EVAL-10 | Qwen base baseline run on all 50 prompts committed to `eval/results/baseline/` | Runtime estimate; 3 passes; result file layout |
| EVAL-11 | `data_pipeline/check_leakage.py` -- hash-overlap; CI-style exit code; passes before Phase 2 | SHA-256 normalization algorithm; empty-case validation |
| DOC-01 | README v1 with thesis, methodology preview, honest risk section, week 2-4 milestone checklist | Portfolio README structure; "results pending" framing |
| DOC-04 | `LICENSE` file (MIT) committed at repo root in Phase 1 | MIT license boilerplate |
</phase_requirements>

---

## Summary

Phase 1 builds the entire project infrastructure and a fully-operational harness, culminating in a committed Qwen base baseline run. Every architectural decision, schema, and file path must be correct here because Phases 2-4 consume these outputs without migration.

The stack is well-understood with versions pinned in STACK.md and verified against PyPI as of May 2026. The only true unknowns are (a) lslint's macOS ARM64 pre-built binary availability and (b) the per-pass inference time for Qwen2.5-Coder-1.5B on an M1/8GB machine. Both have documented fallbacks: regex validator for lslint, and the baseline run is expected to be slow but the 4-week timeline has slack in Week 1.

The most consequential design decisions in Phase 1 are the sealed schemas for `prompts.jsonl` and `eval_summary.json` (locked after this phase) and the `BaseRunner` ABC interface (consumed by Phases 2-4 without change). Getting these right is more important than getting lslint working.

**Primary recommendation:** Prioritize schema correctness and ABC interface design. Time-box lslint spike to 4 hours hard; fall back to regex without guilt.

---

## Standard Stack

### Core Runtime (pyproject.toml -- local, no CUDA)

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| Python | 3.11.x | Runtime | All HF libs support; stable on macOS; avoid 3.12+ until ecosystem fully caught up |
| uv | 0.10.7+ (Homebrew) | Env + lockfile management | `uv sync --frozen` for exact reproduction; native lockfile; dramatically faster than pip |
| mlx-lm | 0.31.3 | Apple Silicon LoRA training (Phase 3) + MLX inference | Apple's own framework, Metal-native, only viable local training tool |
| mlx | 0.31.2 | MLX compute backend | Transitive dep of mlx-lm; Metal-accelerated unified memory |
| transformers | 5.8.0 | Model loading, inference, Hub upload | Required for Qwen base runner; HF Hub integration |
| datasets | 4.8.5 | JSONL loading and processing | `load_dataset("json", data_files=...)` throughout pipeline |
| tokenizers | 0.23.1 | Fast Rust tokenizer | Qwen2.5 BPE tokenizer; Rust binary, no macOS issues |
| huggingface-hub | 1.14.0 | Model card publish, Hub push | ModelCard class, push_to_hub API |
| accelerate | 1.13.0 | Device routing for PyTorch code | Required by transformers for MPS device_map |
| anthropic | >=0.28.0 | Claude API (Phase 4 --live) + mock in Phase 1 | SDK for anthropic runner |
| openai | >=1.0.0 | OpenAI API (Phase 4 --live) + mock in Phase 1 | SDK for GPT-4 runner; add to pyproject.toml (STACK.md omits it but EVAL-07 needs it) |
| tenacity | >=8.0.0 | Retry logic for API runners | Exponential backoff; 3 retries default |
| tensorboard | >=2.15.0 | Training loss curves (Phase 3) | Zero external account; TRL integrates natively |

### Dev Dependencies (dependency-groups)

| Library | Purpose |
|---------|---------|
| ruff | Lint + format; replaces black + flake8 |
| pytest | Test runner; smoke tests in Phase 1 |

### Colab-Only (requirements-colab.txt -- NEVER in pyproject.toml)

| Library | Version | Why Isolated |
|---------|---------|--------------|
| trl | 1.3.0 | CUDA SFTTrainer; MPS support is partial |
| peft | 0.19.1 | LoRA adapter management; Colab path |
| bitsandbytes | 0.43.x | 4-bit QLoRA; CUDA-only, fails at runtime on MPS |

### Tooling (system-level, not in pyproject.toml)

| Tool | Install Path | Purpose |
|------|-------------|---------|
| lslint | Source build (flex+bison+make) or pre-built binary from Makopo/lslint releases | LSL syntax validator -- 4-hr spike |
| git | System | Version control |
| gh | Homebrew `brew install gh` | GitHub CLI for repo creation, public visibility |

### Installation

```bash
# Pin Python and create env
echo "3.11" > .python-version
uv venv --python 3.11
source .venv/bin/activate

# Install all deps from lockfile (after pyproject.toml is written)
uv sync --frozen

# Required for PyTorch MPS ops that fall back to CPU
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

**pyproject.toml canonical structure:**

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
    "openai>=1.0.0",
    "tenacity>=8.0.0",
    "tensorboard>=2.15.0",
]

[dependency-groups]
dev = [
    "ruff",
    "pytest>=8.0.0",
]

[tool.uv]
default-groups = ["dev"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers"
markers = [
    "slow: marks tests that load model weights (deselect with '-m not slow')",
]

[tool.ruff]
target-version = "py311"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I"]
```

**Note on openai:** REQUIREMENTS.md SETUP-03 lists "anthropic" but omits openai. The GPT-4 runner (EVAL-07) requires the openai SDK. Add `openai>=1.0.0` to `pyproject.toml`. The 1.x client-based API is the current standard.

### Alternatives Considered

| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| transformers for Qwen inference | mlx_lm.generate CLI | mlx_lm.generate is faster on MPS; transformers gives Python API control. Use transformers for Phase 1; switch if baseline run exceeds 90 minutes |
| `[dependency-groups]` for dev | `[tool.uv.dev-dependencies]` | Both work; `[dependency-groups]` is PEP 735 standard, preferred for new projects |
| regex fallback validator | libsecondlife / custom parser | libsecondlife is a C# SDK, not a Python linter. Regex is the only viable Python fallback. |
| tenacity for retry | Manual `time.sleep` retry loop | tenacity handles jitter, exception filtering, backoff in 3 lines |

---

## Architecture Patterns

### Recommended Project Structure

```
lsl-coder/
├── .python-version            # "3.11"
├── pyproject.toml             # uv-managed, local (no CUDA)
├── uv.lock                    # generated by uv
├── requirements-colab.txt     # Colab CUDA stack ONLY
├── LICENSE                    # MIT -- committed in first push
├── README.md                  # DOC-01 thesis + milestone checklist
├── check_env.py               # SETUP-06 MPS/dtype smoke test
├── .gitignore                 # ML artifacts excluded
├── data/
│   ├── raw/                   # output of scraper + miner (Phase 2)
│   ├── processed/             # training_pairs.jsonl (Phase 2)
│   └── training/              # train.jsonl, val.jsonl (Phase 2)
├── data_pipeline/
│   └── check_leakage.py       # EVAL-11 -- written Phase 1, run Phase 2
├── eval/
│   ├── RUBRIC.md              # EVAL-04 idiomaticity rubric (0-3, 4 anchors)
│   ├── prompts/
│   │   └── prompts.jsonl      # EVAL-01 50 fixed prompts -- SEALED after Phase 1
│   ├── validators/
│   │   ├── lsl_syntax.py      # EVAL-02 lslint wrapper + regex fallback
│   │   ├── hallucination_detector.py  # EVAL-03
│   │   ├── function_list.json # EVAL-03 placeholder; Phase 2 overwrites
│   │   └── RUNBOOK.md         # documents which validator path ran + how to install lslint
│   ├── runners/
│   │   ├── base.py            # EVAL-05 BaseRunner ABC
│   │   ├── qwen_local.py      # EVAL-06 real Qwen2.5-Coder-1.5B on MPS
│   │   ├── openai_runner.py   # EVAL-07 mock by default
│   │   └── anthropic_runner.py  # EVAL-08 mock by default
│   ├── results/
│   │   └── baseline/          # EVAL-10 run_1.jsonl, run_2.jsonl, run_3.jsonl + eval_summary.json
│   └── aggregator.py          # EVAL-09
├── training/
│   └── run_safe.sh            # TRAIN-02 MLX safe wrapper -- scaffolded Phase 1
├── model_cards/
│   └── README.md              # template with mandatory sections (Phase 4 fills results)
└── checkpoints/               # gitignored; adapter weights (Phase 3)
```

### Pattern 1: BaseRunner ABC (EVAL-05)

**What:** All runners implement a common abstract interface. The `--live` flag is the only runtime toggle.

**Minimum interface:**

```python
# eval/runners/base.py
from abc import ABC, abstractmethod
from dataclasses import dataclass
import time

@dataclass
class GenerationResult:
    text: str
    latency_ms: float
    pass_num: int       # 1, 2, or 3 (for 3-pass protocol)
    runner_name: str

class BaseRunner(ABC):
    """Abstract base for all eval runners.

    Concrete runners implement generate(); the harness calls run_passes().
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique runner identifier used in result JSONL and eval_summary.json."""
        ...

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate LSL code for the given natural-language prompt.

        Must be synchronous. Returns raw string (no post-processing).
        Temperature and max_tokens are set in __init__, not here.
        """
        ...

    def run_passes(self, prompt: str, n_passes: int = 3) -> list[GenerationResult]:
        """Run generate() n_passes times. Called by the harness."""
        results = []
        for i in range(1, n_passes + 1):
            t0 = time.perf_counter()
            text = self.generate(prompt)
            latency_ms = (time.perf_counter() - t0) * 1000
            results.append(GenerationResult(text, latency_ms, i, self.name))
        return results
```

**Design rationale:**
- **Sync, not async.** The 50-prompt set is small enough that async adds complexity without benefit. Mocked runners are instantaneous; the real Qwen runner is CPU/MPS-bound, not I/O-bound.
- **`generate()` not `run()`** per REQUIREMENTS.md EVAL-05 spec.
- **`--live` flag** is set at runner instantiation time (constructor kwarg `live: bool = False`), not inside `generate()`. This keeps the interface clean and makes testing easy.
- **`run_passes()` lives on base class** so the 3-pass protocol is enforced consistently.

### Pattern 2: Mock Runner with Live Toggle (EVAL-07 / EVAL-08)

```python
# eval/runners/openai_runner.py
import os
from tenacity import retry, stop_after_attempt, wait_exponential
from .base import BaseRunner

MOCK_LSL_RESPONSE = """\
// Mock GPT-4 response -- placeholder for Phase 1 smoke testing
default {
    state_entry() {
        llSay(0, "Mock response: real API not activated");
    }
}
"""

class OpenAIRunner(BaseRunner):
    def __init__(self, live: bool = False, temperature: float = 0.2, max_new_tokens: int = 512):
        self.live = live
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        if live:
            import openai
            self._client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    @property
    def name(self) -> str:
        return "gpt4_mock" if not self.live else "gpt4_live"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def generate(self, prompt: str) -> str:
        if not self.live:
            return MOCK_LSL_RESPONSE
        response = self._client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
        )
        return response.choices[0].message.content
```

### Pattern 3: Qwen Local Runner (EVAL-06)

**Loading idiom for MPS/transformers:**

```python
# eval/runners/qwen_local.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from .base import BaseRunner

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B"

class QwenLocalRunner(BaseRunner):
    def __init__(self, temperature: float = 0.2, max_new_tokens: int = 512):
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        # bfloat16 is NOT supported on MPS M1; use float16
        if torch.backends.mps.is_available():
            self.device = "mps"
            self.dtype = torch.float16
        else:
            self.device = "cpu"
            self.dtype = torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=self.dtype,
            device_map=self.device,
        )
        self.model.eval()

    @property
    def name(self) -> str:
        return "qwen_base"

    def generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        # Decode only newly generated tokens
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
```

**Memory footprint on M1/8GB (estimated from community benchmarks):**
- Qwen2.5-Coder-1.5B at float16: approx 3 GB model weights
- KV cache for 512 tokens: approx 200-400 MB additional
- Total: approx 3.5 GB peak -- fits comfortably in 8 GB unified memory
- Speed estimate: 15-30 tok/sec on M1 via MPS. For 50 prompts x 3 passes x approx 256 avg output tokens: about 19 minutes total. Acceptable for a one-time baseline run.
- If baseline run exceeds 90 minutes, switch inference to `mlx_lm.generate` (CLI); it is faster on MPS than transformers+MPS.

### Pattern 4: JSONL Schemas -- Sealed After Phase 1

#### prompts.jsonl (EVAL-01) -- SEALED AFTER PHASE 1

```jsonl
{"id": "p001", "prompt": "[PLACEHOLDER -- category: chat_listener, difficulty: medium]", "category": "chat_listener", "expected_tags": ["llListen", "listen", "llSay"], "grader_notes": "Should use event-driven listen handler, not polling"}
{"id": "p006", "prompt": "[PLACEHOLDER -- category: hud_attachment, difficulty: medium]", "category": "hud_attachment", "expected_tags": ["attach", "ATTACH_HUD_CENTER_1", "llSetCameraParams"], "grader_notes": ""}
```

**ID format:** `p001`-`p050` (zero-padded 3 digits). Category assignment: p001-p005 = chat_listener, p006-p010 = hud_attachment, p011-p015 = vehicle_physics, p016-p020 = particle_system, p021-p025 = http_request, p026-p030 = sensor, p031-p035 = listen_filter, p036-p040 = text_display, p041-p045 = inventory_giver, p046-p050 = timer_state.

**Phase 1 placeholder strategy:** Commit 50 records with correct schema + category. Include a brief category/difficulty hint in the placeholder text so Jon's Phase 2 authoring is guided. The `id` and `category` fields are frozen; `prompt` and `grader_notes` are filled in Phase 2.

#### per-run result record (input to EVAL-09 aggregator)

```jsonl
{
  "run_id": "baseline_run_1",
  "prompt_id": "p001",
  "model": "qwen_base",
  "nl_prompt": "...",
  "generated_lsl": "default { ... }",
  "syntax_valid": true,
  "syntax_errors": [],
  "parser_used": "lslint",
  "hallucinated_functions": [],
  "total_ll_calls": 3,
  "expected_tags_present": ["llListen", "listen"],
  "expected_tags_missing": ["llSay"],
  "idiomaticity_score": null,
  "latency_ms": 1240.5,
  "pass_num": 1,
  "temperature": 0.2,
  "evaluated_at": "2026-05-08T14:00:01Z"
}
```

**Key schema decisions:**
- `idiomaticity_score: null` in Phase 1 -- human grading happens in Phase 4. The field MUST exist now so Phase 4 can populate it without schema migration of committed result files.
- `parser_used: "lslint" | "regex_fallback"` -- lets the model card cite which validation strength was used.
- `pass_num: 1 | 2 | 3` -- enables per-pass variance calculation in the aggregator.
- `total_ll_calls` -- needed for the hallucination_rate denominator calculation.

#### eval_summary.json (EVAL-09 output) -- per baseline run

```json
{
  "run_id": "baseline",
  "model": "qwen_base",
  "n_prompts": 50,
  "n_passes": 3,
  "syntax_pass_rate": {
    "mean": 0.72,
    "spread": 0.08,
    "by_pass": [0.70, 0.76, 0.74]
  },
  "hallucination_rate": {
    "mean": 0.18,
    "spread": 0.04,
    "by_pass": [0.20, 0.16, 0.18]
  },
  "mean_idiomaticity_score": null,
  "mean_latency_ms": 1340.0,
  "evaluated_at": "2026-05-08T14:02:00Z",
  "validator": "lslint",
  "temperature": 0.2
}
```

**Aggregator math:**
- `mean` = arithmetic mean across 3 passes x 50 prompts
- `spread` = max(pass_means) - min(pass_means) -- this is the "max-min" from the locked decision
- `by_pass` = [pass_1_rate, pass_2_rate, pass_3_rate] -- enables reconstructing per-pass variance
- `mean_idiomaticity_score` = null until Phase 4 human grading

**Both per-prompt records AND summary are needed:** Phase 4 reads per-prompt records to build the comparison table; the Phase 4 README reads `eval_summary.json` for top-line numbers.

### Pattern 5: check_leakage.py Algorithm (EVAL-11)

**Algorithm:** SHA-256 of normalized content bytes. Normalization: strip leading/trailing whitespace, collapse all internal whitespace runs to single space, lowercase. Compare sets of hashes.

```python
# data_pipeline/check_leakage.py
"""
Leakage check between training corpus and held-out prompts.
Exit 0 = clean. Exit 1 = overlap detected.
Phase 1: training corpus is empty, always passes.
Phase 2: run before any synthesis begins.
"""
import sys
import json
import re
import hashlib
import argparse
from pathlib import Path


def normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip()).lower()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode()).hexdigest()


def load_hashes_from_jsonl(jsonl_path: Path, field: str) -> set[str]:
    hashes = set()
    if not jsonl_path.exists():
        return hashes
    for line in jsonl_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        value = record.get(field, "")
        if value:
            hashes.add(content_hash(value))
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description="Check for train/holdout leakage")
    parser.add_argument("--train", type=Path, help="Training JSONL (uses 'prompt' field)")
    parser.add_argument(
        "--holdout-prompts",
        type=Path,
        default=Path("eval/prompts/prompts.jsonl"),
    )
    args = parser.parse_args()

    holdout_hashes = load_hashes_from_jsonl(args.holdout_prompts, "prompt")
    train_hashes: set[str] = set()
    if args.train is not None:
        train_hashes = load_hashes_from_jsonl(args.train, "prompt")

    overlap = holdout_hashes & train_hashes
    if overlap:
        print(
            f"LEAKAGE DETECTED: {len(overlap)} holdout prompts overlap with training corpus",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"OK: no leakage. holdout={len(holdout_hashes)}, train={len(train_hashes)}")
    sys.exit(0)


if __name__ == "__main__":
    main()
```

**Phase 1 validation:** Run with `--holdout-prompts eval/prompts/prompts.jsonl` and no `--train` argument. With placeholder prompts and empty train corpus, this exits 0. This proves the script is importable and functional before Phase 2 begins.

### Pattern 6: run_safe.sh MLX Wrapper (TRAIN-02 -- scaffolded in Phase 1)

```bash
#!/usr/bin/env bash
# training/run_safe.sh
# Safe MLX LoRA training wrapper. Enforces memory safety mitigations.
# Must be source-reviewed before any training run.
# Usage: ./training/run_safe.sh [additional mlx_lm.lora args]
set -euo pipefail

# --- Memory check ---
FREE_GB=$(python3 -c "
import subprocess, re
r = subprocess.run(['vm_stat'], capture_output=True, text=True)
for line in r.stdout.splitlines():
    if 'Pages free' in line:
        pages = int(re.sub(r'[^0-9]', '', line.split(':')[1]))
        print(f'{pages * 4096 / 1024**3:.1f}')
        break
")
echo "Free unified memory: ${FREE_GB} GB"
THRESHOLD=4
if python3 -c "exit(0 if float('${FREE_GB}') >= ${THRESHOLD} else 1)"; then
    echo "Memory check: OK (>= ${THRESHOLD} GB free)"
else
    echo "ERROR: Less than ${THRESHOLD} GB free. Close other apps and retry." >&2
    exit 1
fi

# --- Enforce required safety flags ---
# --grad-checkpoint prevents IOGPUMemory kernel panic on runs > 60 iterations
# --max-seq-length 512 caps memory growth; LSL scripts rarely exceed this
exec mlx_lm.lora \
    --grad-checkpoint \
    --max-seq-length 512 \
    "$@"
```

**Notes on run_safe.sh:**
- Does NOT force `--load-in-4bits`. Pass it via `$@` when needed (quantize first with `mlx_lm.convert -q`).
- The first smoke run may use unquantized weights to verify training correctness.
- Document these decisions in `training/RUNBOOK.md`.

### Anti-Patterns to Avoid

- **Merging idiomaticity_score later:** This field must be `null` (not absent) in every result record from Phase 1. Absent fields require schema migration of committed JSONL files; null fields do not.
- **Using `device_map="auto"` for 1.5B models:** On a single-device Mac, "auto" can route layers to CPU unexpectedly. Use explicit `device_map="mps"` or `device_map="cpu"`.
- **bfloat16 on MPS M1:** MPS does not support bfloat16 on M1 (and has slow paths on M2+). Always use `torch.float16` for MPS. MLX handles dtype internally when using mlx-lm directly.
- **Async generate() for a 50-prompt set:** Sync is correct here. Async adds complexity without throughput benefit for a single-device local workload.
- **Committing `checkpoints/` or `data/raw/` to git:** Must be in `.gitignore` from commit 1.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| API retry logic | Manual while/sleep loop | `tenacity` `@retry` decorator | Handles exponential backoff, jitter, exception filtering in 1 decorator |
| LSL lexer/parser | Custom regex-only checker | `lslint` binary (spike, then regex fallback) | lslint validates event signatures, state structure, type mismatches; regex can only check bracket balance |
| Device detection | `platform.machine()` string matching | `torch.backends.mps.is_available()` | Official PyTorch API; handles driver version checks correctly |
| JSONL reading | Manual open/splitlines | `json.loads(line)` per-line (stdlib) for small files | Sufficient and explicit; datasets for large/streaming |
| Abstract base class enforcement | Manual `raise NotImplementedError` in base | `abc.ABC` + `@abstractmethod` | Enforces interface at class definition time, not at call time |
| Hash normalization | Custom tokenizer | Python `re.sub` + `hashlib.sha256` | Sufficient for exact-match leakage detection; simple and auditable |

**Key insight:** The regex fallback for LSL syntax validation is acceptable for Phase 1 but explicitly a fallback. Real LSL structural errors (wrong event signature, nested state blocks, type mismatches) are invisible to regex. The `parser_used` field in `ValidationResult` lets the model card cite which validation strength was used, keeping the methodology honest.

---

## Common Pitfalls

### Pitfall 1: lslint Has No Homebrew Formula and No Recent ARM64 Binary

**What goes wrong:** `brew search lslint` returns `ls-lint` (a completely different filename linter). There is no Homebrew formula for Makopo/lslint. The latest lslint release on GitHub is from April 2023. macOS Sequoia (Darwin 25.x) may have toolchain compatibility issues.

**How to avoid:** Follow the 4-hour spike protocol in order:
1. Download pre-built macOS binary from https://github.com/Makopo/lslint/releases and test on Darwin 25.x (5 minutes)
2. If binary fails: `brew install flex bison && git clone https://github.com/Makopo/lslint && cd lslint && make` (60 minutes max)
3. If make fails: implement regex fallback immediately -- do not debug further
4. Document outcome in `eval/validators/RUNBOOK.md`

Never exceed 4 hours on lslint regardless of outcome.

**Regex fallback minimum spec:**

```python
import re

EVENT_HANDLERS = r'\b(state_entry|touch_start|listen|timer|sensor|http_response|changed|on_rez|attach|money|collision_start|land_collision_start|moving_start|moving_end|object_rez|run_time_permissions|dataserver|link_message|remote_data|email|no_sensor|control)\s*\('

def regex_validate_lsl(lsl_code: str) -> tuple[bool, list[str]]:
    errors = []
    if lsl_code.count('{') != lsl_code.count('}'):
        errors.append("Unbalanced braces")
    if not re.search(EVENT_HANDLERS, lsl_code):
        errors.append("No event handler found")
    if not re.search(r'\bdefault\s*\{', lsl_code):
        errors.append("No default state found")
    return (len(errors) == 0), errors
```

### Pitfall 2: bfloat16 on MPS Causes Silent Failures

**What goes wrong:** PyTorch MPS does not support bfloat16 on M1 chips. `torch_dtype="auto"` may select bfloat16 (based on CUDA conventions), causing a silent float32 upcast (memory doubles) or a runtime error mid-inference.

**How to avoid:** Always detect MPS explicitly and set `torch.float16`. The `check_env.py` smoke test must validate this before any inference code runs.

### Pitfall 3: eval_summary.json Schema Too Thin for Phase 4

**What goes wrong:** If `eval_summary.json` contains only top-line numbers (e.g., `syntax_pass_rate: 0.72` as a scalar), Phase 4 cannot compute mean +/- (max-min) without re-reading all 150 raw result records.

**How to avoid:** Include `by_pass: [float, float, float]` in each metric field from Phase 1. The aggregator computes both scalar and per-pass forms in a single pass. See schema above.

### Pitfall 4: Placeholder Prompts Without Category Guidance

**What goes wrong:** All 50 placeholders are generic text, so Jon has no structural constraint when filling them in Phase 2. Prompt quality varies; some categories may get much harder or easier prompts than others, introducing systematic bias in the held-out set.

**How to avoid:** Phase 1 placeholder text includes the category name, expected difficulty, and one-line description of the core behavior being tested. This guides authoring without locking wording.

### Pitfall 5: README Overclaims Before Results Exist

**What goes wrong:** Writing "This model beats GPT-4 on LSL" in the Phase 1 README when the repo is public from day 1. Early visitors see unfulfilled claims; credibility damage exceeds the value of the strong headline.

**How to avoid:** Use explicit milestone framing with a current-week indicator and placeholder result rows. See README structure section below.

---

## Code Examples

### check_env.py -- MPS Dtype Probe (SETUP-06)

```python
# check_env.py
import sys
import torch


def check_mps() -> tuple[str, object]:
    mps_built = torch.backends.mps.is_built()
    mps_avail = torch.backends.mps.is_available()
    print(f"MPS: built={mps_built}, available={mps_avail}")
    if not mps_avail:
        print("WARNING: MPS not available. Will use CPU.")
        return "cpu", torch.float32
    try:
        t = torch.ones(2, 2, dtype=torch.float16, device="mps")
        _ = (t @ t).sum()
        print("MPS float16 matmul: PASS")
        return "mps", torch.float16
    except Exception as exc:
        print(f"MPS float16: FAIL ({exc}) -- falling back to CPU")
        return "cpu", torch.float32


def main() -> None:
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")

    device, dtype = check_mps()

    try:
        import mlx_lm  # noqa: F401
        print("mlx-lm import: OK")
    except ImportError as exc:
        print(f"mlx-lm import: FAIL -- {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        from transformers import AutoTokenizer  # noqa: F401
        print("transformers import: OK")
    except ImportError as exc:
        print(f"transformers import: FAIL -- {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"\nActive dtype path: device={device}, dtype={dtype}")
    print("Environment check: PASS")


if __name__ == "__main__":
    main()
```

### Hallucination Detector (EVAL-03)

```python
# eval/validators/hallucination_detector.py
import re
import json
from pathlib import Path
from dataclasses import dataclass, field

# LSL function call pattern: starts with 'll' followed by a capital letter
LL_CALL_PATTERN = re.compile(r'\bll[A-Z][a-zA-Z]+(?=\s*\()')


@dataclass
class HallucinationResult:
    hallucinated_functions: list[str] = field(default_factory=list)
    total_ll_calls: int = 0
    hallucination_rate: float = 0.0


def load_function_list(path: Path) -> set[str]:
    """Load canonical ll* function names. Supports list or dict formats."""
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return set(data)
    if isinstance(data, dict):
        return set(data.keys())
    raise ValueError(f"Unexpected function_list format: {type(data)}")


def detect_hallucinations(lsl_code: str, known_functions: set[str]) -> HallucinationResult:
    calls = LL_CALL_PATTERN.findall(lsl_code)
    hallucinated = [fn for fn in calls if fn not in known_functions]
    total = len(calls)
    rate = len(hallucinated) / total if total > 0 else 0.0
    return HallucinationResult(hallucinated, total, rate)
```

**Placeholder function_list.json for Phase 1 (minimal seed -- Phase 2 wiki scraper overwrites):**

```json
[
  "llSay", "llOwnerSay", "llRegionSayTo", "llWhisper", "llShout",
  "llListen", "llListenControl", "llListenRemove",
  "llSensor", "llSensorRepeat", "llSensorRemove",
  "llDetectedKey", "llDetectedName", "llDetectedPos",
  "llSetTimerEvent", "llGetTime", "llResetTime",
  "llHTTPRequest", "llHTTPResponse",
  "llSetText", "llSetPos", "llSetRot", "llSetLocalRot",
  "llSetVehicleType", "llSetVehicleFloatParam",
  "llParticleSystem",
  "llGiveInventory", "llGetInventoryNumber", "llGetInventoryName",
  "llGetOwner", "llGetKey", "llGetPos",
  "llRequestPermissions", "llGetPermissions",
  "llSetCameraParams", "llClearCameraParams",
  "llTeleportAgent", "llAvatarOnLinkSitTarget"
]
```

### Aggregator Core Logic (EVAL-09)

```python
# eval/aggregator.py (core math section)
import json
from pathlib import Path
from statistics import mean


def aggregate_runs(run_jsonl_paths: list[Path]) -> dict:
    """Aggregate per-pass JSONL records into eval_summary.json shape."""
    pass_metrics = []
    for path in sorted(run_jsonl_paths):
        records = [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]
        n = len(records)
        syntax_rate = sum(1 for r in records if r["syntax_valid"]) / n
        halluc_rates = [
            len(r["hallucinated_functions"]) / max(1, r.get("total_ll_calls", 1))
            for r in records
        ]
        pass_metrics.append({
            "syntax": syntax_rate,
            "halluc": mean(halluc_rates),
        })

    syntax_by_pass = [m["syntax"] for m in pass_metrics]
    halluc_by_pass = [m["halluc"] for m in pass_metrics]

    return {
        "syntax_pass_rate": {
            "mean": round(mean(syntax_by_pass), 4),
            "spread": round(max(syntax_by_pass) - min(syntax_by_pass), 4),
            "by_pass": [round(v, 4) for v in syntax_by_pass],
        },
        "hallucination_rate": {
            "mean": round(mean(halluc_by_pass), 4),
            "spread": round(max(halluc_by_pass) - min(halluc_by_pass), 4),
            "by_pass": [round(v, 4) for v in halluc_by_pass],
        },
        "mean_idiomaticity_score": None,  # populated by Phase 4 human grading
    }
```

---

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| `pip + virtualenv` | `uv sync --frozen` with `uv.lock` | 2024-2025 | Exact reproducibility; 10-100x faster install |
| `tool.uv.dev-dependencies` | `[dependency-groups]` (PEP 735) | uv 0.4+ | Standard cross-tool format; `uv add --dev` defaults to new format |
| Unsloth as Apple Silicon training tool | `mlx-lm` as local training tool | May 2026 (confirmed) | Unsloth requires CUDA; mlx-lm is Metal-native |
| `device_map="auto"` for all cases | Explicit `device_map="mps"` for single-device local | Best practice | Avoids accidental CPU layer routing for small models |
| bfloat16 as default dtype | float16 for MPS, bfloat16 for CUDA | PyTorch 2.4+ | MPS bfloat16 is unoptimized on M1 |
| `black` + `flake8` separately | `ruff` replaces both | 2023-2024 | Single tool, 10x faster, unified config |

**Deprecated/outdated:**
- `[tool.uv.dev-dependencies]`: Still works but superseded by `[dependency-groups]`. New projects should use the new format.
- `pip install -r requirements.txt` for local dev: Replaced by `uv sync`. Keep `requirements-colab.txt` only for the Colab fallback path.
- `torch_dtype="auto"` on MPS: "auto" selects bfloat16 based on CUDA conventions. Set float16 explicitly for MPS.

---

## Open Questions

1. **lslint macOS ARM64 binary availability (EVAL-02)**
   - What we know: Latest release is April 2023. Build requires flex + bison + C++ compiler. macOS Sequoia is Darwin 25.x.
   - What is unclear: Whether a pre-built binary in the Releases section works on macOS Sequoia ARM64 without Rosetta.
   - Recommendation: Attempt binary download first (5 minutes). If it fails, attempt source build (60 minutes). Fall back to regex. Never exceed 4 hours. Regex fallback is production-sufficient for Phase 1.

2. **Baseline run time on M1/8GB (EVAL-10)**
   - What we know: Qwen2.5-Coder-1.5B at float16 requires approx 3 GB. MPS inference at 15-30 tok/sec. 50 x 3 x 256 tokens / 20 tok/sec = approx 19 minutes.
   - What is unclear: Whether PYTORCH_ENABLE_MPS_FALLBACK=1 op fallbacks for Qwen2.5 ops fall to CPU (much slower).
   - Recommendation: Run `check_env.py` first. If baseline run exceeds 90 minutes, switch to `mlx_lm.generate` (CLI) for inference.

3. **openai SDK version to pin (EVAL-07)**
   - What we know: STACK.md omits openai. EVAL-07 requires it. The 1.x API (client class) is the current standard.
   - Recommendation: Add `openai>=1.0.0` to `pyproject.toml` dependencies. No further research needed.

---

## Validation Architecture

> nyquist_validation = true in .planning/config.json. Section required.

### Test Framework

| Property | Value |
|----------|-------|
| Framework | pytest >= 8.0.0 |
| Config location | `[tool.pytest.ini_options]` in `pyproject.toml` |
| Quick run command | `pytest tests/ -ra --tb=short -q -m "not slow"` |
| Full suite command | `pytest tests/ -ra --tb=long -v` |

### Phase Requirements to Test Map

| Req ID | Behavior to Verify | Test Type | Automated Command | File Exists? |
|--------|-------------------|-----------|-------------------|-------------|
| SETUP-01 | `LICENSE` file exists at repo root | file existence | `pytest tests/test_setup.py::test_license_exists -x` | Wave 0 |
| SETUP-02 | `.python-version` contains "3.11" | file content | `pytest tests/test_setup.py::test_python_version_pin -x` | Wave 0 |
| SETUP-03 | `pyproject.toml` parseable; mlx-lm + transformers present; trl/peft/bitsandbytes absent | TOML parse | `pytest tests/test_setup.py::test_pyproject_no_cuda_deps -x` | Wave 0 |
| SETUP-04 | `requirements-colab.txt` exists with trl + peft + bitsandbytes | file content | `pytest tests/test_setup.py::test_colab_requirements -x` | Wave 0 |
| SETUP-05 | Required directories all exist with README stubs | dir existence | `pytest tests/test_setup.py::test_skeleton_dirs -x` | Wave 0 |
| SETUP-06 | `check_env.py` exits 0 (MPS check + mlx-lm import) | subprocess | `pytest tests/test_setup.py::test_check_env_passes -x` | Wave 0 |
| SETUP-07 | Full pytest suite passes from clean env | integration | `uv sync --frozen && pytest tests/ -q -m "not slow"` | Wave 0 (is the suite itself) |
| EVAL-01 | `eval/prompts/prompts.jsonl` has 50 records; all 5 fields present; 10 categories x 5 each | JSONL parse | `pytest tests/test_eval.py::test_prompts_schema -x` | Wave 0 |
| EVAL-02 | `lsl_syntax.py` returns a result with `ok`, `errors`, `parser_used` for valid + invalid LSL | unit | `pytest tests/test_eval.py::test_lsl_syntax_validator -x` | Wave 0 |
| EVAL-03 | Hallucination detector correctly identifies a known-fake function; passes on a known-good one | unit | `pytest tests/test_eval.py::test_hallucination_detector -x` | Wave 0 |
| EVAL-04 | `eval/RUBRIC.md` exists and contains anchors 0, 1, 2, 3 with examples | file parse | `pytest tests/test_eval.py::test_rubric_anchors -x` | Wave 0 |
| EVAL-05 | `BaseRunner` is abstract; subclass without `generate` raises `TypeError` at instantiation | unit | `pytest tests/test_eval.py::test_base_runner_abstract -x` | Wave 0 |
| EVAL-06 | `QwenLocalRunner` instantiates and `generate` returns non-empty string | integration/slow | `pytest tests/test_eval.py::test_qwen_runner_smoke -x -m slow` | Wave 0 |
| EVAL-07 | `OpenAIRunner(live=False).generate(prompt)` returns mock string without any HTTP call | unit | `pytest tests/test_eval.py::test_openai_mock -x` | Wave 0 |
| EVAL-08 | `AnthropicRunner(live=False).generate(prompt)` returns mock string without any HTTP call | unit | `pytest tests/test_eval.py::test_anthropic_mock -x` | Wave 0 |
| EVAL-09 | Aggregator given 3 synthetic run JSONL files produces correct `eval_summary.json` shape and math | unit | `pytest tests/test_eval.py::test_aggregator_math -x` | Wave 0 |
| EVAL-10 | `eval/results/baseline/eval_summary.json` exists; has all 3 metric keys; `n_prompts == 50` | file parse | `pytest tests/test_eval.py::test_baseline_results_committed -x` | After baseline run |
| EVAL-11 | `check_leakage.py` exits 0 on empty train; exits 1 when overlap is injected | unit | `pytest tests/test_eval.py::test_check_leakage_logic -x` | Wave 0 |
| DOC-01 | `README.md` contains "thesis", "methodology", and milestone checklist markers | file content | `pytest tests/test_setup.py::test_readme_structure -x` | Wave 0 |
| DOC-04 | `LICENSE` contains "MIT License" text | file content | (same test as SETUP-01) | Wave 0 |

### Sampling Rate

- **Per task commit:** `pytest tests/ -q -m "not slow"` (~5-10 seconds; skips model loading)
- **Per wave merge:** `pytest tests/ -ra --tb=short -q -m "not slow"` (~15 seconds)
- **Phase gate (before closing Phase 1):** `pytest tests/ -ra -v` including `-m slow` after baseline run is committed

### Wave 0 Gaps

- [ ] `tests/__init__.py` -- empty, marks tests as package
- [ ] `tests/conftest.py` -- shared fixtures: sample prompts path, synthetic run JSONL, temp dirs
- [ ] `tests/test_setup.py` -- covers SETUP-01..07, DOC-01, DOC-04
- [ ] `tests/test_eval.py` -- covers EVAL-01..11
- [ ] `pytest` and `ruff` confirmed in `[dependency-groups]` dev section
- [ ] `[tool.pytest.ini_options]` with `testpaths`, `addopts`, `markers` in `pyproject.toml`

**conftest.py fixture patterns:**

```python
# tests/conftest.py
import pytest
import json
from pathlib import Path


@pytest.fixture
def sample_prompts_path(tmp_path):
    """Minimal prompts.jsonl in a temp dir for schema testing."""
    records = [
        {
            "id": f"p{i:03d}",
            "prompt": f"placeholder {i}",
            "category": "chat_listener",
            "expected_tags": ["llListen"],
            "grader_notes": "",
        }
        for i in range(1, 4)
    ]
    p = tmp_path / "prompts.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records))
    return p


@pytest.fixture
def synthetic_run_jsonl(tmp_path):
    """50-record synthetic run_1.jsonl for aggregator testing."""
    records = [
        {
            "run_id": "test_run_1",
            "prompt_id": f"p{i:03d}",
            "model": "qwen_base",
            "syntax_valid": True,
            "syntax_errors": [],
            "parser_used": "regex_fallback",
            "hallucinated_functions": [],
            "total_ll_calls": 3,
            "expected_tags_present": ["llSay"],
            "expected_tags_missing": [],
            "idiomaticity_score": None,
            "latency_ms": 100.0,
            "pass_num": 1,
            "temperature": 0.2,
        }
        for i in range(1, 51)
    ]
    p = tmp_path / "run_1.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records))
    return p
```

---

## lslint Spike Decision Tree

```
4-HOUR SPIKE PROTOCOL (EVAL-02):

Hour 0:
  Download pre-built macOS binary from github.com/Makopo/lslint/releases
  Test: ./lslint --version
  If OK: install to PATH, document in eval/validators/RUNBOOK.md
  EXIT SPIKE and implement lslint wrapper

Hour 1-2:
  If binary fails on Darwin 25.x:
  brew install flex bison
  git clone https://github.com/Makopo/lslint
  cd lslint && make
  If OK: copy binary to PATH, document in RUNBOOK.md
  EXIT SPIKE and implement lslint wrapper

Hour 3-4:
  If make fails (toolchain incompatibility):
  Implement regex fallback (spec in Pitfalls section)
  Set parser_used = "regex_fallback" in ValidationResult
  Document failure mode in RUNBOOK.md
  Add Phase 3 revisit note

HARD STOP at 4 hours regardless of outcome.
Regex fallback is production-sufficient for Phase 1.
```

---

## README v1 Structure (DOC-01)

```markdown
# lsl-coder: A Domain-Specialist LSL Code Model

> **Week 1 scaffold -- results publishing in Week 4 (approximately [date]).**
> This repo is built publicly from day 1 as a documented methodology artifact.

## What This Is

[2-3 sentences: thesis claim. Small specialized model beats large generalists
on the narrow domain of LSL (Linden Scripting Language) for Second Life.
Jon's 19-year domain expertise as the moat.]

## Why It Should Work

[Methodology preview: eval-first discipline, reverse-direction synthesis,
curated 3-5k examples. NOT "see results" -- see methodology + honest risks.]

## Honest Risks

- LSL public corpus under permissive licenses may be smaller than expected (GPL-2.0 excludes major candidates)
- Functional correctness (compiles and runs in-world in Second Life) is not automated in v1
- Timeline is 4 weeks; scope is fixed, not flexible

## Current Status

| Week | Deliverable | Status |
|------|------------|--------|
| 1 (current) | Scaffold + harness + Qwen base baseline | In progress |
| 2 | Data pipeline (scrape + mine + synthesize ~3-5k pairs) | Pending |
| 3 | LoRA fine-tune (mlx-lm local + Colab fallback) | Pending |
| 4 | Final eval + HF Hub publication | Pending |

**Qwen2.5-Coder-1.5B baseline (no fine-tuning):**
*Committed end of Week 1*
- Syntax pass rate: [TBD]%
- Hallucination rate: [TBD]%
- Idiomaticity: pending human grading (Week 4)

## Methodology

[Brief: eval set sealed before training; 3-metric evaluation (syntax, hallucination,
idiomaticity); 3-pass variance reporting; honest negative results documented.]

## Run Locally

*Instructions will be added after HF Hub publication in Week 4.*

## License

MIT -- see LICENSE file.
Qwen2.5-Coder-1.5B base model: Apache 2.0.
```

---

## Sources

### Primary (HIGH confidence)

- [uv managing dependencies](https://docs.astral.sh/uv/concepts/projects/dependencies/) -- PEP 735 `[dependency-groups]`, standard format for dev deps
- [uv PyTorch integration guide](https://docs.astral.sh/uv/guides/integration/pytorch/) -- platform markers, `sys_platform` for CUDA isolation
- [Makopo/lslint GitHub](https://github.com/Makopo/lslint) -- build requirements (flex, bison, make), C++ source structure
- [mlx-lm LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) -- `--grad-checkpoint`, `--max-seq-length`, quantization via preconvert, YAML config
- [Qwen/Qwen2.5-Coder-1.5B HF model card](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) -- 1.54B parameters, float16 approx 3 GB, recommended loading params
- STACK.md (project) -- pinned versions verified against PyPI May 2026
- ARCHITECTURE.md (project) -- JSONL schemas, component boundaries, directory layout
- PITFALLS.md (project) -- 10 pitfalls, Phase 1 prevention strategies
- [pytest ini_options documentation](https://docs.pytest.org/en/stable/reference/customize.html) -- `[tool.pytest.ini_options]` configuration
- [ruff configuration](https://docs.astral.sh/ruff/configuration/) -- pyproject.toml integration

### Secondary (MEDIUM confidence)

- Community benchmarks: Qwen 1.5B on M1 Mac at 30-60 tok/sec with MLX quantization; approx 15-30 tok/sec via transformers+MPS (no quantization). Source: [MLX vs MPS inference comparison, arXiv 2511.05502](https://arxiv.org/abs/2511.05502)
- Makopo/lslint latest release: April 2023 (nightly_build_20230410045235) -- no recent macOS ARM64 binary confirmed. Source: GitHub releases page.
- PyTorch GitHub issue #141864: bfloat16 not supported on MPS M1 (HIGH for M1, MEDIUM for M2+ where it is slow but may not error)

### Tertiary (LOW confidence -- validate during spike)

- lslint macOS Sequoia ARM64 compatibility: unconfirmed until 4-hour spike runs
- Exact per-prompt latency for Qwen2.5-Coder-1.5B on M1/8GB via transformers+MPS: estimated 15-30 tok/sec; actual may vary based on PYTORCH_ENABLE_MPS_FALLBACK op coverage for Qwen2.5 ops

---

## Metadata

**Confidence breakdown:**
- Standard stack (SETUP-01..07): HIGH -- versions verified against PyPI May 2026; uv/ruff/pytest patterns well-documented
- JSONL schemas (EVAL-01, EVAL-09): HIGH -- fields derived from locked decisions in CONTEXT.md and ARCHITECTURE.md schemas
- BaseRunner ABC (EVAL-05): HIGH -- simple stdlib ABC; sync pattern is correct for this workload size
- Qwen runner (EVAL-06): HIGH for loading idiom; MEDIUM for M1/8GB runtime estimate
- lslint spike (EVAL-02): MEDIUM for build instructions; LOW for macOS Sequoia ARM64 binary success rate
- check_leakage.py (EVAL-11): HIGH -- simple SHA-256 hash comparison; empty-case behavior is deterministic
- run_safe.sh (TRAIN-02): HIGH -- flags from mlx-lm LORA.md official docs; memory check pattern from PITFALLS.md
- README structure (DOC-01): HIGH -- portfolio conventions well-established; "scaffold week" framing is clear

**Research date:** 2026-05-08
**Valid until:** 2026-06-08 (stable; all libraries pinned; lslint situation is unlikely to change)
