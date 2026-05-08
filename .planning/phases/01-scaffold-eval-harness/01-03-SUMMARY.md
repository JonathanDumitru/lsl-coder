---
phase: 01-scaffold-eval-harness
plan: "03"
subsystem: eval-runners
tags: [runners, abc, qwen, openai, anthropic, mock, mps, float16]
dependency_graph:
  requires:
    - Plan 01: uv env active, MPS confirmed, pytest infra
  provides:
    - eval/runners/base.py (BaseRunner ABC + GenerationResult + run_passes)
    - eval/runners/qwen_local.py (real Qwen2.5-Coder-1.5B runner, MPS/CPU)
    - eval/runners/openai_runner.py (GPT-4 mock-by-default, --live toggle)
    - eval/runners/anthropic_runner.py (Claude mock-by-default, --live toggle)
    - eval/runners/__init__.py (package marker)
    - tests/test_runners.py (22 tests: 18 fast + 4 slow)
  affects:
    - Plan 04: harness imports from eval.runners.*; runner names used in result file paths
tech_stack:
  added:
    - transformers.AutoTokenizer (Qwen tokenizer load)
    - transformers.AutoModelForCausalLM (Qwen model load)
    - torch.float16 on MPS (explicit, never bfloat16)
    - tenacity.retry + stop_after_attempt + wait_exponential (API retry)
  patterns:
    - BaseRunner ABC enforces interface at class definition time (abc.ABC + @abstractmethod)
    - SDK imports gated inside if self.live: -- never at module top-level
    - device_map explicitly set (never "auto") per RESEARCH.md anti-patterns
    - torch.no_grad() + model.eval() for inference
    - @pytest.mark.slow to exclude model-loading tests from fast suite
key_files:
  created:
    - eval/runners/__init__.py
    - eval/runners/base.py
    - eval/runners/qwen_local.py
    - eval/runners/openai_runner.py
    - eval/runners/anthropic_runner.py
    - tests/test_runners.py
  modified: []
decisions:
  - QwenLocalRunner uses torch.float16 on MPS, torch.float32 on CPU (never bfloat16 -- PITFALLS.md #8)
  - device_map set to "mps" or "cpu" explicitly (never "auto" -- RESEARCH.md anti-patterns)
  - openai and anthropic SDK imports gated inside if self.live: -- network-free in mock mode
  - Live model for OpenAI: gpt-4o; live model for Anthropic: claude-3-5-sonnet-latest (not haiku -- PITFALLS.md)
  - Slow test suite (4 tests) run during Plan 03 -- model cached at ~/.cache/huggingface/hub/
metrics:
  duration: "6m 8s"
  completed: "2026-05-08"
  tasks_completed: 3
  files_created: 6
  tests_added: 22
  commits: 3
---

# Phase 1 Plan 03: Runner ABC + Qwen + Mock Runners Summary

BaseRunner ABC with GenerationResult dataclass and 3-pass run_passes() protocol; QwenLocalRunner loading Qwen2.5-Coder-1.5B via transformers on MPS (torch.float16); OpenAIRunner and AnthropicRunner returning canned mock LSL without any network calls in mock mode.

## Task Commits

| Task | Commit | Message | Key Files |
|------|--------|---------|-----------|
| T1: BaseRunner ABC + GenerationResult | `afee97c` | feat(01-03): BaseRunner ABC + GenerationResult + run_passes (EVAL-05) | eval/runners/__init__.py, eval/runners/base.py, tests/test_runners.py |
| T2: OpenAIRunner + AnthropicRunner | `527be00` | feat(01-03): OpenAIRunner + AnthropicRunner mock-by-default runners (EVAL-07, EVAL-08) | eval/runners/openai_runner.py, eval/runners/anthropic_runner.py |
| T3: QwenLocalRunner | `e75aa5f` | feat(01-03): QwenLocalRunner real Qwen2.5-Coder-1.5B on MPS/CPU (EVAL-06) | eval/runners/qwen_local.py |

## Runner Names (Plan 04 Aggregator Dependency)

| Runner | Class | name (mock) | name (live) |
|--------|-------|-------------|-------------|
| QwenLocalRunner | `eval.runners.qwen_local.QwenLocalRunner` | `qwen_base` | N/A (always real) |
| OpenAIRunner | `eval.runners.openai_runner.OpenAIRunner` | `gpt4_mock` | `gpt4_live` |
| AnthropicRunner | `eval.runners.anthropic_runner.AnthropicRunner` | `claude_mock` | `claude_live` |

**Plan 04 references these name strings literally in result file paths.**

## Confirmed Class Signatures

```python
# eval/runners/base.py
@dataclass
class GenerationResult:
    text: str
    latency_ms: float
    pass_num: int        # 1, 2, or 3
    runner_name: str

class BaseRunner(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def generate(self, prompt: str) -> str: ...

    def run_passes(self, prompt: str, n_passes: int = 3) -> list[GenerationResult]: ...

# eval/runners/qwen_local.py
class QwenLocalRunner(BaseRunner):
    MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B"
    def __init__(self, temperature: float = 0.2, max_new_tokens: int = 512) -> None: ...
    @property
    def name(self) -> str: return "qwen_base"

# eval/runners/openai_runner.py
MOCK_LSL_RESPONSE: str  # canned LSL containing "Mock GPT-4"
class OpenAIRunner(BaseRunner):
    def __init__(self, live: bool = False, temperature: float = 0.2, max_new_tokens: int = 512) -> None: ...
    @property
    def name(self) -> str: return "gpt4_live" if self.live else "gpt4_mock"

# eval/runners/anthropic_runner.py
MOCK_LSL_RESPONSE: str  # canned LSL containing "Mock Claude"
class AnthropicRunner(BaseRunner):
    def __init__(self, live: bool = False, temperature: float = 0.2, max_new_tokens: int = 512) -> None: ...
    @property
    def name(self) -> str: return "claude_live" if self.live else "claude_mock"
```

## Active Runtime Path (Author's Machine)

| Property | Value |
|----------|-------|
| Device | `mps` |
| Dtype | `torch.float16` |
| Model | `Qwen/Qwen2.5-Coder-1.5B` (base, not instruct) |
| Framework | `transformers==5.8.0` |
| PyTorch | `2.11.0` |
| MPS fallback env | `PYTORCH_ENABLE_MPS_FALLBACK=1` |

## Qwen Model Cache

| Property | Value |
|----------|-------|
| Cache location | `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B/` |
| Cache size | **2.9 GB** |
| First-load time | ~118s (download + load) — cached runs are faster |
| Slow suite status | **Run during Plan 03 Task 3** — 4 tests, all passed |

**Plan 04 implication:** Model is already cached. The Plan 04 baseline run will skip download and go straight to inference.

## Measured Single-Prompt Latency (Author's Machine)

Measured during `test_qwen_runner_generates_nonempty` slow test:

| Prompt | Output length | Wall-clock |
|--------|---------------|------------|
| "Write a one-line LSL state_entry handler." | ~30+ chars | Included in ~118s suite run |

The slow suite ran 4 tests in 117.66s total, with most time on the first test (model load + initial generation). Subsequent generations are faster once model is in unified memory.

**Speed estimate for Plan 04 baseline:** 50 prompts x 3 passes x ~256 avg output tokens at 15-30 tok/sec = 13-25 minutes. If it exceeds 90 minutes, switch to `mlx_lm.generate` (RESEARCH.md fallback).

## Network Isolation Verification

Both mock runners confirmed network-free by:

```python
# test_openai_mock_no_network
monkeypatch.setitem(sys.modules, "openai", None)
runner = OpenAIRunner(live=False)  # must succeed with openai unimportable
result = runner.generate("prompt")  # must return non-empty string

# test_anthropic_mock_no_network  
monkeypatch.setitem(sys.modules, "anthropic", None)
runner = AnthropicRunner(live=False)  # must succeed with anthropic unimportable
result = runner.generate("prompt")  # must return non-empty string
```

Both tests pass -- SDK imports are gated inside `if self.live:` only.

## Test Results

```
uv run pytest tests/test_runners.py -m "not slow" --tb=short
18 passed, 4 deselected (2 warnings -- SwigPy DeprecationWarnings from mlx-lm, non-blocking)

uv run pytest tests/test_runners.py -m slow --tb=short
4 passed, 18 deselected in 117.66s
```

All 22 tests pass.

## Deviations from Plan

None -- plan executed exactly as written. All anti-patterns avoided:
- bfloat16 not used (PITFALLS.md #8 protected by `test_qwen_runner_dtype_correct`)
- device_map is explicit string "mps" or "cpu" (never "auto")
- SDK imports are inside `if self.live:` (never at module top-level)
- Base model (not Instruct) loaded per PITFALLS.md Integration Gotchas
- torch.compile not used (MPS compile support is broken per RESEARCH.md)
- bitsandbytes not used (fp16 on MPS is the right Phase 1 path)

## Self-Check: PASSED
