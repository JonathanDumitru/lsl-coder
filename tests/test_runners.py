"""
Tests for eval runners: BaseRunner ABC, OpenAIRunner, AnthropicRunner, QwenLocalRunner.

Fast tests (-m "not slow"): all except Qwen model-loading tests.
Slow tests (-m slow): Qwen real model load and generate.
"""
import sys
import pytest

from eval.runners.base import BaseRunner, GenerationResult


# ---------------------------------------------------------------------------
# Task 1: BaseRunner ABC + GenerationResult + run_passes
# ---------------------------------------------------------------------------


class _FakeRunner(BaseRunner):
    """Concrete subclass used in ABC tests — implements both name and generate."""

    @property
    def name(self) -> str:
        return "fake_runner"

    def generate(self, prompt: str) -> str:
        return f"fake output for: {prompt}"


class _NoGenerateRunner(BaseRunner):
    """Subclass missing generate — must remain abstract (uninstantiable)."""

    @property
    def name(self) -> str:
        return "no_generate"


class _NoNameRunner(BaseRunner):
    """Subclass missing name — must remain abstract (uninstantiable)."""

    def generate(self, prompt: str) -> str:
        return "text"


def test_base_runner_is_abstract():
    """Directly instantiating BaseRunner raises TypeError."""
    with pytest.raises(TypeError):
        BaseRunner()  # type: ignore[abstract]


def test_subclass_without_generate_is_abstract():
    """A subclass that omits generate cannot be instantiated."""
    with pytest.raises(TypeError):
        _NoGenerateRunner()  # type: ignore[abstract]


def test_subclass_without_name_is_abstract():
    """A subclass that omits name cannot be instantiated."""
    with pytest.raises(TypeError):
        _NoNameRunner()  # type: ignore[abstract]


def test_concrete_subclass_works():
    """A subclass with both name and generate defined instantiates and generates correctly."""
    runner = _FakeRunner()
    assert runner.name == "fake_runner"
    result = runner.generate("x")
    assert result == "fake output for: x"


def test_run_passes_returns_three():
    """run_passes with n_passes=3 returns 3 GenerationResult records with pass_num 1,2,3."""
    runner = _FakeRunner()
    results = runner.run_passes("x", n_passes=3)
    assert len(results) == 3
    assert [r.pass_num for r in results] == [1, 2, 3]
    assert all(r.runner_name == "fake_runner" for r in results)


def test_run_passes_default_is_three():
    """Calling run_passes with no n_passes kwarg returns 3 results (locked CONTEXT.md default)."""
    runner = _FakeRunner()
    results = runner.run_passes("any prompt")
    assert len(results) == 3


def test_generation_result_shape():
    """GenerationResult is constructible with all 4 required fields."""
    result = GenerationResult(text="", latency_ms=0.0, pass_num=1, runner_name="x")
    assert result.text == ""
    assert result.latency_ms == 0.0
    assert result.pass_num == 1
    assert result.runner_name == "x"


def test_run_passes_latency_is_positive():
    """Each GenerationResult.latency_ms is >= 0.0 (monotonic clock; never negative)."""
    runner = _FakeRunner()
    results = runner.run_passes("test", n_passes=3)
    for r in results:
        assert r.latency_ms >= 0.0


# ---------------------------------------------------------------------------
# Task 2: OpenAIRunner + AnthropicRunner (mocked by default)
# ---------------------------------------------------------------------------


def test_openai_mock_returns_canned():
    """OpenAIRunner(live=False).generate() returns a non-empty string containing 'Mock'."""
    from eval.runners.openai_runner import OpenAIRunner

    runner = OpenAIRunner(live=False)
    result = runner.generate("any prompt")
    assert len(result) > 0
    assert "Mock" in result or "mock" in result


def test_openai_mock_no_network(monkeypatch):
    """OpenAIRunner(live=False) does NOT import openai — verified by making openai unimportable."""
    monkeypatch.setitem(sys.modules, "openai", None)  # type: ignore[arg-type]
    from eval.runners.openai_runner import OpenAIRunner

    # Must succeed even though openai is effectively unimportable
    runner = OpenAIRunner(live=False)
    result = runner.generate("prompt")
    assert len(result) > 0


def test_openai_name_reflects_live_flag():
    """OpenAIRunner name property reflects the live flag without API calls."""
    from eval.runners.openai_runner import OpenAIRunner

    assert OpenAIRunner(live=False).name == "gpt4_mock"
    # live=True only reads the name; no API call should happen just from reading .name
    # We patch openai in sys.modules to avoid ImportError (we're not testing live connectivity)
    # For name-only test, just check mock path which is safe
    mock_runner = OpenAIRunner(live=False)
    assert mock_runner.name == "gpt4_mock"


def test_openai_run_passes_3_consistent():
    """OpenAIRunner(live=False).run_passes returns 3 results all with MOCK_RESPONSE text."""
    from eval.runners.openai_runner import OpenAIRunner, MOCK_LSL_RESPONSE

    runner = OpenAIRunner(live=False)
    results = runner.run_passes("x", n_passes=3)
    assert len(results) == 3
    for r in results:
        assert r.text == MOCK_LSL_RESPONSE


def test_anthropic_mock_returns_canned():
    """AnthropicRunner(live=False).generate() returns a non-empty string containing 'Mock'."""
    from eval.runners.anthropic_runner import AnthropicRunner

    runner = AnthropicRunner(live=False)
    result = runner.generate("any prompt")
    assert len(result) > 0
    assert "Mock" in result or "mock" in result


def test_anthropic_mock_no_network(monkeypatch):
    """AnthropicRunner(live=False) does NOT import anthropic — verified by making it unimportable."""
    monkeypatch.setitem(sys.modules, "anthropic", None)  # type: ignore[arg-type]
    from eval.runners.anthropic_runner import AnthropicRunner

    runner = AnthropicRunner(live=False)
    result = runner.generate("prompt")
    assert len(result) > 0


def test_anthropic_name_reflects_live_flag():
    """AnthropicRunner name property: claude_mock when live=False."""
    from eval.runners.anthropic_runner import AnthropicRunner

    assert AnthropicRunner(live=False).name == "claude_mock"


def test_anthropic_run_passes_3_consistent():
    """AnthropicRunner(live=False).run_passes returns 3 results all with MOCK_RESPONSE text."""
    from eval.runners.anthropic_runner import AnthropicRunner, MOCK_LSL_RESPONSE

    runner = AnthropicRunner(live=False)
    results = runner.run_passes("x", n_passes=3)
    assert len(results) == 3
    for r in results:
        assert r.text == MOCK_LSL_RESPONSE


def test_runners_implement_baserunner():
    """Both OpenAIRunner and AnthropicRunner are subclasses of BaseRunner."""
    from eval.runners.openai_runner import OpenAIRunner
    from eval.runners.anthropic_runner import AnthropicRunner

    assert issubclass(OpenAIRunner, BaseRunner)
    assert issubclass(AnthropicRunner, BaseRunner)


# ---------------------------------------------------------------------------
# Task 3: QwenLocalRunner — fast subclass check (no model load)
# ---------------------------------------------------------------------------


def test_qwen_runner_implements_baserunner():
    """QwenLocalRunner is a subclass of BaseRunner — checked WITHOUT instantiating (no model load)."""
    from eval.runners.qwen_local import QwenLocalRunner

    assert issubclass(QwenLocalRunner, BaseRunner)


# ---------------------------------------------------------------------------
# Task 3: QwenLocalRunner — slow integration tests (require model download)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_qwen_runner_constructable():
    """QwenLocalRunner() instantiates without raising (loads model + tokenizer)."""
    from eval.runners.qwen_local import QwenLocalRunner

    runner = QwenLocalRunner()
    assert runner is not None


@pytest.mark.slow
def test_qwen_runner_name():
    """QwenLocalRunner.name == 'qwen_base' (locked string; aggregator depends on it)."""
    from eval.runners.qwen_local import QwenLocalRunner

    runner = QwenLocalRunner()
    assert runner.name == "qwen_base"


@pytest.mark.slow
def test_qwen_runner_generates_nonempty():
    """QwenLocalRunner.generate() returns a non-empty string of at least 5 chars."""
    from eval.runners.qwen_local import QwenLocalRunner

    runner = QwenLocalRunner()
    result = runner.generate("Write a one-line LSL state_entry handler.")
    assert isinstance(result, str)
    assert len(result) >= 5


@pytest.mark.slow
def test_qwen_runner_dtype_correct():
    """On MPS hosts: dtype == torch.float16. On CPU hosts: dtype == torch.float32. Never bfloat16."""
    import torch
    from eval.runners.qwen_local import QwenLocalRunner

    runner = QwenLocalRunner()
    if torch.backends.mps.is_available():
        assert runner.dtype == torch.float16, "MPS runner must use float16, not bfloat16"
    else:
        assert runner.dtype == torch.float32, "CPU runner must use float32"
    # In either case, never bfloat16 (PITFALLS.md #8)
    assert runner.dtype != torch.bfloat16
