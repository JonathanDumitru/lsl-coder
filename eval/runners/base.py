"""
BaseRunner ABC and GenerationResult dataclass.

All eval runners inherit from BaseRunner and implement:
  - name (abstract property): unique runner identifier used in result JSONL
  - generate(prompt: str) -> str (abstract method): single-pass LSL generation

The harness calls run_passes() which enforces the 3-pass protocol from CONTEXT.md.
Interface is synchronous — no async/await, no event loop.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import time


@dataclass
class GenerationResult:
    """Single generation result from one pass of a runner.

    Fields:
        text: The raw generated string (no post-processing).
        latency_ms: Wall-clock time for this generation in milliseconds (>= 0).
        pass_num: 1-indexed pass number (1, 2, or 3 for the 3-pass protocol).
        runner_name: The runner's name string (e.g., "qwen_base", "gpt4_mock").
    """

    text: str
    latency_ms: float
    pass_num: int
    runner_name: str


class BaseRunner(ABC):
    """Abstract base for all eval runners.

    Concrete runners implement generate(); the harness calls run_passes().
    Temperature and max_tokens are constructor kwargs, not generate() args.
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
        """Run generate() n_passes times, timed with perf_counter.

        The default n_passes=3 is the locked CONTEXT.md baseline protocol.
        DO NOT change this default — test_run_passes_default_is_three enforces it.

        Args:
            prompt: Natural-language description of the desired LSL behavior.
            n_passes: Number of times to invoke generate(). Defaults to 3.

        Returns:
            List of GenerationResult with pass_num values 1, 2, ..., n_passes.
        """
        results = []
        for i in range(1, n_passes + 1):
            t0 = time.perf_counter()
            text = self.generate(prompt)
            latency_ms = (time.perf_counter() - t0) * 1000
            results.append(GenerationResult(text, latency_ms, i, self.name))
        return results
