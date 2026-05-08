"""
OpenAI GPT-4 runner — mocked by default, real behind --live flag.

Mock mode:
    Returns MOCK_LSL_RESPONSE (a canned syntax-valid LSL script containing "Mock").
    Does NOT import the openai SDK. Network-free by design.

Live mode (--live flag):
    Imports openai SDK inside __init__ only when live=True.
    Requires OPENAI_API_KEY environment variable.
    Wrapped with tenacity retry (3 attempts, exponential backoff).

CONTEXT.md decisions:
    - 3 passes, temperature 0.2 are the defaults
    - Mock runners loop 3 times (run_passes exercises loop machinery)
    - Live SDK import gated behind if self.live: — never at module top-level
"""
import os

from tenacity import retry, stop_after_attempt, wait_exponential

from .base import BaseRunner

# Canned mock response — syntax-valid LSL containing "Mock" per test contract
MOCK_LSL_RESPONSE = """\
// Mock GPT-4 response — placeholder for Phase 1 smoke testing
// Real API activated with --live flag in Phase 4
default {
    state_entry() {
        llSay(0, "Mock response: real GPT-4 API not activated");
    }
}
"""


class OpenAIRunner(BaseRunner):
    """GPT-4 runner with mock-by-default behavior.

    Args:
        live: If False (default), returns MOCK_LSL_RESPONSE without network calls.
              If True, uses the openai SDK with OPENAI_API_KEY.
        temperature: Sampling temperature. Defaults to 0.2 (CONTEXT.md locked protocol).
        max_new_tokens: Maximum tokens to generate. Defaults to 512.
    """

    MOCK_RESPONSE: str = MOCK_LSL_RESPONSE

    def __init__(
        self,
        live: bool = False,
        temperature: float = 0.2,
        max_new_tokens: int = 512,
    ) -> None:
        self.live = live
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        # Only import and instantiate the openai client when live=True.
        # This ensures mock-mode runners NEVER touch the openai package,
        # even if it is not installed. (Verified by test_openai_mock_no_network.)
        if self.live:
            import openai  # noqa: PLC0415

            self._client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    @property
    def name(self) -> str:
        """Runner identifier — reflects live flag, no API call needed."""
        return "gpt4_live" if self.live else "gpt4_mock"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def generate(self, prompt: str) -> str:
        """Generate LSL code.

        Mock mode: returns MOCK_LSL_RESPONSE immediately.
        Live mode: calls GPT-4o via the openai SDK (requires OPENAI_API_KEY).

        The @retry decorator is active in both modes; for mock mode it completes
        in the first attempt (no retries triggered).
        """
        if not self.live:
            return MOCK_LSL_RESPONSE
        response = self._client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
        )
        return response.choices[0].message.content
