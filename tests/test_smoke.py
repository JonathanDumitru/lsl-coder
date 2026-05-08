"""
Smoke tests — SETUP-07: Proves mlx_lm, transformers, and torch all import
successfully in a clean uv-managed environment.

These tests are intentionally minimal — they verify the environment reproduces
correctly from uv.lock. The Qwen-loading integration test lives in Plan 03.
"""


def test_smoke_imports():
    """SETUP-07: mlx_lm, transformers, and torch must all be importable."""
    import mlx_lm  # noqa: F401
    import transformers  # noqa: F401
    import torch  # noqa: F401


def test_smoke_torch_mps_branch():
    """SETUP-07: torch.backends.mps.is_built() must return a bool (not raise)."""
    import torch

    result = torch.backends.mps.is_built()
    assert isinstance(result, bool), (
        f"torch.backends.mps.is_built() must return bool, got {type(result)}"
    )
