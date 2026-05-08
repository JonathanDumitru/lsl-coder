"""
check_env.py — SETUP-06: MPS dtype probe + mlx-lm/transformers import smoke.

Exits 0 on success, 1 on import failure.

Must work offline (no network calls). Must work on M-series Mac (MPS path)
and on Linux CI (CPU fallback path).

DO NOT use torch.compile — MPS compile support is broken (PITFALLS.md "What NOT to Use").
DO NOT request bfloat16 on MPS — use float16 explicitly (PITFALLS.md #8).
"""
import sys
import torch


def check_mps() -> tuple[str, object]:
    """Detect MPS availability and return (device, dtype).

    Returns ("mps", torch.float16) on M-series Mac with working MPS.
    Returns ("cpu", torch.float32) on Linux CI or when MPS is unavailable.
    """
    mps_built = torch.backends.mps.is_built()
    mps_avail = torch.backends.mps.is_available()
    print(f"MPS: built={mps_built}, available={mps_avail}")
    if not mps_avail:
        print("WARNING: MPS not available. Will use CPU.")
        return "cpu", torch.float32
    try:
        # float16 test — do NOT use bfloat16 on MPS (PITFALLS.md #8)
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
