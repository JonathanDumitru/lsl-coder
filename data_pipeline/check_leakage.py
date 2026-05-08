"""
Leakage check between training corpus and held-out prompts — EVAL-11.

CLI:
    python data_pipeline/check_leakage.py [--train PATH] [--holdout-prompts PATH]

Exit codes:
    0 = no leakage (or empty training corpus — Phase 1 empty-case)
    1 = overlap detected; prints count to stderr

Default --holdout-prompts: eval/prompts/prompts.jsonl (relative to CWD / repo root)

Phase 1 usage:
    python data_pipeline/check_leakage.py --holdout-prompts eval/prompts/prompts.jsonl
    → exits 0 (no --train supplied; empty training corpus is always clean)

Phase 2 usage (before any synthesis):
    python data_pipeline/check_leakage.py \
        --train data/training/train.jsonl \
        --holdout-prompts eval/prompts/prompts.jsonl

normalize_text contract (shared with Phase 2 synthesis pipeline — must NOT diverge):
    re.sub(r'\\s+', ' ', text.strip()).lower()
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


def normalize_text(text: str) -> str:
    """Lowercase + collapse whitespace runs to single space + strip.

    This is the canonical normalization function shared between check_leakage.py
    and the Phase 2 synthesis pipeline. If these diverge, leakage detection fails.
    """
    return re.sub(r"\s+", " ", text.strip()).lower()


def content_hash(text: str) -> str:
    """SHA-256 hex digest of normalize_text(text).encode('utf-8').

    Uses SHA-256 (not MD5) per PITFALLS.md #1 — collision resistance matters
    for a publicly-cited methodology artifact.
    """
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def load_hashes_from_jsonl(jsonl_path: Path, field: str) -> set[str]:
    """Return set of content_hash for record[field] across all non-empty lines.

    Returns empty set if path doesn't exist — this is the Phase 1 empty-train case.
    Records where field is absent or empty string are silently skipped.
    """
    hashes: set[str] = set()
    if not jsonl_path.exists():
        return hashes
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        value = record.get(field, "")
        if value:
            hashes.add(content_hash(value))
    return hashes


def main() -> None:
    """argparse CLI; sys.exit(0) on clean, sys.exit(1) on overlap."""
    parser = argparse.ArgumentParser(
        description="Check for train/holdout leakage via SHA-256 hash overlap"
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=None,
        help="Training JSONL path. Uses 'prompt' field. Omit for Phase 1 empty-train case.",
    )
    parser.add_argument(
        "--holdout-prompts",
        type=Path,
        default=Path("eval/prompts/prompts.jsonl"),
        help="Held-out prompts JSONL path (default: eval/prompts/prompts.jsonl).",
    )
    args = parser.parse_args()

    # Load holdout hashes (variable name mandated by RESEARCH.md)
    holdout_hashes = load_hashes_from_jsonl(args.holdout_prompts, "prompt")

    # Load training hashes — empty set if --train not supplied (Phase 1 empty-case)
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

    if not train_hashes:
        print(f"no training corpus yet — empty case OK. holdout={len(holdout_hashes)}")
    else:
        print(
            f"OK: no leakage. holdout={len(holdout_hashes)}, train={len(train_hashes)}"
        )
    sys.exit(0)


if __name__ == "__main__":
    main()
