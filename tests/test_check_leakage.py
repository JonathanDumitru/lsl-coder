"""Tests for data_pipeline/check_leakage.py — EVAL-11 acceptance.

All 6 leakage tests (RED phase). Mix of subprocess (exit-code) and
direct function-level unit tests.
"""
import json
import subprocess
from pathlib import Path

import pytest

# Repo root — subprocess tests invoke the script from here
ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# test_check_leakage_empty_train_exits_zero
# Phase 1 empty-train acceptance: no --train arg → exit 0
# ---------------------------------------------------------------------------

def test_check_leakage_empty_train_exits_zero():
    r = subprocess.run(
        [
            "uv", "run", "python", "data_pipeline/check_leakage.py",
            "--holdout-prompts", "eval/prompts/prompts.jsonl",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0, f"Expected exit 0 (empty train), got {r.returncode}\nstderr: {r.stderr}"


# ---------------------------------------------------------------------------
# test_check_leakage_overlap_exits_one
# Injecting an artificial overlap must cause exit 1.
# ---------------------------------------------------------------------------

def test_check_leakage_overlap_exits_one(tmp_path):
    # Pick the text of the very first prompt from the real holdout set
    holdout_path = ROOT / "eval" / "prompts" / "prompts.jsonl"
    first_record = json.loads(holdout_path.read_text().splitlines()[0])
    holdout_prompt_text = first_record["prompt"]

    # Training JSONL with same prompt text
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({"prompt": holdout_prompt_text}))

    r = subprocess.run(
        [
            "uv", "run", "python", "data_pipeline/check_leakage.py",
            "--train", str(train),
            "--holdout-prompts", str(ROOT / "eval" / "prompts" / "prompts.jsonl"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 1, (
        f"Expected exit 1 (overlap), got {r.returncode}\n"
        f"stdout: {r.stdout}\nstderr: {r.stderr}"
    )


# ---------------------------------------------------------------------------
# test_check_leakage_normalization
# ---------------------------------------------------------------------------

def test_check_leakage_normalization():
    from data_pipeline.check_leakage import normalize_text

    assert normalize_text("  Hello   World  ") == "hello world"
    assert normalize_text("HELLO\tWORLD") == "hello world"
    assert normalize_text("  foo  ") == "foo"
    assert normalize_text("a  b  c") == "a b c"


# ---------------------------------------------------------------------------
# test_check_leakage_hash_deterministic
# ---------------------------------------------------------------------------

def test_check_leakage_hash_deterministic():
    from data_pipeline.check_leakage import content_hash

    h = content_hash("foo")
    assert len(h) == 64, f"SHA-256 hex digest should be 64 chars, got {len(h)}"
    # Case-insensitive via normalization
    assert content_hash("FOO") == h, "content_hash must be case-insensitive"
    # Whitespace-insensitive via normalization
    assert content_hash("  foo  ") == h, "content_hash must be whitespace-insensitive"
    assert content_hash("  FOO  ") == h, "content_hash must be both"


# ---------------------------------------------------------------------------
# test_check_leakage_missing_train_file
# ---------------------------------------------------------------------------

def test_check_leakage_missing_train_file():
    from data_pipeline.check_leakage import load_hashes_from_jsonl

    result = load_hashes_from_jsonl(Path("/nonexistent_path_xyz_abc.jsonl"), "prompt")
    assert isinstance(result, set), "Must return a set"
    assert len(result) == 0, "Must return empty set for missing file"


# ---------------------------------------------------------------------------
# test_check_leakage_default_holdout
# Invoking main() without --holdout-prompts defaults to eval/prompts/prompts.jsonl.
# The prompts file exists (Plan 02), so this should exit 0 (no train arg).
# ---------------------------------------------------------------------------

def test_check_leakage_default_holdout():
    r = subprocess.run(
        ["uv", "run", "python", "data_pipeline/check_leakage.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    # No --train → always exit 0 (empty train case)
    assert r.returncode == 0, (
        f"Expected exit 0 with default holdout path, got {r.returncode}\n"
        f"stdout: {r.stdout}\nstderr: {r.stderr}"
    )
