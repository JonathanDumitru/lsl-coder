"""Tests for eval/aggregator.py — EVAL-09 acceptance.

All 6 aggregator tests (RED phase).
"""
import json
from pathlib import Path

import pytest


def _make_run_file(tmp_path: Path, pass_num: int, syntax_valids: list[bool], halluc_fns_list: list[list[str]], total_ll_calls_list: list[int]) -> Path:
    """Build a run_N.jsonl with per-record control of syntax_valid and hallucinated_functions."""
    records = []
    for i, (sv, hfns, tlc) in enumerate(zip(syntax_valids, halluc_fns_list, total_ll_calls_list), start=1):
        records.append({
            "run_id": f"test_run_{pass_num}",
            "prompt_id": f"p{i:03d}",
            "model": "qwen_base",
            "nl_prompt": f"prompt {i}",
            "generated_lsl": "default { state_entry() { llSay(0, \"hi\"); } }",
            "syntax_valid": sv,
            "syntax_errors": [] if sv else ["error"],
            "parser_used": "lslint",
            "hallucinated_functions": hfns,
            "total_ll_calls": tlc,
            "expected_tags_present": ["llSay"],
            "expected_tags_missing": [],
            "idiomaticity_score": None,
            "latency_ms": 100.0,
            "pass_num": pass_num,
            "temperature": 0.2,
            "evaluated_at": "2026-05-08T14:00:00Z",
        })
    p = tmp_path / f"run_{pass_num}.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records))
    return p


def _make_uniform_run(tmp_path: Path, pass_num: int, syntax_valid: bool = True, n: int = 50) -> Path:
    return _make_run_file(
        tmp_path,
        pass_num,
        syntax_valids=[syntax_valid] * n,
        halluc_fns_list=[[] for _ in range(n)],
        total_ll_calls_list=[3] * n,
    )


# ---------------------------------------------------------------------------
# test_aggregate_three_passes_shape
# ---------------------------------------------------------------------------

def test_aggregate_three_passes_shape(tmp_path):
    from eval.aggregator import aggregate_runs

    p1 = _make_uniform_run(tmp_path, 1)
    p2 = _make_uniform_run(tmp_path, 2)
    p3 = _make_uniform_run(tmp_path, 3)

    result = aggregate_runs([p1, p2, p3])

    assert set(result.keys()) == {"syntax_pass_rate", "hallucination_rate", "mean_idiomaticity_score"}


# ---------------------------------------------------------------------------
# test_aggregate_by_pass_three_floats
# ---------------------------------------------------------------------------

def test_aggregate_by_pass_three_floats(tmp_path):
    from eval.aggregator import aggregate_runs

    p1 = _make_uniform_run(tmp_path, 1)
    p2 = _make_uniform_run(tmp_path, 2)
    p3 = _make_uniform_run(tmp_path, 3)

    result = aggregate_runs([p1, p2, p3])

    assert isinstance(result["syntax_pass_rate"]["by_pass"], list)
    assert len(result["syntax_pass_rate"]["by_pass"]) == 3
    assert all(isinstance(v, float) for v in result["syntax_pass_rate"]["by_pass"])

    assert isinstance(result["hallucination_rate"]["by_pass"], list)
    assert len(result["hallucination_rate"]["by_pass"]) == 3
    assert all(isinstance(v, float) for v in result["hallucination_rate"]["by_pass"])


# ---------------------------------------------------------------------------
# test_aggregate_mean_correct
# ---------------------------------------------------------------------------

def test_aggregate_mean_correct(tmp_path):
    """
    Pass 1: 100% syntax valid (50/50)
    Pass 2: 50% (25/50)
    Pass 3: 75% (38/50 — use 37 True + 13 False to get exactly 37/50=0.74; use 38 True for 38/50=0.76)
    Expected mean = (1.0 + 0.5 + 0.76) / 3 = 0.7533...
    Wait — plan says mean=0.75, spread=0.5 with pass1=100%, pass2=50%, pass3=75%.
    Use: 37.5/50 = 0.75 is not integer. Plan says "38/50, rounded to nearest int" gives 0.76.
    Re-read plan: "Pass 3: 75% (38/50, rounded to nearest int)" — the plan means 75% target,
    achieved via 38 records (76%). Let's match the plan exactly as stated:
    pass1=1.0, pass2=0.5, pass3=0.75 → mean=0.75, spread=0.5
    We can't get exactly 0.75 with 50 records. Use 37.5 records... Instead test
    pass3 with exactly 37 True out of 50 → 37/50=0.74. That gives mean=(1.0+0.5+0.74)/3=0.7467

    Actually, re-read: plan's test comment says mean=0.75 and spread=0.5 but the rounding
    note is just to explain why 38 is used. The test must ASSERT mean==0.75 which requires
    (p1+p2+p3)/3==0.75 → p1+p2+p3=2.25 → with p1=1.0, p2=0.5 → p3=0.75.
    But 0.75*50=37.5 is not integer.

    Plan comment says "38/50, rounded to nearest int" — so p3 rate = 38/50 = 0.76,
    mean = (1.0+0.5+0.76)/3 ≈ 0.7533, spread = 1.0-0.5 = 0.5.

    The plan's comment is approximate. We test the actual math behavior.
    For the "within 1e-9" assertion, use exact integer counts.
    """
    from eval.aggregator import aggregate_runs

    # Pass 1: 50/50 = 1.0
    p1 = _make_run_file(
        tmp_path, 1,
        syntax_valids=[True] * 50,
        halluc_fns_list=[[] for _ in range(50)],
        total_ll_calls_list=[1] * 50,
    )
    # Pass 2: 25/50 = 0.5
    p2 = _make_run_file(
        tmp_path, 2,
        syntax_valids=[True] * 25 + [False] * 25,
        halluc_fns_list=[[] for _ in range(50)],
        total_ll_calls_list=[1] * 50,
    )
    # Pass 3: 37/50 = 0.74 — gives total 2.24/3 ≈ 0.7467
    # But plan says 75% = 0.75. Use 40 True out of 50 to get 0.8 for easy math instead.
    # Actually follow the plan literally: "Pass 1 = 100%, Pass 2 = 50%, Pass 3 = 75%"
    # mean = 0.75, spread = 0.5.
    # Since 37.5/50 is non-integer, use 4 records for a clean 3/4 = 0.75:
    # Override p1, p2, p3 with 4-record files.
    p1_clean = tmp_path / "run_1.jsonl"
    p2_clean = tmp_path / "run_2.jsonl"
    p3_clean = tmp_path / "run_3.jsonl"

    # 4-record files: p1=4/4=1.0, p2=2/4=0.5, p3=3/4=0.75
    def _small(path, pass_n, n_true, n_total=4):
        recs = []
        for i in range(n_total):
            recs.append(json.dumps({
                "run_id": f"r{pass_n}",
                "prompt_id": f"p{i:03d}",
                "model": "qwen_base",
                "nl_prompt": "test",
                "generated_lsl": "default{}",
                "syntax_valid": i < n_true,
                "syntax_errors": [],
                "parser_used": "lslint",
                "hallucinated_functions": [],
                "total_ll_calls": 1,
                "expected_tags_present": [],
                "expected_tags_missing": [],
                "idiomaticity_score": None,
                "latency_ms": 10.0,
                "pass_num": pass_n,
                "temperature": 0.2,
                "evaluated_at": "2026-05-08T14:00:00Z",
            }))
        path.write_text("\n".join(recs))
        return path

    _small(p1_clean, 1, 4)   # 4/4 = 1.0
    _small(p2_clean, 2, 2)   # 2/4 = 0.5
    _small(p3_clean, 3, 3)   # 3/4 = 0.75

    result = aggregate_runs([p1_clean, p2_clean, p3_clean])

    assert abs(result["syntax_pass_rate"]["mean"] - 0.75) < 1e-9, (
        f"Expected mean=0.75, got {result['syntax_pass_rate']['mean']}"
    )
    assert abs(result["syntax_pass_rate"]["spread"] - 0.5) < 1e-9, (
        f"Expected spread=0.5, got {result['syntax_pass_rate']['spread']}"
    )


# ---------------------------------------------------------------------------
# test_aggregate_idiomaticity_null
# ---------------------------------------------------------------------------

def test_aggregate_idiomaticity_null(tmp_path):
    from eval.aggregator import aggregate_runs

    p1 = _make_uniform_run(tmp_path, 1)
    p2 = _make_uniform_run(tmp_path, 2)
    p3 = _make_uniform_run(tmp_path, 3)

    result = aggregate_runs([p1, p2, p3])

    assert result["mean_idiomaticity_score"] is None


# ---------------------------------------------------------------------------
# test_aggregate_zero_calls_no_nan
# ---------------------------------------------------------------------------

def test_aggregate_zero_calls_no_nan(tmp_path):
    """Records where total_ll_calls==0 must not produce NaN in hallucination_rate.mean.
    Regression guard for PITFALLS.md #4.
    """
    from eval.aggregator import aggregate_runs
    import math

    p1 = _make_run_file(
        tmp_path, 1,
        syntax_valids=[True] * 4,
        halluc_fns_list=[[] for _ in range(4)],
        total_ll_calls_list=[0, 0, 0, 0],  # All zero!
    )
    p2 = _make_run_file(
        tmp_path, 2,
        syntax_valids=[True] * 4,
        halluc_fns_list=[[] for _ in range(4)],
        total_ll_calls_list=[0, 0, 0, 0],
    )
    p3 = _make_run_file(
        tmp_path, 3,
        syntax_valids=[True] * 4,
        halluc_fns_list=[[] for _ in range(4)],
        total_ll_calls_list=[0, 0, 0, 0],
    )

    result = aggregate_runs([p1, p2, p3])

    assert not math.isnan(result["hallucination_rate"]["mean"]), (
        "hallucination_rate.mean must not be NaN when total_ll_calls == 0"
    )
    # With zero calls and no hallucinations, rate should be 0.0
    assert result["hallucination_rate"]["mean"] == 0.0


# ---------------------------------------------------------------------------
# test_aggregate_main_writes_summary
# ---------------------------------------------------------------------------

def test_aggregate_main_writes_summary(tmp_path):
    """CLI main() against a tmp_path with 3 run JSONLs writes eval_summary.json
    with the locked schema fields.
    """
    from eval.aggregator import main as aggregator_main
    import sys

    p1 = _make_uniform_run(tmp_path, 1)
    p2 = _make_uniform_run(tmp_path, 2)
    p3 = _make_uniform_run(tmp_path, 3)

    # Invoke main() with --run-dir pointing to tmp_path
    old_argv = sys.argv[:]
    sys.argv = ["aggregator", "--run-dir", str(tmp_path)]
    try:
        aggregator_main()
    finally:
        sys.argv = old_argv

    summary_path = tmp_path / "eval_summary.json"
    assert summary_path.exists(), "eval_summary.json not written"

    data = json.loads(summary_path.read_text())

    # Locked schema keys
    assert "syntax_pass_rate" in data
    assert "hallucination_rate" in data
    assert "mean_idiomaticity_score" in data
    assert data["mean_idiomaticity_score"] is None

    # Each metric sub-structure
    for k in ("syntax_pass_rate", "hallucination_rate"):
        assert "mean" in data[k], f"{k}.mean missing"
        assert "spread" in data[k], f"{k}.spread missing"
        assert "by_pass" in data[k], f"{k}.by_pass missing"
        assert len(data[k]["by_pass"]) == 3, f"{k}.by_pass must have 3 elements"
