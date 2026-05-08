"""Tests for eval/harness.py and the committed baseline results.

Task 2: 7 harness integration tests (fast, gpt4_mock runner).
Task 3: 7 baseline acceptance tests (read committed eval/results/baseline/ files).
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent

EXPECTED_SCHEMA_FIELDS = {
    "run_id",
    "prompt_id",
    "model",
    "nl_prompt",
    "generated_lsl",
    "syntax_valid",
    "syntax_errors",
    "parser_used",
    "hallucinated_functions",
    "total_ll_calls",
    "expected_tags_present",
    "expected_tags_missing",
    "idiomaticity_score",
    "latency_ms",
    "pass_num",
    "temperature",
    "evaluated_at",
}

# ---------------------------------------------------------------------------
# Task 2: Harness end-to-end with mock runner
# ---------------------------------------------------------------------------


def test_harness_end_to_end_with_mock_runner(tmp_path):
    """run_eval with gpt4_mock writes 3 JSONLs + eval_summary.json without raising."""
    from eval.harness import run_eval

    run_eval(runner_name="gpt4_mock", output_dir=tmp_path)

    assert (tmp_path / "run_1.jsonl").exists(), "run_1.jsonl missing"
    assert (tmp_path / "run_2.jsonl").exists(), "run_2.jsonl missing"
    assert (tmp_path / "run_3.jsonl").exists(), "run_3.jsonl missing"
    assert (tmp_path / "eval_summary.json").exists(), "eval_summary.json missing"


def test_harness_jsonl_record_schema(tmp_path):
    """Every record in all 3 JSONLs must have all 17 locked schema fields."""
    from eval.harness import run_eval

    run_eval(runner_name="gpt4_mock", output_dir=tmp_path)

    for pass_n in (1, 2, 3):
        path = tmp_path / f"run_{pass_n}.jsonl"
        lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
        for i, line in enumerate(lines):
            record = json.loads(line)
            missing = EXPECTED_SCHEMA_FIELDS - set(record.keys())
            assert not missing, (
                f"run_{pass_n}.jsonl record {i}: missing fields {missing}"
            )


def test_harness_50_prompts_per_pass(tmp_path):
    """Each run_N.jsonl must have exactly 50 lines."""
    from eval.harness import run_eval

    run_eval(runner_name="gpt4_mock", output_dir=tmp_path)

    for pass_n in (1, 2, 3):
        path = tmp_path / f"run_{pass_n}.jsonl"
        lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
        assert len(lines) == 50, (
            f"run_{pass_n}.jsonl has {len(lines)} lines, expected 50"
        )


def test_harness_pass_num_correct(tmp_path):
    """Records in run_N.jsonl all have pass_num == N."""
    from eval.harness import run_eval

    run_eval(runner_name="gpt4_mock", output_dir=tmp_path)

    for pass_n in (1, 2, 3):
        path = tmp_path / f"run_{pass_n}.jsonl"
        lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
        for record in (json.loads(ln) for ln in lines):
            assert record["pass_num"] == pass_n, (
                f"run_{pass_n}.jsonl: pass_num={record['pass_num']}, expected {pass_n}"
            )


def test_harness_temperature_locked(tmp_path):
    """Every record across all 3 JSONLs must have temperature == 0.2."""
    from eval.harness import run_eval

    run_eval(runner_name="gpt4_mock", output_dir=tmp_path)

    for pass_n in (1, 2, 3):
        path = tmp_path / f"run_{pass_n}.jsonl"
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                assert record["temperature"] == 0.2, (
                    f"run_{pass_n}.jsonl: temperature={record['temperature']}, expected 0.2"
                )


def test_harness_idiomaticity_score_null(tmp_path):
    """Every record must have idiomaticity_score is None (not missing, not 0)."""
    from eval.harness import run_eval

    run_eval(runner_name="gpt4_mock", output_dir=tmp_path)

    for pass_n in (1, 2, 3):
        path = tmp_path / f"run_{pass_n}.jsonl"
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                assert "idiomaticity_score" in record, (
                    "idiomaticity_score field missing (must be null, not absent)"
                )
                assert record["idiomaticity_score"] is None, (
                    f"idiomaticity_score={record['idiomaticity_score']!r}, expected None"
                )


def test_harness_summary_metric_keys(tmp_path):
    """eval_summary.json has all 3 metric keys; syntax/halluc have by_pass triples."""
    from eval.harness import run_eval

    run_eval(runner_name="gpt4_mock", output_dir=tmp_path)

    data = json.loads((tmp_path / "eval_summary.json").read_text())

    assert "syntax_pass_rate" in data
    assert "hallucination_rate" in data
    assert "mean_idiomaticity_score" in data

    for k in ("syntax_pass_rate", "hallucination_rate"):
        assert "by_pass" in data[k], f"{k}.by_pass missing"
        assert len(data[k]["by_pass"]) == 3, f"{k}.by_pass must have 3 elements"

    assert data["mean_idiomaticity_score"] is None


# ---------------------------------------------------------------------------
# Task 3: Baseline committed results (run AFTER baseline is committed)
# ---------------------------------------------------------------------------

BASELINE_DIR = ROOT / "eval" / "results" / "baseline"


def test_baseline_files_committed():
    """All 5 baseline artifacts must exist on disk (committed to repo)."""
    assert (BASELINE_DIR / "run_1.jsonl").exists(), "baseline run_1.jsonl missing"
    assert (BASELINE_DIR / "run_2.jsonl").exists(), "baseline run_2.jsonl missing"
    assert (BASELINE_DIR / "run_3.jsonl").exists(), "baseline run_3.jsonl missing"
    assert (BASELINE_DIR / "eval_summary.json").exists(), "baseline eval_summary.json missing"
    assert (BASELINE_DIR / "RUNBOOK.md").exists(), "baseline RUNBOOK.md missing"


def test_baseline_50_prompts_per_pass():
    """Each run_N.jsonl in the committed baseline has exactly 50 lines."""
    for pass_n in (1, 2, 3):
        path = BASELINE_DIR / f"run_{pass_n}.jsonl"
        lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
        assert len(lines) == 50, (
            f"baseline run_{pass_n}.jsonl has {len(lines)} lines, expected 50"
        )


def test_baseline_summary_n_prompts_50():
    """eval_summary.json has n_prompts==50, n_passes==3, model=='qwen_base'."""
    data = json.loads((BASELINE_DIR / "eval_summary.json").read_text())
    assert data["n_prompts"] == 50, f"n_prompts={data['n_prompts']}"
    assert data["n_passes"] == 3, f"n_passes={data['n_passes']}"
    assert data["model"] == "qwen_base", f"model={data['model']!r}"


def test_baseline_three_metrics_present():
    """eval_summary.json has all 3 metrics with locked sub-structure."""
    data = json.loads((BASELINE_DIR / "eval_summary.json").read_text())

    assert "syntax_pass_rate" in data
    assert "hallucination_rate" in data
    assert "mean_idiomaticity_score" in data
    assert data["mean_idiomaticity_score"] is None, (
        f"mean_idiomaticity_score={data['mean_idiomaticity_score']!r}, expected null"
    )

    for k in ("syntax_pass_rate", "hallucination_rate"):
        assert "mean" in data[k], f"{k}.mean missing"
        assert "spread" in data[k], f"{k}.spread missing"
        assert "by_pass" in data[k], f"{k}.by_pass missing"
        assert len(data[k]["by_pass"]) == 3, f"{k}.by_pass must have 3 elements"
        assert all(isinstance(v, (int, float)) for v in data[k]["by_pass"]), (
            f"{k}.by_pass values must be numeric"
        )


def test_baseline_temperature_locked():
    """Every record across all 3 baseline JSONLs must have temperature == 0.2."""
    for pass_n in (1, 2, 3):
        path = BASELINE_DIR / f"run_{pass_n}.jsonl"
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                assert record["temperature"] == 0.2, (
                    f"baseline run_{pass_n}: temperature={record['temperature']}"
                )


def test_baseline_pass_num_consistency():
    """Records in run_N.jsonl all have pass_num == N."""
    for pass_n in (1, 2, 3):
        path = BASELINE_DIR / f"run_{pass_n}.jsonl"
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                assert record["pass_num"] == pass_n, (
                    f"baseline run_{pass_n}: pass_num={record['pass_num']}"
                )


def test_baseline_validator_path_documented():
    """RUNBOOK.md contains the active validator name AND it matches eval_summary.json.validator."""
    runbook = (BASELINE_DIR / "RUNBOOK.md").read_text()
    summary = json.loads((BASELINE_DIR / "eval_summary.json").read_text())

    validator_in_summary = summary.get("validator", "")
    assert validator_in_summary, "eval_summary.json.validator is empty"

    assert validator_in_summary in runbook, (
        f"RUNBOOK.md does not mention validator '{validator_in_summary}' "
        f"(from eval_summary.json.validator)"
    )
