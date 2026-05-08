"""
Tests for LSL validators: syntax validator and hallucination detector.

EVAL-02: LSL syntax validator (lslint + regex fallback)
EVAL-03: Hallucination detector against function_list.json
"""

from pathlib import Path

from eval.validators.lsl_syntax import validate_lsl, ValidationResult

ROOT = Path(__file__).parent.parent
FUNC_LIST = ROOT / "eval" / "validators" / "function_list.json"

# ---------------------------------------------------------------------------
# LSL Syntax Validator Tests (Task 2)
# ---------------------------------------------------------------------------

VALID_LSL = "default { state_entry() { llSay(0, \"hi\"); } }"
MISSING_BRACE = "default { state_entry() { llSay(0, \"hi\");"
NO_EVENT_HANDLER = "default { }"
NO_DEFAULT_STATE = "state foo { state_entry() { } }"


def test_validation_result_shape():
    """validate_lsl('') returns object with ok (bool), errors (list), parser_used (str)."""
    result = validate_lsl("")
    assert hasattr(result, "ok"), "ValidationResult missing 'ok'"
    assert hasattr(result, "errors"), "ValidationResult missing 'errors'"
    assert hasattr(result, "parser_used"), "ValidationResult missing 'parser_used'"
    assert isinstance(result.ok, bool), f"ok must be bool, got {type(result.ok)}"
    assert isinstance(result.errors, list), f"errors must be list, got {type(result.errors)}"
    assert result.parser_used in {"lslint", "regex_fallback"}, (
        f"parser_used must be 'lslint' or 'regex_fallback', got '{result.parser_used}'"
    )


def test_valid_lsl_passes():
    """Known-valid minimal LSL returns ok=True."""
    result = validate_lsl(VALID_LSL)
    assert result.ok is True, (
        f"Expected ok=True for valid LSL, got ok={result.ok}, errors={result.errors}"
    )


def test_unbalanced_braces_fails():
    """LSL with missing close brace returns ok=False with error mentioning 'brace'."""
    result = validate_lsl(MISSING_BRACE)
    assert result.ok is False, f"Expected ok=False for unbalanced braces, got ok={result.ok}"
    brace_errors = [e for e in result.errors if "brace" in e.lower()]
    assert brace_errors, (
        f"Expected at least one error mentioning 'brace', got errors={result.errors}"
    )


def test_no_event_handler_fails():
    """LSL with no event handlers returns ok=False with error mentioning 'event handler'."""
    result = validate_lsl(NO_EVENT_HANDLER)
    assert result.ok is False, (
        f"Expected ok=False for no event handler, got ok={result.ok}"
    )
    handler_errors = [e for e in result.errors if "event handler" in e.lower()]
    assert handler_errors, (
        f"Expected error mentioning 'event handler', got errors={result.errors}"
    )


def test_no_default_state_fails():
    """LSL with no default state returns ok=False."""
    result = validate_lsl(NO_DEFAULT_STATE)
    assert result.ok is False, (
        f"Expected ok=False for missing default state, got ok={result.ok}"
    )


def test_parser_used_documented():
    """Whichever parser is active, RUNBOOK.md documents that path."""
    result = validate_lsl(VALID_LSL)
    runbook_path = ROOT / "eval" / "validators" / "RUNBOOK.md"
    assert runbook_path.exists(), "eval/validators/RUNBOOK.md does not exist"
    runbook_text = runbook_path.read_text()
    assert "parser_used" in runbook_text, (
        "RUNBOOK.md must document parser_used field and which path is active"
    )
    assert result.parser_used in runbook_text, (
        f"RUNBOOK.md must document active parser '{result.parser_used}'"
    )


# ---------------------------------------------------------------------------
# Hallucination Detector Tests (Task 3)
# ---------------------------------------------------------------------------

from eval.validators.hallucination_detector import (
    detect_hallucinations,
    load_function_list,
    HallucinationResult,
)

LSL_WITH_KNOWN = 'default { state_entry() { llSay(0, "hi"); } }'
LSL_WITH_FAKE = "default { state_entry() { llGetAgentInfo2(); } }"
LSL_WITH_MIXED = "default { state_entry() { llSay(0, \"hi\"); llGetAgentInfo2(); } }"
LSL_NO_LL_CALLS = "default { state_entry() { integer x = 5; } }"


def test_hallucination_result_shape():
    """detect_hallucinations('', set()) returns correct shape."""
    result = detect_hallucinations("", set())
    assert hasattr(result, "hallucinated_functions"), "Missing hallucinated_functions"
    assert hasattr(result, "total_ll_calls"), "Missing total_ll_calls"
    assert hasattr(result, "hallucination_rate"), "Missing hallucination_rate"
    assert isinstance(result.hallucinated_functions, list)
    assert isinstance(result.total_ll_calls, int)
    assert isinstance(result.hallucination_rate, float)


def test_known_function_not_hallucinated():
    """llSay is known — hallucinated_functions == [] and hallucination_rate == 0.0."""
    known = load_function_list(FUNC_LIST)
    result = detect_hallucinations(LSL_WITH_KNOWN, known)
    assert result.hallucinated_functions == [], (
        f"llSay should not be hallucinated; got {result.hallucinated_functions}"
    )
    assert result.hallucination_rate == 0.0, (
        f"Expected rate 0.0, got {result.hallucination_rate}"
    )


def test_fabricated_function_caught():
    """llGetAgentInfo2 is fabricated — must appear in hallucinated_functions and rate == 1.0."""
    known = load_function_list(FUNC_LIST)
    result = detect_hallucinations(LSL_WITH_FAKE, known)
    assert "llGetAgentInfo2" in result.hallucinated_functions, (
        f"Expected llGetAgentInfo2 in hallucinated_functions, got {result.hallucinated_functions}"
    )
    assert abs(result.hallucination_rate - 1.0) < 1e-9, (
        f"Expected hallucination_rate == 1.0, got {result.hallucination_rate}"
    )


def test_mixed_calls_partial_rate():
    """1 known + 1 fake call returns hallucination_rate == 0.5."""
    known = load_function_list(FUNC_LIST)
    result = detect_hallucinations(LSL_WITH_MIXED, known)
    assert abs(result.hallucination_rate - 0.5) < 1e-9, (
        f"Expected hallucination_rate == 0.5, got {result.hallucination_rate}"
    )
    assert result.total_ll_calls == 2, (
        f"Expected total_ll_calls == 2, got {result.total_ll_calls}"
    )


def test_zero_calls_zero_rate():
    """No ll* calls => total_ll_calls == 0 AND hallucination_rate == 0.0 (no NaN)."""
    known = load_function_list(FUNC_LIST)
    result = detect_hallucinations(LSL_NO_LL_CALLS, known)
    assert result.total_ll_calls == 0, (
        f"Expected total_ll_calls == 0, got {result.total_ll_calls}"
    )
    assert result.hallucination_rate == 0.0, (
        f"Expected hallucination_rate == 0.0 (not NaN), got {result.hallucination_rate}"
    )
    import math
    assert not math.isnan(result.hallucination_rate), "hallucination_rate must not be NaN"


def test_function_list_loadable():
    """function_list.json loads as set[str] with len >= 30 and 'llSay' present."""
    known = load_function_list(FUNC_LIST)
    assert isinstance(known, set), f"load_function_list must return set, got {type(known)}"
    assert len(known) >= 30, f"function_list must have >= 30 entries, got {len(known)}"
    assert "llSay" in known, "function_list must contain 'llSay'"


def test_function_list_has_all_expected_tag_functions():
    """Every ll* function in prompts.jsonl expected_tags must be in function_list.json."""
    import json

    prompts_path = ROOT / "eval" / "prompts" / "prompts.jsonl"
    known = load_function_list(FUNC_LIST)

    missing = []
    for line in prompts_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        for tag in record.get("expected_tags", []):
            # Only check ll* functions; skip event handler names and constants
            if tag.startswith("ll") and tag not in known:
                missing.append((record["id"], tag))

    assert not missing, (
        f"These ll* expected_tags are missing from function_list.json:\n"
        + "\n".join(f"  {pid}: {fn}" for pid, fn in missing)
    )
