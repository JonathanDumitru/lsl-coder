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
# Hallucination Detector Tests (Task 3 — appended below)
# ---------------------------------------------------------------------------
# (Task 3 tests will be added to this file in the hallucination detector task)
