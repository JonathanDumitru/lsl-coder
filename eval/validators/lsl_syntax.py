"""
LSL syntax validator — lslint wrapper with regex fallback.

Public API:
    validate_lsl(lsl_code: str) -> ValidationResult

ValidationResult fields:
    ok: bool               — True if no errors detected
    errors: list[str]      — human-readable error descriptions
    parser_used: str       — "lslint" or "regex_fallback"

lslint spike outcome: binary downloaded from Makopo/lslint releases
(nightly_build_20230410045235, macOS x86_64, runs via Rosetta 2 on ARM64).
Active parser: lslint. See eval/validators/RUNBOOK.md for full spike log.

NEVER raises from validate_lsl() — all errors are returned as ValidationResult.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# lslint binary resolution
# ---------------------------------------------------------------------------

LSLINT_BIN_CANDIDATES = [
    Path(__file__).parent.parent.parent / "tools" / "lslint",  # vendored
    Path("lslint"),  # PATH lookup
]

# ---------------------------------------------------------------------------
# Regex fallback constants (used both as primary fallback and for supplemental
# brace-check even when lslint is active — lslint reports "end of file" for
# missing braces rather than "brace", so we enrich the error list explicitly).
# ---------------------------------------------------------------------------

EVENT_HANDLERS = (
    r"\b(state_entry|state_exit|touch_start|touch|touch_end|listen|timer|"
    r"sensor|no_sensor|http_response|http_request|changed|on_rez|attach|"
    r"money|collision_start|collision|collision_end|land_collision_start|"
    r"land_collision|land_collision_end|moving_start|moving_end|object_rez|"
    r"run_time_permissions|dataserver|link_message|remote_data|email|"
    r"control|at_target|not_at_target|at_rot_target|not_at_rot_target|"
    r"transaction_result|path_update|experience_permissions|"
    r"experience_permissions_denied)\s*\("
)


# ---------------------------------------------------------------------------
# ValidationResult dataclass
# ---------------------------------------------------------------------------


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    parser_used: str = "regex_fallback"


# ---------------------------------------------------------------------------
# lslint integration
# ---------------------------------------------------------------------------


def _resolve_lslint() -> Path | None:
    """Return the path to the lslint binary, or None if not available."""
    for candidate in LSLINT_BIN_CANDIDATES:
        if candidate.is_file():
            return candidate
        which = shutil.which(str(candidate))
        if which:
            return Path(which)
    return None


def _parse_lslint_output(output: str) -> list[str]:
    """Parse lslint stdout/stderr into a list of error strings.

    lslint output format: 'ERROR:: (line, col): message'
    We extract the human-readable message part.
    """
    errors = []
    for line in output.splitlines():
        line = line.strip()
        if line.startswith("ERROR::"):
            # Extract message after the coordinate part: "ERROR:: (  1,  1): <message>"
            parts = line.split(":", 3)
            if len(parts) >= 4:
                msg = parts[3].strip()
                errors.append(msg)
            else:
                # Fallback: use the whole line minus the prefix
                errors.append(line[len("ERROR::"):].strip())
    return errors


def _validate_with_lslint(bin_path: Path, code: str) -> ValidationResult:
    """Run lslint via stdin and parse output.

    Supplemental brace check is added to errors when braces are imbalanced,
    because lslint reports "unexpected end of file" rather than "unbalanced braces".
    This ensures the error list is self-documenting for downstream consumers.
    """
    try:
        result = subprocess.run(
            [str(bin_path)],
            input=code,
            capture_output=True,
            text=True,
            timeout=10,
        )
        combined_output = result.stdout + result.stderr
        errors = _parse_lslint_output(combined_output)

        # Supplemental structural checks for self-documenting error messages.
        # lslint catches these structurally but may not use the exact phrasing
        # that downstream consumers expect.
        if code.count("{") != code.count("}"):
            errors.insert(0, "Unbalanced braces (open: {}, close: {})".format(
                code.count("{"), code.count("}")
            ))

        ok = result.returncode == 0 and len(errors) == 0
        return ValidationResult(ok=ok, errors=errors, parser_used="lslint")

    except subprocess.TimeoutExpired:
        return ValidationResult(
            ok=False,
            errors=["lslint timeout exceeded (10s)"],
            parser_used="lslint",
        )
    except Exception as exc:
        raise  # Re-raise so the caller (validate_lsl) can fall through to regex


# ---------------------------------------------------------------------------
# Regex fallback
# ---------------------------------------------------------------------------


def _validate_with_regex(code: str) -> ValidationResult:
    """Pure-regex LSL validation — structural checks only.

    Minimum spec:
    - Balanced braces
    - At least one event handler present
    - Default state present
    """
    errors = []
    if code.count("{") != code.count("}"):
        errors.append("Unbalanced braces (open: {}, close: {})".format(
            code.count("{"), code.count("}")
        ))
    if not re.search(EVENT_HANDLERS, code):
        errors.append("No event handler found in script")
    if not re.search(r"\bdefault\s*\{", code):
        errors.append("No default state found in script")
    return ValidationResult(ok=len(errors) == 0, errors=errors, parser_used="regex_fallback")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_lsl(lsl_code: str) -> ValidationResult:
    """Validate LSL code syntax.

    Tries lslint first (vendored binary at tools/lslint). Falls back to
    the regex validator if lslint is unavailable or raises an exception.

    Never raises. Returns ValidationResult for any input string, including
    empty string and non-LSL input.

    Args:
        lsl_code: Raw LSL source code as a string.

    Returns:
        ValidationResult with ok, errors, and parser_used fields.
    """
    bin_path = _resolve_lslint()
    if bin_path is not None:
        try:
            return _validate_with_lslint(bin_path, lsl_code)
        except Exception:
            # Never raise — fall through to regex fallback
            pass
    return _validate_with_regex(lsl_code)
