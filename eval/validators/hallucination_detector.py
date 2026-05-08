"""
LSL hallucination detector — identifies fabricated ll* function calls.

Reads canonical function names from function_list.json (Phase 1 placeholder;
Phase 2 wiki scraper overwrites at same path without schema migration).

Public API:
    load_function_list(path: Path) -> set[str]
    detect_hallucinations(lsl_code: str, known_functions: set[str]) -> HallucinationResult

Critical invariants:
- total_ll_calls == 0 => hallucination_rate == 0.0 (NOT NaN; see PITFALLS.md #4)
- Duplicate calls count separately (llSay(); llSay() => total_ll_calls=2)
- Returns hallucinated_functions in encounter order (not deduped or sorted)
- The regex matches function CALLS only: llSay(...) matches; llSay = 5 does not
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# Matches ll* function CALLS (not assignments or declarations).
# Pattern: word boundary + 'll' + capital letter + alphanumeric* + optional whitespace + '('
# The lookahead (?=\s*\() ensures we only match calls, not variable names or assignments.
LL_CALL_PATTERN = re.compile(r"\bll[A-Z][a-zA-Z0-9]+(?=\s*\()")


@dataclass
class HallucinationResult:
    hallucinated_functions: list[str] = field(default_factory=list)
    total_ll_calls: int = 0
    hallucination_rate: float = 0.0


def load_function_list(path: Path) -> set[str]:
    """Load canonical ll* function names from a JSON file.

    Supports two formats:
    - list: ["llSay", "llOwnerSay", ...]  (Phase 1 placeholder and Phase 2 wiki scraper output)
    - dict: {"llSay": {...}, ...}          (alternative format, uses dict keys)

    Args:
        path: Path to the function_list.json file.

    Returns:
        set[str] of canonical function names.

    Raises:
        ValueError: If the JSON format is not list or dict.
    """
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        return set(data)
    if isinstance(data, dict):
        return set(data.keys())
    raise ValueError(f"Unexpected function_list format: {type(data)}")


def detect_hallucinations(lsl_code: str, known_functions: set[str]) -> HallucinationResult:
    """Detect hallucinated ll* function calls in LSL code.

    Scans lsl_code for ll* function calls using a regex lookahead pattern,
    then computes which calls are not in the known_functions set.

    Args:
        lsl_code: LSL source code as a string (may be empty).
        known_functions: Set of canonical ll* function names (from load_function_list).

    Returns:
        HallucinationResult with:
          - hallucinated_functions: list of unrecognized ll* calls (in encounter order,
            with duplicates preserved — same function called twice = two entries)
          - total_ll_calls: total number of ll* call sites found (with duplicates)
          - hallucination_rate: len(hallucinated) / total_ll_calls, or 0.0 if total == 0
    """
    calls = LL_CALL_PATTERN.findall(lsl_code)
    hallucinated = [fn for fn in calls if fn not in known_functions]
    total = len(calls)
    # PITFALLS.md #4: avoid div-by-zero; aggregator math depends on rate == 0.0 when total == 0
    rate = len(hallucinated) / total if total > 0 else 0.0
    return HallucinationResult(
        hallucinated_functions=hallucinated,
        total_ll_calls=total,
        hallucination_rate=rate,
    )
