---
phase: 01-scaffold-eval-harness
plan: "02"
subsystem: eval
tags: [lsl, lslint, validators, prompts, rubric, hallucination-detector, jsonl, tdd]

dependency_graph:
  requires:
    - phase: 01-01
      provides: eval/ skeleton, tests/conftest.py fixtures, pyproject.toml with pytest config
  provides:
    - eval/__init__.py (package marker; enables from eval.validators... imports)
    - eval/prompts/prompts.jsonl (50-record sealed prompt set, 10 categories x 5)
    - eval/prompts/RUNBOOK.md (schema seal contract documentation)
    - eval/RUBRIC.md (0-3 idiomaticity rubric, 4 anchors with worked LSL examples)
    - eval/validators/__init__.py (package marker)
    - eval/validators/lsl_syntax.py (validate_lsl + ValidationResult; lslint active)
    - eval/validators/hallucination_detector.py (detect_hallucinations + HallucinationResult)
    - eval/validators/function_list.json (128-entry placeholder; Phase 2 overwrites)
    - eval/validators/RUNBOOK.md (lslint spike outcome + reinstallation docs)
    - eval/validators/function_list.README.md (Phase 2 overwrite contract)
    - tools/lslint (vendored macOS binary, nightly_build_20230410045235)
    - tests/test_eval_schema.py (7 schema + rubric tests)
    - tests/test_validators.py (13 validator tests: 6 lsl_syntax + 7 hallucination)
  affects:
    - Plan 03: runners will call validate_lsl() and detect_hallucinations() per-prompt
    - Plan 04: harness.py imports from eval.validators.lsl_syntax and eval.validators.hallucination_detector
    - Phase 2: DATA-02 wiki scraper overwrites function_list.json at same path

tech_stack:
  added:
    - tools/lslint (macOS x86_64 binary via Rosetta 2; nightly_build_20230410045235)
  patterns:
    - TDD RED-GREEN for all eval artifacts (tests written first, committed before implementation)
    - lslint as primary LSL validator with regex fallback dispatch in validate_lsl()
    - ValidationResult dataclass with parser_used field for model card attribution
    - HallucinationResult with rate=0.0 for zero-call case (PITFALLS.md #4 compliance)
    - function_list.json as flat JSON array (Phase 2 overwrites same path, no migration)
    - Supplemental brace check in lslint path enriches "end of file" error to "Unbalanced braces"

key_files:
  created:
    - eval/__init__.py
    - eval/prompts/prompts.jsonl
    - eval/prompts/RUNBOOK.md
    - eval/RUBRIC.md
    - eval/validators/__init__.py
    - eval/validators/lsl_syntax.py
    - eval/validators/hallucination_detector.py
    - eval/validators/function_list.json
    - eval/validators/RUNBOOK.md
    - eval/validators/function_list.README.md
    - tests/test_eval_schema.py
    - tests/test_validators.py
    - tools/lslint
  modified: []

key_decisions:
  - "lslint spike succeeded at Step 1 (5 min): macOS x86_64 binary (nightly_build_20230410045235) runs via Rosetta 2 on ARM64/Darwin 25.x; parser_used='lslint' for all eval runs"
  - "LL_CALL_PATTERN uses [a-zA-Z0-9]+ (not [a-zA-Z]+) to catch digit-suffixed functions like llGetAgentInfo2"
  - "Supplemental brace check in lslint path inserts 'Unbalanced braces' error message since lslint says 'unexpected end of file' for this case"
  - "function_list.json is 128 entries (RESEARCH.md seed + all 16 ll* expected_tags functions); covers all prompts.jsonl cross-check"
  - "tools/lslint is vendored (committed to repo) — no install step needed on fresh clone"

requirements_completed: [EVAL-01, EVAL-02, EVAL-03, EVAL-04]

duration: "11m 7s"
completed: "2026-05-08"
---

# Phase 1 Plan 02: Sealed Prompts, Validators, and Rubric Summary

**50-prompt sealed eval set (10 categories x 5), 0-3 idiomaticity rubric with worked LSL examples, lslint-backed syntax validator (spike succeeded in 5 min), and hallucination detector against 128-function placeholder list — all green (20 tests).**

## Performance

- **Duration:** 11m 7s
- **Started:** 2026-05-08T~08:51Z
- **Completed:** 2026-05-08T~09:02Z
- **Tasks:** 3
- **Files created:** 13 (excluding summary)

## Accomplishments

- Sealed 50-prompt JSONL eval set with correct id/category alignment (p001-p050); schema and category order are immutable after Phase 1
- Locked idiomaticity rubric (0-3, 4 anchors) with worked LSL examples per anchor; committed dormant until Phase 4 grading
- lslint spike: binary download from Makopo/lslint releases succeeded in ~5 min; macOS x86_64 binary runs via Rosetta 2 on Darwin 25.x ARM64; parser_used="lslint" for all eval runs
- Hallucination detector with zero-call rate safety (0.0, not NaN); 128-function placeholder list covers all expected_tags
- Full test suite: 20 new tests + 32 existing = 52 passed

## Spike Timeline (EVAL-02)

| Hour | Step | Outcome |
|------|------|---------|
| 0 (5 min) | Download `lslint_nightly_build_20230410045235_osx.zip` from GitHub releases | SUCCESS — binary prints version, validates LSL via stdin, exits 0/1 correctly |
| — | Source build (Hour 1-2) | NOT NEEDED — skipped |
| — | Regex fallback (Hour 3-4) | NOT NEEDED — skipped |

**Active validator: lslint** (parser_used="lslint")
**Binary install path:** `tools/lslint` (vendored in repo; no install step on fresh clone)

## Task Commits

1. **Task 1 RED: schema + rubric tests** — `fa6c477` (test)
2. **Task 1 GREEN: prompts, RUNBOOK, RUBRIC, eval/__init__.py** — `ec1c11c` (feat)
3. **Task 2 RED: lsl_syntax tests** — `2c55adf` (test)
4. **Task 2 GREEN: lsl_syntax.py, RUNBOOK.md, tools/lslint** — `6e8e657` (feat)
5. **Task 3 RED: hallucination detector tests** — `ee5913f` (test)
6. **Task 3 GREEN: hallucination_detector.py, function_list.json** — `ed2a186` (feat)

## Files Created

- `eval/__init__.py` — Package marker for eval.validators.* imports (Plan 04 contract)
- `eval/prompts/prompts.jsonl` — 50 placeholder records, schema sealed
- `eval/prompts/RUNBOOK.md` — Seal contract; Phase 2 fill-in instructions
- `eval/RUBRIC.md` — 0-3 idiomaticity rubric locked; 4 anchors with worked LSL examples
- `eval/validators/__init__.py` — Package marker
- `eval/validators/lsl_syntax.py` — validate_lsl() + ValidationResult; lslint dispatcher
- `eval/validators/hallucination_detector.py` — detect_hallucinations() + HallucinationResult
- `eval/validators/function_list.json` — 128-entry canonical ll* placeholder list
- `eval/validators/RUNBOOK.md` — Spike outcome, CLI reference, regex fallback spec
- `eval/validators/function_list.README.md` — Phase 2 overwrite contract
- `tests/test_eval_schema.py` — 7 schema and rubric tests
- `tests/test_validators.py` — 13 validator tests (6 lsl_syntax, 7 hallucination)
- `tools/lslint` — Vendored macOS binary (x86_64, Rosetta 2)

## Function List Details

- Phase 1 size: **128 entries**
- Source: RESEARCH.md seed list (39 functions) + additional LSL stdlib functions + 16 ll* from expected_tags
- All 16 ll* functions referenced in `prompts.jsonl` `expected_tags` are present (cross-check test passes)
- Phase 2 wiki scraper will overwrite at `eval/validators/function_list.json` — same path, no migration
- Delta tracking: Phase 2 post-overwrite count will be recorded in 01-02 or 02-xx SUMMARY for comparison

## Decisions Made

- lslint binary vendored to `tools/lslint` (project-relative), not PATH-dependent — ensures reproducibility on fresh clone without install steps
- Supplemental brace check runs even with lslint active: lslint reports "unexpected end of file" for missing braces; supplemental check inserts human-readable "Unbalanced braces (open: N, close: M)" at front of errors list
- regex fallback remains production-sufficient for CI environments without the binary — dispatcher auto-selects based on binary availability

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Fixed LL_CALL_PATTERN to match digit-suffixed ll* function names**

- **Found during:** Task 3 (hallucination detector implementation + TDD GREEN)
- **Issue:** RESEARCH.md specifies pattern `\bll[A-Z][a-zA-Z]+(?=\s*\()` which uses `[a-zA-Z]+` (letters only). `llGetAgentInfo2` ends in digit `2` — the pattern matched only `llGetAgentInfo`, leaving `2` behind, so the function was never found in the match list and was incorrectly treated as "not a call at all" (total_ll_calls=0, hallucination_rate=0.0). The test `test_fabricated_function_caught` caught this.
- **Fix:** Changed pattern to `\bll[A-Z][a-zA-Z0-9]+(?=\s*\()` — digits allowed in the suffix. Real LSL functions with numeric suffixes (e.g. `llHTTPRequest2` if added in future) and hallucinated variants like `llGetAgentInfo2` are now both detected correctly.
- **Files modified:** `eval/validators/hallucination_detector.py`
- **Verification:** `test_fabricated_function_caught` passes; `test_mixed_calls_partial_rate` passes
- **Committed in:** `ed2a186` (Task 3 feat commit)

---

**Total deviations:** 1 auto-fixed (Rule 1 — Bug)
**Impact on plan:** Essential correctness fix. Without it, hallucinated functions with numeric suffixes (like `llGetAgentInfo2`) would be silently missed — false negatives in the hallucination detector would undercount the hallucination rate.

## Issues Encountered

None beyond the LL_CALL_PATTERN bug (documented as deviation above).

## User Setup Required

None — `tools/lslint` is vendored in the repository. No install steps required on fresh clone.

## Next Phase Readiness

**Plan 03 (runners):**
- `from eval.validators.lsl_syntax import validate_lsl, ValidationResult` — ready
- `from eval.validators.hallucination_detector import detect_hallucinations, load_function_list` — ready
- `eval/prompts/prompts.jsonl` readable at 50 records — ready

**Plan 04 (aggregator/harness):**
- All validator contracts are stable; `parser_used="lslint"` is the consistent value for model card
- `function_list.json` will be overwritten by Phase 2 wiki scraper at same path — no migration in Plan 04 needed

**Phase 2 (data pipeline):**
- `eval/validators/function_list.json` placeholder ready for overwrite by DATA-02 wiki scraper
- Overwrite should produce a JSON array of strings at the same path — schema sealed

---

## Self-Check

Checked all 13 required files exist: FOUND (all 13).
Checked all 6 task commits exist: FOUND (fa6c477, ec1c11c, 2c55adf, 6e8e657, ee5913f, ed2a186).
Final test run: `uv run pytest tests/test_eval_schema.py tests/test_validators.py -x --tb=short` — 20 passed.
Full suite: `uv run pytest -m "not slow"` — 52 passed.

## Self-Check: PASSED

---

*Phase: 01-scaffold-eval-harness*
*Completed: 2026-05-08*
