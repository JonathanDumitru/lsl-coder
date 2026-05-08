# LSL Syntax Validator — Spike Outcome and RUNBOOK

## Active Validator

**Active validator: lslint**

**`parser_used` field value in all ValidationResult objects: `"lslint"`**

---

## 4-Hour Spike Timeline

**Spike started:** 2026-05-08 (Phase 1, Plan 02 execution)

### Step 1 — Pre-built macOS binary (Hour 0, ~5 minutes)

**Action:** Downloaded pre-built macOS binary from GitHub:
```
https://github.com/Makopo/lslint/releases/download/nightly_build_20230410045235/lslint_nightly_build_20230410045235_osx.zip
```

**Result: SUCCESS**

```
$ file tools/lslint
tools/lslint: Mach-O 64-bit executable x86_64

$ tools/lslint --version
lslint nightly_build_20230410045235

$ echo 'default { state_entry() { llSay(0, "hi"); } }' | tools/lslint
TOTAL:: Errors: 0  Warnings: 0

$ echo 'default { }' | tools/lslint
ERROR:: (  1,  1): State must have at least one event handler.
TOTAL:: Errors: 1  Warnings: 0
```

**Binary is x86_64 but runs on macOS ARM64 (Apple Silicon) via Rosetta 2.** Confirmed working on
Darwin 25.x (macOS Sequoia) on the author's M1 machine.

**Install path:** `tools/lslint` (project-relative, vendored in the repository)

**Spike stopped after Step 1** — binary works. Steps 2 (source build) and 3 (regex fallback) were
not needed.

---

## lslint CLI Reference

**Binary location:** `tools/lslint` (relative to repo root)

**Reads from stdin:** Yes. Pass LSL code on stdin with no file argument.

**Exit code:** 0 = no errors, non-zero = errors found.

**Output format:**
```
ERROR:: (line, col): error message
TOTAL:: Errors: N  Warnings: M
```

**Relevant flags used:**
- None beyond default behavior (stdin, Mono rules enabled by default)

**To reinstall on a fresh clone:**
```bash
curl -L "https://github.com/Makopo/lslint/releases/download/nightly_build_20230410045235/lslint_nightly_build_20230410045235_osx.zip" \
  -o /tmp/lslint_osx.zip
unzip /tmp/lslint_osx.zip -d /tmp/
cp /tmp/lslint tools/lslint
chmod +x tools/lslint
tools/lslint --version  # should print: lslint nightly_build_20230410045235
```

**On Linux CI:** Use the `linux64.zip` asset from the same release. Update the CI download URL.

---

## Regex Fallback Spec

The regex fallback is implemented in `eval/validators/lsl_syntax.py` as `_validate_with_regex()`.
It is used automatically if `tools/lslint` is not found (e.g., CI environments without the binary).

**Three checks (in order):**

1. **Balanced braces:** `code.count("{") != code.count("}")`
   - Error: `"Unbalanced braces (open: N, close: M)"`

2. **Event handler presence:** regex match against known LSL event handler names
   - Pattern: `\b(state_entry|touch_start|listen|timer|sensor|http_response|changed|...)\s*(`
   - Full list covers all standard SL event handlers as of LSL wiki 2026
   - Error: `"No event handler found in script"`

3. **Default state presence:** `\bdefault\s*\{`
   - Error: `"No default state found in script"`

**What regex fallback CANNOT catch** (known limitations for model card):
- Wrong event handler signatures (e.g., `state_entry(integer n)`)
- Type mismatches in function arguments
- Undeclared variables
- Nested state blocks
- Function call vs. definition confusion

These are all detectable by lslint. The `parser_used` field in `ValidationResult` lets the model
card cite which validation strength was used. When `parser_used == "regex_fallback"`, the eval
report should note that only structural checks were applied.

---

## Supplemental Brace Check

Even when lslint is active, `_validate_with_lslint()` runs a supplemental brace count check.
This is because lslint reports `"syntax error, unexpected end of file"` for unbalanced braces —
a message that doesn't mention "brace". The supplemental check inserts `"Unbalanced braces (...)"` 
at the front of the error list when the brace count is off, making errors self-documenting.

This does not affect the `parser_used` field — it remains `"lslint"` when lslint is active.

---

## Reinstallation Notes

The vendored `tools/lslint` binary is **committed to the repository** (binary file, ~328 KB).
On fresh clone, no installation step is needed — the binary is already present.

If the binary is accidentally deleted:
```bash
make install-lslint  # (not yet implemented — run the curl commands above manually)
```

Phase 3 may revisit lslint if a source build with a newer LSL function set is needed.
The April 2023 binary may be missing LSL functions added to Second Life after that date;
the hallucination detector's `function_list.json` is the authoritative list for Phase 1.

---

*Last updated: 2026-05-08 (Phase 1, Plan 02)*
*Spike conducted by: automated scaffold agent*
*lslint version: nightly_build_20230410045235*
