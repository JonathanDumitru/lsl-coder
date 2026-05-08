---
phase: 1
slug: scaffold-eval-harness
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-05-08
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 8.x |
| **Config file** | `pyproject.toml` `[tool.pytest.ini_options]` (created in Wave 0) |
| **Quick run command** | `uv run pytest -x --tb=short` |
| **Full suite command** | `uv run pytest --tb=short` |
| **Estimated runtime** | ~30 seconds (excludes the live Qwen baseline run, which is its own ~19 minute job) |

---

## Sampling Rate

- **After every task commit:** Run `uv run pytest -x --tb=short` (fail fast on first regression)
- **After every plan wave:** Run `uv run pytest --tb=short` (full suite)
- **Before `/gsd:verify-work`:** Full suite must be green AND `eval/results/baseline/eval_summary.json` must contain all 3 metrics
- **Max feedback latency:** 60 seconds for the unit suite; baseline run is run-once per phase, not per commit

---

## Per-Task Verification Map

The Per-Task Verification Map is filled in by the planner after PLAN.md files are created. Each task in each plan gets one row mapping it to a requirement, a test type, and the exact command that verifies it.

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| (filled by planner) | | | | | | | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

Wave 0 establishes the test infrastructure before any feature code is written. For Phase 1 — a greenfield scaffold — Wave 0 is non-trivial and listed concretely below. The planner should map these to specific tasks.

- [ ] Create `pyproject.toml` with `[tool.pytest.ini_options]` configured for `tests/` and `eval/` test discovery — required by SETUP-03
- [ ] Create `tests/__init__.py` and `tests/conftest.py` with shared fixtures (mock prompts file, mock function list)
- [ ] Create `tests/test_smoke.py` — minimal "imports work, mlx-lm loads, transformers loads" test required by SETUP-07
- [ ] Create `tests/test_runner_protocol.py` — verifies `BaseRunner` ABC, mock OpenAI/Claude runners, Qwen runner all conform to the same interface (EVAL-05/06/07/08)
- [ ] Create `tests/test_validators.py` — verifies `lsl_syntax.py` returns `ValidationResult(ok, errors, parser_used)` and `hallucination_detector.py` handles the placeholder function list correctly (EVAL-02/03)
- [ ] Create `tests/test_aggregator.py` — verifies `eval_summary.json` shape: 3 metrics × N runners with `by_pass: [float, float, float]` (EVAL-09)
- [ ] Install pytest via `uv add --dev pytest pytest-asyncio` (asyncio dep is preemptive — keeps the door open for a future async runner without re-tooling the suite)

---

## Manual-Only Verifications

Some Phase 1 requirements cannot be fully automated by unit tests. They are verified by reading committed artifacts or running specific commands by hand. The planner should still capture these in the per-task map with `manual` test type.

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Repo is public on GitHub with MIT license | SETUP-01, DOC-04 | Requires GitHub web check; not a code property | Visit GitHub repo URL; confirm "Public" badge; confirm `LICENSE` is detected as MIT in the sidebar |
| `uv sync --frozen` reproduces env from clean clone | SETUP-02 | Cross-machine reproducibility; a single-machine pytest cannot prove it | On a separate working tree (or fresh clone): `uv sync --frozen && uv run python -c "import mlx_lm, transformers"` exits 0 |
| `check_env.py` prints MPS available + active dtype | SETUP-06 | Output is informational — value depends on the host machine | `uv run python check_env.py` — verify printed line includes "MPS: available" and a dtype name |
| Qwen base baseline run committed with all 3 metrics | EVAL-10 | Runs the actual model end-to-end (~19 min); not a unit test | Inspect `eval/results/baseline/eval_summary.json`: contains keys `syntax_pass_rate`, `hallucination_rate`, `mean_idiomaticity_score`; each has `by_pass: [a, b, c]` |
| 50 prompts match fixed schema and are sealed | EVAL-01 | Schema check is automated, but "sealed" is a process invariant verified by reading `eval/prompts/RUNBOOK.md` | `uv run python -m eval.validate_prompts` exits 0 AND `eval/prompts/RUNBOOK.md` documents the seal |
| `data_pipeline/check_leakage.py` exits 0 on empty case | EVAL-11 | Smoke run; can be automated with subprocess but kept manual for clarity | `uv run python data_pipeline/check_leakage.py` exits 0; logs "no training corpus yet — empty case OK" |
| README v1 contains thesis, methodology, risks, week 2–4 checklist | DOC-01 | Documentation completeness is reviewed, not unit-tested | Inspect committed `README.md`; confirm sections: Thesis, Methodology, Risks, Week 2–4 Checklist |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies (planner fills the per-task map)
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references (the 7 items listed above)
- [ ] No watch-mode flags (pytest invoked without `--watch`; `uv run` is non-interactive)
- [ ] Feedback latency < 60s for the unit suite (baseline run is excluded — it's a one-shot acceptance gate)
- [ ] `nyquist_compliant: true` set in frontmatter once planner has filled the per-task map and the plan-checker has signed off

**Approval:** pending
