---
phase: 1
slug: scaffold-eval-harness
status: planned
nyquist_compliant: true
wave_0_complete: false
created: 2026-05-08
updated: 2026-05-08
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.
> Per-task map populated by planner on 2026-05-08 after PLAN files created.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 8.x |
| **Config file** | `pyproject.toml` `[tool.pytest.ini_options]` (created in Plan 01 Task 2) |
| **Quick run command** | `uv run pytest -x --tb=short` |
| **Full suite command** | `uv run pytest --tb=short` |
| **Slow suite command** | `uv run pytest -m slow --tb=short` (Qwen real runner; ~5-10 min first run, faster cached) |
| **Estimated runtime** | ~30 seconds for `-m "not slow"`; the live Qwen baseline run is its own ~19-25 minute job (Plan 04 Task 3) |

---

## Sampling Rate

- **After every task commit:** Run `uv run pytest -x --tb=short` (fail fast on first regression)
- **After every plan wave:** Run `uv run pytest --tb=short` (full unit suite)
- **Before `/gsd:verify-work`:** Full unit suite must be green AND `eval/results/baseline/eval_summary.json` must contain all 3 metrics
- **Max feedback latency:** 60 seconds for the unit suite; baseline run is run-once per phase, not per commit
- **Slow tests:** run once during Plan 03 Task 3 OR rolled into Plan 04 Task 3 (the actual baseline run loads the same model)

---

## Per-Task Verification Map

Each task in each plan maps to a requirement, a test type, and the exact command that verifies it. Status updated by execute-phase.

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 01-01 T1 | 01 | 1 | SETUP-01, SETUP-05, DOC-01, DOC-04 | unit + manual | `uv run pytest tests/test_setup.py::test_license_exists tests/test_setup.py::test_python_version_pin tests/test_setup.py::test_skeleton_dirs tests/test_setup.py::test_gitignore_excludes_artifacts tests/test_setup.py::test_readme_structure -x --tb=short` | yes (created in this task) | ⬜ pending |
| 01-01 T2 | 01 | 1 | SETUP-02, SETUP-03, SETUP-04 | unit | `uv run pytest tests/test_setup.py::test_pyproject_parseable tests/test_setup.py::test_pyproject_no_cuda_deps tests/test_setup.py::test_pytest_config_present tests/test_setup.py::test_dependency_groups_dev tests/test_setup.py::test_colab_requirements -x --tb=short` | yes | ⬜ pending |
| 01-01 T3 | 01 | 1 | SETUP-06, SETUP-07 | integration + unit | `uv run pytest tests/test_smoke.py tests/test_setup.py::test_check_env_exits_zero tests/test_setup.py::test_run_safe_sh_enforces_grad_checkpoint -x --tb=short` | yes | ⬜ pending |
| 01-02 T1 | 02 | 2 | EVAL-01, EVAL-04 | unit | `uv run pytest tests/test_eval_schema.py -x --tb=short` | yes (created in this task) | ⬜ pending |
| 01-02 T2 | 02 | 2 | EVAL-02 | unit + manual spike | `uv run pytest tests/test_validators.py -k 'lsl or syntax or validation_result or unbalanced or event_handler or default_state or parser_used' -x --tb=short` | yes | ⬜ pending |
| 01-02 T3 | 02 | 2 | EVAL-03 | unit | `uv run pytest tests/test_validators.py -k 'hallucin or function_list' -x --tb=short` | yes | ⬜ pending |
| 01-03 T1 | 03 | 2 | EVAL-05 | unit | `uv run pytest tests/test_runners.py -k 'base or abstract or run_passes or generation_result or concrete' -x --tb=short` | yes | ⬜ pending |
| 01-03 T2 | 03 | 2 | EVAL-07, EVAL-08 | unit (mock + monkeypatch) | `uv run pytest tests/test_runners.py -k 'openai or anthropic or mock or live or implements_baserunner' -x --tb=short` | yes | ⬜ pending |
| 01-03 T3 | 03 | 2 | EVAL-06 | integration (slow) | `uv run pytest tests/test_runners.py -k 'qwen' -m slow -x --tb=short` (and fast subclass: `uv run pytest tests/test_runners.py::test_qwen_runner_implements_baserunner -x`) | yes | ⬜ pending |
| 01-04 T1 | 04 | 3 | EVAL-09, EVAL-11 | unit + subprocess | `uv run pytest tests/test_aggregator.py tests/test_check_leakage.py -x --tb=short` | yes (created in this task) | ⬜ pending |
| 01-04 T2 | 04 | 3 | EVAL-09 (harness wiring) | integration (mock runner) | `uv run pytest tests/test_baseline_results.py -k 'harness or end_to_end' -x --tb=short` | yes | ⬜ pending |
| 01-04 T3 | 04 | 3 | EVAL-10 | integration + manual | `uv run pytest tests/test_baseline_results.py -k 'baseline' -x --tb=short` (after committing baseline files) | yes | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

**Coverage check:** Every Phase 1 requirement ID (SETUP-01..07, EVAL-01..11, DOC-01, DOC-04 = 20 IDs) is mapped to at least one row above. Confirmed:

| Req | Plan/Task |
|-----|-----------|
| SETUP-01 | 01-01 T1 |
| SETUP-02 | 01-01 T2 |
| SETUP-03 | 01-01 T2 |
| SETUP-04 | 01-01 T2 |
| SETUP-05 | 01-01 T1 |
| SETUP-06 | 01-01 T3 |
| SETUP-07 | 01-01 T3 |
| EVAL-01 | 01-02 T1 |
| EVAL-02 | 01-02 T2 |
| EVAL-03 | 01-02 T3 |
| EVAL-04 | 01-02 T1 |
| EVAL-05 | 01-03 T1 |
| EVAL-06 | 01-03 T3 |
| EVAL-07 | 01-03 T2 |
| EVAL-08 | 01-03 T2 |
| EVAL-09 | 01-04 T1 + T2 |
| EVAL-10 | 01-04 T3 |
| EVAL-11 | 01-04 T1 |
| DOC-01 | 01-01 T1 |
| DOC-04 | 01-01 T1 |

---

## Wave 0 Requirements

Wave 0 establishes the test infrastructure before any feature code is written. For Phase 1 — a greenfield scaffold — Wave 0 work is folded INTO Plan 01 (the test scaffolding cannot live anywhere else when the entire repo is greenfield).

Mapped to Plan 01 tasks:

- [ ] `pyproject.toml` with `[tool.pytest.ini_options]` configured for `tests/` discovery — **Plan 01 Task 2** (SETUP-03)
- [ ] `tests/__init__.py` (empty) and `tests/conftest.py` with shared fixtures (`sample_prompts_path`, `synthetic_run_jsonl`) — **Plan 01 Task 1**
- [ ] `tests/test_setup.py` covering SETUP-01..07, DOC-01, DOC-04 (5 + 5 + 2 = 12 tests across Tasks 1-3) — **Plan 01 Tasks 1, 2, 3**
- [ ] `tests/test_smoke.py` with mlx-lm + transformers + torch import checks (SETUP-07) — **Plan 01 Task 3**
- [ ] `tests/test_eval_schema.py` covering EVAL-01, EVAL-04 — **Plan 02 Task 1**
- [ ] `tests/test_validators.py` covering EVAL-02, EVAL-03 — **Plan 02 Tasks 2, 3**
- [ ] `tests/test_runners.py` covering EVAL-05, EVAL-06, EVAL-07, EVAL-08 — **Plan 03 Tasks 1, 2, 3**
- [ ] `tests/test_aggregator.py` covering EVAL-09 — **Plan 04 Task 1**
- [ ] `tests/test_check_leakage.py` covering EVAL-11 — **Plan 04 Task 1**
- [ ] `tests/test_baseline_results.py` covering EVAL-09 wiring + EVAL-10 acceptance — **Plan 04 Tasks 2, 3**
- [ ] `pytest` and `ruff` in `[dependency-groups].dev` — **Plan 01 Task 2**
- [ ] `[tool.pytest.ini_options]` with `testpaths`, `addopts`, `markers = ["slow: ..."]` in `pyproject.toml` — **Plan 01 Task 2**

**Note on `pytest-asyncio`:** The original VALIDATION.md draft mentioned `pytest-asyncio` as preemptive. The runners (Plan 03) are explicitly synchronous (CONTEXT.md / RESEARCH.md design rationale), so `pytest-asyncio` is NOT installed. Re-add only if a future async runner is introduced.

---

## Manual-Only Verifications

Some Phase 1 requirements cannot be fully automated by unit tests. They are verified by reading committed artifacts or running specific commands by hand. Captured in the per-task map with `manual` test type or as Plan SUMMARY assertions.

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Repo is public on GitHub with MIT license | SETUP-01, DOC-04 | Requires GitHub web check; not a code property | Visit GitHub repo URL printed in `01-01-SUMMARY.md`; confirm "Public" badge; confirm `LICENSE` is detected as MIT in the right sidebar |
| `uv sync --frozen` reproduces env from clean clone | SETUP-02 | Cross-machine reproducibility; a single-machine pytest cannot prove it | On a separate working tree (or fresh clone): `uv sync --frozen && uv run python -c "import mlx_lm, transformers"` exits 0 |
| `check_env.py` prints MPS available + active dtype | SETUP-06 | Output is informational — value depends on the host machine | `uv run python check_env.py` — verify printed line includes "MPS:" and a dtype name; `01-01-SUMMARY.md` records what was actually printed |
| Qwen base baseline run committed with all 3 metrics | EVAL-10 | Runs the actual model end-to-end (~19-25 min); not a unit test, but `tests/test_baseline_results.py` enforces invariants on the committed artifacts | Inspect `eval/results/baseline/eval_summary.json`: contains keys `syntax_pass_rate`, `hallucination_rate`, `mean_idiomaticity_score`; first two have `by_pass: [a, b, c]`; last is null |
| 50 prompts match fixed schema and are sealed | EVAL-01 | Schema check is automated (test_prompts_schema); "sealed" is a process invariant verified by reading `eval/prompts/RUNBOOK.md` | `uv run pytest tests/test_eval_schema.py -x` AND `eval/prompts/RUNBOOK.md` documents the seal |
| `data_pipeline/check_leakage.py` exits 0 on empty case | EVAL-11 | Smoke run; automated via subprocess in `tests/test_check_leakage.py::test_check_leakage_empty_train_exits_zero` | Test command above |
| README v1 contains thesis, methodology, risks, week 2–4 checklist | DOC-01 | Documentation completeness reviewed by `tests/test_setup.py::test_readme_structure` (substring assertions); deeper review still benefits from a human read | Inspect committed `README.md`; confirm sections: Thesis, Methodology, Risks, Week 2–4 Checklist |
| 4-hour lslint spike outcome | EVAL-02 | Time-boxed manual spike; outcome documented in `eval/validators/RUNBOOK.md` | Read RUNBOOK.md after Plan 02 Task 2; verify `parser_used` matches what `eval_summary.json.validator` will report |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies (planner filled the per-task map)
- [x] Sampling continuity: no 3 consecutive tasks without automated verify (every task in every plan has a pytest command)
- [x] Wave 0 covers all MISSING references (the 12 items above are all owned by a Plan 01-04 task)
- [x] No watch-mode flags (pytest invoked without `--watch`; `uv run` is non-interactive)
- [x] Feedback latency < 60s for the unit suite (baseline run is excluded — it is a one-shot acceptance gate)
- [x] `nyquist_compliant: true` set in frontmatter — per-task map populated; ready for plan-checker.

**Approval:** planner-approved 2026-05-08. Awaiting plan-checker / execute-phase to update Status column.
