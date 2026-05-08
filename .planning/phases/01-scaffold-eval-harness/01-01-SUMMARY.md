---
phase: 01-scaffold-eval-harness
plan: "01"
subsystem: scaffold
tags: [setup, environment, testing, github, mlx, pyproject, pytest]
dependency_graph:
  requires: []
  provides:
    - LICENSE (MIT, repo-root, committed in first push)
    - .python-version (3.11 pin)
    - pyproject.toml (10 local deps, no CUDA, pytest+ruff config)
    - requirements-colab.txt (CUDA fallback stack)
    - uv.lock (deterministic lockfile)
    - check_env.py (MPS dtype probe, exits 0)
    - training/run_safe.sh (MLX safe launcher, executable)
    - tests/conftest.py (sample_prompts_path + synthetic_run_jsonl fixtures)
    - tests/test_setup.py (12 tests covering SETUP-01..07, DOC-01, DOC-04)
    - tests/test_smoke.py (2 smoke import tests)
    - Directory skeleton (data/, data_pipeline/, eval/, training/, model_cards/, checkpoints/)
    - Public GitHub repo: https://github.com/JonathanDumitru/lsl-coder
  affects:
    - Plan 02: consumes conftest.py fixtures, eval/ skeleton, directory layout
    - Plan 03: consumes eval/ runners infrastructure, check_env.py for MPS detection
    - Plan 04: consumes aggregator scaffold, run_safe.sh for baseline run
tech_stack:
  added:
    - mlx-lm==0.31.3 (Apple Silicon LoRA training)
    - transformers==5.8.0 (model loading, inference)
    - datasets==4.8.5 (JSONL loading)
    - tokenizers==0.22.2 (fast Rust tokenizer; see Deviations)
    - huggingface-hub==1.14.0 (Hub upload)
    - accelerate==1.13.0 (MPS device routing)
    - anthropic>=0.28.0 (Claude API)
    - openai>=1.0.0 (GPT-4 API)
    - tenacity>=8.0.0 (retry logic)
    - tensorboard>=2.15.0 (training curves)
    - ruff (lint+format, dev dep)
    - pytest>=8.0.0 (test runner, dev dep)
    - torch==2.11.0 (transitive, MPS backend)
  patterns:
    - uv sync --frozen for deterministic environment reproduction
    - PEP 735 [dependency-groups] for dev dependencies
    - Two-environment split: pyproject.toml (local/MPS) vs requirements-colab.txt (CUDA)
    - MPS dtype probe (float16 explicit, no bfloat16 on MPS)
    - pytest -m "not slow" for fast CI-safe suite
key_files:
  created:
    - LICENSE
    - .python-version
    - .gitignore
    - README.md
    - pyproject.toml
    - requirements-colab.txt
    - uv.lock
    - check_env.py
    - training/run_safe.sh
    - tests/__init__.py
    - tests/conftest.py
    - tests/test_setup.py
    - tests/test_smoke.py
    - data/README.md
    - data_pipeline/README.md
    - eval/README.md
    - training/README.md
    - model_cards/README.md
    - checkpoints/.gitkeep
    - data/raw/.gitkeep
  modified: []
decisions:
  - tokenizers pinned to 0.22.2 (plan specified 0.23.1, which conflicts with transformers==5.8.0 upper bound <=0.23.0; 0.23.0 does not exist on PyPI; 0.22.2 is the highest available compatible version)
  - MPS path active on author's machine (device=mps, dtype=torch.float16); Plan 03 Qwen runner should use float16
metrics:
  duration: "8m 3s"
  completed: "2026-05-08"
  tasks_completed: 3
  files_created: 19
  tests_added: 14
  commits: 3
---

# Phase 1 Plan 01: Repo Scaffold + Environment Bootstrap Summary

Python 3.11 environment via uv with 10 pinned local dependencies (mlx-lm, transformers, datasets, etc.), MIT LICENSE in first commit, public GitHub repo, directory skeleton, README v1, check_env.py MPS probe, training/run_safe.sh MLX safety wrapper, and pytest harness (14 tests covering SETUP-01..07, DOC-01, DOC-04).

## Public Repo URL

**https://github.com/JonathanDumitru/lsl-coder**

Repo is public with MIT LICENSE detected in GitHub sidebar. Verify at: https://github.com/JonathanDumitru/lsl-coder

## Task Commits

| Task | Commit | Message | Key Files |
|------|--------|---------|-----------|
| T1: Skeleton + LICENSE + README | `4b0910a` | chore(01-01): initial public scaffold | LICENSE, .gitignore, .python-version, README.md, 6 skeleton dirs, tests/conftest.py, tests/test_setup.py |
| T2: pyproject.toml + lockfile | `3e17ff7` | feat(01-01): pyproject.toml + uv lockfile + requirements-colab.txt | pyproject.toml, requirements-colab.txt, uv.lock |
| T3: check_env.py + run_safe.sh | `ba3495a` | feat(01-01): check_env.py + run_safe.sh + smoke tests | check_env.py, training/run_safe.sh, tests/test_smoke.py |

## Pinned Dependency Versions (for Plans 02-04)

| Library | Version | Notes |
|---------|---------|-------|
| mlx-lm | 0.31.3 | Apple Silicon LoRA training |
| transformers | 5.8.0 | Model loading, inference |
| datasets | 4.8.5 | JSONL loading |
| tokenizers | 0.22.2 | Plan specified 0.23.1 — see Deviations |
| huggingface-hub | 1.14.0 | Hub upload |
| accelerate | 1.13.0 | MPS device routing |
| anthropic | >=0.28.0 | Claude API (resolved: 0.x latest) |
| openai | >=1.0.0 | GPT-4 API |
| tenacity | >=8.0.0 | Retry logic |
| tensorboard | >=2.15.0 | Training curves |
| torch | 2.11.0 | Transitive, MPS backend |

## MPS Probe Output (Author's Machine)

```
Python: 3.11.14 (main, Feb 12 2026, 00:41:29) [Clang 21.1.4]
PyTorch: 2.11.0
MPS: built=True, available=True
MPS float16 matmul: PASS
mlx-lm import: OK
transformers import: OK

Active dtype path: device=mps, dtype=torch.float16
Environment check: PASS
```

**Plan 03 implication:** Qwen runner must use `torch.float16` and `device_map="mps"` (or "cpu" on CI). MPS is confirmed working.

## Test Results

```
uv run pytest -m "not slow" -x --tb=short
14 passed (12 in test_setup.py, 2 in test_smoke.py)
```

All SETUP-01..07, DOC-01, DOC-04 requirements verified green.

## Plan-Level Acceptance Checks

| Check | Result |
|-------|--------|
| `uv lock --check` exits 0 | PASSED |
| `uv run python check_env.py` exits 0 with "Active dtype path:" | PASSED |
| `uv run pytest -m "not slow"` exits 0 (14 tests) | PASSED |
| No files >1MB in git history | PASSED |
| Repo public with MIT LICENSE detected by GitHub | PASSED (manual: https://github.com/JonathanDumitru/lsl-coder) |
| `uv sync --frozen` reproducible from clean clone | Manual check pending (cross-machine) |

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Fixed tokenizers version incompatibility with transformers==5.8.0**

- **Found during:** Task 2 (`uv sync` failed to resolve)
- **Issue:** Plan specified `tokenizers==0.23.1`, but `transformers==5.8.0` declares `tokenizers<=0.23.0,>=0.22.0`. PyPI has no `tokenizers==0.23.0` — versions jump from `0.22.2` to `0.23.1`.
- **Fix:** Pinned `tokenizers==0.22.2` (highest version satisfying the constraint). The plan's RESEARCH.md listed `0.23.1` from STACK.md but this was not cross-checked against transformers' actual metadata.
- **Impact:** No functional impact. `tokenizers==0.22.2` fully supports Qwen2.5 tokenization. Plan 02-04 tests will use `0.22.2`.
- **Files modified:** `pyproject.toml`
- **Commits:** `3e17ff7`

## Fixtures Exported for Plans 02-04

| Fixture | Location | Returns |
|---------|----------|---------|
| `sample_prompts_path` | `tests/conftest.py` | `Path` to 3-record `prompts.jsonl` in `tmp_path` |
| `synthetic_run_jsonl` | `tests/conftest.py` | `Path` to 50-record `run_1.jsonl` in `tmp_path` |

## Self-Check: PASSED
