---
gsd_state_version: 1.0
milestone: v1.0
milestone_name: milestone
status: planning
stopped_at: Completed 01-scaffold-eval-harness/01-02-PLAN.md
last_updated: "2026-05-08T13:04:04.012Z"
last_activity: 2026-05-08 — Roadmap created; ready to plan Phase 1
progress:
  total_phases: 4
  completed_phases: 0
  total_plans: 4
  completed_plans: 3
  percent: 0
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-05-08)

**Core value:** A user describes what they want a Second Life object to do, and lsl-coder produces working LSL that beats GPT-4 and Claude on this narrow domain via curated data and disciplined evaluation
**Current focus:** Phase 1 — Scaffold + Eval Harness

## Current Position

Phase: 1 of 4 (Scaffold + Eval Harness)
Plan: 0 of TBD in current phase
Status: Ready to plan
Last activity: 2026-05-08 — Roadmap created; ready to plan Phase 1

Progress: [░░░░░░░░░░] 0%

## Performance Metrics

**Velocity:**
- Total plans completed: 0
- Average duration: -
- Total execution time: 0 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| - | - | - | - |

**Recent Trend:**
- Last 5 plans: none yet
- Trend: -

*Updated after each plan completion*
| Phase 01-scaffold-eval-harness P01 | 8 | 3 tasks | 19 files |
| Phase 01-scaffold-eval-harness P03 | 6m 8s | 3 tasks | 6 files |
| Phase 01-scaffold-eval-harness P02 | 667 | 3 tasks | 13 files |

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- Pre-project: Unsloth replaced by mlx-lm — Unsloth is CUDA-only as of May 2026; mlx-lm v0.31.3 is the local LoRA training tool
- Pre-project: Eval-first discipline enforced — harness and Qwen base baseline must exist before any training data is generated
- Pre-project: GGUF Q4_K_M is a Phase 3 deliverable — must be validated on M1/8GB before publication begins
- Pre-project: GPT-4/Claude runners are mocked in Phases 1–3; `--live` activates only in Phase 4 final eval
- [Phase 01-scaffold-eval-harness]: tokenizers pinned to 0.22.2 (plan specified 0.23.1, incompatible with transformers==5.8.0 <=0.23.0 upper bound; 0.23.0 does not exist on PyPI)
- [Phase 01-scaffold-eval-harness]: MPS active on author machine (device=mps, dtype=torch.float16); Plan 03 Qwen runner must use float16
- [Phase 01-scaffold-eval-harness]: QwenLocalRunner: torch.float16 on MPS, torch.float32 on CPU; device_map explicit (never auto); openai/anthropic SDK imports gated in if self.live: branch
- [Phase 01-scaffold-eval-harness]: Slow Qwen tests run during Plan 03: model cached at ~/.cache/huggingface/hub/ (2.9 GB); Plan 04 baseline run skips download
- [Phase 01-scaffold-eval-harness]: lslint spike succeeded at Step 1 (5 min): macOS x86_64 binary runs via Rosetta 2 on ARM64/Darwin 25.x; parser_used='lslint' for all eval runs
- [Phase 01-scaffold-eval-harness]: LL_CALL_PATTERN uses [a-zA-Z0-9]+ to catch digit-suffixed ll* functions like llGetAgentInfo2
- [Phase 01-scaffold-eval-harness]: tools/lslint vendored in repo (no install step on fresh clone)

### Pending Todos

None yet.

### Blockers/Concerns

- Phase 2 risk: License landscape for public LSL repos may be hostile. If miner allowlist rejects most candidates, contingency curation strategy must be ready before synthesis begins.
- Phase 2 risk: CC BY-SA on LSL Wiki — use wiki content only for the factual function list; never publish verbatim wiki text.
- Phase 3 risk: Colab fallback must be smoke-tested during Phase 2 on a 10-example subset — not improvised when MLX hits a wall in Week 3 (TRAIN-06 is mapped to Phase 2 for this reason).

## Session Continuity

Last session: 2026-05-08T13:04:04.009Z
Stopped at: Completed 01-scaffold-eval-harness/01-02-PLAN.md
Resume file: None
