# Phase 1 Placeholder Prompts — Sealed Schema

## Status: SEALED after Phase 1

The schema for `eval/prompts/prompts.jsonl` is **sealed** after Phase 1 completes. No schema changes
are permitted after this point. Phase 4 results are tied to this exact schema; any field rename or
addition would require re-running all baseline and fine-tuned model evaluations.

## Schema (5 fields — immutable after Phase 1)

| Field | Type | Description |
|-------|------|-------------|
| `id` | `str` matching `^p\d{3}$` | Unique prompt identifier (p001–p050). **Immutable.** |
| `prompt` | `str` | Natural-language task description. Placeholder in Phase 1; filled in Phase 2. |
| `category` | `str` | One of the 10 locked categories. **Immutable.** |
| `expected_tags` | `list[str]` | LSL function names / idioms a good answer should contain. Set in Phase 1. |
| `grader_notes` | `str` | Hints for the Phase 4 human rater. May be empty placeholder in Phase 1. |

## Phase 2 Instructions

**Replace `[PLACEHOLDER — ...]` text with the real prompt; do NOT change `id` or `category`.**

Jon fills `prompt` and may expand `grader_notes` in Phase 2 alongside authoring grading reference
answers. The `id`, `category`, and `expected_tags` fields are frozen and must not change.

## Why This Is Sealed

Per **PITFALLS.md #1** (eval contamination): the eval set must be treated as a sealed envelope
before any training data generation begins. If prompts are modified after Phase 2 data generation
starts, there is a risk of unconscious leakage — Jon may have seen the scripts used to build
training data and could (even unintentionally) write prompts that overlap with that corpus.

Sealing the schema now — before any data is generated — protects the integrity of the Phase 4
head-to-head model comparison. Any change to `id` or `category` would invalidate the Phase 4
result files that reference prompts by `prompt_id`.

## Category Assignment (immutable)

| Category | Prompt IDs |
|----------|-----------|
| `chat_listener` | p001–p005 |
| `hud_attachment` | p006–p010 |
| `vehicle_physics` | p011–p015 |
| `particle_system` | p016–p020 |
| `http_request` | p021–p025 |
| `sensor` | p026–p030 |
| `listen_filter` | p031–p035 |
| `text_display` | p036–p040 |
| `inventory_giver` | p041–p045 |
| `timer_state` | p046–p050 |

## Record Count

Exactly 50 records. This count is also sealed — no prompts may be added or removed.

---

*Sealed: Phase 1 (2026-05-08)*
*Schema authored by: automated scaffold (01-02-PLAN.md)*
*Phase 2 fill-in by: Jon (User Group LLC)*
