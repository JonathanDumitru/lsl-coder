# Phase 1: Scaffold + Eval Harness — Context

**Gathered:** 2026-05-08
**Status:** Ready for planning

<domain>
## Phase Boundary

Build the repo skeleton, reproducible Python environment, and a working eval harness — including the 50-prompt held-out set, syntax validator (with lslint spike + regex fallback), hallucination detector (placeholder function list), three runners (Qwen base real, GPT-4 mocked, Claude mocked), and the aggregator. End-of-phase deliverable: a committed Qwen base baseline run with all three metrics on all 50 prompts. **No training data is generated. No model is fine-tuned.** Phase 2 is gated on `data_pipeline/check_leakage.py` existing and exiting 0.

</domain>

<decisions>
## Implementation Decisions

### 50-prompt held-out set composition
- **Domain-spread mix:** 10 categories × 5 prompts each
- Categories (sealed after Phase 1, never modified):
  1. `chat_listener` — listen channel, parse text, respond
  2. `hud_attachment` — attached HUDs, screen-space UI, llSetCameraParams
  3. `vehicle_physics` — vehicle types, llSetVehicleType, gravity/banking
  4. `particle_system` — llParticleSystem, emitter parameters
  5. `http_request` — llHTTPRequest, llHTTPResponse, JSON parsing
  6. `sensor` — llSensor, llSensorRepeat, llDetectedKey
  7. `listen_filter` — llListen with filters, channel discipline
  8. `text_display` — llSetText, hovertext positioning, color
  9. `inventory_giver` — llGiveInventory, prim contents, permissions
  10. `timer_state` — state machines + llSetTimerEvent + state transitions
- Per-prompt schema: `{id, prompt, category, expected_tags, grader_notes}` where `expected_tags` is a list of LSL function names or idioms a good answer should contain
- **The prompts themselves are placeholders in Phase 1** — schema and category structure are sealed; Jon hand-fills the exact prompt text in Phase 2 alongside grading reference answers

### Idiomaticity rubric (0–3, 4-anchor)
- **0** — Broken or fundamentally non-idiomatic (e.g., busy-loop instead of event handlers, or won't compile)
- **1** — Works but un-idiomatic (e.g., polling with llSensor at 0.1s instead of `llListen`; using `llSay` where `llRegionSayTo` is correct)
- **2** — Correct and mostly idiomatic (right event handlers, right functions, but missing some polish — e.g., not using LL constants, awkward state machine)
- **3** — Idiomatic. An SL veteran would write this. Right event handlers, right functions, LL constants, clean state machine, permissions handled
- Each anchor includes **one worked example** in `eval/RUBRIC.md` so future graders (Jon today, possibly others later) calibrate
- Jon is the rater for v1. Grading happens in Phase 4 against final eval results, not in Phase 1
- Rubric file is committed in Phase 1 even though no grading runs yet — locks the standard before any model is trained

### Repo visibility timing
- **Public on GitHub from first push.** Not private-then-flip
- Aligns with PROJECT.md core constraint (`Public from day one`) and the portfolio thesis that documented methodology — including dead ends — is the artifact
- README v1 explicitly says "scaffold week — results in week 4" so visitors landing early aren't confused
- License file (MIT) is in the *first* commit, not added later

### Baseline runner protocol
- **3 passes, temperature 0.2** for the Qwen base baseline
- Aggregator reports `mean ± (max - min)` per metric per runner
- Stored as `eval/results/baseline/run_{1,2,3}.jsonl` + `eval/results/baseline/eval_summary.json` (the merged summary)
- Same 3-pass + temp 0.2 protocol applies to the GPT-4 / Claude / fine-tuned runners in Phase 4 — keeps comparisons apples-to-apples
- Mocked GPT-4 / Claude runners in Phase 1 still run 3 times (canned responses are deterministic, but exercising the loop catches loop-related bugs)

### Claude's Discretion
- Exact lslint install path on macOS (Homebrew, cargo, source) — pick whatever installs cleanly inside the 4-hour spike; document in `eval/validators/RUNBOOK.md`
- Regex fallback specifics — minimum check is balanced braces + presence of at least one event handler + no obvious tokenizer errors. Add more checks only if cheap
- `pyproject.toml` exact version pins — use what `STACK.md` recommends; pin to patch version, not exact commit
- `tenacity` retry policy for the (mocked-now, real-later) API runners — sane defaults (3 retries, exponential backoff)
- Test runner config (`pytest`, `ruff`, `mypy` if added) — pick reasonable defaults, no need to customize beyond what `STACK.md` mandates

</decisions>

<specifics>
## Specific Ideas

- Held-out prompts sealed after Phase 1 means even Jon doesn't get to add new categories later. This is on purpose — eval set drift is one of the named pitfalls
- "Worked example per rubric anchor" matters because in Phase 4, Jon will grade 50 prompts × 4 models = 200 outputs. Without anchors, his rubric drifts mid-grading and the comparison numbers wobble
- The 3-pass-temp-0.2 protocol came from pitfalls research: "syntax pass rate alone is misleading" → if a single-pass number is reported, downstream readers will assume it's ground truth. Reporting variance keeps the methodology honest
- Public-from-day-one is part of the *thesis* — Jon's pitch is that documented methodology is the artifact. Hiding the early scaffold weakens that

</specifics>

<code_context>
## Existing Code Insights

### Reusable Assets

(None — this is a greenfield repo. Phase 1 *creates* all of the assets that Phases 2–4 reuse.)

### Established Patterns

The constraints from `.planning/research/STACK.md` and `.planning/research/ARCHITECTURE.md` are the patterns Phase 1 must establish:
- **Layered file-based pipeline** — each stage reads/writes JSONL; no in-memory hand-offs across stages
- **Two-environment split** — `pyproject.toml` for local (mlx-lm), `requirements-colab.txt` for CUDA fallback. Never mix
- **Mock → live runner protocol** — runners share `BaseRunner` ABC; `--live` is the only flag that activates real APIs
- **Eval is a peer of training**, not a subfolder — `eval/` lives at the repo root, gated by build order
- **Per-example provenance from ingestion** — every JSONL record has `source_url, license, retrieval_timestamp, prompt_template_version` (not retroactive)

### Integration Points

- `eval/validators/function_list.json` — populated by Phase 1 as a placeholder, **rewritten** by Phase 2 wiki scraper. The hallucination detector reads the same path — no migration needed
- `eval/results/baseline/eval_summary.json` — Phase 1 writes; Phase 4 reads to populate the comparison table
- `data_pipeline/check_leakage.py` — Phase 1 writes; Phase 2 *runs* it as the gate before synthesis
- `training/run_safe.sh` — Phase 1 writes; Phase 3 invokes it

</code_context>

<deferred>
## Deferred Ideas

- **Idiomaticity inter-rater reliability check** — eventually run a second grader (another LSL veteran) on a sample to measure rater agreement. Out of scope for v1 (Jon is sole rater); add to v2 backlog
- **Pairwise comparison grading mode** — could supplement the absolute 0–3 rubric in Phase 4 if numbers are too close to call. Not in Phase 1 scope; revisit only if Phase 4 results land within margin-of-error of each other
- **CI smoke tests on GitHub Actions (macOS runner)** — listed as POL-01 in REQUIREMENTS.md v2. Not blocking; add anytime after Phase 1 if scaffold is stable
- **Architecture diagram (Mermaid) in README** — POL-02 in v2. Could be a low-cost Phase 1 add, but explicitly deferred to keep Phase 1 focused on the eval-first deliverable

</deferred>

---

*Phase: 01-scaffold-eval-harness*
*Context gathered: 2026-05-08*
