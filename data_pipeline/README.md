# data_pipeline/

Scripts that transform raw LSL scripts into clean NL→LSL training pairs.

**Populated in:** Phase 2 (data pipeline); `check_leakage.py` is scaffolded in Phase 1.

## Pipeline Stages

1. `license_check.py` — filter source repos to permissive licenses only (Phase 2)
2. `scraper.py` — download raw LSL scripts from GitHub with `topic:lsl` filter (Phase 2)
3. `dedup.py` — MinHash near-dedup at Jaccard 0.8 threshold (Phase 2)
4. `synthesize.py` — reverse-direction NL synthesis via Claude API (Phase 2)
5. `validate_pairs.py` — hallucination + function-list check on every training pair (Phase 2)
6. `check_leakage.py` — hash-overlap check between training corpus and eval holdout (Phase 1)

## Usage

```bash
# Phase 1: verify no leakage (always passes with empty training corpus)
uv run python data_pipeline/check_leakage.py

# Phase 2: full pipeline (add --help for options)
uv run python data_pipeline/license_check.py ...
```
