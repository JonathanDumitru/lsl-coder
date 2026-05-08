Phase 1 placeholder. Phase 2 (DATA-02) overwrites this file with the full canonical list scraped from secondlife.wiki/wiki/Category:LSL_Functions. Schema (a JSON array of canonical `ll*` function names) is sealed.

The Phase 1 seed contains 128 canonical `ll*` functions covering all categories referenced in `eval/prompts/prompts.jsonl` `expected_tags` fields, plus common standard library functions from the LSL wiki. All entries in this file are verified canonical SL functions — no hallucinated or OpenSim-only functions are included.

The Phase 2 wiki scraper will overwrite this file at the same path with no schema migration required. The hallucination detector (`hallucination_detector.py`) reads this file via `load_function_list()` which accepts both list and dict formats.
