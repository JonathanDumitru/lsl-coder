# data/

Raw and processed training data for lsl-coder.

**Populated in:** Phase 2 (data pipeline).

## Directory Layout

```
data/
├── raw/          # Raw LSL scripts scraped from GitHub (gitignored)
├── processed/    # training_pairs.jsonl — NL→LSL pairs after synthesis + validation
└── training/     # train.jsonl and val.jsonl — final split for mlx-lm
```

## Notes

- `raw/` is gitignored — contains scraped scripts before license filtering and dedup.
- `processed/` and `training/` are gitignored — derived artifacts regenerated from `data_pipeline/`.
- Dataset provenance will be documented in `data/PROVENANCE.md` (Phase 2).
- The held-out evaluation prompts live in `eval/prompts/prompts.jsonl`, not here.
