"""
Aggregator for per-pass JSONL eval results — EVAL-09.

Public API:
  aggregate_runs(run_jsonl_paths: list[Path]) -> dict
  main() -> None  (CLI: --run-dir <path>)

Locked schema for eval_summary.json (Phase 1; consumed by Phase 4 comparison table):
  {
    "run_id": str,
    "model": str,
    "n_prompts": int,
    "n_passes": int,
    "syntax_pass_rate":   {"mean": float, "spread": float, "by_pass": [f, f, f]},
    "hallucination_rate": {"mean": float, "spread": float, "by_pass": [f, f, f]},
    "mean_idiomaticity_score": None,  # Phase 4 human grading
    "mean_latency_ms": float,
    "evaluated_at": str,
    "validator": str,
    "temperature": float,
  }

Math invariants:
  - mean = arithmetic mean of pass-level rates (each pass weighs equally)
  - spread = max(pass_means) - min(pass_means) (CONTEXT.md "max-min" definition)
  - by_pass = [pass_1_rate, pass_2_rate, pass_3_rate] — exactly 3 floats
  - Hallucination rate per record: len(hallucinated_functions) / max(1, total_ll_calls)
    (prevents NaN/ZeroDivision when total_ll_calls == 0 — PITFALLS.md #4)
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean


def aggregate_runs(run_jsonl_paths: list[Path]) -> dict:
    """Aggregate per-pass JSONL records into the locked eval_summary.json shape.

    Args:
        run_jsonl_paths: List of exactly 3 JSONL paths (one per pass).
                         Raises ValueError if len != 3.

    Returns:
        Dict with keys: syntax_pass_rate, hallucination_rate, mean_idiomaticity_score.
        Each rate metric has sub-keys: mean (float), spread (float), by_pass (list[float]).
        mean_idiomaticity_score is always None in Phase 1.
    """
    paths = sorted(run_jsonl_paths)
    if len(paths) != 3:
        raise ValueError(
            f"aggregate_runs requires exactly 3 JSONL files, got {len(paths)}"
        )

    pass_metrics = []
    for path in paths:
        lines = [l for l in Path(path).read_text().splitlines() if l.strip()]
        records = [json.loads(line) for line in lines]
        n = len(records)
        if n == 0:
            raise ValueError(f"No records found in {path}")

        syntax_rate = sum(1 for r in records if r["syntax_valid"]) / n

        halluc_rates = [
            len(r["hallucinated_functions"]) / max(1, r.get("total_ll_calls", 1))
            for r in records
        ]
        halluc_rate = mean(halluc_rates)

        pass_metrics.append({
            "syntax": syntax_rate,
            "halluc": halluc_rate,
        })

    syntax_by_pass = [m["syntax"] for m in pass_metrics]
    halluc_by_pass = [m["halluc"] for m in pass_metrics]

    return {
        "syntax_pass_rate": {
            "mean": round(mean(syntax_by_pass), 4),
            "spread": round(max(syntax_by_pass) - min(syntax_by_pass), 4),
            "by_pass": [round(v, 4) for v in syntax_by_pass],
        },
        "hallucination_rate": {
            "mean": round(mean(halluc_by_pass), 4),
            "spread": round(max(halluc_by_pass) - min(halluc_by_pass), 4),
            "by_pass": [round(v, 4) for v in halluc_by_pass],
        },
        "mean_idiomaticity_score": None,  # populated by Phase 4 human grading
    }


def main() -> None:
    """CLI entry point.

    Usage:
        python -m eval.aggregator --run-dir <dir>

    Reads run_*.jsonl from <dir>, computes aggregate_runs, and writes
    eval_summary.json to the same directory.
    """
    parser = argparse.ArgumentParser(description="Aggregate per-pass eval JSONL files")
    parser.add_argument(
        "--run-dir",
        required=True,
        type=Path,
        help="Directory containing run_1.jsonl, run_2.jsonl, run_3.jsonl",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_paths = sorted(run_dir.glob("run_*.jsonl"))

    metrics = aggregate_runs(run_paths)

    # Read first record for metadata fields
    first_records = [
        json.loads(line)
        for line in run_paths[0].read_text().splitlines()
        if line.strip()
    ]
    first = first_records[0]

    # Compute mean latency across all passes
    all_latencies = []
    for p in run_paths:
        for line in p.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                all_latencies.append(rec.get("latency_ms", 0.0))
    mean_latency = round(sum(all_latencies) / len(all_latencies), 2) if all_latencies else 0.0

    summary = {
        **metrics,
        "run_id": "baseline",
        "model": first.get("model", "unknown"),
        "n_prompts": len(first_records),
        "n_passes": len(run_paths),
        "mean_latency_ms": mean_latency,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "validator": first.get("parser_used", "unknown"),
        "temperature": first.get("temperature", 0.2),
    }

    out_path = run_dir / "eval_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Written: {out_path}")


if __name__ == "__main__":
    main()
