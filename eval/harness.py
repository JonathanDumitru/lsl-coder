"""
End-to-end eval harness — EVAL-09 (wiring) / EVAL-10 (baseline run).

Loads prompts.jsonl, instantiates the named runner, runs n_passes per prompt,
validates each generation (syntax + hallucination), writes per-pass JSONLs
and eval_summary.json.

Per-record schema (17 fields — LOCKED — do NOT remove or rename):
    run_id, prompt_id, model, nl_prompt, generated_lsl, syntax_valid, syntax_errors,
    parser_used, hallucinated_functions, total_ll_calls, expected_tags_present,
    expected_tags_missing, idiomaticity_score, latency_ms, pass_num, temperature,
    evaluated_at
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from eval.aggregator import aggregate_runs
from eval.runners.anthropic_runner import AnthropicRunner
from eval.runners.base import BaseRunner
from eval.runners.openai_runner import OpenAIRunner
from eval.runners.qwen_local import QwenLocalRunner
from eval.validators.hallucination_detector import detect_hallucinations, load_function_list
from eval.validators.lsl_syntax import validate_lsl

# ---------------------------------------------------------------------------
# Runner registry
# ---------------------------------------------------------------------------

RUNNER_REGISTRY: dict = {
    "qwen_base": lambda live: QwenLocalRunner(),
    "gpt4_mock": lambda live: OpenAIRunner(live=False),
    "gpt4_live": lambda live: OpenAIRunner(live=True),
    "claude_mock": lambda live: AnthropicRunner(live=False),
    "claude_live": lambda live: AnthropicRunner(live=True),
}

_DEFAULT_PROMPTS = Path("eval/prompts/prompts.jsonl")
_DEFAULT_FUNCTION_LIST = Path("eval/validators/function_list.json")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_and_record(
    prompt: dict,
    gen,
    runner: BaseRunner,
    function_list: set,
) -> dict:
    """Validate one generation and return the 17-field locked record dict."""
    syntax = validate_lsl(gen.text)
    halluc = detect_hallucinations(gen.text, function_list)

    expected = set(prompt.get("expected_tags", []))
    present = sorted(t for t in expected if t in gen.text)
    missing = sorted(t for t in expected if t not in gen.text)

    return {
        "run_id": f"baseline_run_{gen.pass_num}",
        "prompt_id": prompt["id"],
        "model": runner.name,
        "nl_prompt": prompt["prompt"],
        "generated_lsl": gen.text,
        "syntax_valid": syntax.ok,
        "syntax_errors": syntax.errors,
        "parser_used": syntax.parser_used,
        "hallucinated_functions": halluc.hallucinated_functions,
        "total_ll_calls": halluc.total_ll_calls,
        "expected_tags_present": present,
        "expected_tags_missing": missing,
        "idiomaticity_score": None,  # Phase 4 human grading — NEVER populate here
        "latency_ms": gen.latency_ms,
        "pass_num": gen.pass_num,
        "temperature": getattr(runner, "temperature", 0.2),
        "evaluated_at": _now_iso(),
    }


def _mean_latency(paths: list) -> float:
    lats = []
    for p in paths:
        for line in p.read_text().splitlines():
            if line.strip():
                lats.append(json.loads(line)["latency_ms"])
    return round(sum(lats) / len(lats), 2) if lats else 0.0


def run_eval(
    runner_name: str,
    output_dir: Path,
    prompts_path: Path = _DEFAULT_PROMPTS,
    function_list_path: Path = _DEFAULT_FUNCTION_LIST,
    n_passes: int = 3,
    live: bool = False,
) -> None:
    """Run the full eval loop for one runner.

    For each prompt in prompts_path, calls runner.run_passes(prompt, n_passes).
    Writes validated 17-field records to output_dir/run_{pass_num}.jsonl.
    Then calls aggregate_runs and writes eval_summary.json.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if runner_name not in RUNNER_REGISTRY:
        raise ValueError(
            f"Unknown runner: {runner_name!r}. Available: {list(RUNNER_REGISTRY.keys())}"
        )

    runner = RUNNER_REGISTRY[runner_name](live)
    prompts_path = Path(prompts_path)
    prompts = [
        json.loads(line)
        for line in prompts_path.read_text().splitlines()
        if line.strip()
    ]
    function_list = load_function_list(Path(function_list_path))

    # Open one file handle per pass — write and flush incrementally
    handles = {
        p: open(output_dir / f"run_{p}.jsonl", "w")
        for p in range(1, n_passes + 1)
    }
    try:
        for idx, prompt in enumerate(prompts):
            results = runner.run_passes(prompt["prompt"], n_passes=n_passes)
            for gen in results:
                record = _validate_and_record(prompt, gen, runner, function_list)
                handles[gen.pass_num].write(json.dumps(record) + "\n")
                handles[gen.pass_num].flush()
            if (idx + 1) % 10 == 0:
                print(f"  [{runner_name}] {idx + 1}/{len(prompts)} prompts complete")
    finally:
        for h in handles.values():
            h.close()

    # Aggregate pass files into eval_summary.json
    run_paths = sorted(output_dir.glob("run_*.jsonl"))
    metrics = aggregate_runs(run_paths)

    first_lines = [ln for ln in run_paths[0].read_text().splitlines() if ln.strip()]
    first = json.loads(first_lines[0])

    summary = {
        **metrics,
        "run_id": "baseline",
        "model": first["model"],
        "n_prompts": len(prompts),
        "n_passes": n_passes,
        "mean_latency_ms": _mean_latency(run_paths),
        "evaluated_at": _now_iso(),
        "validator": first["parser_used"],
        "temperature": first["temperature"],
    }

    (output_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{runner_name}] eval_summary.json written to {output_dir}")


def main() -> None:
    """CLI entry point.

    Usage:
        uv run python -m eval.harness --runner qwen_base --output eval/results/baseline
    """
    ap = argparse.ArgumentParser(description="Run LSL eval harness")
    ap.add_argument(
        "--runner",
        required=True,
        choices=list(RUNNER_REGISTRY.keys()),
        help="Runner name",
    )
    ap.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory for run_*.jsonl and eval_summary.json",
    )
    ap.add_argument(
        "--prompts",
        type=Path,
        default=_DEFAULT_PROMPTS,
        help=f"Prompts JSONL path (default: {_DEFAULT_PROMPTS})",
    )
    ap.add_argument(
        "--n-passes",
        type=int,
        default=3,
        help="Number of passes per prompt (default: 3)",
    )
    ap.add_argument(
        "--live",
        action="store_true",
        help="Activate live API calls (Phase 4 only)",
    )
    args = ap.parse_args()

    print(f"Starting eval: runner={args.runner}, output={args.output}, n_passes={args.n_passes}")
    run_eval(
        runner_name=args.runner,
        output_dir=args.output,
        prompts_path=args.prompts,
        n_passes=args.n_passes,
        live=args.live,
    )
    print("Done.")


if __name__ == "__main__":
    main()
