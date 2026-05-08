import pytest
import json
from pathlib import Path


@pytest.fixture
def sample_prompts_path(tmp_path):
    """Minimal prompts.jsonl in a temp dir for schema testing."""
    records = [
        {
            "id": f"p{i:03d}",
            "prompt": f"placeholder {i}",
            "category": "chat_listener",
            "expected_tags": ["llListen"],
            "grader_notes": "",
        }
        for i in range(1, 4)
    ]
    p = tmp_path / "prompts.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records))
    return p


@pytest.fixture
def synthetic_run_jsonl(tmp_path):
    """50-record synthetic run_1.jsonl for aggregator testing."""
    records = [
        {
            "run_id": "test_run_1",
            "prompt_id": f"p{i:03d}",
            "model": "qwen_base",
            "syntax_valid": True,
            "syntax_errors": [],
            "parser_used": "regex_fallback",
            "hallucinated_functions": [],
            "total_ll_calls": 3,
            "expected_tags_present": ["llSay"],
            "expected_tags_missing": [],
            "idiomaticity_score": None,
            "latency_ms": 100.0,
            "pass_num": 1,
            "temperature": 0.2,
        }
        for i in range(1, 51)
    ]
    p = tmp_path / "run_1.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records))
    return p
