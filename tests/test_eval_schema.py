"""
Tests for the sealed 50-prompt eval set schema and idiomaticity rubric.

EVAL-01: 50 prompts, 10 categories x 5, sealed schema
EVAL-04: Idiomaticity rubric 0-3 with worked examples
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
PROMPTS_PATH = ROOT / "eval" / "prompts" / "prompts.jsonl"
RUBRIC_PATH = ROOT / "eval" / "RUBRIC.md"
PROMPTS_RUNBOOK_PATH = ROOT / "eval" / "prompts" / "RUNBOOK.md"

LOCKED_CATEGORIES = {
    "chat_listener",
    "hud_attachment",
    "vehicle_physics",
    "particle_system",
    "http_request",
    "sensor",
    "listen_filter",
    "text_display",
    "inventory_giver",
    "timer_state",
}

# Category assignment: p001-p005 = chat_listener, etc.
CATEGORY_RANGES = [
    ("chat_listener", 1, 5),
    ("hud_attachment", 6, 10),
    ("vehicle_physics", 11, 15),
    ("particle_system", 16, 20),
    ("http_request", 21, 25),
    ("sensor", 26, 30),
    ("listen_filter", 31, 35),
    ("text_display", 36, 40),
    ("inventory_giver", 41, 45),
    ("timer_state", 46, 50),
]


def load_prompts():
    """Load all prompts from prompts.jsonl."""
    records = []
    for line in PROMPTS_PATH.read_text().splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def test_prompts_count():
    """prompts.jsonl must have exactly 50 non-empty lines."""
    lines = [l for l in PROMPTS_PATH.read_text().splitlines() if l.strip()]
    assert len(lines) == 50, f"Expected 50 prompts, got {len(lines)}"


def test_prompts_schema():
    """Every record must have all 5 required keys with correct types."""
    records = load_prompts()
    id_pattern = re.compile(r"^p\d{3}$")
    for i, record in enumerate(records):
        assert "id" in record, f"Record {i} missing 'id'"
        assert "prompt" in record, f"Record {i} missing 'prompt'"
        assert "category" in record, f"Record {i} missing 'category'"
        assert "expected_tags" in record, f"Record {i} missing 'expected_tags'"
        assert "grader_notes" in record, f"Record {i} missing 'grader_notes'"

        assert id_pattern.match(record["id"]), (
            f"Record {i} id '{record['id']}' does not match ^p\\d{{3}}$"
        )
        assert isinstance(record["expected_tags"], list), (
            f"Record {i} expected_tags must be a list, got {type(record['expected_tags'])}"
        )
        assert isinstance(record["grader_notes"], str), (
            f"Record {i} grader_notes must be a str, got {type(record['grader_notes'])}"
        )


def test_prompts_category_distribution():
    """Must have exactly 10 distinct categories AND exactly 5 prompts per category."""
    records = load_prompts()
    categories = [r["category"] for r in records]
    unique_cats = set(categories)

    assert unique_cats == LOCKED_CATEGORIES, (
        f"Category mismatch.\nExpected: {sorted(LOCKED_CATEGORIES)}\nGot: {sorted(unique_cats)}"
    )

    from collections import Counter
    counts = Counter(categories)
    for cat, count in counts.items():
        assert count == 5, f"Category '{cat}' has {count} prompts, expected 5"


def test_prompts_id_category_alignment():
    """p001-p005 = chat_listener, p006-p010 = hud_attachment, ... p046-p050 = timer_state."""
    records = load_prompts()
    # Build id -> record map
    by_id = {r["id"]: r for r in records}

    for category, start, end in CATEGORY_RANGES:
        for n in range(start, end + 1):
            pid = f"p{n:03d}"
            assert pid in by_id, f"Missing prompt id {pid}"
            actual_cat = by_id[pid]["category"]
            assert actual_cat == category, (
                f"Prompt {pid} has category '{actual_cat}', expected '{category}'"
            )


def test_rubric_anchors():
    """RUBRIC.md must contain all four anchor headers and each followed by an LSL code fence."""
    text = RUBRIC_PATH.read_text()

    for anchor_num in range(4):
        anchor_str = f"Anchor {anchor_num}"
        assert anchor_str in text, f"RUBRIC.md missing '{anchor_str}'"

    # Each anchor section must be followed (somewhere after it) by a code fence
    # Find positions of each anchor
    for anchor_num in range(4):
        anchor_str = f"Anchor {anchor_num}"
        pos = text.find(anchor_str)
        assert pos != -1, f"Anchor {anchor_num} not found"

        # Find the next anchor or end of text
        next_pos = len(text)
        for next_anchor in range(anchor_num + 1, 4):
            np = text.find(f"Anchor {next_anchor}", pos + 1)
            if np != -1:
                next_pos = np
                break

        section = text[pos:next_pos]
        # Check for code fence (```lsl or just ```)
        assert "```" in section, (
            f"Anchor {anchor_num} section has no code fence (```). "
            f"Each anchor must have a worked LSL example."
        )


def test_rubric_no_grading_yet():
    """RUBRIC.md must mention 'Phase 4' to indicate grading hasn't happened yet."""
    text = RUBRIC_PATH.read_text()
    assert "Phase 4" in text, (
        "RUBRIC.md must contain 'Phase 4' to indicate grading happens in Phase 4, "
        "not Phase 1 (prevents readers from thinking the rubric has been applied)."
    )


def test_prompts_runbook_seal():
    """eval/prompts/RUNBOOK.md must document the seal contract."""
    text = PROMPTS_RUNBOOK_PATH.read_text()
    assert "sealed" in text.lower(), (
        "RUNBOOK.md must contain 'sealed' to document that the schema is frozen."
    )
    assert "Phase 2" in text, (
        "RUNBOOK.md must mention 'Phase 2' to document when prompt text is filled in."
    )
