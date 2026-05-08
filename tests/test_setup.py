"""
Setup verification tests — covers SETUP-01..07, DOC-01, DOC-04.

Tests use pathlib.Path relative to the repo root (two levels above this file)
so they remain correct regardless of the working directory at pytest invocation.
"""
from pathlib import Path

ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Task 1 tests: license, python pin, skeleton dirs, gitignore, readme
# ---------------------------------------------------------------------------


def test_license_exists():
    """SETUP-01 / DOC-04: LICENSE file must exist and contain MIT license text."""
    license_path = ROOT / "LICENSE"
    assert license_path.exists(), "LICENSE file not found at repo root"
    text = license_path.read_text()
    assert "MIT License" in text, "LICENSE file does not contain 'MIT License'"


def test_python_version_pin():
    """SETUP-02: .python-version must exist and pin to Python 3.11."""
    pv_path = ROOT / ".python-version"
    assert pv_path.exists(), ".python-version file not found at repo root"
    content = pv_path.read_text().strip()
    assert content.startswith("3.11"), f".python-version must start with '3.11', got: {content!r}"


def test_skeleton_dirs():
    """SETUP-05: Required directories must exist; each (except checkpoints/) must have README.md."""
    dirs_with_readme = ["data", "data_pipeline", "eval", "training", "model_cards"]
    for d in dirs_with_readme:
        dir_path = ROOT / d
        assert dir_path.is_dir(), f"Directory '{d}/' not found"
        readme = dir_path / "README.md"
        assert readme.exists(), f"README.md missing from '{d}/'"

    # checkpoints/ must exist but only needs .gitkeep, not README.md
    checkpoints = ROOT / "checkpoints"
    assert checkpoints.is_dir(), "Directory 'checkpoints/' not found"


def test_gitignore_excludes_artifacts():
    """SETUP-01: .gitignore must exclude ML artifacts."""
    gi_path = ROOT / ".gitignore"
    assert gi_path.exists(), ".gitignore not found at repo root"
    text = gi_path.read_text()
    required_patterns = [
        "checkpoints/",
        "*.safetensors",
        "*.gguf",
        "__pycache__/",
        ".venv/",
    ]
    for pattern in required_patterns:
        assert pattern in text, f"Pattern '{pattern}' missing from .gitignore"


def test_readme_structure():
    """DOC-01: README.md must contain thesis, methodology, risks, and week milestone checklist."""
    readme_path = ROOT / "README.md"
    assert readme_path.exists(), "README.md not found at repo root"
    text = readme_path.read_text().lower()

    assert "week 1 scaffold" in text, "README.md missing 'Week 1 scaffold' banner"
    assert "what this is" in text or "thesis" in text, (
        "README.md missing thesis section ('What This Is' or 'thesis')"
    )
    assert "methodology" in text, "README.md missing 'Methodology' section"
    assert "honest risks" in text or "risks" in text, (
        "README.md missing risks section ('Honest Risks' or 'Risks')"
    )
    # Must have a week milestone checklist line mentioning "Week 4"
    assert "week 4" in text, "README.md missing 'Week 4' milestone checklist entry"


# ---------------------------------------------------------------------------
# Task 2 tests: pyproject.toml, requirements-colab.txt, pytest/ruff config
# ---------------------------------------------------------------------------

import tomllib  # noqa: E402 (stdlib Python 3.11+)


def _parse_pyproject():
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_pyproject_parseable():
    """SETUP-03: pyproject.toml must be valid TOML with correct name and python requirement."""
    data = _parse_pyproject()
    project = data["project"]
    assert project["name"] == "lsl-coder", f"Expected name 'lsl-coder', got {project['name']!r}"
    rp = project["requires-python"]
    assert rp.startswith(">=3.11"), f"requires-python must start with '>=3.11', got {rp!r}"


def test_pyproject_no_cuda_deps():
    """SETUP-03: Local deps must include all required libs and exclude CUDA-only libs."""
    data = _parse_pyproject()
    deps = data["project"]["dependencies"]
    # Normalise: extract package names (before ==, >=, <=, ~=, !=)
    import re

    dep_names = {re.split(r"[><=!~]", d)[0].strip().lower() for d in deps}

    required = {
        "mlx-lm",
        "transformers",
        "datasets",
        "tokenizers",
        "huggingface-hub",
        "accelerate",
        "anthropic",
        "openai",
        "tenacity",
        "tensorboard",
    }
    for pkg in required:
        assert pkg in dep_names, f"Required dependency '{pkg}' missing from pyproject.toml"

    forbidden = {"trl", "peft", "bitsandbytes", "unsloth"}
    for pkg in forbidden:
        assert pkg not in dep_names, (
            f"Forbidden CUDA-only dependency '{pkg}' found in pyproject.toml"
        )


def test_pytest_config_present():
    """SETUP-03: [tool.pytest.ini_options] must be present with testpaths and slow marker."""
    data = _parse_pyproject()
    opts = data["tool"]["pytest"]["ini_options"]
    assert opts["testpaths"] == ["tests"], (
        f"pytest testpaths must be ['tests'], got {opts['testpaths']!r}"
    )
    markers = opts["markers"]
    assert any(m.startswith("slow:") for m in markers), (
        "pytest markers must include a 'slow:' entry"
    )


def test_dependency_groups_dev():
    """SETUP-03: [dependency-groups].dev must include ruff and pytest."""
    data = _parse_pyproject()
    dev_deps = data["dependency-groups"]["dev"]
    import re

    dev_names = {re.split(r"[><=!~]", d)[0].strip().lower() for d in dev_deps}
    assert "ruff" in dev_names, "ruff missing from [dependency-groups].dev"
    assert "pytest" in dev_names, "pytest missing from [dependency-groups].dev"


def test_colab_requirements():
    """SETUP-04: requirements-colab.txt must exist with CUDA stack and must NOT contain mlx-lm."""
    req_path = ROOT / "requirements-colab.txt"
    assert req_path.exists(), "requirements-colab.txt not found"
    text = req_path.read_text()
    import re

    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.startswith("#")]
    line_names = {re.split(r"[><=!~]", l)[0].strip().lower() for l in lines}
    for pkg in ("trl", "peft", "bitsandbytes"):
        assert pkg in line_names, f"'{pkg}' missing from requirements-colab.txt"
    assert "mlx-lm" not in line_names, "mlx-lm must NOT appear in requirements-colab.txt"


# ---------------------------------------------------------------------------
# Task 3 tests: check_env.py and training/run_safe.sh
# ---------------------------------------------------------------------------


def test_check_env_exits_zero(tmp_path):
    """SETUP-06: check_env.py must exit 0 and print 'Active dtype path:'."""
    import subprocess

    r = subprocess.run(
        ["uv", "run", "python", "check_env.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, f"check_env.py exited {r.returncode}\nstderr: {r.stderr}"
    assert "Active dtype path:" in r.stdout, (
        f"'Active dtype path:' not found in check_env.py output:\n{r.stdout}"
    )


def test_run_safe_sh_enforces_grad_checkpoint():
    """SETUP-06 / TRAIN-02: run_safe.sh must be executable and contain required safety flags."""
    import os

    p = ROOT / "training" / "run_safe.sh"
    assert p.exists(), "training/run_safe.sh not found"
    assert os.access(p, os.X_OK), "training/run_safe.sh must be executable"
    text = p.read_text()
    assert "--grad-checkpoint" in text, "'--grad-checkpoint' not found in run_safe.sh"
    assert "--max-seq-length 512" in text, "'--max-seq-length 512' not found in run_safe.sh"
