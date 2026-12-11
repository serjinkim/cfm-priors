"""The original code's dead readout path stays removed.

evaluate.predict_evalset had no caller and could not run: it called the GPT-2 model as
model(tokens, mask), while TransformerModel.forward takes (xs, ys). The live readout is
cpfn.pfns.readout.predict_evalset (two queries). pfns/data.py's token helpers were used only
by that dead function. The tests pin:
1. cpfn.pfns.data no longer exists, and evaluate has no predict_evalset;
2. no Python file in the repo imports either;
3. every path that ruff's extend-exclude names exists (data.py's entry is gone with it).
"""

import importlib
import re
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DEAD = re.compile(r"cpfn\.pfns\.data|from cpfn\.pfns import data|tokens_from_raw|TaskStream")


def test_the_old_token_module_is_gone():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("cpfn.pfns.data")


def test_evaluate_keeps_only_the_live_functions():
    from cpfn.pfns import evaluate

    assert not hasattr(evaluate, "predict_evalset")
    for name in ("summarize", "family_reference", "summarize_family", "stratified"):
        assert callable(getattr(evaluate, name))


def test_nothing_imports_the_removed_code():
    hits = []
    for sub in ("src", "scripts", "analysis", "tests"):
        for path in (REPO / sub).rglob("*.py"):
            if path.resolve() == Path(__file__).resolve():
                continue
            for i, line in enumerate(path.read_text().splitlines(), 1):
                if DEAD.search(line) or ("evaluate" in line and "predict_evalset" in line):
                    hits.append(f"{path.relative_to(REPO)}:{i}: {line.strip()}")
    assert not hits, hits


def test_ruff_excludes_only_existing_files():
    cfg = tomllib.loads((REPO / "pyproject.toml").read_text())
    entries = cfg["tool"]["ruff"]["extend-exclude"]
    missing = [e for e in entries if not any(c in e for c in "*?[") and not (REPO / e).exists()]
    assert not missing, missing
    assert "src/cpfn/pfns/data.py" not in entries
