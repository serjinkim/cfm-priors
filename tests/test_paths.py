from pathlib import Path

from cpfn.utils import paths


def test_default_root(monkeypatch):
    monkeypatch.delenv("CPFN_DATA", raising=False)
    assert paths.data_root() == Path("data")


def test_env_overrides_root(monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(tmp_path))
    assert paths.data_root() == tmp_path
    assert paths.runs_dir() == tmp_path / "runs"
    assert paths.logs_dir() == tmp_path / "logs"
    assert paths.evalsets_dir() == tmp_path / "evalsets"
    assert paths.run_dir("e3_07", 2) == tmp_path / "runs" / "e3_07" / "seed2"


def test_empty_env_is_unset(monkeypatch):
    monkeypatch.setenv("CPFN_DATA", "")
    assert paths.data_root() == Path("data")
