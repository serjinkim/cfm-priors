"""Run provenance: a resume records a change of training code, the curve contract's settings
are fixed for the life of a run, and the tools that write B-block inputs refuse a dirty tree
unless --allow-dirty (recorded)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from cpfn.utils import run_meta

REPO = Path(__file__).resolve().parents[1]
DEFAULTS = {"train_steps": 10, "batch_size": 8}


def _load_script(name):
    spec = importlib.util.spec_from_file_location(
        f"_script_{name}", REPO / "scripts" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sh(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _commit(repo, rel, text, msg):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    _sh(repo, "add", rel)
    _sh(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", msg)
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()  # fmt: skip


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repo standing in for the checkout: src/, scripts/train.py, a docs file."""
    r = tmp_path / "repo"
    r.mkdir()
    _sh(r, "init", "-q")
    _commit(r, "src/cpfn/a.py", "x = 1\n", "src")
    _commit(r, "scripts/train.py", "print(1)\n", "train")
    _commit(r, "docs/plan.md", "plan\n", "docs")
    monkeypatch.setattr(run_meta, "REPO", r)
    return r


def _cfg(exp="b1", **ev):
    return {"exp": exp, "run_name": "u", "task": {"t": 1}, "training": {"train_steps": 10},
            "eval": {"sets": ["fam_S"], **ev}}  # fmt: skip


def _start(run_dir, cfg):
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_meta.save_run_meta(run_dir, cfg, 0, "cpu", {"t": 1})


# The training code of a resumed run ---------------------------------------------------------


def test_training_code_id_ignores_docs_and_tracks_src_and_the_trainer(repo):
    a = run_meta.training_code_id()
    assert set(a) == {"src", "scripts/train.py"} and all(a.values())
    _commit(repo, "docs/plan.md", "plan 2\n", "docs")
    assert run_meta.training_code_id() == a
    _commit(repo, "src/cpfn/a.py", "x = 2\n", "src")
    b = run_meta.training_code_id()
    assert b["src"] != a["src"] and b["scripts/train.py"] == a["scripts/train.py"]
    _commit(repo, "scripts/train.py", "print(2)\n", "train")
    assert run_meta.training_code_id()["scripts/train.py"] != a["scripts/train.py"]


def test_every_segment_records_its_training_code(repo, tmp_path):
    meta = _start(tmp_path / "run", _cfg())
    assert meta["training_code"] == run_meta.training_code_id()


def test_a_docs_commit_does_not_block_a_resume(repo, tmp_path):
    run = tmp_path / "run"
    _start(run, _cfg())
    _commit(repo, "docs/plan.md", "plan 2\n", "docs only")
    info = run_meta.check_resume(run, _cfg(), 0, DEFAULTS)
    assert info["training_code_changed"] is False


@pytest.mark.parametrize("rel, text", [("src/cpfn/a.py", "x = 2\n"),
                                       ("scripts/train.py", "print(2)\n")])  # fmt: skip
@pytest.mark.parametrize("exp", ["b1", "test"])
def test_a_resume_with_other_training_code_is_recorded_not_refused(repo, tmp_path, exp, rel, text):
    run = tmp_path / "run"
    _start(run, _cfg(exp))
    _commit(repo, rel, text, "changes the training code")
    info = run_meta.check_resume(run, _cfg(exp), 0, DEFAULTS)
    assert info["training_code_changed"] is True
    meta = run_meta.save_run_meta(run, _cfg(exp), 0, "cpu", {"t": 1}, extra=info)
    seg = meta["resumes"][-1]
    assert seg["training_code_changed"] is True
    assert seg["training_code_before"] == meta["training_code"]
    assert seg["training_code"] == run_meta.training_code_id()


def test_the_last_segment_is_the_reference(repo, tmp_path):
    run = tmp_path / "run"
    _start(run, _cfg("b1"))
    _commit(repo, "src/cpfn/a.py", "x = 2\n", "src")
    info = run_meta.check_resume(run, _cfg("b1"), 0, DEFAULTS)
    run_meta.save_run_meta(run, _cfg("b1"), 0, "cpu", {"t": 1}, extra=info)
    # the next resume, on the same code as the last segment, records no change
    assert run_meta.check_resume(run, _cfg("b1"), 0, DEFAULTS)["training_code_changed"] is False


def test_runs_started_before_the_field_fall_back_to_their_git_hash(repo, tmp_path):
    run = tmp_path / "run"
    _start(run, _cfg("b1"))
    meta = json.loads((run / "meta.json").read_text())
    del meta["training_code"]
    (run / "meta.json").write_text(json.dumps(meta))
    assert run_meta.check_resume(run, _cfg("b1"), 0, DEFAULTS)["training_code_changed"] is False
    _commit(repo, "src/cpfn/a.py", "x = 2\n", "src")
    assert run_meta.check_resume(run, _cfg("b1"), 0, DEFAULTS)["training_code_changed"] is True


@pytest.mark.parametrize("exp", ["b1", "test"])
def test_an_unknown_earlier_commit_cannot_be_verified(repo, tmp_path, exp):
    run = tmp_path / "run"
    _start(run, _cfg(exp))
    meta = json.loads((run / "meta.json").read_text())
    del meta["training_code"]
    meta["git_hash"] = "0" * 40
    (run / "meta.json").write_text(json.dumps(meta))
    info = run_meta.check_resume(run, _cfg(exp), 0, DEFAULTS)
    assert info["training_code_changed"] is None and info["training_code_before"] is None


def test_a_fresh_run_directory_needs_no_check(repo, tmp_path):
    assert run_meta.check_resume(tmp_path / "new", _cfg("b1"), 0, DEFAULTS) is None


# The curve contract is fixed for the life of a run ------------------------------------------


@pytest.mark.parametrize(
    "key, old, new",
    [
        ("curve_sets", None, ["S"]),
        ("curve_sets", ["S", "W"], ["S"]),
        ("curve_tasks", None, 2000),
        ("curve_tasks", 2000, 4000),
        ("curve_predictions", "all", "tail"),
    ],
)
def test_a_resume_cannot_change_the_curve_contract(repo, tmp_path, key, old, new):
    run = tmp_path / "run"
    _start(run, _cfg("test", **({} if old is None else {key: old})))
    with pytest.raises(RuntimeError, match=f"eval.{key}"):
        run_meta.check_resume(run, _cfg("test", **{key: new}), 0, DEFAULTS)


def test_a_resume_may_still_change_the_final_sets(repo, tmp_path):
    run = tmp_path / "run"
    _start(run, _cfg("test", curve_sets=["S"]))
    cfg = _cfg("test", curve_sets=["S"])
    cfg["eval"]["sets"] = ["fam_S", "fam_W"]
    assert run_meta.check_resume(run, cfg, 0, DEFAULTS)["training_code_changed"] is False


# Tools that write B-block inputs -------------------------------------------------------------


def test_script_git_state_refuses_a_dirty_tree_unless_allowed(monkeypatch):
    monkeypatch.setattr(run_meta, "git_state", lambda: ("abc", [" M src/x.py"]))
    with pytest.raises(SystemExit, match="make_evalsets.py --pool refuses"):
        run_meta.script_git_state("make_evalsets.py --pool", allow_dirty=False)
    got = run_meta.script_git_state("make_evalsets.py --pool", allow_dirty=True)
    assert got == {"commit": "abc", "dirty": True, "allow_dirty": True}
    monkeypatch.setattr(run_meta, "git_state", lambda: ("abc", []))
    assert run_meta.script_git_state("x", allow_dirty=False) == {
        "commit": "abc",
        "dirty": False,
        "allow_dirty": False,
    }


@pytest.mark.parametrize(
    "git, ok",
    [({"commit": "abc", "dirty": False}, True), ({"commit": "abc", "dirty": True}, False),
     ({"commit": None, "dirty": False}, False), (None, False)],
)  # fmt: skip
def test_input_git_flags_inputs_built_from_a_dirty_or_unknown_tree(git, ok):
    manifest = {} if git is None else {"git": git}
    if ok:
        assert run_meta.input_git(manifest, "pool_manifest.json", allow_dirty=False) == git
    else:
        with pytest.raises(SystemExit, match="pool_manifest.json"):
            run_meta.input_git(manifest, "pool_manifest.json", allow_dirty=False)
        got = run_meta.input_git(manifest, "pool_manifest.json", allow_dirty=True)
        assert got["accepted_with_allow_dirty"] is True


def test_make_evalsets_pool_refuses_a_dirty_tree(monkeypatch, tmp_path):
    mod = _load_script("make_evalsets")
    monkeypatch.setattr(mod.run_meta, "git_state", lambda: ("abc", [" M src/x.py"]))
    out = tmp_path / "sets"
    argv = ["make_evalsets.py", str(out), "30", "--pool", "--families", "I0.75"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="uncommitted"):
        mod.main()
    assert not out.exists() or not any(out.iterdir())
    monkeypatch.setattr(sys, "argv", [*argv, "--allow-dirty"])
    mod.main()
    man = json.loads((out / "pool_manifest.json").read_text())
    assert man["git"] == {"commit": "abc", "dirty": True, "allow_dirty": True}


def test_b0_map_refuses_sets_built_from_a_dirty_tree(monkeypatch, tmp_path):
    mod = _load_script("b0_map")
    monkeypatch.setattr(mod.run_meta, "git_state", lambda: ("abc", []))
    sets = tmp_path / "sets"
    sets.mkdir()
    (sets / "pool_manifest.json").write_text(
        json.dumps({"N": 30, "git": {"commit": "old", "dirty": True}, "sets": []})
    )
    argv = ["b0_map.py", "a", "--evalsets", str(sets), "--out", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="pool_manifest.json"):
        mod.main()


# The trainer's record of the pool manifest ----------------------------------------------------


def _sets_dir(tmp_path, git, names=("fam_S", "fam_W"), corrupt=None):
    d = tmp_path / "evalsets"
    d.mkdir()
    entries = []
    for n in names:
        (d / f"{n}.npz").write_bytes(n.encode())
        entries.append({"file": f"{n}.npz", "sha256": run_meta.sha256_file(d / f"{n}.npz")})
    if corrupt:
        (d / f"{corrupt}.npz").write_bytes(b"changed")
    (d / "pool_manifest.json").write_text(json.dumps({"git": git, "sets": entries}))
    return d


def test_the_pool_manifest_record_of_a_clean_build(tmp_path):
    d = _sets_dir(tmp_path, {"commit": "abc", "dirty": False})
    got = run_meta.pool_manifest_inputs(d, ["fam_S", "fam_W"], "b1")
    assert got["git"] == {"commit": "abc", "dirty": False} and got["clean"] is True
    assert got["sha256"] == run_meta.sha256_file(d / "pool_manifest.json")
    assert got["problems"] == [] and got["sets"] == ["fam_S", "fam_W"]


@pytest.mark.parametrize(
    "git, corrupt, missing, problem",
    [
        ({"commit": "abc", "dirty": True}, None, False, "dirty"),
        ({"commit": None, "dirty": False}, None, False, "dirty"),
        ({"commit": "abc", "dirty": False}, "fam_W", False, "fam_W.npz differs"),
        ({"commit": "abc", "dirty": False}, None, True, "pool_manifest.json"),
    ],
)  # fmt: skip
def test_a_dirty_or_stale_pool_manifest_is_flagged_not_refused(
    tmp_path, git, corrupt, missing, problem
):
    d = _sets_dir(tmp_path, git, corrupt=corrupt)
    if missing:
        (d / "pool_manifest.json").unlink()
    got = run_meta.pool_manifest_inputs(d, ["fam_S", "fam_W"], "b1")
    assert got["clean"] is False or got["problems"]
    if problem == "dirty":
        assert got["clean"] is False and got["problems"] == []
    else:
        assert any(problem in p for p in got["problems"])


def test_a_set_the_manifest_does_not_list_is_a_problem(tmp_path):
    d = _sets_dir(tmp_path, {"commit": "abc", "dirty": False}, names=("fam_S",))
    (d / "fam_W.npz").write_bytes(b"w")
    assert run_meta.pool_manifest_inputs(d, ["fam_S", "fam_W"], "b1")["problems"] == [
        f"fam_W is not in {d / 'pool_manifest.json'}"
    ]


# A manifest merged from several builds (make_evalsets --pool) keeps only the latest build's git
# at the top level. The checks read builds[*].git: each set is judged by the last build that
# wrote its family.


def _merged_dir(tmp_path, builds, names=("S", "W")):
    d = tmp_path / "evalsets"
    d.mkdir()
    entries = []
    for n in names:
        (d / f"fam_{n}.npz").write_bytes(n.encode())
        sha = run_meta.sha256_file(d / f"fam_{n}.npz")
        entries.append({"family": n, "file": f"fam_{n}.npz", "sha256": sha})
    man = {"git": builds[-1]["git"], "sets": entries, "builds": builds}
    (d / "pool_manifest.json").write_text(json.dumps(man))
    return d, man


CLEAN = {"commit": "new", "dirty": False}
DIRTY = {"commit": "old", "dirty": True}


def test_a_dirty_earlier_build_whose_sets_are_still_in_use_is_refused(tmp_path):
    builds = [{"git": DIRTY, "families": ["S", "W"]}, {"git": CLEAN, "families": ["S"]}]
    d, man = _merged_dir(tmp_path, builds)  # top-level git is clean, W came from a dirty build
    with pytest.raises(SystemExit, match="fam_W|W"):
        run_meta.input_git(man, "pool_manifest.json", allow_dirty=False)
    got = run_meta.input_git(man, "pool_manifest.json", allow_dirty=True)
    assert got["accepted_with_allow_dirty"] is True
    assert {"git": DIRTY, "families": ["W"]} in got["builds"]
    rec = run_meta.pool_manifest_inputs(d, ["fam_S", "fam_W"], "b1")
    assert rec["clean"] is False and {"git": DIRTY, "families": ["W"]} in rec["builds"]
    # only S in use: its last build is clean
    assert run_meta.pool_manifest_inputs(d, ["fam_S"], "b1")["clean"] is True


def test_a_dirty_build_fully_rebuilt_from_a_clean_tree_is_accepted(tmp_path):
    builds = [{"git": DIRTY, "families": ["S", "W"]}, {"git": CLEAN, "families": ["W", "S"]}]
    d, man = _merged_dir(tmp_path, builds)
    got = run_meta.input_git(man, "pool_manifest.json", allow_dirty=False)
    assert got["commit"] == "new" and got["builds"] == [{"git": CLEAN, "families": ["S", "W"]}]
    rec = run_meta.pool_manifest_inputs(d, ["fam_S", "fam_W"], "b1")
    assert rec["clean"] is True and rec["builds"] == [{"git": CLEAN, "families": ["S", "W"]}]


def test_a_set_no_build_lists_has_unknown_provenance(tmp_path):
    builds = [{"git": CLEAN, "families": ["S"]}]
    d, man = _merged_dir(tmp_path, builds)
    with pytest.raises(SystemExit, match="W"):
        run_meta.input_git(man, "pool_manifest.json", allow_dirty=False)
    assert run_meta.pool_manifest_inputs(d, ["fam_S", "fam_W"], "b1")["clean"] is False


def test_a_manifest_without_builds_is_judged_by_its_top_level_git(tmp_path):
    d = _sets_dir(tmp_path, {"commit": "abc", "dirty": False})
    rec = run_meta.pool_manifest_inputs(d, ["fam_S", "fam_W"], "b1")
    assert rec["builds"] is None and rec["clean"] is True
