"""A partial pool build merges into the manifest instead of truncating it, and B0 stage a
does not run silently on a partial pool. The tests pin:
1. a build into a folder that already has a manifest merges into it: the earlier entries are
   kept unchanged, a rebuilt family's entry is replaced in place, new families are appended,
   and "builds" records each build's families, time, and commit;
2. the merge is refused, before any set is written, when N, the design, or the pool differ
   from the manifest's, or when a kept set's file is missing or no longer has its SHA-256;
3. b0_map.py a refuses sets that do not cover the whole pool, unless --partial-pool, which
   the summary records with the missing families.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cpfn.priors.families import candidate_pool
from cpfn.utils.run_meta import sha256_file

REPO = Path(__file__).resolve().parents[1]
N = 30


def _run(*args):
    cmd = [sys.executable, *map(str, args)]
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


def _pool(out, n, families, earlier):
    return _run(REPO / "scripts" / "make_evalsets.py", out, n, "--pool", "--allow-dirty",
                "--families", ",".join(families), "--earlier-dir", earlier)  # fmt: skip


def _man(out):
    return json.loads((out / "pool_manifest.json").read_text())


@pytest.fixture(scope="module")
def earlier(tmp_path_factory):
    out = tmp_path_factory.mktemp("earlier")
    r = _run(REPO / "scripts" / "make_evalsets.py", out, N)
    assert r.returncode == 0, r.stderr
    return out


@pytest.fixture
def first(earlier, tmp_path):
    """A folder with W and S built and their manifest."""
    out = tmp_path / "sets"
    r = _pool(out, N, ["S", "W"], earlier)
    assert r.returncode == 0, r.stderr
    return out


# 1. Merge ---------------------------------------------------------------------------------


def test_a_second_build_merges_into_the_manifest(first, earlier):
    before = _man(first)
    r = _pool(first, N, ["D1_0.2", "V1e0.05"], earlier)
    assert r.returncode == 0, r.stderr
    man = _man(first)
    assert [e["family"] for e in man["sets"]] == ["S", "W", "D1_0.2", "V1e0.05"]
    old = {e["family"]: e for e in before["sets"]}
    for e in man["sets"]:
        if e["family"] in old:
            assert e == old[e["family"]]  # kept unchanged
        assert e["sha256"] == sha256_file(first / e["file"])
    assert [sorted(b["families"]) for b in man["builds"]] == [["S", "W"], ["D1_0.2", "V1e0.05"]]
    assert all(set(b) >= {"created_utc", "git", "families"} for b in man["builds"])
    assert man["N"] == N and man["pool"] == before["pool"] and man["design"] == before["design"]


def test_rebuilding_a_family_replaces_its_entry(first, earlier):
    r = _pool(first, N, ["S"], earlier)
    assert r.returncode == 0, r.stderr
    man = _man(first)
    assert [e["family"] for e in man["sets"]] == ["S", "W"]  # S keeps its place
    for e in man["sets"]:
        assert e["sha256"] == sha256_file(first / e["file"])
    assert [b["families"] for b in man["builds"]] == [["S", "W"], ["S"]]


def test_a_manifest_without_builds_is_read_as_one_build(first, earlier):
    path = first / "pool_manifest.json"
    man = _man(first)
    man.pop("builds")  # as a manifest written before "builds" existed
    path.write_text(json.dumps(man))
    r = _pool(first, N, ["D1_0.2"], earlier)
    assert r.returncode == 0, r.stderr
    builds = _man(first)["builds"]
    assert builds[0] == {"created_utc": man["created_utc"], "git": man["git"],
                         "families": ["S", "W"]}  # fmt: skip
    assert builds[1]["families"] == ["D1_0.2"]


# 2. Refusals -------------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["N", "design", "pool"])
def test_a_merge_with_another_n_design_or_pool_is_refused(first, earlier, field):
    path = first / "pool_manifest.json"
    man = _man(first)
    n = N
    if field == "N":
        n = N + 1
    elif field == "design":
        man["design"]["n_max"] += 1
    else:
        man["pool"][3]["s"] *= 2
    path.write_text(json.dumps(man))
    r = _pool(first, n, ["D1_0.2"], earlier)
    assert r.returncode != 0 and f"another {field}" in r.stderr
    assert not (first / "fam_D1_0.2.npz").exists()  # refused before writing
    assert _man(first) == man


@pytest.mark.parametrize("damage", ["sha256", "missing"])
def test_a_merge_over_a_changed_kept_set_is_refused(first, earlier, damage):
    man = _man(first)
    if damage == "sha256":
        man["sets"][0]["sha256"] = "0" * 64
        (first / "pool_manifest.json").write_text(json.dumps(man))
    else:
        (first / man["sets"][0]["file"]).unlink()
    r = _pool(first, N, ["D1_0.2"], earlier)
    assert r.returncode != 0 and man["sets"][0]["file"] in r.stderr
    assert not (first / "fam_D1_0.2.npz").exists()


# 3. Stage a on a partial pool -----------------------------------------------------------------


def test_stage_a_refuses_a_partial_pool_unless_asked(first, tmp_path):
    r = _run(REPO / "scripts" / "b0_map.py", "a", "--evalsets", first, "--out", tmp_path / "a",
             "--allow-dirty")  # fmt: skip
    assert r.returncode != 0 and "--partial-pool" in r.stderr
    assert not (tmp_path / "a").exists()  # refused before the output folder is made
    r = _run(REPO / "scripts" / "b0_map.py", "a", "--evalsets", first, "--out", tmp_path / "a",
             "--allow-dirty", "--partial-pool", "--bank-size", 2)  # fmt: skip
    assert r.returncode == 0, r.stderr
    summ = json.loads((tmp_path / "a" / "summary.json").read_text())
    assert summ["partial_pool"] is True
    assert set(summ["missing_families"]) == set(candidate_pool()) - {"W", "S"}
