"""Study 2's cells, subset rule and pilot selection rule (scripts/make_s2_configs.py,
scripts/s2_select.py), on synthetic runs.

- make_s2_configs.py: every Study 2 cell is a B1 cell of configs/b1 with only S2_CHANGES changed;
  the pilot is 4 settings x 3 priors; the main cells are the subset rule's priors, which hold every
  prior each subset pair needs (S, S + j, {j}), at most SUBSET_CAP, from the design's pair order
  and K only.
- s2_select.py: fewest collapsed runs, then the lowest pooled between-seed SD (within 10% tied),
  then the setting closest to Study 1's; a candidate whose median tail ratio is more than 5% above
  the control's is not eligible; an unfinished control keeps Study 1's setting.
"""

import datetime as dt
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mk = _load("make_s2_configs")
sel = _load("s2_select")
DESIGN = json.loads((REPO / "configs" / "b1" / "design.json").read_text())


def _paths(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_paths(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _changed(a, b):
    pa, pb = _paths(a), _paths(b)
    return {k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k)}


# the subset rule ------------------------------------------------------------------------------


def test_the_subset_rule_holds_every_prior_its_pairs_need():
    pairs, priors = mk.subset_rule(DESIGN)
    assert len(priors) <= mk.SUBSET_CAP and len(set(priors)) == len(priors)
    bank = DESIGN["bank"]
    for p in pairs:
        for need in (mk.bank_name(p["S"], bank), mk.bank_name([*p["S"], p["j"]], bank), p["j"]):
            assert need in priors
    assert all(p in DESIGN["analysis_pairs"] for p in pairs)


def test_the_subset_rule_is_round_robin_over_K_in_design_order():
    pairs, priors = mk.subset_rule(DESIGN)
    # the registered numbers: 48 priors, 18 pairs, 3 per K at K = 1 to 6
    assert (len(priors), len(pairs)) == (48, 18)
    assert {K: sum(p["K"] == K for p in pairs) for K in range(1, 7)} == dict.fromkeys(
        range(1, 7), 3
    )
    for K in range(1, 7):  # within each K the design's own order
        mine = [p for p in pairs if p["K"] == K]
        theirs = [p for p in DESIGN["analysis_pairs"] if p["K"] == K]
        assert [theirs.index(p) for p in mine] == sorted(theirs.index(p) for p in mine)


def test_the_subset_rule_reads_no_outcome():
    """The rule's result depends only on the pairs' order and K: shuffled features change nothing."""
    d = {k: DESIGN[k] for k in ("bank", "analysis_pairs")}  # nothing else is passed
    d["analysis_pairs"] = [
        {"S": p["S"], "j": p["j"], "K": p["K"]} for p in DESIGN["analysis_pairs"]
    ]

    def key(r):
        pairs, priors = r
        return [("+".join(p["S"]), p["j"], p["K"]) for p in pairs], priors

    assert key(mk.subset_rule(d)) == key(mk.subset_rule(DESIGN))


# the cells -----------------------------------------------------------------------------------


def test_pilot_cells_change_only_the_listed_keys(tmp_path):
    man = mk.write_pilot(tmp_path / "pilot")
    assert len(man["cells"]) == 12 and man["seeds"] == list(range(20, 28))
    cells = mk.b1_cells()
    for row in man["cells"]:
        c = json.loads((tmp_path / "pilot" / f"{row['cell']}.json").read_text())
        _, b1 = cells[row["prior"]]
        assert _changed(b1, c) <= set(mk.S2_CHANGES)
        assert c["exp"] == "s2" and c["run_name"] == f"s2_pilot/{row['setting']}/{row['prior']}"
        assert c["eval"]["curve_full_steps"] == [105_000, 107_500, 109_375]
        assert c["eval"]["curve_tasks"] == 2_000 and c["eval"]["curve_predictions"] == "tail"
        want = mk.PILOT_SETTINGS[row["setting"]]
        assert c["training"]["learning_rate"] == want["learning_rate"]
        assert c["training"].get("grad_clip_norm") == want.get("grad_clip_norm")
        assert c["training"].get("adam_beta2") == want.get("adam_beta2")
    c0 = json.loads((tmp_path / "pilot" / "00.json").read_text())
    assert "grad_clip_norm" not in c0["training"] and "adam_beta2" not in c0["training"]
    # C3 is Adam's beta2 = 0.95 at Study 1's rate, no clipping
    assert mk.PILOT_SETTINGS["C3"] == {"learning_rate": 1e-3, "adam_beta2": 0.95}
    assert "training.adam_beta2" in mk.S2_CHANGES


def test_main_cells_are_the_subset_with_the_chosen_setting(tmp_path):
    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps({"chosen": "C1",
                                  "training": {"learning_rate": 1e-3, "grad_clip_norm": 1.0}}))  # fmt: skip
    d = mk.write_main(tmp_path / "main", choice)
    _, priors = mk.subset_rule(DESIGN)
    n = len(list((tmp_path / "main").glob("[0-9]*.json")))
    assert n == d["n_priors_realised"] == len(priors) == 48
    cells = mk.b1_cells()
    for i, name in enumerate(priors):
        c = json.loads((tmp_path / "main" / f"{i:02d}.json").read_text())
        assert c["run_name"] == f"s2_main/{name}"
        assert _changed(cells[name][1], c) <= set(mk.S2_CHANGES)
        assert c["training"]["grad_clip_norm"] == 1.0
    assert d["seeds"] == list(range(10, 18))
    assert d["choice"]["chosen"] == "C1"
    with pytest.raises(SystemExit):  # never over existing cells
        mk.write_main(tmp_path / "main", choice)


def test_main_cells_with_the_beta2_setting(tmp_path):
    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps({"chosen": "C3",
                                  "training": {"learning_rate": 1e-3, "adam_beta2": 0.95}}))  # fmt: skip
    mk.write_main(tmp_path / "main", choice)
    c = json.loads((tmp_path / "main" / "00.json").read_text())
    assert c["training"]["adam_beta2"] == 0.95 and "grad_clip_norm" not in c["training"]


# the selection rule --------------------------------------------------------------------------


def _t(collapsed, sd, median=1.05, finished=24, n_runs=24):
    return {"n_runs": n_runs, "n_finished": finished, "n_collapsed": collapsed, "pooled_sd": sd,
            "median_tail3": median}  # fmt: skip


def _table(**rows):
    return {k: rows.get(k, _t(9, 0.5)) for k in ("C0", "C1", "C2", "C3")}


def test_fewest_collapsed_runs_wins():
    table = {"C0": _t(4, 0.10), "C1": _t(1, 0.20), "C2": _t(2, 0.05), "C3": _t(3, 0.01)}
    assert sel.choose(table)[0] == "C1"


def test_equal_collapses_go_to_the_lower_sd_and_near_ties_to_study_1():
    table = {"C0": _t(2, 0.105), "C1": _t(2, 0.10), "C2": _t(3, 0.01), "C3": _t(2, 0.20)}
    assert sel.choose(table)[0] == "C0"  # within 10% of the lowest SD: Study 1's setting
    table["C0"] = _t(2, 0.12)
    assert sel.choose(table)[0] == "C1"


def test_the_closeness_order_is_registered():
    """Closest to Study 1 is C0, then C1 (clip), C2 (lr 3e-4), C3 (beta2)."""
    assert sel.CLOSENESS == ("C0", "C1", "C2", "C3")
    assert sel.choose(_table(C0=_t(1, 0.1), C1=_t(1, 0.1), C2=_t(1, 0.1), C3=_t(1, 0.1)))[0] == "C0"
    assert sel.choose(_table(C0=_t(3, 0.1), C1=_t(1, 0.1), C2=_t(1, 0.1), C3=_t(1, 0.1)))[0] == "C1"
    assert sel.choose(_table(C0=_t(3, 0.1), C1=_t(3, 0.1), C2=_t(1, 0.1), C3=_t(1, 0.1)))[0] == "C2"
    assert sel.choose(_table(C0=_t(3, 0.1), C1=_t(3, 0.1), C2=_t(3, 0.1), C3=_t(1, 0.1)))[0] == "C3"


def test_a_worse_tail_ratio_makes_a_candidate_ineligible():
    table = {"C0": _t(3, 0.1, median=1.05), "C1": _t(3, 0.1), "C2": _t(0, 0.1, median=1.20),
             "C3": _t(3, 0.1)}  # fmt: skip
    chosen, reasons = sel.choose(table)
    assert chosen == "C0" and any("C2: not eligible" in r for r in reasons)


def test_unfinished_runs():
    table = {"C0": _t(3, 0.1), "C1": _t(0, 0.1, finished=23), "C2": _t(3, 0.1), "C3": _t(3, 0.1)}
    assert sel.choose(table)[0] == "C0"  # C1 not eligible
    table["C0"] = _t(3, 0.1, finished=20)
    assert sel.choose(table)[0] == "C0"  # an unfinished control keeps Study 1's setting


def _write_run(root, setting, prior, seed, collapse=False, tail=1.05, steps=109_375):
    d = root / "s2_pilot" / setting / prior / f"seed{seed}"
    d.mkdir(parents=True)
    rows = []
    for st in (27_500, 30_000, 105_000, 107_500, steps):
        for k in prior.split("+"):
            n = 60 if st >= 105_000 else 10
            R0 = 1.0 if n == 60 else 0.9
            r_net = R0 if (collapse and st == 30_000) else 0.03 * tail
            rows.append({"step": st, "evalset": f"fam_{k}", "evalset_sha256": "a" * 64,
                         "n_tasks": n, "R_net": r_net, "R_bayes": 0.03, "ratio": r_net / 0.03,
                         "R_zero": R0})  # fmt: skip
        rows.append({"step": st, "evalset": "stratified", "R_net": 0.03 * tail, "R_bayes": 0.03,
                     "ratio": tail})  # fmt: skip
    (d / "eval_curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "eval_summary.json").write_text(json.dumps({"steps_done": steps}))


def test_end_to_end_on_synthetic_pilot_runs(tmp_path, monkeypatch, capsys):
    cells = tmp_path / "cells"
    man = mk.write_pilot(cells)
    ref = {"rule": sel.cr.RULE, "band": sel.cr.COLLAPSE_BAND, "first_step": sel.cr.COLLAPSE_FIRST_STEP,
           "sets": {f"fam_{k}": {"sha256": "a" * 64, "n_tasks": 60, "R0": 1.0}
                    for k in DESIGN["bank"]}}  # fmt: skip
    (tmp_path / "ref.json").write_text(json.dumps(ref))
    monkeypatch.setattr(sel.cr, "load", lambda p: ref)
    monkeypatch.setattr(sel.cr, "reference_record", lambda p: {"path": str(p)})
    a, b = tmp_path / "part_a", tmp_path / "part_b"
    for s in man["settings"]:
        for p in man["priors"]:
            for k in man["seeds"]:
                root = a if k in man["seed_split"]["part_a"] else b
                collapse = (s == "C0" and k in (20, 25)) or (s == "C2" and k == 21)
                _write_run(root, s, p, k, collapse=collapse and p == man["priors"][1],
                           tail=1.05 + 0.001 * k)  # fmt: skip
    out = tmp_path / "choice.json"
    sel.main(["--pilot-cells", str(cells), "--runs", str(a), str(b), "--ref",
              str(tmp_path / "ref.json"), "--out", str(out), "--allow-dirty", "--deadline", "2099-01-01T00:00:00-05:00"])  # fmt: skip
    ch = json.loads(out.read_text())
    assert ch["table"]["C0"]["n_collapsed"] == 2 and ch["table"]["C2"]["n_collapsed"] == 1
    assert ch["table"]["C1"]["n_collapsed"] == 0 and ch["table"]["C3"]["n_collapsed"] == 0
    assert ch["chosen"] == "C1"  # C1 and C3 tie at zero and equal SD; C1 is closer to Study 1
    assert ch["training"] == {"learning_rate": 1e-3, "grad_clip_norm": 1.0}
    assert ch["git"]["allow_dirty"] is True
    assert ch["fallback"] is None and ch["seeds_read"] == list(range(20, 28))
    assert ch["table"]["C0"]["n_runs"] == 24
    assert not (tmp_path / "choice.json.tmp").exists()  # written atomically
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    assert f"choice SHA-256 {sha}" in capsys.readouterr().out  # the logged SHA-256

    # fallback A: part_a's own pilot runs only, thresholds unchanged
    out_a = tmp_path / "choice_a.json"
    sel.main(["--pilot-cells", str(cells), "--runs", str(a), "--ref", str(tmp_path / "ref.json"),
              "--out", str(out_a), "--allow-dirty", "--fallback-own-seeds", "--deadline", "2099-01-01T00:00:00-05:00"])  # fmt: skip
    ch = json.loads(out_a.read_text())
    assert ch["fallback"] == "A" and ch["seeds_read"] == [20, 21, 22, 23]
    assert ch["table"]["C0"]["n_runs"] == 12 and ch["table"]["C0"]["n_collapsed"] == 1
    assert ch["table"]["C2"]["n_collapsed"] == 1
    assert all(r["seed"] in (20, 21, 22, 23) for r in ch["table"]["C0"]["runs"])
    assert ch["chosen"] == "C1"


def test_an_unreadable_runs_root_fails_loudly(tmp_path, monkeypatch):
    cells = tmp_path / "cells"
    mk.write_pilot(cells)
    monkeypatch.setattr(sel.cr, "load", lambda p: {})
    (tmp_path / "mine" / "s2_pilot").mkdir(parents=True)
    with pytest.raises(SystemExit, match="cannot read"):
        sel.main(["--pilot-cells", str(cells), "--runs", str(tmp_path / "mine"),
                  str(tmp_path / "theirs"), "--ref", "r.json", "--out", str(tmp_path / "c.json"),
                  "--allow-dirty", "--deadline", "2099-01-01T00:00:00-05:00"])  # fmt: skip
    assert not (tmp_path / "c.json").exists()


# Deadline, half-written files, overwrites, non-finite tails, seeds ----------------------------


def _pilot(tmp_path, monkeypatch, collapse=None, tail=None):
    """Synthetic pilot runs on two roots; returns (cells, roots, ref path)."""
    cells = tmp_path / "cells"
    man = mk.write_pilot(cells)
    ref = {"rule": sel.cr.RULE, "band": sel.cr.COLLAPSE_BAND, "first_step": sel.cr.COLLAPSE_FIRST_STEP,
           "sets": {f"fam_{k}": {"sha256": "a" * 64, "n_tasks": 60, "R0": 1.0}
                    for k in DESIGN["bank"]}}  # fmt: skip
    monkeypatch.setattr(sel.cr, "load", lambda p: ref)
    monkeypatch.setattr(sel.cr, "reference_record", lambda p: {"path": str(p)})
    a, b = tmp_path / "part_a", tmp_path / "part_b"
    for st in man["settings"]:
        for pr in man["priors"]:
            for k in man["seeds"]:
                root = a if k in man["seed_split"]["part_a"] else b
                key = (st, pr, k)
                _write_run(root, st, pr, k, collapse=bool(collapse and key in collapse),
                           tail=(tail or {}).get(key, 1.05 + 0.001 * k))  # fmt: skip
    a.mkdir(exist_ok=True)
    b.mkdir(exist_ok=True)
    return cells, man, (a, b)


def _select(cells, roots, out, *extra, deadline="2099-01-01T00:00:00-05:00"):
    sel.main(["--pilot-cells", str(cells), "--runs", *map(str, roots), "--ref", "ref.json",
              "--out", str(out), "--allow-dirty", "--deadline", deadline, *extra])  # fmt: skip
    return json.loads(Path(out).read_text())


def test_a_run_finished_after_the_deadline_does_not_count(tmp_path, monkeypatch):
    import os
    import time

    cells, man, roots = _pilot(tmp_path, monkeypatch)
    late = roots[0] / "s2_pilot" / "C1" / man["priors"][0] / "seed20" / "eval_summary.json"
    now = time.time()
    os.utime(late, (now + 3600, now + 3600))  # finished an hour after the deadline
    deadline = dt.datetime.fromtimestamp(now + 60).astimezone().isoformat(timespec="seconds")
    ch = _select(cells, roots, tmp_path / "c.json", deadline=deadline)
    t = ch["table"]["C1"]
    assert t["n_finished"] == 23 and "C1" != ch["chosen"]
    rec = next(r for r in t["runs"] if r["seed"] == 20 and r["prior"] == man["priors"][0])
    assert rec["finished"] is False and rec["after_deadline"] is True and rec["finished_at"]
    assert all(r["finished_at"] for r in ch["table"]["C0"]["runs"])


def test_a_half_written_summary_is_not_finished(tmp_path):
    d = tmp_path / "seed20"
    d.mkdir()
    (d / "eval_summary.json").write_text('{"steps_done": 109')
    assert sel.finished(d, 109_375, None) == (False, None)


def test_sleep_is_clamped_to_the_time_left():
    assert sel.sleep_seconds(0.0, 1000.0) == sel.POLL_SECONDS
    assert sel.sleep_seconds(0.0, 42.0) == 42.0
    assert sel.sleep_seconds(10.0, 5.0) == 0.0


def test_an_existing_choice_is_never_overwritten(tmp_path, monkeypatch):
    cells, _, roots = _pilot(tmp_path, monkeypatch)
    out = tmp_path / "c.json"
    first = _select(cells, roots, out)
    before = out.read_bytes()
    with pytest.raises(SystemExit, match="exists"):
        _select(cells, roots, out)
    assert out.read_bytes() == before
    # with the explicit flag, only when the choice and its training keys are unchanged
    again = _select(cells, roots, out, "--rewrite-if-same")
    assert (again["chosen"], again["training"]) == (first["chosen"], first["training"])
    out.write_text(json.dumps({**first, "chosen": "C2", "training": {"learning_rate": 3e-4}}))
    with pytest.raises(SystemExit, match="differs"):
        _select(cells, roots, out, "--rewrite-if-same")


def test_a_non_finite_tail_counts_as_collapsed_and_leaves_the_median(tmp_path, monkeypatch):
    pr = "W+S"
    cells, _, roots = _pilot(tmp_path, monkeypatch, tail={("C2", pr, 21): float("nan"),
                                                          ("C2", pr, 22): float("inf")})  # fmt: skip
    ch = _select(cells, roots, tmp_path / "c.json")
    t = ch["table"]["C2"]
    assert t["n_collapsed"] == 2 and t["n_finished"] == 24
    bad = [r for r in t["runs"] if r.get("nonfinite_tail")]
    assert sorted(r["seed"] for r in bad) == [21, 22] and all(r["collapsed"] for r in bad)
    assert math.isfinite(t["median_tail3"]) and math.isfinite(t["pooled_sd"])
    assert ch["chosen"] != "C2"


def test_seeds_are_checked_against_the_part():
    assert mk.check_seeds("part_a", "pilot", [20, 21, 22, 23]) is None
    assert mk.check_seeds("part_b", "main", [14, 15, 16, 17]) is None
    for acct, stage, seeds in (("part_a", "main", [14, 15, 16, 17]),
                               ("part_b", "pilot", [20, 21, 22, 23]),
                               ("part_a", "main", [10, 11, 12])):  # fmt: skip
        with pytest.raises(SystemExit, match="seeds"):
            mk.check_seeds(acct, stage, seeds)
    with pytest.raises(SystemExit):
        mk.main(["check-seeds", "--account", "part_b", "--stage", "main", "--seeds", "10 11 12 13"])
    mk.main(["check-seeds", "--account", "part_b", "--stage", "main", "--seeds", "14 15 16 17"])


def test_the_tests_import_this_checkouts_src():
    import cpfn

    assert Path(cpfn.__file__).resolve().is_relative_to(REPO / "src")


# Two selection paths ------------------------------------------------------------------------


def test_the_choice_records_its_path_and_fallback(tmp_path, monkeypatch, capsys):
    cells, _, roots = _pilot(tmp_path, monkeypatch)
    ch = _select(cells, roots, tmp_path / "i.json")
    assert (ch["path"], ch["fallback"]) == ("i", None)
    ch = _select(cells, roots[:1], tmp_path / "a.json", "--fallback-own-seeds")
    assert (ch["path"], ch["fallback"]) == ("i", "A")
    assert "path i, fallback A" in capsys.readouterr().out


def test_path_ii_reads_all_96_runs_from_one_root(tmp_path, monkeypatch, capsys):
    cells, man, roots = _pilot(tmp_path, monkeypatch)
    solo = tmp_path / "solo"  # every pilot run on one part
    for st in man["settings"]:
        for pr in man["priors"]:
            for k in man["seeds"]:
                _write_run(solo, st, pr, k)
    ch = _select(cells, [solo], tmp_path / "ii.json", "--solo")
    assert (ch["path"], ch["fallback"]) == ("ii", None)
    assert ch["seeds_read"] == list(range(20, 28)) and ch["table"]["C0"]["n_runs"] == 24
    assert ch["table"]["C0"]["n_finished"] == 24
    assert "path ii" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="solo"):
        _select(cells, [solo], tmp_path / "x.json", "--solo", "--fallback-own-seeds")
    with pytest.raises(SystemExit, match="solo"):
        _select(cells, [solo, roots[0]], tmp_path / "y.json", "--solo")


def test_path_ii_part_a_pilot_takes_both_halves():
    for seeds in ([20, 21, 22, 23], [24, 25, 26, 27]):
        assert mk.check_seeds("part_a", "pilot", seeds, solo=True) is None
    with pytest.raises(SystemExit, match="seeds"):
        mk.check_seeds("part_a", "pilot", [24, 25, 26, 27])  # path (i): part_b's
    with pytest.raises(SystemExit, match="seeds"):
        mk.check_seeds("part_a", "main", [14, 15, 16, 17], solo=True)  # mains stay split
    with pytest.raises(SystemExit):
        mk.check_seeds("part_b", "pilot", [20, 21, 22, 23], solo=True)  # solo is part_a's only
    mk.main(["check-seeds", "--account", "part_a", "--stage", "pilot", "--seeds", "24 25 26 27",
             "--solo"])  # fmt: skip
