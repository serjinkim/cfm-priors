"""Tests of scripts/explore_collapse_probe.py (CL6): per-task prediction statistics and snapshot
weight norms."""

import csv
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rows(path):
    with gzip.open(path, "rt") as f:
        return list(csv.DictReader(f))


def test_task_stats_recompute_the_curve_risk_and_read_collapse(tmp_path):
    probe = _load("explore_collapse_probe")
    ev = tmp_path / "evalsets"
    ev.mkdir()
    rng = np.random.default_rng(0)
    tau = rng.normal(size=200)
    np.savez(ev / "fam_W.npz", tau=tau)
    rd = tmp_path / "runs" / "W" / "seed0"
    (rd / "curve").mkdir(parents=True)
    rows = []
    for step, pred in ((2500, 0.9 * tau + 0.1 * rng.normal(size=200)), (5000, np.zeros(200))):
        np.save(rd / "curve" / f"pred_fam_W_step{step}.npy", pred)
        rows.append(
            {
                "step": step,
                "evalset": "fam_W",
                "R_net": float(np.mean((pred - tau) ** 2)),
                "R_bayes": 0.01,
                "ratio": 1.0,
            }
        )
    (rd / "eval_curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out"
    probe.main(["tasks", "--runs", str(tmp_path / "runs"), "--evalsets", str(ev),
                "--out", str(out), "--allow-dirty"])  # fmt: skip
    got = {int(r["step"]): r for r in _rows(out / "task_stats.csv.gz")}
    assert set(got) == {2500, 5000}
    assert float(got[2500]["slope"]) == pytest.approx(0.9, abs=0.05)
    assert float(got[2500]["corr"]) > 0.9
    assert float(got[5000]["share_small"]) == 1.0 and float(got[5000]["sd_pred"]) == 0.0
    for r in got.values():
        assert abs(float(r["R_net_recomputed"]) - float(r["R_net_curve"])) <= 1e-12
    man = json.loads((out / "manifest.json").read_text())
    assert man["max_abs_R_net_diff"] <= 1e-12


def test_snapshot_norms_split_q_and_k(tmp_path):
    probe = _load("explore_collapse_probe")
    from cpfn.models.gpt2 import build_model

    m = build_model({"family": "gpt2", "n_layer": 2, "n_embd": 16, "n_head": 2}, n_dims=6,
                    n_positions=20)  # fmt: skip
    rd = tmp_path / "runs" / "W" / "seed0"
    rd.mkdir(parents=True)
    torch.save(m.state_dict(), rd / "model_27344.pt")
    out = tmp_path / "out"
    probe.main(["snapshots", "--runs", str(tmp_path / "runs"), "--out", str(out), "--allow-dirty"])
    rows = _rows(out / "snapshot_stats.csv.gz")
    assert {int(r["layer"]) for r in rows if r["layer"] != ""} == {0, 1}
    sd = m.state_dict()
    w = sd["_backbone.h.1.attn.c_attn.weight"]
    q, k = w[:, :16], w[:, 16:32]
    r1 = next(r for r in rows if r["layer"] == "1")
    assert float(r1["q_norm"]) == pytest.approx(float(q.norm()), rel=1e-6)
    assert float(r1["qk_norm_product"]) == pytest.approx(float(q.norm() * k.norm()), rel=1e-6)
    assert int(next(r for r in rows if r["layer"] == "")["step"]) == 27344
