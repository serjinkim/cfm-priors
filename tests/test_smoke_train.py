"""Smoke test for the GPT-2 trainer: configs/smoke/00.json, 300 steps on CPU.

The loss must fall, the two-query evaluation must run end to end on an eval set built by
scripts/make_evalsets.py (256 tasks per set, in a temporary $CPFN_DATA), and the eval curve and
the S rule must compute from the saved outputs (their values mean nothing here).
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import curves
from cpfn.pfns.train import train

REPO = Path(__file__).resolve().parents[1]


def test_smoke_train(tmp_path, monkeypatch, record_property):
    monkeypatch.setenv("CPFN_DATA", str(tmp_path))
    subprocess.run(
        [sys.executable, str(REPO / "scripts" / "make_evalsets.py"), str(tmp_path / "evalsets"),
         "256"],
        check=True,
        capture_output=True,
    )  # fmt: skip
    cfg = json.loads((REPO / "configs" / "smoke" / "00.json").read_text())
    result = train(cfg, 0, device="cpu")
    run_dir = Path(result["run_dir"])
    assert run_dir == tmp_path / "runs" / "smoke_00" / "seed0"

    rows = [json.loads(line) for line in (run_dir / "train_log.jsonl").read_text().splitlines()]
    first, last = np.mean([r["loss"] for r in rows[:3]]), np.mean([r["loss"] for r in rows[-3:]])
    record_property("loss_first_30", first)
    record_property("loss_last_30", last)
    assert rows[-1]["step"] == 300 and last < first

    s = result["eval"]["conf_s00.1_mix"]
    assert s["n_tasks"] == 256 and s["orth_ok"] and np.isfinite(s["risk"])
    pred = np.load(run_dir / "pred_conf_s00.1_mix.npy")
    assert pred.shape == (256,) and np.all(np.isfinite(pred))
    assert np.isfinite(s["shuffle_sensitivity"])

    curve = [json.loads(line) for line in (run_dir / "eval_curve.jsonl").read_text().splitlines()]
    assert [r["step"] for r in curve] == [100, 200, 300]
    assert all(np.isfinite(r["ratio"]) for r in curve)
    assert (run_dir / "curve" / "pred_conf_s00.1_mix_step300.npy").exists()
    assert curves.read_curve(run_dir, "conf_s00.1_mix")[300]["ratio"] == pytest.approx(
        curve[-1]["ratio"]
    )
    p = curves.pick_s(run_dir.parent, "conf_s00.1_mix")
    assert p["steps"] == [100, 200, 300] and "recommendation" in p  # 300 steps never reach 1.05
    assert p["seeds"] == [0] and p["evalset_sha256"] == s["evalset_sha256"]
