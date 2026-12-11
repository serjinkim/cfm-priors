"""The oracle arm's label token (P9, B2).

The family label goes into every x-token as a one-hot over the prior's families, between x and
t: [x, label, t]. The readout's query x is the context mean of every column but t, and the
label is constant within a task, so the query carries the same label. The arm's Bayes reference
is the family expert f_k. The tests pin:
1. a labelled task draws the same tasks as the unlabelled one; its x-tokens carry the one-hot;
2. the readout's query carries the label, and a predictor whose slope depends on the label
   reads out that family's slope; predict_evalset adds a set's label;
3. a labelled run is scored on its prior's family sets against f_k (curve, summary, the
   stratified risks);
4. refused: a label token outside family_mixture, a labelled run scored on a set outside its
   prior, a resume that adds or drops the label, re-scoring a labelled run on another family's
   set;
5. the resolved task records the label and its order; an unlabelled task's is unchanged.
(The existing readout tests, tests/test_readout.py, run unchanged.)
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cpfn.eval import rescore
from cpfn.pfns import readout
from cpfn.pfns import tasks as tasks_mod
from cpfn.pfns.train import train
from cpfn.utils import rng as rng_streams

REPO = Path(__file__).resolve().parents[1]
FAMS = ("S", "D1_0.2", "I0.237")
D = 5


def _cell(label=True, families=FAMS, **kw):
    cell = {"setting": "family_mixture", "families": list(families), "weights": "uniform", **kw}
    if label:
        cell["label_token"] = True
    return cell


def test_labelled_tokens_carry_the_one_hot_of_the_same_tasks():
    lab, plain = tasks_mod.build_task(_cell()), tasks_mod.build_task(_cell(label=False))
    assert lab.n_dims == plain.n_dims + len(FAMS) == D + 1 + 3
    a = lab.sample(20, 16, rng_streams.stream(lab.rng_tag, 1, 5))
    b = plain.sample(20, 16, rng_streams.stream(plain.rng_tag, 1, 5))
    for k in ("ys", "target", "tau", "K"):
        np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_array_equal(a["xs"][..., :D], b["xs"][..., :D])
    np.testing.assert_array_equal(a["xs"][..., -1], b["xs"][..., -1])
    onehot = np.eye(3, dtype=np.float32)[b["K"]]
    np.testing.assert_array_equal(
        a["xs"][..., D : D + 3], np.broadcast_to(onehot[:, None], (16, 20, 3))
    )


class SlopeByLabel(torch.nn.Module):
    """f(token) = c + (label . slopes) t + w'x: linear in t with the label's slope."""

    def __init__(self, slopes, w):
        super().__init__()
        self.slopes, self.w = slopes, w

    def forward(self, xs, ys):
        label = xs[..., D:-1]
        return 0.3 + (label @ self.slopes) * xs[..., -1] + xs[..., :D] @ self.w


def test_the_query_carries_the_label():
    task = tasks_mod.build_task(_cell())
    b = task.sample(30, 24, np.random.default_rng(0))
    xs = torch.from_numpy(b["xs"].astype(np.float64))
    ys = torch.from_numpy(b["ys"].astype(np.float64))
    n = torch.full((24,), 25)
    x_q, _, _ = readout.query_points(xs, n)
    np.testing.assert_array_equal(x_q[:, D:].numpy(), np.eye(3)[b["K"]])
    slopes = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    got = readout.tau_hat(SlopeByLabel(slopes, torch.ones(D, dtype=torch.float64)), xs, ys, n)
    np.testing.assert_allclose(got.numpy(), slopes.numpy()[b["K"]], rtol=0, atol=1e-12)


# 3 to 5 need family sets ----------------------------------------------------------------


def _run(*args, env=None):
    return subprocess.run([sys.executable, *map(str, args)], check=False, capture_output=True,
                          text=True, env=env)  # fmt: skip


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("cpfn_data")
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "earlier", 40)
    assert r.returncode == 0, r.stderr
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "evalsets", 40, "--pool", "--allow-dirty", "--families",
             ",".join(FAMS + ("W",)), "--earlier-dir", root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root


def test_predict_evalset_adds_the_sets_label(data_root):
    E = np.load(data_root / "evalsets" / "fam_D1_0.2.npz")
    slopes = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    model = SlopeByLabel(slopes, torch.zeros(D, dtype=torch.float64)).float()
    model.slopes, model.w = slopes.float(), torch.zeros(D)
    f = readout.predict_evalset(model, data_root / "evalsets" / "fam_D1_0.2.npz", "cpu",
                                label=np.eye(3)[1])  # fmt: skip
    assert f.shape == (40,)
    np.testing.assert_allclose(f, -1.0, rtol=0, atol=1e-5)  # D1_0.2 is the second family
    assert E["raw"].shape[-1] == D + 2


def _cfg(label=True, sets=FAMS, **task):
    return {
        "exp": "test",
        "run_name": "oracle",
        "task": _cell(label=label, **task),
        "model": {"n_layer": 1, "n_embd": 16, "n_head": 2},
        "training": {"task_budget": "online", "train_steps": 6, "batch_size": 8,
                     "learning_rate": 1e-3, "save_every_steps": 3, "keep_every_steps": 3,
                     "eval_every_steps": 3, "log_every_steps": 1,
                     "curriculum": {"points": {"start": 6, "end": 12, "inc": 2, "interval": 3}}},
        "eval": {"sets": [f"fam_{k}" for k in sets], "risk": "stratified"},
    }  # fmt: skip


def test_a_labelled_run_is_scored_against_the_family_experts(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    run_dir = Path(train(_cfg(), 0, run_dir=tmp_path / "run", device="cpu")["run_dir"])
    resolved = json.loads((run_dir / "resolved_task.json").read_text())
    assert resolved["label_token"] is True and resolved["label_order"] == list(FAMS)
    summ = json.loads((run_dir / "eval_summary.json").read_text())["eval"]
    curve = [json.loads(x) for x in (run_dir / "eval_curve.jsonl").read_text().splitlines()]
    for k in FAMS:
        E = np.load(data_root / "evalsets" / f"fam_{k}.npz")
        own = E["f"][:, int(E["family_index"])]
        f = np.load(run_dir / f"pred_fam_{k}.npy")
        s = summ[f"fam_{k}"]
        assert s["R_bayes_P"] == pytest.approx(np.mean((own - E["tau"]) ** 2), rel=1e-12)
        assert s["R_bayes_P"] == pytest.approx(s["bayes_risk"], rel=1e-12)
        assert s["A"] == pytest.approx(np.mean((f - own) ** 2), rel=1e-12) and s["M"] == 0.0
        row = next(r for r in curve if r["step"] == 6 and r["evalset"] == f"fam_{k}")
        assert row["R_bayes"] == pytest.approx(s["R_bayes_P"], rel=1e-12)
    st = summ["stratified"]
    assert st["R_bayes"] == pytest.approx(np.mean([summ[f"fam_{k}"]["bayes_risk"] for k in FAMS]))
    # re-scoring the labelled snapshot gives the run's own predictions
    r = rescore.rescore(run_dir, [f"fam_{k}" for k in FAMS], step=3,
                        evalsets_dir=data_root / "evalsets", out_root=tmp_path / "rs",
                        device="cpu")  # fmt: skip
    for k in FAMS:
        np.testing.assert_allclose(np.load(Path(r["dir"]) / f"pred_fam_{k}.npy"),
                                   np.load(run_dir / "curve" / f"pred_fam_{k}_step3.npy"),
                                   rtol=0, atol=1e-6)  # fmt: skip
    with pytest.raises(ValueError, match="fam_W"):
        rescore.rescore(run_dir, ["fam_W"], step=3, evalsets_dir=data_root / "evalsets",
                        out_root=tmp_path / "rs2", device="cpu")  # fmt: skip


def test_label_token_outside_family_mixture_is_refused():
    with pytest.raises(ValueError, match="label_token"):
        tasks_mod.build_task({"setting": "confounding", "spec": {}, "alpha": 0.5,
                              "label_token": True})  # fmt: skip


def test_a_labelled_run_is_not_scored_outside_its_prior(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    with pytest.raises(ValueError, match="fam_W"):
        train(_cfg(sets=FAMS + ("W",)), 0, run_dir=tmp_path / "r", device="cpu")


@pytest.mark.parametrize("first, then", [(False, True), (True, False)])
def test_a_resume_cannot_add_or_drop_the_label(data_root, monkeypatch, tmp_path, first, then):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    train(_cfg(label=first), 0, run_dir=tmp_path / "r", device="cpu", stop_after=3)
    with pytest.raises(RuntimeError):
        train(_cfg(label=then), 0, run_dir=tmp_path / "r", device="cpu")


def test_an_unlabelled_resolved_task_is_unchanged():
    r = tasks_mod.build_task(_cell(label=False)).resolved()
    assert "label_token" not in r and "label_order" not in r
