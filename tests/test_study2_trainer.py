"""Study 2's trainer options, on CPU with small family sets.

- eval.curve_full_steps: with eval.curve_tasks, the curve scores only the first curve_tasks tasks
  of each curve set (a cheap probe for the collapse diagnostic), except at the listed steps,
  which score every task (the registered tail 105,000, 107,500, 109,375). Such a run's curve rows
  also carry R_zero, the risk of tau_hat = 0 on the tasks scored (mean tau^2), so a probe row can
  be read by the collapse diagnostic without a reference over the same tasks. Without the key the
  curve is Study 1's, row for row.
- training.grad_clip_norm: clip the global gradient norm before each Adam step; train_log rows then
  record the mean and largest pre-clip norm and the share of clipped steps in the window. Without
  the key the step and the log rows are Study 1's.
- collapse_ref.collapsed_points reads a probe row (n_tasks below the reference's) against the row's
  own R_zero; a probe row without R_zero is still refused.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cpfn.pfns.train import get_training_optimizer, train, train_step
from cpfn.utils import run_meta

REPO = Path(__file__).resolve().parents[1]
FAMS = ("I0.237", "I0.75", "D1_0.2", "V1e0.4")
N = 40
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_train_curve as ttc


def _load(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cr = _load("collapse_ref")


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("cpfn_data")
    r = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "make_evalsets.py"), str(root / "evalsets"),
         str(N), "--pool", "--families", ",".join(FAMS), "--allow-dirty"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root


def _cfg(**ev):
    return ttc._cfg(train_steps=13, **ev)


def _sparse(**more):
    return _cfg(curve_sets=["I0.75", "D1_0.2"], curve_tasks=10, curve_full_steps=[9, 12, 13],
                curve_predictions="tail", **more)  # fmt: skip


# eval.curve_full_steps ------------------------------------------------------------------------


def test_full_steps_score_every_task_and_probes_the_first_ones(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    run = Path(train(_sparse(), 0, run_dir=tmp_path / "run", device="cpu")["run_dir"])
    curve = ttc._curve(run)
    assert sorted(curve) == [3, 6, 9, 12, 13]
    for step in (3, 6, 9, 12, 13):
        for k in ("I0.75", "D1_0.2"):
            E = ttc._E(data_root, k)
            r = curve[step][f"fam_{k}"]
            n = N if step in (9, 12, 13) else 10
            assert r["n_tasks"] == n
            assert r["R_zero"] == pytest.approx(float(np.mean(E["tau"][:n] ** 2)), rel=1e-12)
    for step in (9, 12, 13):  # the tail keeps every task's prediction
        assert np.load(run / "curve" / f"pred_fam_I0.75_step{step}.npy").shape == (N,)
    assert not (run / "curve" / "pred_fam_I0.75_step6.npy").exists()


def test_without_full_steps_the_curve_rows_are_study_1s(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    run = Path(train(_cfg(curve_sets=["I0.75", "D1_0.2"], curve_tasks=10), 0,
                     run_dir=tmp_path / "run", device="cpu")["run_dir"])  # fmt: skip
    rows = [json.loads(x) for x in (run / "eval_curve.jsonl").read_text().splitlines()]
    assert all("R_zero" not in r for r in rows)
    assert {r["n_tasks"] for r in rows if "n_tasks" in r} == {10}


@pytest.mark.parametrize(
    "change, match",
    [
        ({"curve_full_steps": [9, 12, 13]}, "curve_tasks"),  # no curve_tasks
        ({"curve_tasks": 10, "curve_full_steps": [12, 13]}, "last three"),
        ({"curve_tasks": 10, "curve_full_steps": [8, 9, 12, 13]}, "curve step"),
        ({"curve_tasks": 10, "curve_full_steps": "9,12,13"}, "list"),
        ({"curve_tasks": 10, "curve_full_steps": [9, 12, 12, 13]}, "twice"),
    ],
)
def test_bad_full_steps_are_refused_before_anything_is_written(tmp_path, change, match):
    cfg = _cfg(curve_sets=["I0.75", "D1_0.2"], **change)
    with pytest.raises(ValueError, match=match):
        train(cfg, 0, run_dir=tmp_path / "run", device="cpu")
    assert not (tmp_path / "run").exists()


def test_full_steps_need_curve_sets(tmp_path):
    with pytest.raises(ValueError, match="curve_sets"):
        train(_cfg(curve_full_steps=[9, 12, 13]), 0, run_dir=tmp_path / "run", device="cpu")


def test_full_steps_may_not_change_on_a_resume():
    assert "eval.curve_full_steps" in run_meta.RESUME_FIXED


# training.grad_clip_norm ----------------------------------------------------------------------


def _toy():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    xs = torch.randn(8, 4) * 100.0
    target = torch.randn(8, 1)

    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, xs, ys):
            return self.m(xs)

    w = Wrap()
    return w, xs, target, torch.optim.Adam(w.parameters(), lr=1e-3)


def test_train_step_clips_the_global_gradient_norm():
    w, xs, target, opt = _toy()
    loss_func = torch.nn.functional.mse_loss
    _loss, _, norm = train_step(w, xs, None, target, opt, loss_func, clip=0.5)
    assert norm > 0.5  # the pre-clip norm is returned
    after = torch.sqrt(sum((p.grad**2).sum() for p in w.parameters()))
    assert float(after) == pytest.approx(0.5, rel=1e-5)


def test_train_step_without_clip_is_study_1s():
    w, xs, target, opt = _toy()
    out = train_step(w, xs, None, target, opt, torch.nn.functional.mse_loss)
    assert len(out) == 2  # (loss, output): Study 1's signature


def test_clipped_runs_log_the_norms(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    cfg = _cfg()
    cfg["training"]["grad_clip_norm"] = 1e-3  # every step is clipped
    run = Path(train(cfg, 0, run_dir=tmp_path / "run", device="cpu")["run_dir"])
    rows = [json.loads(x) for x in (run / "train_log.jsonl").read_text().splitlines()]
    assert rows and all(
        {"grad_norm_mean", "grad_norm_max", "clipped_share"} <= set(r) for r in rows
    )
    assert all(r["clipped_share"] == 1.0 for r in rows)
    plain = Path(train(_cfg(), 0, run_dir=tmp_path / "plain", device="cpu")["run_dir"])
    rows = [json.loads(x) for x in (plain / "train_log.jsonl").read_text().splitlines()]
    assert all("grad_norm_mean" not in r for r in rows)


@pytest.mark.parametrize("bad", [0, -1.0, "1.0", True])
def test_a_bad_clip_is_refused(tmp_path, bad):
    cfg = _cfg()
    cfg["training"]["grad_clip_norm"] = bad
    with pytest.raises(ValueError, match="grad_clip_norm"):
        train(cfg, 0, run_dir=tmp_path / "run", device="cpu")


# collapse_ref reads probe rows against their own R_zero ---------------------------------------


SHA = "a" * 64


def _row(step, R_net, n_tasks=60, **extra):
    return {"step": step, "evalset": "fam_S", "evalset_sha256": SHA, "n_tasks": n_tasks,
            "R_net": R_net, "R_bayes": 0.03, "ratio": R_net / 0.03, **extra}  # fmt: skip


def _ref(R0):
    return {"rule": cr.RULE, "band": cr.COLLAPSE_BAND, "first_step": cr.COLLAPSE_FIRST_STEP,
            "sets": {"fam_S": {"sha256": SHA, "n_tasks": 60, "R0": R0}}}  # fmt: skip


def test_probe_rows_are_read_against_their_own_r_zero(tmp_path):
    rd = tmp_path / "run" / "seed0"
    rd.mkdir(parents=True)
    rows = [_row(30_000, 1.5 * 1.005, n_tasks=10, R_zero=1.5),  # probe, collapsed on its tasks
            _row(32_500, 2.0, n_tasks=10, R_zero=1.5),  # probe, not collapsed on its tasks
            _row(35_000, 2.0 * 1.002, R_zero=2.0)]  # full row: the reference's R0  # fmt: skip
    (rd / "eval_curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    pts = cr.collapsed_points(rd, ["fam_S"], _ref(2.0))
    assert [(p["step"], p["R0"]) for p in pts] == [(30_000, 1.5), (35_000, 2.0)]
    assert pts[0]["n_tasks"] == 10 and pts[0]["R0_source"] == "row"
    assert pts[1]["R0_source"] == "reference"


def test_a_probe_row_without_r_zero_is_still_refused(tmp_path):
    rd = tmp_path / "run" / "seed0"
    rd.mkdir(parents=True)
    (rd / "eval_curve.jsonl").write_text(json.dumps(_row(30_000, 2.0, n_tasks=10)) + "\n")
    with pytest.raises(ValueError, match="n_tasks"):
        cr.collapsed_points(rd, ["fam_S"], _ref(2.0))


def test_a_full_row_whose_r_zero_disagrees_with_the_reference_is_refused(tmp_path):
    rd = tmp_path / "run" / "seed0"
    rd.mkdir(parents=True)
    (rd / "eval_curve.jsonl").write_text(json.dumps(_row(30_000, 2.0, R_zero=2.5)) + "\n")
    with pytest.raises(ValueError, match="R_zero"):
        cr.collapsed_points(rd, ["fam_S"], _ref(2.0))


# training.adam_beta2 (Study 2's pilot arm C3) ---------------------------------------------------


def _b1_training():
    cell = json.loads((REPO / "configs" / "b1" / "00.json").read_text())
    return cell["training"]


def test_a_b1_cell_builds_the_same_optimizer_as_before():
    tr = _b1_training()
    assert "adam_beta2" not in tr
    torch.manual_seed(0)
    m = torch.nn.Linear(3, 1)
    new = get_training_optimizer(m, tr)
    old = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=tr["learning_rate"])
    assert new.defaults == old.defaults
    assert new.defaults["betas"] == (0.9, 0.999)


def test_adam_beta2_reaches_torchs_adam():
    tr = {**_b1_training(), "adam_beta2": 0.95}
    opt = get_training_optimizer(torch.nn.Linear(3, 1), tr)
    assert opt.defaults["betas"] == (0.9, 0.95)
    assert opt.param_groups[0]["betas"] == (0.9, 0.95)


@pytest.mark.parametrize("bad", [0, 1, 1.5, -0.1, "0.95", True])
def test_a_bad_beta2_is_refused(tmp_path, bad):
    cfg = _cfg()
    cfg["training"]["adam_beta2"] = bad
    with pytest.raises(ValueError, match="adam_beta2"):
        train(cfg, 0, run_dir=tmp_path / "run", device="cpu")
    assert not (tmp_path / "run").exists()


def test_a_beta2_run_trains_and_may_not_change_on_resume(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    cfg = _cfg()
    cfg["training"]["adam_beta2"] = 0.95
    train(cfg, 0, run_dir=tmp_path / "run", device="cpu", stop_after=4)
    cfg["training"]["adam_beta2"] = 0.99
    with pytest.raises(RuntimeError, match="adam_beta2"):
        train(cfg, 0, run_dir=tmp_path / "run", device="cpu")
