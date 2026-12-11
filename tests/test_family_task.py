"""The FamilyMixture training task (pfns/tasks.py) and its stratified evaluation.

Training tasks and eval sets draw from the same sampler (families.sample_families). The tests
pin:
1. a W + S prior gives CausalLinear's batch byte for byte for the same seed and step (both
   mix levels, uniform and 95/5 weights), and the target is the noise-free mean tau t + beta'x;
2. resolved_task.json records every family's definition (name, s, w, pool index), the
   weights, the design, and the bank;
3. the two-query readout applied to the exact Bayes predictor of a family prior equals
   mix_experts' f within 1e-9;
4. a resumed run equals an uninterrupted one bit for bit;
5. bad task cells are refused;
6. the eval curve and the final evaluation on family sets are stratified over the prior's
   families (the instability diagnostic reads the curve's ratio);
7. a CPU smoke: a cell from scripts/make_b1_configs.py, a few steps on CPU, scored on family
   sets made by scripts/make_evalsets.py.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cpfn.eval.b1_design import BANK
from cpfn.pfns import readout
from cpfn.pfns import tasks as tasks_mod
from cpfn.pfns.train import train
from cpfn.priors.families import (
    DEFAULT_DESIGN,
    FamilyPrior,
    candidate_pool,
    family_experts,
    mix_experts,
    sample_families,
)
from cpfn.utils import rng as rng_streams

REPO = Path(__file__).resolve().parents[1]
FAMS = BANK  # the 20-family bank, the eval sets of 6, 7


def _cell(families=("W", "S"), **task):
    return {"setting": "family_mixture", "families": list(families), **task}


# 1. Same sampler as the earlier task ------------------------------------------------------


@pytest.mark.parametrize("weights, alpha", [("uniform", 0.5), ([0.95, 0.05], 0.05)])
@pytest.mark.parametrize("mix_level", ["task", "batch"])
def test_w_plus_s_batches_equal_causal_linear(weights, alpha, mix_level):
    fam = tasks_mod.build_task(_cell(weights=weights, mix_level=mix_level))
    old = tasks_mod.build_task(
        {"setting": "confounding", "spec": {}, "alpha": alpha, "mix_level": mix_level}
    )
    assert (fam.n_dims, fam.n_positions, fam.rng_tag) == (old.n_dims, old.n_positions, old.rng_tag)
    for step, n_points in [(0, 10), (7, 41), (3, 101)]:  # 101 = n_max + 1, the readout's query
        a = fam.sample(n_points, 32, rng_streams.stream(fam.rng_tag, 3, step))
        b = old.sample(n_points, 32, rng_streams.stream(old.rng_tag, 3, step))
        for k in ("xs", "ys", "target", "tau", "K"):
            assert a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes(), (k, step)


def test_target_is_the_noise_free_mean():
    pool = candidate_pool()
    task = tasks_mod.build_task(_cell(("S", "D1_0.2", "I0.237"), weights=[0.2, 0.3, 0.5]))
    batch = task.sample(20, 16, np.random.default_rng(4))
    prior = FamilyPrior((pool["S"], pool["D1_0.2"], pool["I0.237"]), (0.2, 0.3, 0.5))
    D = sample_families(prior, 16, np.random.default_rng(4), n=20, keep_raw=True,
                        return_params=True)  # fmt: skip
    raw = D["raw"][:, :20]
    X, T = raw[..., :5].astype(float), raw[..., 5].astype(float)
    mean = D["tau"][:, None] * T + np.einsum("bnd,bd->bn", X, D["beta"])
    np.testing.assert_array_equal(batch["target"], mean.astype(np.float32))
    np.testing.assert_array_equal(batch["K"], D["K"])
    np.testing.assert_array_equal(batch["ys"], raw[..., 6])


# 2. The resolved task ------------------------------------------------------------------


def test_resolved_task_records_the_families_weights_design_and_bank():
    pool = candidate_pool()
    bank = list(BANK)
    task = tasks_mod.build_task(_cell(("M", "S"), weights="uniform", bank=bank))
    r = json.loads(json.dumps(task.resolved()))
    assert r["setting"] == "family_mixture" and r["weights"] == [0.5, 0.5]
    assert [f["name"] for f in r["families"]] == ["M", "S"]
    names = list(pool)
    for f in r["families"] + r["bank"]:
        spec = pool[f["name"]]
        assert (
            f["s"] == spec.s
            and f["w"] == list(spec.w)
            and f["pool_index"] == names.index(f["name"])
        )
    assert [f["name"] for f in r["bank"]] == bank
    assert r["design"] == json.loads(json.dumps(DEFAULT_DESIGN.__dict__))
    assert r["rng_tag"] == rng_streams.TRAIN_TAG and r["mix_level"] == "task"
    assert r["target"] == "mean"


# 3. The readout on the exact Bayes predictor ---------------------------------------------


class BayesPredictor(torch.nn.Module):
    """The exact predictive mean of the noise-free outcome tau t + beta'x at every position,
    from the pairs before it, under a family prior (float64)."""

    def __init__(self, prior):
        super().__init__()
        self.prior = prior

    def forward(self, xs, ys):
        design = self.prior.design
        x = xs.detach().double().numpy()
        y = ys.detach().double().numpy()
        Z = np.concatenate([x[..., -1:], x[..., :-1]], axis=-1)  # [T, X], as the references
        B, L, p = Z.shape
        out = np.zeros((B, L))
        for i in range(1, L):
            stats = {
                "ZZ": np.einsum("bni,bnj->bij", Z[:, :i], Z[:, :i]),
                "ZY": np.einsum("bni,bn->bi", Z[:, :i], y[:, :i]),
                "YY": np.einsum("bn,bn->b", y[:, :i], y[:, :i]),
                "n": np.full(B, i),
            }
            _, logm = family_experts(stats, self.prior)
            pi = mix_experts(np.zeros_like(logm), logm, self.prior.weights)["pi"]
            theta = np.zeros((B, p))
            for k, fam in enumerate(self.prior.families):
                v = np.concatenate([[design.s_tau**2], fam.beta_var])
                P = stats["ZZ"] / design.sig_Y**2 + np.diag(1.0 / v)[None]
                post = np.linalg.solve(P, (stats["ZY"] / design.sig_Y**2)[..., None])[..., 0]
                theta += pi[:, k : k + 1] * post
            out[:, i] = np.einsum("bi,bi->b", theta, Z[:, i])
        return torch.from_numpy(out)


def test_readout_of_the_exact_bayes_predictor_is_mix_experts_f():
    pool = candidate_pool()
    prior = FamilyPrior((pool["S"], pool["D1_0.2"], pool["V4e1.6"]), (0.5, 0.3, 0.2))
    D = sample_families(prior, 24, np.random.default_rng(11), keep_raw=True)
    raw = torch.from_numpy(D["raw"].astype(np.float64))
    n = D["n"]
    tau_hat = readout.tau_hat(BayesPredictor(prior), raw[..., :6], raw[..., 6], n).numpy()
    r = D["raw"].astype(np.float64)  # the references on the very tokens the model saw
    Z = np.concatenate([r[..., 5:6], r[..., :5]], axis=-1)
    mask = (np.arange(r.shape[1])[None, :] < n[:, None]).astype(float)
    Zm, Ym = Z * mask[..., None], r[..., 6] * mask
    stats = {"ZZ": np.einsum("bni,bnj->bij", Zm, Zm), "ZY": np.einsum("bni,bn->bi", Zm, Ym),
             "YY": np.einsum("bn,bn->b", Ym, Ym), "n": n}  # fmt: skip
    f_k, logm = family_experts(stats, prior)
    f = mix_experts(f_k, logm, prior.weights)["f"]
    np.testing.assert_allclose(tau_hat, f, rtol=0, atol=1e-9)


# 4. Resume --------------------------------------------------------------------------------


def _cfg(train_steps=8, families=("S", "D1_0.2", "I0.237"), **extra):
    return {
        "exp": "test",
        "run_name": "unit_fam",
        "task": _cell(families, weights="uniform"),
        "model": {"n_layer": 1, "n_embd": 16, "n_head": 2},
        "training": {
            "task_budget": "online",
            "train_steps": train_steps,
            "batch_size": 8,
            "learning_rate": 1e-3,
            "save_every_steps": 4,
            "keep_every_steps": 0,
            "log_every_steps": 1,
            "curriculum": {"points": {"start": 6, "end": 12, "inc": 2, "interval": 3}},
        },
        **extra,
    }


def test_resume_is_bit_exact(tmp_path):
    cfg = _cfg()
    a, b = tmp_path / "a", tmp_path / "b"
    train(cfg, 2, run_dir=a, device="cpu")
    assert train(cfg, 2, run_dir=b, device="cpu", stop_after=5)["steps_done"] == 5
    train(cfg, 2, run_dir=b, device="cpu")
    sa, sb = torch.load(a / "state.pt"), torch.load(b / "state.pt")
    assert sa["train_step"] == sb["train_step"] == 7
    for k, v in sa["model_state_dict"].items():
        assert torch.equal(v, sb["model_state_dict"][k]), k
    for k, st in sa["optimizer_state_dict"]["state"].items():
        for name, v in st.items():
            assert torch.equal(v, sb["optimizer_state_dict"]["state"][k][name]), (k, name)
    la = [json.loads(x) for x in (a / "train_log.jsonl").read_text().splitlines()]
    lb = [json.loads(x) for x in (b / "train_log.jsonl").read_text().splitlines()]
    assert [r["loss"] for r in la] == [r["loss"] for r in lb]
    assert json.loads((a / "resolved_task.json").read_text())["setting"] == "family_mixture"


# 5. Bad cells -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cell, match",
    [
        (_cell(("S", "nope")), "unknown family"),
        (_cell(("S", "S")), "unique"),
        (_cell(()), "at least one family"),
        (_cell(("W", "S"), weights=[0.5]), "weights"),
        (_cell(("W", "S"), weights=[0.7, 0.7]), "sum to 1"),
        (_cell(("W", "S"), weights=[1.2, -0.2]), "non-negative"),
        (_cell(("W", "S"), weights="equal"), "uniform"),
        (_cell(("W", "S"), bank=["W", "M"]), "bank"),
        (_cell(("W", "S"), mix_level="step"), "mix_level"),
        (_cell(("W", "S"), target="y"), "target"),
    ],
)  # fmt: skip
def test_bad_cells_are_refused(cell, match):
    with pytest.raises(ValueError, match=match):
        tasks_mod.build_task(cell)


# 6 and 7. Stratified evaluation on family sets ----------------------------------------------


def _run(*args, env=None):
    return subprocess.run([sys.executable, *map(str, args)], check=False, capture_output=True,
                          text=True, env=env)  # fmt: skip


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    """$CPFN_DATA with family sets of 48 tasks for the bank, built by make_evalsets.py."""
    root = tmp_path_factory.mktemp("cpfn_data")
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "earlier", 48)
    assert r.returncode == 0, r.stderr
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "evalsets", 48, "--pool", "--allow-dirty",
             "--families", ",".join(FAMS), "--earlier-dir", root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root


def _fP(E, families, weights):
    names = [str(x) for x in E["pool_names"]]
    cols = [names.index(k) for k in families]
    return mix_experts(E["f"][:, cols], E["logm"][:, cols], np.asarray(weights))["f"]


def test_eval_curve_and_summary_are_stratified(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    prior = ("S", "D1_0.2")
    cfg = _cfg(train_steps=6, families=prior,
               eval={"sets": [f"fam_{k}" for k in FAMS], "risk": "stratified"})  # fmt: skip
    cfg["task"]["bank"] = list(FAMS)
    cfg["training"]["eval_every_steps"] = 3
    run_dir = Path(train(cfg, 0, run_dir=tmp_path / "run", device="cpu")["run_dir"])
    rows = [json.loads(x) for x in (run_dir / "eval_curve.jsonl").read_text().splitlines()]
    assert sorted({r["step"] for r in rows}) == [3, 6]
    for step in (3, 6):
        at = {r["evalset"]: r for r in rows if r["step"] == step}
        assert set(at) == {f"fam_{k}" for k in FAMS} | {"stratified"}
        for k in FAMS:
            E = np.load(data_root / "evalsets" / f"fam_{k}.npz")
            f = np.load(run_dir / "curve" / f"pred_fam_{k}_step{step}.npy")
            r = at[f"fam_{k}"]
            assert r["R_net"] == pytest.approx(np.mean((f - E["tau"]) ** 2), rel=1e-12)
            rb = np.mean((_fP(E, prior, [0.5, 0.5]) - E["tau"]) ** 2)
            assert r["R_bayes"] == pytest.approx(rb, rel=1e-12)
            assert r["ratio"] == pytest.approx(r["R_net"] / r["R_bayes"], rel=1e-12)
        s = at["stratified"]
        assert s["families"] == list(prior)
        for key in ("R_net", "R_bayes"):
            want = 0.5 * at["fam_S"][key] + 0.5 * at["fam_D1_0.2"][key]
            assert s[key] == pytest.approx(want, rel=1e-12)
        assert s["ratio"] == pytest.approx(s["R_net"] / s["R_bayes"], rel=1e-12)
    summ = json.loads((run_dir / "eval_summary.json").read_text())["eval"]
    for k in FAMS:
        E = np.load(data_root / "evalsets" / f"fam_{k}.npz")
        f = np.load(run_dir / f"pred_fam_{k}.npy")
        s = summ[f"fam_{k}"]
        own = E["f"][:, int(E["family_index"])]
        assert f.shape == (48,) and s["n_tasks"] == 48
        assert s["risk"] == pytest.approx(np.mean((f - E["tau"]) ** 2), rel=1e-12)
        assert s["bayes_risk"] == pytest.approx(np.mean((own - E["tau"]) ** 2), rel=1e-12)
        fP = _fP(E, prior, [0.5, 0.5])
        assert s["R_bayes_P"] == pytest.approx(np.mean((fP - E["tau"]) ** 2), rel=1e-12)
        assert s["A"] == pytest.approx(np.mean((f - fP) ** 2), rel=1e-12)
        assert np.isfinite(s["shuffle_sensitivity"])
    st = summ["stratified"]
    assert st["families"] == list(prior) and st["weights"] == [0.5, 0.5]
    assert st["R_net"] == pytest.approx(0.5 * (summ["fam_S"]["risk"] + summ["fam_D1_0.2"]["risk"]))


def test_family_run_needs_the_priors_sets_among_its_eval_sets(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    cfg = _cfg(train_steps=2, families=("S", "I0.0562"),  # I0.0562 is not in the bank
               eval={"sets": [f"fam_{k}" for k in FAMS], "risk": "stratified"})  # fmt: skip
    with pytest.raises(ValueError, match="fam_I0.0562"):
        train(cfg, 0, run_dir=tmp_path / "r", device="cpu")


def test_cpu_smoke_from_a_b1_cell(data_root, tmp_path):
    out = tmp_path / "b1"
    r = _run(REPO / "scripts" / "make_b1_configs.py", "--n-priors", 4, "--kmax", 2, "--out", out,
             "--design-log", tmp_path / "design_log.jsonl")  # fmt: skip
    assert r.returncode == 0, r.stderr
    cell = json.loads((out / "02.json").read_text())
    assert cell["task"]["setting"] == "family_mixture" and cell["task"]["bank"] == list(FAMS)
    # shrink the cell for CPU (exp b1 refuses a dirty tree; the smoke is not a B1 run)
    cell.update(exp="smoke", run_name="smoke_b1_cell",
                model={"n_layer": 1, "n_embd": 16, "n_head": 2})  # fmt: skip
    # three curve points: the trainer's curve contract needs at least three (eval.curve_sets)
    cell["training"].update(train_steps=30, keep_every_steps=0, eval_every_steps=10,
                            save_every_steps=10, batch_size=8)  # fmt: skip
    path = tmp_path / "cell.json"
    path.write_text(json.dumps(cell))
    env = {**__import__("os").environ, "CPFN_DATA": str(data_root)}
    r = _run(REPO / "scripts" / "train.py", "--config", path, "--seed", 0, "--device", "cpu",
             env=env)  # fmt: skip
    assert r.returncode == 0, r.stderr
    run_dir = data_root / "runs" / "smoke_b1_cell" / "seed0"
    summ = json.loads((run_dir / "eval_summary.json").read_text())
    assert summ["steps_done"] == 30 and np.isfinite(summ["eval"]["stratified"]["ratio"])
    resolved = json.loads((run_dir / "resolved_task.json").read_text())
    assert [f["name"] for f in resolved["families"]] == cell["task"]["families"]
    assert [f["name"] for f in resolved["bank"]] == list(FAMS)


def test_the_bank_is_the_fixed_20_family_bank():
    """20 pool families: 9 scales, 5 directions near S, 6 concentrations."""
    pool = candidate_pool()
    assert len(BANK) == len(set(BANK)) == 20 and all(k in pool for k in BANK)
    kinds = [k[0] if k[0] in "IVD" else "I" for k in BANK]
    assert (kinds.count("I"), kinds.count("V"), kinds.count("D")) == (9, 5, 6)
    assert set(BANK) == {
        "W", "I0.237", "I0.316", "M", "I0.75", "S", "I1.33", "I1.78", "I2.37",
        "V1e0.4", "V1e0.8", "V1e1.6", "V4e0.8", "V4e1.6",
        "D1_0.2", "D2_0.2", "D3_0.2", "D1_0.05", "D2_0.05", "D3_0.05",
    }  # fmt: skip
