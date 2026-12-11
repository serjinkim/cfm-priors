"""Stage a's quoted numbers, recomputed from the committed table results/b0/stage_a/table.csv.gz.
Only stage a's table is read; no B0 stage b output.

The κ bound is not checked here: this table has no κ column (see tests/test_b0_kappa.py)."""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "results" / "b0" / "stage_a" / "table.csv.gz"
_spec = importlib.util.spec_from_file_location("fig_b0", REPO / "analysis" / "fig_b0.py")
fig_b0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fig_b0)

pytestmark = pytest.mark.skipif(not TABLE.exists(), reason="stage a's committed table is absent")


@pytest.fixture(scope="module")
def status():
    return fig_b0.stage_a_status(fig_b0.read(TABLE))


def test_c2_is_negative_in_most_pairs_and_in_every_high_label_error_pair(status):
    """C2's lower bound is negative in 1,997 of 2,862 (69.8%); by label error band
    2 of 506, 467 of 828, 1,528 of 1,528."""
    c2 = status["C2_negative"]
    assert c2["all"] == [1997, 2862]
    assert c2["by_label_err"] == {
        "<0.05": [2, 506],
        "0.05-0.15": [467, 828],
        ">=0.15": [1528, 1528],
    }


def test_c1_is_nearly_tight(status):
    """rho = lemma_gain / lemma_ub has minimum 0.419 and median 0.818; lemma_ub / lemma_gain
    has median 1.223 over all pairs and 1.085 over the 1,572 point-measurable ones."""
    assert status["rho"]["min"] == pytest.approx(0.4189, abs=5e-4)
    assert status["rho"]["median"] == pytest.approx(0.8177, abs=5e-4)
    assert status["ub_over_gain_median"]["all"] == pytest.approx(1.2229, abs=5e-4)
    assert status["ub_over_gain_median"]["point_measurable"] == pytest.approx(1.0853, abs=5e-4)


def test_log_gain_is_mostly_coverage_and_rho_follows_novelty(status):
    """Cov(log Δ_B, ·)/Var(log Δ_B) is 0.916 for log U_j and 0.084 for
    log rho (log w is constant at w = 1/2); Spearman(rho, novelty) = 0.849."""
    split = status["log_gain_split"]
    assert split["log_U_j"] == pytest.approx(0.916, abs=1e-3)
    assert split["log_rho"] == pytest.approx(0.084, abs=1e-3)
    assert abs(split["log_w"]) < 1e-4
    assert status["spearman_rho_novelty"] == pytest.approx(0.849, abs=1e-3)


def test_novelty_and_separability_are_one_axis_at_k1(status):
    """Spearman of novelty with label_err, label_floor, bc_data is near -1."""
    sp = status["spearman_novelty"]
    assert sp["label_err"] == pytest.approx(-0.986, abs=1e-3)
    assert sp["label_floor"] == pytest.approx(-0.998, abs=1e-3)
    assert sp["bc_data"] == pytest.approx(-0.987, abs=1e-3)


def test_p9_holds_on_lemma_gain_and_db_pp_is_noise_near_s(status):
    """P9 read on lemma_gain: the log-log slopes of the
    four direction paths from `S` over δ ≤ 0.4 are 1.006 to 1.009 and lemma_gain/D_B is 0.0029 to
    0.0034 there; dB_Pp is negative on 10.1% of the 444 pairs with novelty below 0.05."""
    p9 = status["P9"]
    slopes = [p9[v]["slope"] for v in ("V1", "V2", "V3", "V4")]
    assert min(slopes) == pytest.approx(1.0057, abs=5e-4)
    assert max(slopes) == pytest.approx(1.0091, abs=5e-4)
    for v in ("V1", "V2", "V3", "V4"):
        ratio = [g / d for g, d in zip(p9[v]["lemma_gain"], p9[v]["novelty"])]
        assert all(0.0029 <= ratio[i] <= 0.0034 for i in p9[v]["near"])  # δ <= 0.4
        assert all(0.0023 <= x <= 0.0040 for x in ratio)  # the whole path, δ up to 1.6
    # on dB_Pp the same slopes fail: 0.56 and 0.73 on V1 and V3, none through V2's and V4's
    # negative estimates
    assert p9["V2"]["slope_dB_Pp"] is None and p9["V4"]["slope_dB_Pp"] is None
    assert p9["V1"]["slope_dB_Pp"] == pytest.approx(0.555, abs=1e-3)
    assert p9["V3"]["slope_dB_Pp"] == pytest.approx(0.731, abs=1e-3)
    # the isotropic grid's nearest point is at D_B = 0.10, outside the local regime
    assert p9["iso_down"]["slope"] == pytest.approx(1.027, abs=1e-3)
    assert p9["iso_up"]["slope"] == pytest.approx(1.391, abs=1e-3)
    near = status["near"]
    assert near["n"] == 444
    assert near["dB_Pp_negative_share"] == pytest.approx(0.101, abs=1e-3)
    assert near["lemma_gain_nonpositive"] == 0
