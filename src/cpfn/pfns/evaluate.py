"""Decomposition and diagnostics of saved predictions against an eval set's stored exact
references (NumPy only). Predictions come from cpfn.pfns.readout.predict_evalset, the
two-query tau_hat readout."""

import numpy as np

from cpfn import decompose
from cpfn.priors.families import mix_experts


def summarize(path, f, alpha):
    """Decomposition on this evaluation set for a network trained on P_alpha, plus diagnostics."""
    E = np.load(path)
    key = f"{alpha:g}"
    fP = E[f"fP_{key}"]
    fG = E[f"fG_{key}"]
    fQ = E["fQ"]
    tau = E["tau"]
    r = decompose.decomposition(f, fP, fQ, tau)
    out = {
        "risk": r["risk"][0],
        "bayes_risk": r["bayes_risk"][0],
        "M": r["M"][0],
        "A": r["A"][0],
        "I": r["I"][0],
        "M_norm": r["normalized"]["M"],
        "A_norm": r["normalized"]["A"],
        "I_norm": r["normalized"]["I"],
        "orth_ok": bool(r["orth_ok"]),
    }
    if "fgrid" in E:
        out["s_hat"] = decompose.effective_adjustment(f, E["fgrid"], E["sgrid"])
    den = np.mean((fG - fP) ** 2)
    out["Gamma_on_Q"] = (
        float(1 - np.mean((f - fP) ** 2) / den) if den >= 0.1 * r["bayes_risk"][0] else None
    )
    if "f0" in E and f"logodds_{key}" in E:
        c, wh, wb, cnt = decompose.projected_gate_curve(
            f, E["f0"], E["f1"], E[f"logodds_{key}"], np.linspace(-8, 8, 17)
        )
        out["gate_curve"] = {
            "centres": c.tolist(),
            "w_hat": wh.tolist(),
            "w_exact": wb.tolist(),
            "counts": cnt.tolist(),
        }
    return out


# Family sets: the training prior's Bayes estimator from the set's stored experts ------------


def family_reference(E, families, weights):
    """f_P on a family set (cpfn.priors.family_sets): the Bayes estimator of the prior over
    `families` with `weights`, from the set's experts f and log marginals logm of every pool
    family."""
    names = [str(x) for x in E["pool_names"]]
    cols = [names.index(k) for k in families]
    w = np.asarray(weights, dtype=float)
    return mix_experts(E["f"][:, cols], E["logm"][:, cols], w)["f"]


def summarize_family(E, f, families, weights):
    """On family k's set, for a network trained on the prior (families, weights): its risk,
    R_k(f_P) and the ratio to it, and the decomposition with f_Q = f_k (the set's own
    family expert), so BR = R_k(f_k) and M = E_k(f_P - f_k)^2."""
    tau = E["tau"]
    fP = family_reference(E, families, weights)
    fQ = E["f"][:, int(E["family_index"])]
    r = decompose.decomposition(f, fP, fQ, tau)
    R_P = float(np.mean((fP - tau) ** 2))
    return {
        "risk": r["risk"][0],
        "R_bayes_P": R_P,
        "ratio_P": r["risk"][0] / R_P,
        "bayes_risk": r["bayes_risk"][0],
        "M": r["M"][0],
        "A": r["A"][0],
        "I": r["I"][0],
        "M_norm": r["normalized"]["M"],
        "A_norm": r["normalized"]["A"],
        "I_norm": r["normalized"]["I"],
        "orth_ok": bool(r["orth_ok"]),
    }


def stratified(per_set, families, weights, net, bayes):
    """The stratified risks R_P = sum_k alpha_k R_k over the prior's families' sets,
    from per_set[f"fam_{k}"][net] and [bayes]."""
    r_net = float(sum(w * per_set[f"fam_{k}"][net] for k, w in zip(families, weights)))
    r_bayes = float(sum(w * per_set[f"fam_{k}"][bayes] for k, w in zip(families, weights)))
    return {"families": list(families), "weights": list(weights), "R_net": r_net,
            "R_bayes": r_bayes, "ratio": r_net / r_bayes}  # fmt: skip
