"""B-spread in the isotropic K = 2 case, from exact experts (no training).

The added family j has scale 1 and its nearest parent family a is fixed (fixed novelty D_B(j, a)).
The second parent b moves away from a, either on the far side of j ("inside": j lies between a and
b) or beyond a ("outside"). For each b the script reports U_j = E_j[(f_P - f_j)^2] and
(K + 1) Delta_B(P') = E_j[pi a^2] on N tasks of j, against the spread D_B(a, b). U_(j|a) is the
single-family value that U_j tends to as b grows without bound.

Usage: python analysis/explore/b_spread_k2.py [--n 20000] [--wide]
"""

import argparse

import numpy as np

from cpfn.priors.families import (
    DesignSpec,
    FamilyPrior,
    bhattacharyya,
    family_mixture,
    isotropic,
    mix_experts,
    sample_families,
)
from cpfn.utils.rng import ANALYSIS_TAG, stream

CONFIGS = {
    0.75: {
        "inside": (1 / 0.75, 1.5, 1.78, 2.0, 2.37, 3.16),
        "outside": (0.6, 0.5, 0.42, 0.316, 0.237),
    },
    1.333: {"inside": (0.75, 0.6, 0.5, 0.42, 0.316), "outside": (1.5, 1.78, 2.0, 2.37, 3.16)},
}
# --wide: further inside points, out to spread 10.5
WIDE = {
    0.75: (4.2, 5.6, 7.5, 10.0, 17.8, 31.6, 100.0),
    1.333: (0.237, 0.178, 0.1, 0.056, 0.03, 0.01),
}


def point(sa, sb, n, sj=1.0, seed=7, design=None):
    """(U_j, its SE, (K + 1) Delta_B(P'), U_(j|a)) for the parent {a, b} and the added family j."""
    D = design or DesignSpec()
    fams = (isotropic("a", sa, D.d), isotropic("b", sb, D.d), isotropic("j", sj, D.d))
    Pp = FamilyPrior.uniform(fams, D)
    ref = family_mixture(sample_families(Pp, n, stream(ANALYSIS_TAG, seed), family=2), Pp)
    fP = mix_experts(ref["f_k"][:, :2], ref["logm"][:, :2], (0.5, 0.5))["f"]
    a = fP - ref["f_k"][:, 2]
    U_a = float(np.mean((ref["f_k"][:, 0] - ref["f_k"][:, 2]) ** 2))
    return (
        float(np.mean(a**2)),
        float(np.std(a**2) / np.sqrt(n)),
        float(np.mean(ref["pi"][:, 2] * a**2)),
        U_a,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--wide", action="store_true", help="add inside points out to spread 10.5")
    args = ap.parse_args()
    D = DesignSpec()
    for sa, sides in CONFIGS.items():
        nov = bhattacharyya(isotropic("j", 1.0, D.d), isotropic("a", sa, D.d))
        print(f"nearest parent a = {sa:g}: novelty D_B(j, a) = {nov:.3f}")
        for side, bs in sides.items():
            for sb in bs + (WIDE[sa] if args.wide and side == "inside" else ()):
                U, se, g, U_a = point(sa, sb, args.n, design=D)
                spread = bhattacharyya(isotropic("a", sa, D.d), isotropic("b", sb, D.d))
                print(f"  {side:7s} s_b={sb:5.3f} spread={spread:6.3f}  U_j={U:.5f}±{se:.5f}  "
                      f"(K+1)gain={g:.5f}  U_(j|a)={U_a:.5f}")  # fmt: skip


if __name__ == "__main__":
    main()
