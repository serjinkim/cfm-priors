"""B0 figures and descriptive readings from scripts/b0_map.py's table.csv.

Usage: python analysis/fig_b0.py --stage a --table results/b0/stage_a/table.csv \
           --out outputs/b0_stage_a.pdf [--summary OUT.json]
       python analysis/fig_b0.py --stage b --table <stage_b>/table.csv.gz \
           --out outputs/b0_stage_b.pdf [--summary OUT.json]

Stage b's point table flags point_measurable (Delta_B >= 0.1 R); a table with CIs (ci.csv) has
the full measurable rule, which the figure uses when present.

Stage a: Delta_B on P' in units of R_P'(f_P') against the Bhattacharyya distance of the added
family j to S, every ordered pair, by the kind of j; the scale sweep, the same ratio over the
isotropic pairs (existing scale by added scale); and the near paths from S. Stage b: the ratio
against novelty, one panel per K; filled markers are measurable. The dashed line is 0.1, the
measurability threshold.

Stage b with --summary OUT.json also writes the descriptive Bayes-side readings P23 to P25,
whose expected signs were fixed before stage b was read. One least-squares fit over every pair
with a positive gain and novelty, for y = log((K + 1) lemma_gain) (H1's K expression, the same
estimand as (K + 1) dB_Pp) and y = log U_j:

    y = b0 + b_K K + b_N log novelty + b_D d_rel
        + [K >= 2] (b_S spread_S + b_I in_range + b_SI spread_S in_range)

d_rel = log R_Qj(f_j) - log R_P(f_P) is the signed relative difficulty: the added family's
own Bayes risk against the parent's stratified Bayes risk, read from the risk columns only
(R_Qj_fj, R_Pp_fPp), never from a gain column. in_range: j inside the coordinate-wise box of
the parent families' beta-prior variances (B-spread). P23 reads the spread slopes b_S
(outside) and b_S + b_SI (inside); P24 reads b_K, b_N and the within-K Spearman of novelty;
P25 reads b_D. These are descriptions, not tests.

Stage a with --summary OUT.json writes stage_a_status: the P9 reading on lemma_gain (the same
estimand Delta_B(P') as dB_Pp, whose tau cross term dominates near `S`), with the log-log slope
of lemma_gain against novelty_bh on each path away from `S` (the four direction paths
V<i>e<delta> over delta <= 0.4, and the isotropic grid up and down from `S`); the C2 lower
bound's negative share by label-error band; rho = lemma_gain / lemma_ub; and the split of
Var(log lemma_gain) into log w, log U_j and log rho. Descriptions of a seen table, not tests.
"""

import argparse
import csv
import gzip
import json
import math
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

# the reference palette's tokens
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#fcfcfb"
# categorical slots 1 to 3 (validated all-pairs for scatter); shape is the second encoding
KINDS = {
    "scale": ("isotropic scale (incl. W, M, S)", "#2a78d6", "o"),
    "direction": ("direction (S' family)", "#eb6834", "s"),
    "concentration": ("concentration (D family)", "#1baf7a", "^"),
}
BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
THRESHOLD = 0.1  # DELTA_B_MIN of cpfn.eval.pilot; the line is drawn, not used to decide
DIRECTION = re.compile(r"^V(\d+)e([0-9.]+)$")  # pool name V<i>e<delta>: direction i, step delta
DELTA_NEAR = 0.4  # the near end of a direction path (D_B <= 0.0104 there)
ISO_NEAR = 3  # grid points nearest the parent on each side of the isotropic path
LABEL_BANDS = (("<0.05", 0.0, 0.05), ("0.05-0.15", 0.05, 0.15), (">=0.15", 0.15, math.inf))


def read(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                r[k] = {"True": True, "False": False}.get(v, v)
    return rows


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=6, width=0.6, length=2.5)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def _ratio_axes(ax, xlabel):
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1e-3, linscale=0.5)
    ax.axhline(
        THRESHOLD, color=INK2, lw=0.8, ls=(0, (3, 2)), label="threshold Δ_B = 0.1 R_P'(f_P')"
    )
    ax.set_xlabel(xlabel, fontsize=7, color=INK)
    _style(ax)


def stage_a(rows, out):
    fig, (ax, hx, px) = plt.subplots(1, 3, figsize=(10.2, 2.7),
                                     gridspec_kw={"width_ratios": [1.3, 1, 1.1]})  # fmt: skip
    fig.patch.set_facecolor(SURFACE)
    for kind, (label, color, marker) in KINDS.items():
        sel = [r for r in rows if (r["kind_j"] if r["kind_j"] != "anchor" else "scale") == kind]
        ax.scatter([r["novelty_bh"] for r in sel], [r["dB_Pp_rel"] for r in sel], s=14,
                   c=color, marker=marker, edgecolors=SURFACE, linewidths=0.4, label=label)  # fmt: skip
    _ratio_axes(ax, "Bhattacharyya distance of j to S")
    ax.set_ylabel("Δ_B on P' / R_P'(f_P')", fontsize=7, color=INK)
    ax.set_title("every pair S = {k}, j", fontsize=7, color=INK, loc="left")
    # lower right: empty in stage a (no pair below 0); the threshold line is named here too
    ax.legend(fontsize=6, frameon=False, loc="lower right", labelcolor=INK2)

    s_of = {r["j"]: r["s_j"] for r in rows}
    iso = sorted({r["j"] for r in rows if r["kind_j"] in ("scale", "anchor")}, key=s_of.get)
    M = np.full((len(iso), len(iso)), np.nan)
    for r in rows:
        if r["S"] in iso and r["j"] in iso:
            M[iso.index(r["S"]), iso.index(r["j"])] = np.log10(max(r["dB_Pp_rel"], 1e-4))
    cmap = LinearSegmentedColormap.from_list("blue", BLUE)
    cmap.set_bad(SURFACE)
    im = hx.imshow(M, cmap=cmap, vmin=-4, vmax=max(1.0, np.nanmax(M)), origin="lower")
    ticks = [f"{s_of[k]:.2g}" for k in iso]
    hx.set_xticks(range(len(iso)), ticks, rotation=90)
    hx.set_yticks(range(len(iso)), ticks)
    hx.set_xlabel("added scale s_j", fontsize=7, color=INK)
    hx.set_ylabel("existing scale s_k", fontsize=7, color=INK)
    hx.set_title("scale sweep, log10 of the ratio", fontsize=7, color=INK, loc="left")
    hx.tick_params(colors=INK2, labelsize=5, width=0.6, length=2)
    for side in hx.spines.values():
        side.set_visible(False)
    cb = fig.colorbar(im, ax=hx, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6, colors=INK2)
    cb.outline.set_visible(False)
    _near_panel(px, near_paths(rows))
    fig.tight_layout()
    fig.savefig(out)
    return fig


def _near_panel(ax, paths):
    """P9 on lemma_gain: each path away from `S`, log-log, with a slope-1 guide."""
    color = {"iso_up": KINDS["scale"][1], "iso_down": KINDS["scale"][1]}
    marker = {"iso_up": "o", "iso_down": "v"}
    label = {"V1": "direction paths V1 to V4", "iso_up": "isotropic, s_j > 1",
             "iso_down": "isotropic, s_j < 1"}  # fmt: skip
    for name, p in paths.items():
        c = color.get(name, KINDS["direction"][1])
        ax.plot(p["novelty"], p["lemma_gain"], color=c, lw=0.6, marker=marker.get(name, "s"),
                ms=2.5, label=label.get(name))  # fmt: skip
    xs = [x for p in paths.values() for x in p["novelty"]]
    if xs:
        lo, hi = min(xs), max(xs)
        ax.plot([lo, hi], [0.003 * lo, 0.003 * hi], color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Bhattacharyya distance of j to S", fontsize=7, color=INK)
    ax.set_ylabel("lemma_gain (Δ_B on P', by (I3))", fontsize=7, color=INK)
    ax.set_title("near paths from S (dashed: slope 1)", fontsize=7, color=INK, loc="left")
    ax.legend(fontsize=6, frameon=False, loc="upper left", labelcolor=INK2)
    _style(ax)


def _slope(x, y):
    if len(x) < 2 or min(x) <= 0 or min(y) <= 0:
        return None
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def near_paths(rows, parent="S"):
    """B-near (P9, read on lemma_gain): for each path away from `parent`, the
    points (delta or s_j, novelty_bh, lemma_gain, dB_Pp) ordered by novelty, and the log-log
    slope of lemma_gain against novelty over the near end: delta <= DELTA_NEAR on the direction
    paths V<i>, the ISO_NEAR grid points nearest the parent on the isotropic paths up and down.
    slope_dB_Pp is the same slope on dB_Pp, None when a near estimate is not positive."""
    s_of = {r["j"]: float(r["s_j"]) for r in rows}
    s0 = s_of.get(parent, 1.0)
    groups = {}
    for r in rows:
        if r["S"] != parent:
            continue
        m = DIRECTION.match(r["j"])
        if m:
            groups.setdefault(f"V{m.group(1)}", []).append((float(m.group(2)), r))
        elif r["kind_j"] in ("scale", "anchor"):
            key = "iso_up" if float(r["s_j"]) > s0 else "iso_down"
            groups.setdefault(key, []).append((float(r["s_j"]), r))
    out = {}
    for name in sorted(groups, key=lambda k: (k.startswith("iso"), k)):
        pts = sorted(groups[name], key=lambda t: float(t[1]["novelty_bh"]))
        if name.startswith("iso"):
            near = list(range(min(ISO_NEAR, len(pts))))
        else:
            near = [i for i, (d, _) in enumerate(pts) if d <= DELTA_NEAR]
        nov = [float(r["novelty_bh"]) for _, r in pts]
        gain = [float(r["lemma_gain"]) for _, r in pts]
        dB = [float(r["dB_Pp"]) for _, r in pts]
        p = {"s_j" if name.startswith("iso") else "delta": [d for d, _ in pts],
             "novelty": nov, "lemma_gain": gain, "dB_Pp": dB, "near": near,
             "slope": _slope([nov[i] for i in near], [gain[i] for i in near]),
             "slope_dB_Pp": _slope([nov[i] for i in near], [dB[i] for i in near]),
             "dB_Pp_negative": sum(1 for x in dB if x < 0)}  # fmt: skip
        out[name] = p
    return out


def _share(y, x):
    return float(np.cov(y, x)[0, 1] / np.var(y, ddof=1))


def stage_a_status(rows):
    """The stage a readings: C2's negative share overall and by label-error band,
    rho = lemma_gain / lemma_ub (the share of the C1 cap the gain realizes),
    lemma_ub / lemma_gain, Cov(log gain, .)/Var(log gain) for
    log w = log(lemma_ub / U_j), log U_j and log rho (they sum to 1), Spearman of rho and of the
    separability columns with novelty, the near pairs (novelty < 0.05), and P9's paths."""
    col = {k: np.array([float(r[k]) for r in rows]) for k in
           ("lemma_gain", "lemma_ub", "lemma_lb", "U_j", "label_err", "novelty_bh")}  # fmt: skip
    meas = np.array([bool(r["point_measurable"]) for r in rows])
    neg = col["lemma_lb"] < 0
    err = col["label_err"]
    bands = {}
    for name, lo, hi in LABEL_BANDS:
        sel = (err >= lo) & (err < hi)
        bands[name] = [int(neg[sel].sum()), int(sel.sum())]
    g, ub, U = col["lemma_gain"], col["lemma_ub"], col["U_j"]
    rho = g / ub
    lg = np.log(g)
    nov = col["novelty_bh"]
    near = nov < 0.05
    dB = np.array([float(r["dB_Pp"]) for r in rows])
    return {
        "source": "B0 stage a point table; descriptions of a seen table",
        "n_pairs": len(rows),
        "C2_negative": {"all": [int(neg.sum()), len(rows)], "by_label_err": bands},
        "rho": {"min": float(rho.min()), "median": float(np.median(rho)), "max": float(rho.max())},
        "ub_over_gain_median": {
            "all": float(np.median(ub / g)),
            "point_measurable": float(np.median(ub[meas] / g[meas])) if meas.any() else None,
        },
        "log_gain_split": {
            "log_w": _share(lg, np.log(ub / U)),
            "log_U_j": _share(lg, np.log(U)),
            "log_rho": _share(lg, np.log(rho)),
        },
        "spearman_rho_novelty": float(spearmanr(rho, nov)[0]),
        "spearman_novelty": {
            k: float(spearmanr(nov, [float(r[k]) for r in rows])[0])
            for k in ("label_err", "label_floor", "bc_data")
        },
        "near": {
            "n": int(near.sum()),
            "dB_Pp_negative_share": float((dB[near] < 0).mean()) if near.any() else None,
            "lemma_gain_nonpositive": int((g[near] <= 0).sum()),
        },
        "P9": near_paths(rows),
    }


def counts_by_K(rows):
    """Pairs and measurable pairs per K, by the table's measurable column (`measurable` when it
    has one, else `point_measurable`): [(K, n, m, flag)]. The one count, used by stage_b's panel
    titles and by analysis/report/b0.py's table."""
    flag = "measurable" if "measurable" in rows[0] else "point_measurable"
    out = []
    for K in sorted({int(r["K"]) for r in rows}):
        sel = [r for r in rows if int(r["K"]) == K]
        out.append((K, len(sel), sum(1 for r in sel if bool(r[flag])), flag))
    return out


def stage_b(rows, out):
    counts = counts_by_K(rows)
    Ks = [K for K, _, _, _ in counts]
    # at most three panels a row (six in one row overlap the titles at the real counts); an
    # empty grid cell is removed, so there is one axis per K
    ncols = min(3, len(Ks))
    nrows = math.ceil(len(Ks) / ncols)
    fig, grid = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.1 * nrows + 0.35), sharex=True,
                             sharey=True, squeeze=False)  # fmt: skip
    fig.patch.set_facecolor(SURFACE)
    cells = list(grid.flat)
    for ax in cells[len(Ks) :]:
        fig.delaxes(ax)
    axes = cells[: len(Ks)]
    color = KINDS["scale"][1]
    flag = counts[0][3]
    many = len(rows) > 5000  # the |S| <= 6 point table: small, rasterized markers
    for i, (ax, (K, n, m, _)) in enumerate(zip(axes, counts)):
        for meas, face, label in ((True, color, "measurable"), (False, SURFACE, "not")):
            sel = [r for r in rows if int(r["K"]) == K and bool(r[flag]) == meas]
            ax.scatter([r["novelty_bh"] for r in sel], [r["dB_Pp_rel"] for r in sel],
                       s=2 if many else 14, facecolors=face, edgecolors=color,
                       linewidths=0.3 if many else 0.6, label=label, rasterized=many)  # fmt: skip
        _ratio_axes(ax, "novelty of j")
        if i + ncols < len(Ks):  # a panel below shows the shared x axis
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
        if i % ncols == 0:
            ax.set_ylabel("Δ_B on P' / R_P'(f_P')", fontsize=7, color=INK)
        ax.set_title(f"K = {K}: {m} of {n} measurable", fontsize=7, color=INK, loc="left")
    # one legend below the panels (the markers and the threshold line), off every panel's data
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, frameon=False, loc="lower center", ncol=3,
               labelcolor=INK2)  # fmt: skip
    fig.tight_layout(rect=(0, 0.35 / (2.1 * nrows + 0.35), 1, 1))
    fig.savefig(out)
    return fig


# Descriptive readings (P23 to P25) ----------------------------------------------------------


def in_range(S, j, pool):
    """Whether j lies in the coordinate-wise box spanned by the beta-prior variances of S's
    families (B-spread). Isotropic: min s_k <= s_j <= max s_k. At K = 1 the
    box is a point."""
    V = np.array([pool[k].beta_var for k in S])
    v = np.asarray(pool[j].beta_var)
    tol = 1e-12 * np.abs(V).max()
    return bool(np.all(v >= V.min(axis=0) - tol) and np.all(v <= V.max(axis=0) + tol))


def parent_risks(rows):
    """R_P(f_P) of every prior the table names, keyed by frozenset of families: a single
    family's from R_Qj_fj (its own set), a larger prior's from R_Pp_fPp of a row whose P' it
    is. Risk columns only."""
    out = {}
    for r in rows:
        S = r["S"].split("+")
        out.setdefault(frozenset([r["j"]]), float(r["R_Qj_fj"]))
        out.setdefault(frozenset(S) | {r["j"]}, float(r["R_Pp_fPp"]))
    return out


def derived(rows, pool):
    """Copies of the rows with gain_k1 = (K + 1) lemma_gain, dB_k1 = (K + 1) dB_Pp, d_rel
    (nan when the table gives no parent risk), and in_range."""
    risk = parent_risks(rows)
    out = []
    for r in rows:
        S = r["S"].split("+")
        K = int(r["K"])
        parent = risk.get(frozenset(S))
        d = math.log(float(r["R_Qj_fj"])) - math.log(parent) if parent else math.nan
        out.append({**r, "gain_k1": (K + 1) * float(r["lemma_gain"]),
                    "dB_k1": (K + 1) * float(r["dB_Pp"]), "d_rel": d,
                    "in_range": in_range(S, r["j"], pool)})  # fmt: skip
    return out


def _fit(cols, y):
    names = list(cols)
    X = np.column_stack([np.ones(len(y))] + [cols[k] for k in names])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return dict(zip(["const", *names], map(float, b)))


def descriptive(rows, pool):
    """The registered descriptive readings P23 to P25 (module docstring)."""
    rows = derived(rows, pool)
    ok = [r for r in rows if r["gain_k1"] > 0 and r["novelty_bh"] > 0 and r["U_j"] > 0
          and math.isfinite(r["d_rel"])]  # fmt: skip
    K = np.array([float(r["K"]) for r in ok])
    many_K = len(set(K)) > 1
    big = (K >= 2).astype(float)
    sp = np.array([r["spread_S_bh"] for r in ok]) * big
    inside = np.array([float(r["in_range"]) for r in ok]) * big
    cols = {"log_novelty": np.log([r["novelty_bh"] for r in ok]),
            "d_rel": np.array([r["d_rel"] for r in ok])}  # fmt: skip
    if many_K:
        cols["K"] = K
    if big.any():
        cols.update(spread=sp, in_range=inside, spread_x_in=sp * inside)
    fit = {
        "log_gain_k1": _fit(cols, np.log([r["gain_k1"] for r in ok])),
        "log_U_j": _fit(cols, np.log([r["U_j"] for r in ok])),
    }
    p23 = None
    if big.any():
        p23 = {y: {"spread_slope_out": f["spread"], "spread_slope_in": f["spread"] + f["spread_x_in"]}
               for y, f in fit.items()}  # fmt: skip
        p23.update(n_in=int(inside.sum()), n_out=int(big.sum() - inside.sum()))
    by_K = {}
    for k in sorted(set(K)):
        sel = [r for r in ok if float(r["K"]) == k]
        rho = spearmanr([r["novelty_bh"] for r in sel], [r["gain_k1"] for r in sel])[0]
        by_K[str(int(k))] = {"n": len(sel), "spearman_log_novelty": float(rho),
                             "median_gain_k1": float(np.median([r["gain_k1"] for r in sel]))}  # fmt: skip
    g = fit["log_gain_k1"]
    return {
        "registered": "predictions P23 to P25 (written before B0 stage b was read); descriptive",
        "fit": fit,
        "P23": p23,
        "P24": {
            "K": g.get("K"),
            "log_novelty": g["log_novelty"],
            "by_K": by_K,
            "excluded": len(rows) - len(ok),
        },
        "P25": {"d_rel": g["d_rel"]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["a", "b"], required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", help="write the readings to this JSON: stage a, the status "
                    "readings (P9, C2, rho); stage b, P23 to P25")  # fmt: skip
    args = ap.parse_args()
    rows = read(args.table)
    (stage_a if args.stage == "a" else stage_b)(rows, args.out)
    print("wrote", args.out)
    if args.summary:
        if args.stage == "a":
            summary = stage_a_status(rows)
        else:
            from cpfn.priors.families import candidate_pool

            summary = descriptive(rows, candidate_pool())
        with open(args.summary, "w") as f:
            json.dump(summary, f, indent=1)
        print("wrote", args.summary)


if __name__ == "__main__":
    main()
