"""Figure 1: B0's exact Bayes map with the design pairs on top.

Background: stage b's 875,900 (S, j) pairs binned on log novelty (x) x d_rel (y); each bin is
coloured by the median exact Bayes relative gain on P', Delta_B(P') / R(f_P') (dB_Pp / R_Pp_fPp),
on a log colour scale in a neutral grey ramp (bins with fewer than min_n pairs left blank; the
median is order-preserving, so the colour is also the median of log Delta_B / R wherever that
median is positive). One panel pooled over K; small multiples by K for the appendix.

Points: B1's 45 design pairs at their registered covariates, coloured on a diverging blue-grey-red
scale centred at 0 by the network quantity on P' from results/b1/summary/pairs.csv (the
registered seed-mean pair values, read here descriptively): primary the gap
(Delta_N - Delta_B) / R(f_P'), variant Delta_N / R(f_P'). Marker shape is K; the 31 near pairs of
H2 (prior_summary.json confirmatory.h2.near_pairs) carry an outer ring.

Outputs (out folder): fig1_b0_map_b1.pdf (column width), fig1_b0_map_b1_dN.pdf (the Delta_N
variant), fig1_b0_map_b1_talk.pdf and .png (16:9, gap and Delta_N side by side),
fig1_b0_map_b1_byK.pdf (appendix), fig1_bins.csv (every populated bin, pooled and by K),
fig1_points.csv (the 45 points) and fig1_captions.json. Styling: fig_b0's tokens through
analysis/report/tables.style() and rc().

--study s2 draws Study 2's 18 pairs instead of B1's. --study s2b draws Study 2's 18 pairs
(registered values) and Study 2b's far pairs from scripts/s2b_summary.py's s2b_summary.json
(main.per_pair, block s2b; pre-specified exploratory, not registered), the latter with a dashed
square outline.

Usage: python analysis/explore/fig1.py [--table PATH] [--out DIR] [--study b1|s2|s2b]
[--allow-dirty]
(analysis/explore/b0.py's full run also calls make() so that B0's manifest lists the files.)
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "analysis") not in sys.path:
    sys.path.insert(0, str(REPO / "analysis"))

PAIRS = REPO / "results" / "b1" / "summary" / "pairs.csv"
PRIOR_SUMMARY = REPO / "results" / "b1" / "summary" / "prior_summary.json"
GREY = ["#f3f2ef", "#d9d7d2", "#b9b6af", "#97948d", "#75726c", "#52514e", "#353431"]
DIVERGING = ["#1757ac", "#519ced", "#efefef", "#f08788", "#c42f30"]  # blue - grey - red
MARKERS = {1: "o", 2: "s", 3: "^", 4: "D", 5: "v", 6: "P"}
CAPTION = (
    "[descriptive] Figure 1. Exact Bayes map of B0 stage b: the 875,900 (S, j) pairs binned on "
    "log novelty x d_rel, each bin coloured (grey, log scale) by the median exact relative gain "
    "Delta_B(P')/R(f_P'); bins with fewer than {min_n} pairs blank. Points: {points}, "
    "coloured on a diverging scale centred at 0 by {what} on P' (seed mean of the {seeds} "
    "seeds); shape = K; ringed = the {n_near} near additions. {status}"
)
STATUS = "The points are registered pair estimates ({src}), shown here descriptively."
# whose pairs the points are (the report's map shows Study 2's 18 pairs; Study 1's 45 stay the
# default and keep their file names)
STUDIES = {
    "b1": {
        "points": "B1's {n} design pairs",
        "seeds": "four",
        "short": "B1 design pairs",
        "src": "results/b1/summary/pairs.csv",
        "prefix": "fig1",
    },
    "s2": {
        "points": "Study 2's {n} pairs",
        "seeds": "eight",
        "short": "Study 2 pairs",
        "src": "results/s2/summary/pairs.csv",
        "prefix": "fig1_s2",
    },
    "s2b": {
        "points": "{n2} main-experiment additions and {nb} far-addition extensions",
        "seeds": "eight",
        "short": "near and far additions",
        "src": "results/s2/summary/pairs.csv and results/s2b/summary/s2b_summary.json",
        "prefix": "fig1_s2b",
        "status": "The main-experiment points are confirmatory pair estimates; the {nb} far "
        "additions (dashed square outline) were specified before their networks were trained "
        "and are shown descriptively.",
    },
}
WHAT = {"gap": "the network-minus-Bayes gap (Delta_N - Delta_B)/R(f_P')",
        "dN": "the network gain Delta_N/R(f_P')"}  # fmt: skip
LABEL = {"gap": r"$(\Delta_N-\Delta_B)/R(f_{P'})$ on $P'$", "dN": r"$\Delta_N/R(f_{P'})$ on $P'$"}
KEY = {"gap": "gap_over_unit", "dN": "dN_over_unit"}
LINTHRESH = 0.1  # H2's margin in R units: the point scale is linear inside it, log outside


# ---------------------------------------------------------------------------------------------
# Data


def ratio(T):
    return np.asarray(T["dB_Pp"], float) / np.asarray(T["R_Pp_fPp"], float)


def bin_map(T, edges, min_n=5):
    """Populated bins (n >= min_n) of the log novelty x d_rel grid, pooled ("all") and per K:
    {K, ix, iy, x_lo, x_hi, y_lo, y_hi, n, n_nonpositive, median_ratio, median_log10}. Bins are
    [lo, hi), the last one closed; pairs outside the edges are left out."""
    xe, ye = (np.asarray(e, float) for e in edges)
    x, y = np.asarray(T["log_novelty"], float), np.asarray(T["d_rel"], float)
    r = ratio(T)
    inside = (x >= xe[0]) & (x <= xe[-1]) & (y >= ye[0]) & (y <= ye[-1]) & np.isfinite(r)
    ix = np.clip(np.searchsorted(xe, x, side="right") - 1, 0, len(xe) - 2)
    iy = np.clip(np.searchsorted(ye, y, side="right") - 1, 0, len(ye) - 2)
    cell = ix * (len(ye) - 1) + iy
    K = np.asarray(T["K"]).astype(int)
    rows = []
    for k in ["all", *sorted({int(v) for v in np.unique(K)})]:
        s = inside if k == "all" else inside & (K == k)
        idx = np.flatnonzero(s)
        order = idx[np.argsort(cell[idx], kind="stable")]
        cs = cell[order]
        cuts = np.flatnonzero(np.diff(cs)) + 1
        for grp in np.split(order, cuts):
            if len(grp) < min_n:
                continue
            c = int(cell[grp[0]])
            a, b = divmod(c, len(ye) - 1)
            v = r[grp]
            med = float(np.median(v))
            rows.append({"K": k, "ix": a, "iy": b, "x_lo": float(xe[a]), "x_hi": float(xe[a + 1]),
                         "y_lo": float(ye[b]), "y_hi": float(ye[b + 1]), "n": len(grp),
                         "n_nonpositive": int((v <= 0).sum()), "median_ratio": med,
                         "median_log10": math.log10(med) if med > 0 else None})  # fmt: skip
    return rows


def grid(rows, edges, K="all"):
    """(nx, ny) array of the bins' median ratio for one K (NaN where blank)."""
    M = np.full((len(edges[0]) - 1, len(edges[1]) - 1), np.nan)
    for r in rows:
        if r["K"] == K:
            M[r["ix"], r["iy"]] = r["median_ratio"]
    return M


def design_points(pairs=PAIRS, prior_summary=PRIOR_SUMMARY):
    """B1's 45 design pairs on P' (pairs.csv, measure Pp) with the near flag of H2."""
    near = json.loads(Path(prior_summary).read_text())["confirmatory"]["h2"]["near_pairs"]
    near = {tuple(x) for x in near}
    out = []
    with open(pairs, newline="") as f:
        for r in csv.DictReader(f):
            if r["measure"] != "Pp":
                continue
            u = float(r["unit"])
            out.append({"S": r["S"], "j": r["j"], "K": int(r["K"]),
                        "log_novelty": float(r["log_novelty"]), "d_rel": float(r["d_rel"]),
                        "gap_over_unit": float(r["gap_over_unit"]),
                        "dN_over_unit": float(r["delta_N"]) / u,
                        "dB_over_unit": float(r["delta_B"]) / u,
                        "near": (r["S"], r["j"]) in near})  # fmt: skip
    return out


def s2b_points(summary):
    """Study 2b's far pairs on P' from s2b_summary.json (main.per_pair, block s2b): seed means of
    the seeds used, covariates from the pair's features (prior_exp.pair_features, as Study 2's)."""
    out = []
    for r in json.loads(Path(summary).read_text())["main"]["per_pair"]:
        if r["block"] != "s2b":
            continue
        if r["near"]:
            raise ValueError(f"{r['S']} + {r['j']}: a Study 2b pair marked near (2b is far pairs)")
        m, f = r["measures"]["Pp"], r["features"]
        out.append({"S": r["S"], "j": r["j"], "K": int(r["K"]),
                    "log_novelty": float(f["log_novelty"]), "d_rel": float(f["d_rel"]),
                    "gap_over_unit": float(m["gap_over_unit"]["point"]),
                    "dN_over_unit": float(m["delta_N_over_unit"]["point"]),
                    "dB_over_unit": float(m["delta_B_over_unit"]),
                    "near": False, "block": "s2b"})  # fmt: skip
    return out


def default_edges(T, points, nbins=36):
    """Edges over the population's 0.5% to 99.5% range, widened to hold every design point."""
    pts = np.array([[p["log_novelty"], p["d_rel"]] for p in points])
    out = []
    for c, col in enumerate(("log_novelty", "d_rel")):
        v = np.asarray(T[col], float)
        lo, hi = np.quantile(v[np.isfinite(v)], [0.005, 0.995])
        lo, hi = min(lo, pts[:, c].min()), max(hi, pts[:, c].max())
        pad = 0.02 * (hi - lo)
        out.append(np.linspace(lo - pad, hi + pad, nbins + 1))
    return tuple(out)


# ---------------------------------------------------------------------------------------------
# Drawing


def _style():
    from explore import common as cm

    tables = cm._report_tables()
    fb, _cats = tables.style()
    return fb, tables.rc()


def _draw(ax, M, edges, points, key, *, norm_map, norm_pts, fb, msize=22, ring=46, show_k=True):
    from matplotlib.colors import LinearSegmentedColormap

    grey = LinearSegmentedColormap.from_list("grey", GREY).with_extremes(bad=fb.SURFACE)
    im = ax.pcolormesh(edges[0], edges[1], np.ma.masked_invalid(np.where(M > 0, M, np.nan)).T,
                       cmap=grey, norm=norm_map, shading="flat", rasterized=True)  # fmt: skip
    div = LinearSegmentedColormap.from_list("div", DIVERGING)
    sc = None
    for k, mk in MARKERS.items():
        pk = [p for p in points if p["K"] == k]
        if not pk:
            continue
        xs = [p["log_novelty"] for p in pk]
        ys = [p["d_rel"] for p in pk]
        nr = [p for p in pk if p["near"]]
        fb2 = [p for p in pk if p.get("block") == "s2b"]
        if fb2:
            ax.scatter([p["log_novelty"] for p in fb2], [p["d_rel"] for p in fb2], s=ring * 3.4,
                       marker="s", facecolors="none", edgecolors=fb.INK, linewidths=0.7,
                       linestyles="--", zorder=3)  # fmt: skip
        if nr:
            ax.scatter([p["log_novelty"] for p in nr], [p["d_rel"] for p in nr], s=ring * 3.4,
                       marker="o", facecolors="none", edgecolors=fb.INK, linewidths=0.7,
                       zorder=3)  # fmt: skip
        sc = ax.scatter(xs, ys, c=[p[KEY[key]] for p in pk], cmap=div, norm=norm_pts, s=msize,
                        marker=mk, edgecolors=fb.INK, linewidths=0.5, zorder=4)  # fmt: skip
    ax.set_xlabel("log novelty (Bhattacharyya distance of j to its nearest family in S)")
    ax.set_ylabel(r"$d_{\mathrm{rel}} = \log R(f_j) - \log R(f_P)$")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(edges[0][0], edges[0][-1])
    ax.set_ylim(edges[1][0], edges[1][-1])
    return im, sc


def _legend(ax, fb, loc="upper left", fontsize=None, ks=MARKERS, outside=False, s2b=False):
    from matplotlib.lines import Line2D

    h = [Line2D([], [], ls="", marker=m, mfc="#ffffff", mec=fb.INK, mew=0.6, ms=4.5,
                label=f"K = {k}") for k, m in MARKERS.items() if k in ks]  # fmt: skip
    h.append(Line2D([], [], ls="", marker="o", mfc="none", mec=fb.INK, mew=0.8, ms=8,
                    label="near addition"))  # fmt: skip
    if s2b:  # a dashed outline, as drawn (a Line2D marker would be solid)
        h.append(ax.scatter([], [], marker="s", s=48, facecolors="none", edgecolors=fb.INK,
                            linewidths=0.8, linestyles="--",
                            label="far addition"))  # fmt: skip
    kw = (
        {"bbox_to_anchor": (0.0, 1.02), "ncol": 4, "frameon": False}
        if outside
        else {"ncol": 1, "frameon": True, "framealpha": 0.9, "edgecolor": fb.GRID}
    )
    ax.legend(handles=h, loc=loc, fontsize=fontsize, handletextpad=0.3, borderpad=0.4,
              labelspacing=0.3, columnspacing=0.8, borderaxespad=0.0, **kw)  # fmt: skip


def _sym_ticks(cb, norm):
    t = [v for v in (-10, -1, -0.1, 0, 0.1, 1, 10) if norm.vmin <= v <= norm.vmax]
    cb.set_ticks(t)
    cb.set_ticklabels([f"{v:g}" for v in t])


def _norms(rows, points):
    from matplotlib.colors import LogNorm, SymLogNorm

    med = np.array([r["median_ratio"] for r in rows if r["median_ratio"] > 0])
    norm_map = LogNorm(vmin=float(np.quantile(med, 0.02)), vmax=float(med.max()), clip=True)
    # symmetric log scale centred at 0: linear inside +-0.1 (H2's margin), one shared range
    lim = max(abs(p[KEY[k]]) for p in points for k in KEY)
    pts = {key: SymLogNorm(linthresh=LINTHRESH, linscale=0.6, vmin=-lim, vmax=lim, base=10)
           for key in KEY}  # fmt: skip
    return norm_map, pts


def make(T, out, *, nbins=36, min_n=5, points=None, study="b1"):
    """Writes the figures, the per-bin and per-point tables and the captions into `out`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fb, rc = _style()
    points = points if points is not None else design_points()
    st = STUDIES[study]
    n_near = sum(p["near"] for p in points)
    nb = sum(p.get("block") == "s2b" for p in points)
    has_b = nb > 0
    cnt = {"n": len(points), "n2": len(points) - nb, "nb": nb}
    fmt = {"points": st["points"].format(**cnt), "seeds": st["seeds"], "n_near": n_near,
           "src": st["src"]}  # fmt: skip
    fmt["status"] = st.get("status", STATUS).format(**cnt, src=st["src"])
    pre = st["prefix"]
    edges = default_edges(T, points, nbins)
    rows = bin_map(T, edges, min_n=min_n)
    norm_map, norm_pts = _norms(rows, points)
    M = grid(rows, edges)
    caps = {}
    with plt.rc_context(rc):
        # column width, primary (gap) and variant (Delta_N)
        for key, name in (
            ("gap", f"fig1_b0_map_{study}.pdf"),
            ("dN", f"fig1_b0_map_{study}_dN.pdf"),
        ):
            fig = plt.figure(figsize=(3.45, 3.9))
            ax = fig.add_axes([0.15, 0.27, 0.66, 0.58])
            cax_m = fig.add_axes([0.84, 0.27, 0.025, 0.58])
            cax_p = fig.add_axes([0.15, 0.095, 0.66, 0.022])
            im, sc = _draw(ax, M, edges, points, key, norm_map=norm_map, norm_pts=norm_pts[key],
                           fb=fb, msize=20, ring=20)  # fmt: skip
            ax.xaxis.label.set_text("log novelty")
            cb = fig.colorbar(im, cax=cax_m)
            cb.set_label(r"median $\Delta_B(P')/R(f_{P'})$ per bin (exact Bayes)", fontsize=6)
            cb.ax.tick_params(labelsize=6)
            cp = fig.colorbar(sc, cax=cax_p, orientation="horizontal")
            _sym_ticks(cp, sc.norm)
            cp.set_label(LABEL[key] + ", " + st["short"], fontsize=6)
            cp.ax.tick_params(labelsize=6)
            _legend(ax, fb, fontsize=5.5, loc="lower left", outside=True, s2b=has_b)
            fig.savefig(out / name)
            plt.close(fig)
            caps[name] = CAPTION.format(min_n=min_n, what=WHAT[key], **fmt) + (
                " The point colour scale is symmetric log, linear within +-0.1 R(f_P') (the "
                "margin); values are in fig1_points.csv."
            )
        # 16:9 talk version: gap and Delta_N side by side
        with plt.rc_context({"font.size": 11}):
            fig = plt.figure(figsize=(13.333, 7.5))
            axes = [fig.add_axes([0.06, 0.24, 0.38, 0.66]), fig.add_axes([0.53, 0.24, 0.38, 0.66])]
            cax_m = fig.add_axes([0.93, 0.24, 0.012, 0.66])
            for i, (ax, key) in enumerate(zip(axes, ("gap", "dN"))):
                im, sc = _draw(ax, M, edges, points, key, norm_map=norm_map,
                               norm_pts=norm_pts[key], fb=fb, msize=70, ring=70)  # fmt: skip
                ax.set_title(("Network minus Bayes" if key == "gap" else "Network gain")
                             + " on the exact Bayes map", fontsize=13, loc="left")  # fmt: skip
                cax = fig.add_axes([0.06 + 0.47 * i, 0.09, 0.38, 0.02])
                cp = fig.colorbar(sc, cax=cax, orientation="horizontal")
                _sym_ticks(cp, sc.norm)
                cp.set_label(LABEL[key] + ", " + st["short"] + " (seed mean)")
                if i == 0:
                    _legend(ax, fb, fontsize=10, s2b=has_b)
            cb = fig.colorbar(im, cax=cax_m)
            cb.set_label(r"median $\Delta_B(P')/R(f_{P'})$ per bin")
            for suf in ("pdf", "png"):
                fig.savefig(out / f"fig1_b0_map_{study}_talk.{suf}", dpi=150)
            plt.close(fig)
        both = WHAT["gap"] + " (left) and " + WHAT["dN"] + " (right)"
        talk = CAPTION.format(min_n=min_n, what=both, **fmt) + " 16:9 version for slides."
        caps[f"fig1_b0_map_{study}_talk.pdf"] = caps[f"fig1_b0_map_{study}_talk.png"] = talk
        # appendix: small multiples by K (the map of each K, its own design pairs)
        ks = sorted({r["K"] for r in rows if r["K"] != "all"})
        nc = 3
        nr = math.ceil(len(ks) / nc)
        fig, axs = plt.subplots(nr, nc, figsize=(7.0, 2.35 * nr + 0.7), squeeze=False,
                                sharex=True, sharey=True)  # fmt: skip
        sc_any = None
        for a, k in zip(axs.flat, ks):
            pk = [p for p in points if p["K"] == k]
            im, sc = _draw(a, grid(rows, edges, K=k), edges, pk, "gap", norm_map=norm_map,
                           norm_pts=norm_pts["gap"], fb=fb, msize=18, ring=18)  # fmt: skip
            a.set_title(f"K = {k}: {sum(r['n'] for r in rows if r['K'] == k):,} in shown bins, "
                        f"{len(pk)} shown", fontsize=6, loc="left")  # fmt: skip
            a.set_xlabel("log novelty" if a in axs[-1] else "")
            a.set_ylabel(r"$d_{\mathrm{rel}}$" if a in axs[:, 0] else "")
            sc_any = sc if sc is not None else sc_any
        sc = sc_any
        for a in list(axs.flat)[len(ks) :]:
            a.set_visible(False)
        fig.subplots_adjust(left=0.08, right=0.88, top=0.93, bottom=0.17, wspace=0.08,
                            hspace=0.3)  # fmt: skip
        cb = fig.colorbar(im, cax=fig.add_axes([0.9, 0.17, 0.015, 0.76]))
        cb.set_label(r"median $\Delta_B(P')/R(f_{P'})$ per bin", fontsize=6)
        cp = fig.colorbar(sc, cax=fig.add_axes([0.08, 0.06, 0.8, 0.018]),
                          orientation="horizontal")  # fmt: skip
        _sym_ticks(cp, sc.norm)
        cp.set_label(LABEL["gap"] + ", " + st["short"], fontsize=6)
        _legend(axs.flat[0], fb, fontsize=5, ks=(), s2b=has_b)
        fig.savefig(out / f"fig1_b0_map_{study}_byK.pdf")
        plt.close(fig)
        caps[f"fig1_b0_map_{study}_byK.pdf"] = (
            CAPTION.format(min_n=min_n, what=WHAT["gap"], **fmt)
            + " Small multiples by K (appendix): each panel bins only that K's pairs and shows "
            "only that K's design pairs; the colour scales are shared across panels."
        )
    caps[f"{pre}_bins.csv"] = ("[descriptive] Figure 1's bins: every populated bin of log novelty "
                             "x d_rel, pooled (K = all) and per K, with its pair count, the "
                             "count with Delta_B(P') <= 0, and the median Delta_B(P')/R(f_P').")  # fmt: skip
    caps[f"{pre}_points.csv"] = ("[descriptive] Figure 1's points: " + fmt["points"] + " on P' "
                                 "(registered seed-mean pair values from " + st["src"] + "), with "
                                 "the near-addition flag.")  # fmt: skip
    cols = list(rows[0])
    with open(out / f"{pre}_bins.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    with open(out / f"{pre}_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for p in points for k in p)), restval="")
        w.writeheader()
        w.writerows(points)
    meta = {"edges_log_novelty": [float(v) for v in edges[0]],
            "edges_d_rel": [float(v) for v in edges[1]], "min_n": min_n,
            "n_binned_pooled": int(sum(r["n"] for r in rows if r["K"] == "all")),
            "n_table": len(T["K"]), "map_norm": [norm_map.vmin, norm_map.vmax],
            "points_norm": {k: [v.vmin, v.vmax] for k, v in norm_pts.items()}}  # fmt: skip
    (out / f"{pre}_captions.json").write_text(json.dumps(caps, indent=1) + "\n")
    (out / f"{pre}_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return {"n_points": len(points), "n_near": n_near, **meta,
            "files": sorted(caps)}  # fmt: skip


def main(argv=None):
    from explore import b0
    from explore import common as cm

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default=str(b0.DEFAULT_TABLE))
    ap.add_argument("--out", default=str(cm.out_dirs(b0.GROUP)[0] / "fig1"))
    ap.add_argument("--nbins", type=int, default=36)
    ap.add_argument("--min-n", type=int, default=5)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument(
        "--study",
        choices=sorted(STUDIES),
        default="b1",
        help="whose pairs to draw: b1 (default), s2 (needs --pairs, --prior-summary) or s2b "
        "(also --s2b-summary)",
    )
    ap.add_argument("--pairs", default=str(PAIRS), help="the study's pairs.csv")
    ap.add_argument(
        "--prior-summary",
        default=str(PRIOR_SUMMARY),
        help="the study's prior_summary.json (near pairs of H2)",
    )
    ap.add_argument("--s2b-summary", help="Study 2b's s2b_summary.json (--study s2b)")
    args = ap.parse_args(argv)
    if args.study != "b1" and (
        args.pairs == str(PAIRS) or args.prior_summary == str(PRIOR_SUMMARY)
    ):
        ap.error(f"--study {args.study} needs Study 2's --pairs and --prior-summary")
    if args.study == "s2b" and not args.s2b_summary:
        ap.error("--study s2b needs --s2b-summary (study2:results/s2b/summary/s2b_summary.json)")
    cm.git_record(args.allow_dirty)
    out = cm.check_out_dir(args.out)
    T = b0.load(args.table)
    points = design_points(args.pairs, args.prior_summary)
    if args.study == "s2b":
        points = [{**p, "block": "s2"} for p in points] + s2b_points(args.s2b_summary)
    res = make(T, out, nbins=args.nbins, min_n=args.min_n, study=args.study, points=points)
    cm.write_manifest(out, ids=["B0-8"], inputs={"stage_b_table": args.table,
                      "pairs": args.pairs, "prior_summary": args.prior_summary,
                      **({"s2b_summary": args.s2b_summary} if args.s2b_summary else {})},
                      params={"nbins": args.nbins, "min_n": args.min_n,
                              "figure": "Figure 1", "study": args.study},
                      allow_dirty=args.allow_dirty)  # fmt: skip
    print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1))
    return res


if __name__ == "__main__":
    main()
