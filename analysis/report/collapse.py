"""Collapse figures and tables across blocks (collapse: the network's risk sitting at that of
the constant predictor tau_hat = 0). Display only: every number is read from the collapse scans
(scripts/collapse_ref.py scan), the collapse reference, prior_summary.json's collapse block, the
gate cell's per-seed curves, and the eval curves of the B1 example runs; nothing is recomputed.

- collapse_rates (table) and collapse_rates_figure: collapsed runs per block, B1 to B4, on the
  scans' basis (every run of the block; B1 396), with B1's analysis set (392) beside it.
- collapse_b1_size_seed: B1's collapsed share by the number of families in the prior and by seed.
- collapse_b1_timing: each collapsed B1 run's collapsed curve steps, against the first counted
  step and the tail steps.
- collapse_example_gate: the gate cell's per-seed ratio curves, with the plateau R0/R(f_P')
  on conf_s00.1_strong from committed files.
- collapse_example_b1: three B1 runs chosen mechanically (select_examples), their ratio on each
  own family set, with the plateau R0/R(f) per set.
- b3_collapse, b4_collapse: the scans of B3 and B4 as b1_collapse is written.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .tables import Col, rc, style

BLOCK_ORDER = ("b1", "b2", "b3", "b4")
TAIL = (105_000, 107_500, 109_375)  # the network outcome's steps (the tail-3 mean)


def _kilo(ax):
    """Training steps in thousands on the x axis (the curves run to 200,000)."""
    from matplotlib.ticker import FuncFormatter

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))


RULE_EXAMPLES = (
    "the first two collapsed runs in the B1 scan's run order (results/collapse/b1.json "
    "runs[]), plus the same prior's non-collapsed run with the lowest seed number"
)


def _shares(scan, key):
    items = sorted(scan[key].items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 1 << 30)
    return [(k, v["runs"], v["collapsed"]) for k, v in items]


def left_out_note(scan_b1, summ):
    """Why the B1 scan has more runs than the analysis set: the priors prior_summary.py does not
    load (in no design pair), named when they account for the whole difference."""
    if summ is None or "collapse" not in summ:
        return ""
    n_scan, n_set = scan_b1["n_runs"], summ["collapse"]["n_runs"]
    if n_scan == n_set:
        return ""
    from cpfn.eval import b1_design

    loaded = {r["run"].split("/")[0] for r in (summ.get("stability") or {}).get("runs", [])}
    seeds = len(summ.get("seeds") or [])
    missing = [k for k in b1_design.BANK if k not in loaded]
    who = "runs of priors in no design pair, which prior_summary.py does not load"
    if missing and seeds and len(missing) * seeds == n_scan - n_set:
        names = ", ".join("{" + k + "}" for k in missing)
        who = (f"those of the prior{'s' if len(missing) > 1 else ''} {names}, in no design pair, "
               "which prior_summary.py does not load")  # fmt: skip
    return (
        f"{summ['collapse']['n_collapsed']} also on the analysis set of {n_set}; the "
        f"{n_scan - n_set} runs left out are {who}"
    )


def rates(rep, scans, sources, summ=None):
    """collapse_rates (table) and collapse_rates_figure (bars) from the scans of every block."""
    blocks = [b for b in BLOCK_ORDER if b in scans]
    rows = [{"block": b.upper(), "runs": scans[b]["n_runs"], "collapsed": scans[b]["n_collapsed"],
             "share": scans[b]["n_collapsed"] / scans[b]["n_runs"], "source": sources[b]}
            for b in blocks]  # fmt: skip
    if summ is not None and "collapse" in summ:
        c = summ["collapse"]
        rows.append({"block": "B1 (analysis set)", "runs": c["n_runs"], "collapsed": c["n_collapsed"],
                     "share": c["n_collapsed"] / c["n_runs"], "source": "prior_summary.json"})  # fmt: skip
    b1note = ""
    if "b1" in scans:
        s = scans["b1"]
        extra = left_out_note(s, summ)
        b1note = f" B1: {s['n_collapsed']} of {s['n_runs']} runs" + (f" ({extra})" if extra else "")
        b1note += "."
    ref = next(iter(scans.values()))
    rule = (f"A run is collapsed when a curve point from step {ref['first_step']:,} on, on one of "
            f"its own family sets, lies within +/-{ref['band']:g} R0 of R0 = mean tau^2 (the risk "
            "of tau_hat = 0); reported for every run, never used to drop one.")  # fmt: skip
    cols = [Col("block"), Col("runs"), Col("collapsed"), Col("share", digits=3),
            Col("source", show=False)]  # fmt: skip
    rep.table("collapse_rates", cols, rows, caption="Collapsed runs per block (every run of each "
              "block; B1's analysis set beside it)", role="diagnostic",
              source=", ".join(sources[b] for b in blocks), notes=[rule + b1note])  # fmt: skip
    fb, cats = style()

    def draw(path):
        with plt.rc_context(rc()):
            fig, ax = plt.subplots(figsize=(3.0, 2.0))
            fig.patch.set_facecolor(fb.SURFACE)
            x = np.arange(len(blocks))
            share = [scans[b]["n_collapsed"] / scans[b]["n_runs"] for b in blocks]
            ax.bar(x, share, width=0.6, color=cats[0], label="collapsed share")
            for xi, b, sh in zip(x, blocks, share):
                ax.text(xi, sh, f"{scans[b]['n_collapsed']}/{scans[b]['n_runs']}", ha="center",
                        va="bottom", fontsize=6, color=fb.INK2)  # fmt: skip
            ax.set_xticks(x, [b.upper() for b in blocks])
            ax.set_ylabel("share of runs collapsed", fontsize=7)
            ax.set_ylim(0, max(share) * 1.3)
            fb._style(ax)
            fig.tight_layout()
            fig.savefig(path)
            plt.close(fig)

    rep.figure("collapse_rates_figure", draw, caption="Collapse to a constant predictor: share of "
               f"runs per block (every run of the block).{b1note} " + rule, role="diagnostic",
               source=", ".join(sources[b] for b in blocks))  # fmt: skip


def size_seed(rep, scan, source):
    """B1's collapsed share by prior size and by seed, on the scan's basis (every run)."""
    fb, cats = style()
    panels = [("by_prior_size", "families in the prior"), ("by_seed", "seed")]

    def draw(path):
        with plt.rc_context(rc()):
            fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.0))
            fig.patch.set_facecolor(fb.SURFACE)
            for ax, (key, xlabel) in zip(axes, panels):
                sh = _shares(scan, key)
                x = np.arange(len(sh))
                ax.bar(x, [c / n for _, n, c in sh], width=0.6, color=cats[0], label="share")
                for xi, (_, n, c) in zip(x, sh):
                    ax.text(xi, c / n, f"{c}/{n}", ha="center", va="bottom", fontsize=5.5,
                            color=fb.INK2)  # fmt: skip
                ax.set_xticks(x, [k for k, _, _ in sh])
                ax.set_xlabel(xlabel, fontsize=7)
                ax.set_ylabel("share collapsed", fontsize=7)
                ax.set_ylim(0, max(c / n for _, n, c in sh) * 1.35)
                fb._style(ax)
            fig.tight_layout()
            fig.savefig(path)
            plt.close(fig)

    rep.figure("collapse_b1_size_seed", draw, caption=f"B1: collapsed runs by prior size and by "
               f"seed ({scan['n_collapsed']} of {scan['n_runs']} runs, every B1 run)",
               role="diagnostic", source=source)  # fmt: skip


def timing(rep, scan, source):
    """Each collapsed run's collapsed steps (one row per run, ordered by its first collapsed step),
    with the first counted step and the tail steps marked."""
    fb, cats = style()
    runs = sorted(scan["runs"], key=lambda r: (min(r["steps"]), r["run"]))
    n_single = sum(len(r["steps"]) == 1 for r in runs)
    in_tail = sum(bool(set(r["steps"]) & set(TAIL)) for r in runs)

    def draw(path):
        with plt.rc_context(rc()):
            fig, ax = plt.subplots(figsize=(4.2, 0.8 + 0.07 * len(runs)))
            fig.patch.set_facecolor(fb.SURFACE)
            ax.axvspan(TAIL[0], TAIL[-1], color=fb.GRID, lw=0, label="tail-3 steps")
            ax.axvline(scan["first_step"], color=fb.INK2, lw=0.6, ls=(0, (3, 2)),
                       label=f"first counted step ({scan['first_step']:,})")  # fmt: skip
            for i, r in enumerate(runs):
                ax.plot([min(r["steps"]), max(r["steps"])], [i, i], color=cats[0], lw=0.6,
                        label="_span")  # fmt: skip
            xs = [s for r in runs for s in r["steps"]]
            ys = [i for i, r in enumerate(runs) for _ in r["steps"]]
            ax.scatter(xs, ys, s=6, color=cats[0], label="collapsed curve point", zorder=3)
            ax.set_yticks([])
            ax.set_ylabel(f"collapsed runs ({len(runs)})", fontsize=7)
            ax.set_xlabel("training step", fontsize=7)
            _kilo(ax)
            ax.set_xlim(0, TAIL[-1] * 1.02)
            ax.legend(fontsize=5.5, frameon=False, loc="upper left")
            fb._style(ax)
            fig.tight_layout()
            fig.savefig(path)
            plt.close(fig)

    rep.figure("collapse_b1_timing", draw, caption=f"B1: when the {len(runs)} collapsed runs "
               f"collapsed (one row per run). {n_single} runs are collapsed at a single curve "
               f"point; {in_tail} at a tail-3 step (105,000 to 109,375)", role="diagnostic",
               source=source)  # fmt: skip


def example_gate(rep, f14, ref, diag, source):
    """The gate cell's per-seed ratio curves on its two sets, log scale, with the plateau
    R0/R(f_P') where both are in committed files (conf_s00.1_strong: R0 from collapse_ref.json,
    R(f_P') = R_bayes of the gate cell's diagnose file)."""
    fb, cats = style()
    sets = list(f14)
    plateau = {}
    if diag is not None and diag.get("evalset") in ref["sets"]:
        st = diag["evalset"]
        plateau[st] = ref["sets"][st]["R0"] / diag["overall"]["R_bayes"]

    def draw(path):
        with plt.rc_context(rc()):
            fig, axes = plt.subplots(1, len(sets), figsize=(2.8 * len(sets), 2.5), sharey=True)
            axes = np.atleast_1d(axes)
            fig.patch.set_facecolor(fb.SURFACE)
            for ax, st in zip(axes, sets):
                for i, (seed, v) in enumerate(f14[st].items()):
                    steps = sorted(v["ratio"], key=int)
                    ax.plot([int(k) for k in steps], [v["ratio"][k] for k in steps],
                            color=cats[i % len(cats)], lw=0.8, label=seed)  # fmt: skip
                if st in plateau:
                    ax.axhline(plateau[st], color=fb.INK2, lw=0.7, ls=(0, (3, 2)),
                               label=f"R0/R(f_P') = {plateau[st]:.2f}")  # fmt: skip
                ax.set_yscale("log")
                ax.set_ylim(top=max(max(plateau.values(), default=1), max(
                    x for v in f14[st].values() for x in v["ratio"].values())) * 1.8)  # fmt: skip
                ax.set_title(st, fontsize=7, loc="left")
                ax.set_xlabel("training step", fontsize=7)
                _kilo(ax)
                fb._style(ax)
            axes[0].set_ylabel("R(net)/R(f_P') (log)", fontsize=7)
            seen = {}
            for ax in axes:
                for h, n in zip(*ax.get_legend_handles_labels()):
                    seen.setdefault(n, h)
            fig.legend(list(seen.values()), list(seen), fontsize=5.5, frameon=False,
                       loc="lower center", ncol=len(seen))  # fmt: skip
            fig.tight_layout(rect=(0, 0.1, 1, 1))
            fig.savefig(path)
            plt.close(fig)

    line = "; ".join(f"{st}: R0/R(f_P') = {v:.2f}" for st, v in plateau.items())
    rep.figure("collapse_example_gate", draw, caption="The K = 1 gate cell's per-seed ratio curves "
               "(B1's protocol to 200,000 steps): a collapse to the constant predictor and its "
               f"recovery. Dashed line {line} (R0 from collapse_ref.json, R(f_P') from the gate "
               "cell's diagnose file). The P10 reference cell's plateau on conf_s00.5_strong, "
               "37.008, is quoted from a rebuild of the set, "
               "not drawn", role="descriptive", source=source)  # fmt: skip


def select_examples(scan):
    """RULE_EXAMPLES: the first two collapsed runs in the scan's order, and the lowest-seed
    non-collapsed run of the first one's prior."""
    runs = [r["run"] for r in scan["runs"]]
    if len(runs) < 2:
        raise SystemExit("the B1 scan has fewer than two collapsed runs: no curve examples")
    prior = runs[0].split("/")[0]
    collapsed = set(runs)
    seeds = sorted(int(k) for k in scan["by_seed"])
    third = next((f"{prior}/seed{k}" for k in seeds if f"{prior}/seed{k}" not in collapsed), None)
    if third is None:
        raise SystemExit(f"every seed of {prior} collapsed: no non-collapsed example")
    return [runs[0], runs[1], third]


def read_examples(rep, root, scan):
    """The synced eval curves under root (<prior>/seed<k>/eval_curve.jsonl), which must be exactly
    the runs select_examples names; each file is recorded by SHA-256."""
    root = Path(root)
    want = select_examples(scan)
    have = sorted(
        f"{p.parent.parent.name}/{p.parent.name}" for p in root.glob("*/seed*/eval_curve.jsonl")
    )
    if sorted(want) != have:
        raise SystemExit(f"--curve-examples {root} holds {have}, not the selection rule's runs "
                         f"{want} ({RULE_EXAMPLES})")  # fmt: skip
    curves = {}
    for run in want:
        prior, seed = run.split("/")
        path = rep.input_dir_file("curve_examples", root, root / prior / seed / "eval_curve.jsonl")
        last = {}
        for line in path.read_text().splitlines():
            r = json.loads(line)
            last[(r["step"], r["evalset"])] = r  # the last row per step and set (after a resume)
        curves[run] = list(last.values())
    return want, curves


def example_b1(rep, root, scan, ref, source):
    """The rule's three B1 runs: R(net)/R(f) on each own family set (one panel per set), log scale,
    with the plateau R0/R(f) and the scan's collapsed points marked."""
    runs, curves = read_examples(rep, root, scan)
    fb, cats = style()
    fams = [f"fam_{k}" for k in runs[0].split("/")[0].split("+")]
    pts = {r["run"]: r.get("points", []) for r in scan["runs"]}

    def draw(path):
        with plt.rc_context(rc()):
            fig, axes = plt.subplots(1, len(fams), figsize=(2.8 * len(fams), 2.6), sharey=True)
            axes = np.atleast_1d(axes)
            fig.patch.set_facecolor(fb.SURFACE)
            for ax, fam in zip(axes, fams):
                rb = None
                for i, run in enumerate(runs):
                    rows = sorted((r for r in curves[run] if r["evalset"] == fam),
                                  key=lambda r: r["step"])  # fmt: skip
                    rb = rows[0]["R_bayes"]
                    ax.plot([r["step"] for r in rows], [r["ratio"] for r in rows],
                            color=cats[i % len(cats)], lw=0.8, label=run)  # fmt: skip
                    cp = [p for p in pts.get(run, []) if p["set"] == fam]
                    if cp:
                        ax.scatter([p["step"] for p in cp], [p["R_net"] / rb for p in cp], s=10,
                                   facecolors="none", edgecolors=fb.INK, lw=0.6,
                                   label="collapsed point" if i == 0 else "_collapsed")  # fmt: skip
                ax.axhline(ref["sets"][fam]["R0"] / rb, color=fb.INK2, lw=0.7, ls=(0, (3, 2)),
                           label=f"R0/R(f) = {ref['sets'][fam]['R0'] / rb:.1f}")  # fmt: skip
                ax.axvspan(TAIL[0], TAIL[-1], color=fb.GRID, lw=0, label="_tail")
                ax.set_yscale("log")
                ax.set_ylim(top=ref["sets"][fam]["R0"] / rb * 2.5)
                ax.set_title(f"{fam} (plateau R0/R(f) = {ref['sets'][fam]['R0'] / rb:.1f})",
                             fontsize=7, loc="left")  # fmt: skip
                ax.set_xlabel("training step", fontsize=7)
                _kilo(ax)
                fb._style(ax)
            axes[0].set_ylabel("R(net)/R(f) on the own set (log)", fontsize=7)
            seen = {}
            for h, n in zip(*axes[0].get_legend_handles_labels()):
                seen.setdefault(n.split(" = ")[0] if n.startswith("R0/R(f)") else n, h)
            fig.legend(list(seen.values()), list(seen), fontsize=5.5, frameon=False,
                       loc="lower center", ncol=3)  # fmt: skip
            fig.tight_layout(rect=(0, 0.14, 1, 1))
            fig.savefig(path)
            plt.close(fig)

    rep.figure("collapse_example_b1", draw, caption=f"Three B1 runs ({', '.join(runs)}), chosen "
               f"mechanically: {RULE_EXAMPLES}. Ratio on each own family set; dashed line the "
               "plateau R0/R(f) (R0 from collapse_ref.json, R(f) from the curve rows); open "
               "circles the scan's collapsed points; grey band the tail-3 steps",
               role="descriptive", source=source)  # fmt: skip


def scan_table(rep, scan, source, block):
    """b3_collapse or b4_collapse: the scan written as b1_collapse is (b1.collapse_table)."""
    from . import b1

    b1.collapse_table(rep, {"collapse": scan}, source, name=f"{block}_collapse",
                      label=block.upper())  # fmt: skip
