"""B3's and B4's registered checks as committed (display only): b3_p10_check from
configs/b3/p10_check.json (the P10 convergence criterion) and b4_lr_pick (table and figure) from
configs/b4/lr_pick.json (B4's learning-rate pick). B3's and B4's main outcomes are not in the
repository; their collapse scans are formatted by collapse.scan_table.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .tables import Col, rc, style


def p10_check(rep, d, source):
    flat = d.get("flat") or {}
    rows = [{"quantity": "S_P10", "value": d.get("S_p10")}, {"quantity": "S", "value": d.get("S")},
            {"quantity": "within S", "value": d.get("within_S")},
            {"quantity": "flat at S", "value": d.get("flat_at_S")},
            {"quantity": "rel_change at S", "value": flat.get("rel_change")},
            {"quantity": "flat rule: last step", "value": flat.get("step_end")},
            {"quantity": "flat rule: step at 0.8 S", "value": flat.get("step_80")},
            {"quantity": "converged", "value": d.get("converged")}]  # fmt: skip
    rep.table("b3_p10_check", [Col("quantity"), Col("value", digits=4)], rows,
              caption="B3: the P10 convergence check on the reference cell b3/p10_ref_k1_S",
              role="provenance", source=source,
              notes=[("P10 not converged within S: all four B3 budgets are labelled below S_P10. "
                     "rel_change: the seed-pooled ratio at the last curve point up to S over the "
                     "one at 0.8 S, minus 1.")])  # fmt: skip


def lr_pick(rep, d, source):
    rows = [{"arch": a, "lr": lr, "tail_ratio": r, "picked": float(lr) == v["lr"],
             "edge": v.get("edge")} for a, v in d.items() for lr, r in v["tail_ratio"].items()]  # fmt: skip
    rep.table("b4_lr_pick", [Col("arch"), Col("lr"), Col("tail_ratio", "tail-3 ratio", digits=4),
                             Col("picked"), Col("edge")], rows,
              caption="B4: the learning-rate sweep per architecture and the picked rate",
              role="provenance", source=source,
              notes=[("Tail-3 mean of R(net)/R(f) on {S} at S steps, one seed; the pick is the lowest "
                     "ratio, extended once below the grid when the pick is at its edge (L4_w256: "
                     "1e-4 added, 3e-4 kept).")])  # fmt: skip
    fb, cats = style()

    def draw(path):
        with plt.rc_context(rc()):
            fig, ax = plt.subplots(figsize=(3.4, 2.2))
            fig.patch.set_facecolor(fb.SURFACE)
            for i, (a, v) in enumerate(d.items()):
                lrs = sorted(v["tail_ratio"], key=float)
                ax.plot([float(x) for x in lrs], [v["tail_ratio"][x] for x in lrs], "o-",
                        color=cats[i % len(cats)], ms=3, lw=0.8, label=a)  # fmt: skip
                ax.plot([v["lr"]], [v["tail_ratio"][next(x for x in lrs if float(x) == v["lr"])]],
                        "s", ms=7, mfc="none", mec=fb.INK, mew=0.7,
                        label="picked" if i == 0 else "_picked")  # fmt: skip
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("learning rate", fontsize=7)
            ax.set_ylabel("tail-3 ratio (log)", fontsize=7)
            ax.legend(fontsize=5.5, frameon=False)
            fb._style(ax)
            fig.tight_layout()
            fig.savefig(path)
            plt.close(fig)

    rep.figure("b4_lr_pick_figure", draw, caption="B4: tail-3 ratio against the learning rate per "
               "architecture; squares the picked rates", role="provenance", source=source)  # fmt: skip
