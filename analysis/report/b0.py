"""B0's figures and tables through analysis/fig_b0.py (its functions are imported, not copied).

Stage a: fig_b0.stage_a's figure and fig_b0.stage_a_status's readings, described from a seen
table. Stage b: fig_b0.stage_b's figure, the measurable count per K, and the descriptive
readings P23 to P25, from fig_b0.descriptive or, when given, from the summary JSON that
`fig_b0.py --stage b --summary` wrote (used as given, never refitted; with the table also given,
it must equal fig_b0.descriptive on that table).
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .tables import Col, load_analysis


def stage_a(rep, path):
    fb = load_analysis("fig_b0")
    rows = fb.read(path)
    source = path.name

    def draw(out):
        fig = fb.stage_a(rows, out)
        plt.close(fig)

    rep.figure("b0_stage_a", draw, caption="B0 stage a: Delta_B on P' against novelty, the "
               "scale sweep, and the near paths from S", role="descriptive", source=source)  # fmt: skip
    st = fb.stage_a_status(rows)
    out = [{"quantity": "pairs", "value": st["n_pairs"]}]
    neg, n = st["C2_negative"]["all"]
    out.append({"quantity": "C2 bound negative", "value": neg, "n": n})
    for band, (k, m) in st["C2_negative"]["by_label_err"].items():
        out.append({"quantity": f"C2 bound negative, label error {band}", "value": k, "n": m})
    for k in ("min", "median", "max"):
        out.append({"quantity": f"rho {k}", "value": st["rho"][k],
                    "note": "rho = lemma_gain / lemma_ub"})  # fmt: skip
    for k, v in st["ub_over_gain_median"].items():
        out.append({"quantity": f"lemma_ub / lemma_gain median ({k.replace('_', '-')})",
                    "value": v})  # fmt: skip
    for k, v in st["log_gain_split"].items():
        out.append({"quantity": f"log gain split: {k.replace('_', ' ', 1)}", "value": v,
                    "note": "Cov(log gain, .)/Var(log gain)"})  # fmt: skip
    out.append({"quantity": "Spearman(rho, novelty)", "value": st["spearman_rho_novelty"]})
    for k, v in st["spearman_novelty"].items():
        out.append({"quantity": f"Spearman(novelty, {k})", "value": v})
    nr = st["near"]
    out += [{"quantity": "near pairs (novelty < 0.05)", "value": nr["n"]},
            {"quantity": "near: share with dB_Pp < 0", "value": nr["dB_Pp_negative_share"]},
            {"quantity": "near: lemma_gain <= 0", "value": nr["lemma_gain_nonpositive"]}]  # fmt: skip
    for name, p in st["P9"].items():
        out.append({"quantity": f"P9 slope, path {name}", "value": p["slope"],
                    "n": len(p["near"]), "note": "log-log slope of lemma_gain on novelty, near "
                    "end"})  # fmt: skip
        out.append({"quantity": f"P9 slope on dB_Pp, path {name}", "value": p["slope_dB_Pp"],
                    "n": len(p["near"])})  # fmt: skip
    rep.table("b0_stage_a_status", [Col("quantity"), Col("value"), Col("n"),
                                    Col("note", show=False)], out,
              caption="B0 stage a readings (fig_b0.stage_a_status)", role="descriptive",
              source=source,
              notes=["Descriptions of a seen table; not tests."])  # fmt: skip


def stage_b(rep, path=None, summary=None, summary_name=None):
    """path: stage b's point table (the figure, the counts per K, and, without summary, the
    readings); summary: the parsed `fig_b0.py --stage b --summary` JSON, used as given. Either
    may be None: the table is large and may be absent, in which case the readings come from the
    summary alone."""
    fb = load_analysis("fig_b0")
    rows = fb.read(path) if path is not None else None
    source = path.name if path is not None else summary_name
    if rows is not None and summary is not None:
        check_summary_matches(fb, rows, summary, source, summary_name)
    if rows is None:
        for block in ("b0_stage_b", "b0_stage_b_counts"):
            rep.skip(block, "stage b's table not given (--b0-b); it is large and not "
                     "committed, so b0_stage_b.pdf is drawn where it is stored")  # fmt: skip
    else:
        _stage_b_table(rep, fb, rows, source)
    if summary is None:
        from cpfn.priors.families import candidate_pool

        summary = fb.descriptive(rows, candidate_pool())
        dsource = f"{source} (fig_b0.descriptive)"
    else:
        dsource = summary_name
    fit = [{"outcome": y, "term": t, "coef": v} for y, f in summary["fit"].items()
           for t, v in f.items()]  # fmt: skip
    rep.table("b0_stage_b_fit", [Col("outcome"), Col("term"), Col("coef", "coefficient")], fit,
              caption="B0 stage b: the descriptive least-squares fits", role="descriptive",
              source=dsource,
              notes=[("y = b0 + b_K K + b_N log novelty + b_D d_rel + [K >= 2](b_S spread + b_I "
                      "in_range + b_SI spread in_range) (fig_b0.py docstring).")])  # fmt: skip
    rep.table("b0_p23_p25", [Col("reading"), Col("outcome"), Col("quantity"), Col("value"),
                             Col("n")], readings(summary),
              caption="B0 stage b: the descriptive readings P23 to P25", role="descriptive",
              source=dsource,
              notes=[summary.get("registered", "descriptive")])  # fmt: skip
    readings_figure(rep, summary, dsource)


def readings_figure(rep, s, source):
    """b0_p23_p25_figure (display only): P23's spread slopes inside and outside the range of S
    for log (K + 1) Delta_B(P') and log U_j with b_I, P24's within-K Spearman of novelty by K
    (b_N and b_K in the title), and P25's b_D, as the summary records them. The predicted signs,
    as first written and as revised, are in the caption."""
    if s.get("P23") is None:
        rep.skip("b0_p23_p25_figure", "the stage b summary has no K >= 2 rows (P23)")
        return
    from .tables import rc, style

    fb, cats = style()
    outs = (("log_gain_k1", "log (K+1) Delta_B"), ("log_U_j", "log U_j"))
    by_K = sorted(s["P24"]["by_K"].items(), key=lambda kv: int(kv[0]))

    def draw(path):
        with plt.rc_context(rc()):
            fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2),
                                     gridspec_kw={"width_ratios": [1.6, 1.4, 0.6]})  # fmt: skip
            fig.patch.set_facecolor(fb.SURFACE)
            ax = axes[0]
            ax.axhline(0, color=fb.INK2, lw=0.5)
            for i, (y, lab) in enumerate(outs):
                vals = [s["P23"][y]["spread_slope_out"], s["P23"][y]["spread_slope_in"],
                        s["fit"][y]["in_range"]]  # fmt: skip
                ax.plot([i - 0.2, i, i + 0.2], vals, "o", color=cats[i], ms=4, label=lab)
            ax.set_xticks([-0.2, 0, 0.2, 0.8, 1, 1.2], ["out", "in", "b_I"] * 2, fontsize=6)
            ax.set_title("P23: spread slopes (outside, inside) and b_I", fontsize=7, loc="left")
            ax.legend(fontsize=5.5, frameon=False, loc="lower left")
            fb._style(ax)
            ax = axes[1]
            ax.plot([int(k) for k, _ in by_K], [v["spearman_log_novelty"] for _, v in by_K], "o-",
                    color=cats[0], ms=3, lw=0.8, label="within-K Spearman")  # fmt: skip
            ax.set_ylim(0, 1)
            ax.set_xlabel("K", fontsize=7)
            ax.set_ylabel("within-K Spearman(novelty, gain)", fontsize=6.5)
            ax.set_title(f"P24: b_N {s['P24']['log_novelty']:.3f}, b_K {s['P24']['K']:.3f}",
                         fontsize=7, loc="left")  # fmt: skip
            fb._style(ax)
            ax = axes[2]
            ax.axhline(0, color=fb.INK2, lw=0.5)
            ax.plot([0], [s["P25"]["d_rel"]], "D", color=cats[1], ms=4, label="b_D")
            ax.set_xticks([0], ["b_D"])
            ax.set_title("P25", fontsize=7, loc="left")
            fb._style(ax)
            fig.tight_layout()
            fig.savefig(path)
            plt.close(fig)

    rep.figure("b0_p23_p25_figure", draw, caption="B0 stage b: the readings P23 to P25 "
               "(descriptive; rows written before stage b was read). P23's row predicted inside "
               "< 0 and outside >= 0 (so b_SI < 0); a revised expectation, also written before "
               "stage b was read, predicts b_I < 0, outside near 0, and no sign "
               "for a single inside slope. P24 predicted b_N > 0, every within-K Spearman > 0, "
               "b_K < 0; P25 b_D > 0", role="descriptive", source=source)  # fmt: skip


SUMMARY_KEYS = ("fit", "P23", "P24", "P25")


def check_summary_matches(fb, rows, summary, source, summary_name, rtol=1e-12):
    """Refuse a --b0-b-summary that is not fig_b0.descriptive's on the --b0-b table: otherwise a
    swapped table changes the figure and the counts but not the fits
    and P23 to P25, which the report takes from the summary as given. The summary JSON records no
    source table, so the readings are recomputed on the table and compared (fit, P23, P24, P25,
    relative tolerance rtol); the summary's numbers are still the ones formatted."""
    from cpfn.priors.families import candidate_pool

    want = fb.descriptive(rows, candidate_pool())
    for key in SUMMARY_KEYS:
        diff = _first_difference(summary.get(key), want[key], key, rtol)
        if diff is not None:
            raise SystemExit(f"--b0-b-summary: {summary_name} was not computed from the --b0-b "
                             f"table {source} ({diff}); give the summary that "
                             "`analysis/fig_b0.py --stage b --summary` wrote from that table, or "
                             "only one of the two")  # fmt: skip


def _first_difference(a, b, path, rtol):
    if isinstance(b, dict):
        if not isinstance(a, dict) or set(a) != set(b):
            return f"{path}: keys differ"
        for k in b:
            d = _first_difference(a[k], b[k], f"{path}.{k}", rtol)
            if d is not None:
                return d
        return None
    if isinstance(b, (int, float)) and not isinstance(b, bool) and b is not None:
        if not isinstance(a, (int, float)) or isinstance(a, bool):
            return f"{path}: {a!r} against {b!r}"
        if math.isnan(b) and math.isnan(a):
            return None
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=rtol):
            return f"{path}: {a!r} against {b!r} recomputed from the table"
        return None
    return None if a == b else f"{path}: {a!r} against {b!r}"


def readings(s):
    out = []
    if s["P23"] is None:
        out.append({"reading": "P23", "outcome": None, "quantity": "no K >= 2 rows"})
    else:
        for y in ("log_gain_k1", "log_U_j"):
            for q in ("spread_slope_out", "spread_slope_in"):
                out.append({"reading": "P23", "outcome": y, "quantity": q, "value": s["P23"][y][q]})
        out += [{"reading": "P23", "outcome": None, "quantity": "pairs inside the range",
                 "value": s["P23"]["n_in"]},
                {"reading": "P23", "outcome": None, "quantity": "pairs outside the range",
                 "value": s["P23"]["n_out"]}]  # fmt: skip
    p24 = s["P24"]
    out += [{"reading": "P24", "outcome": "log_gain_k1", "quantity": "K", "value": p24["K"]},
            {"reading": "P24", "outcome": "log_gain_k1", "quantity": "log_novelty",
             "value": p24["log_novelty"]}]  # fmt: skip
    for K, b in p24["by_K"].items():
        out.append({"reading": "P24", "outcome": "gain_k1",
                    "quantity": f"Spearman(novelty, gain), K = {K}",
                    "value": b["spearman_log_novelty"], "n": b["n"]})  # fmt: skip
    out.append({"reading": "P24", "outcome": None, "quantity": "rows left out of the log fits",
                "value": p24["excluded"]})  # fmt: skip
    out.append({"reading": "P25", "outcome": "log_gain_k1", "quantity": "d_rel",
                "value": s["P25"]["d_rel"]})  # fmt: skip
    return out


def _stage_b_table(rep, fb, rows, source):
    def draw(out):
        fb.stage_b(rows, out)
        plt.close("all")

    rep.figure("b0_stage_b", draw, caption="B0 stage b: Delta_B on P' against novelty, by K",
               role="descriptive", source=source)  # fmt: skip
    counts = [{"K": K, "pairs": n, "measurable": m, "rule": flag}
              for K, n, m, flag in fb.counts_by_K(rows)]  # fmt: skip
    flag = counts[0]["rule"]
    rep.table("b0_stage_b_counts", [Col("K", "$K$"), Col("pairs"), Col("measurable"),
                                    Col("rule", show=False)], counts,
              caption="B0 stage b: pairs and measurable pairs per K", role="descriptive",
              source=source,
              notes=[f"Measurable by the table's {flag} column."])  # fmt: skip
