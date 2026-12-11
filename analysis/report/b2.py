"""B2's tables and figures for H4 from scripts/b2_summary.py's output JSON.

Every number is read from b2_summary.json; nothing is recomputed. H4's deciding test is the
seed-replicate t of h4.seed_t (the mean of the per-seed r, its SE, t and p), named first in
b2_h4_pairs' notes and the figure's title when the summary holds it; the pooled r, CI and p of
the summary's --ci kind (h4.ci, h4.p) are descriptive, as are the per-pair split E_rep, E_acc,
c_stat and the costs c_gate and c_comp (point estimates). The deadline status comes from the
cutoff record b2_summary.py read. Every B2 output carries the note "P10 not converged within S".
Also formatted: b2_runs (per run: the rule 1.4 instability flag, the flat rule at each budget
and the last-quarter slope of the stratified ratio), b2_full_context (full-context steps per arm
and pair), b2_h4_sensitivity (H4 with unstable and/or collapsed runs removed) and b2_collapse
(the collapse diagnostic of every B2 run, in b1_collapse's form; skipped without it).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .b1 import P10_NOTE, collapse_table, full_failure_note
from .tables import Col, rc, style

COST_KEYS = ("R_rep", "R_acc", "R_orc", "R_fPp", "R_fk", "E_rep", "E_acc", "c_stat", "c_gate",
             "c_comp", "V_k", "raw_acc_minus_orc", "share_removed")  # fmt: skip


def _role(h4):
    return "confirmatory" if h4.get("confirmatory") else "exploratory"


def render(rep, doc, source):
    """B2's outputs from one b2_summary.json (doc); blocks the file lacks are skipped and listed
    (a hand-written file with only an h4 block gives H4's slot in b1_h4 and nothing here)."""
    h4 = doc["h4"]
    if h4.get("pairs"):
        pairs(rep, h4, source)
        share_figure(rep, h4, source)
    else:
        rep.skip("b2_h4_pairs", f"{source} has no h4.pairs")
    if "deadline" in doc:
        deadline(rep, doc, source)
    else:
        rep.skip("b2_deadline", f"{source} has no deadline block")
    if doc.get("costs"):
        costs(rep, doc, source)
        costs_figure(rep, doc, source)  # display only
        full_context(rep, doc, source)
    else:
        rep.skip("b2_costs", f"{source} has no costs block")
        rep.skip("b2_full_context", f"{source} has no costs block")
    runs_table(rep, doc, source)
    h4_sensitivity(rep, doc, source)
    # the collapse diagnostic (b2_summary.py --collapse-ref), formatted as B1's b1_collapse;
    # skipped with the reason without it
    collapse_table(_P10(rep), doc, source, name="b2_collapse", label="B2")


class _P10:
    """rep whose tables carry P10_NOTE (every B2 result)."""

    def __init__(self, rep):
        self._rep = rep

    def __getattr__(self, name):
        return getattr(self._rep, name)

    def table(self, name, cols, rows, *, notes=(), **kw):
        return self._rep.table(name, cols, rows, notes=[*notes, P10_NOTE], **kw)


def runs_table(rep, doc, source):
    """Per B2 run: rule 1.4's flag (each own set and the stratified risk), the archived flat rule
    at each budget and the last-quarter slope of the stratified ratio (reported, never used to
    drop a run)."""
    stab = {r["run"]: r for r in (doc.get("stability") or {}).get("runs") or []}
    diag = {r["run"]: r for r in doc.get("diagnostics") or []}
    if not stab and not diag:
        rep.skip("b2_runs", f"{source} has no stability or diagnostics block")
        return
    rows = []
    for run in sorted(set(stab) | set(diag)):
        st, d = stab.get(run, {}), diag.get(run, {})
        lq = d.get("last_quarter_slope") or {}
        flat = d.get("flat") or {}
        rows.append({"run": run, "unstable_rule_1_4": st.get("unstable"),
                     "flags": "; ".join(st.get("flags") or []) or None,
                     "last_quarter_slope": lq.get("slope"), "slope_points": lq.get("n_points"),
                     **{f"flat_{b}": f.get("flat") for b, f in flat.items()},
                     **{f"flat_{b}_rel_change": f.get("rel_change") for b, f in flat.items()}})  # fmt: skip
    budgets = sorted({k[5:].split("_")[0] for r in rows for k in r if k.startswith("flat_")},
                     key=int)  # fmt: skip
    cols = [Col("run"), Col("unstable_rule_1_4", "rule 1.4"), Col("flags", show=False),
            Col("last_quarter_slope", "last-quarter slope"), Col("slope_points", "points"),
            *[c for b in budgets for c in (Col(f"flat_{b}", f"flat at {b}"),
                                           Col(f"flat_{b}_rel_change", show=False))]]  # fmt: skip
    unstable = (doc.get("stability") or {}).get("unstable") or []
    notes = [(doc.get("stability") or {}).get("rule", ""),
             f"Unstable runs (rule 1.4): {', '.join(unstable) or 'none'}.",
             ("Flat rule and last-quarter slope of the stratified ratio: per-run convergence "
              "diagnostics, never used to drop a run."), P10_NOTE]  # fmt: skip
    rep.table("b2_runs", cols, rows, caption="B2: per-run diagnostics", role="descriptive",
              source=source, notes=[n for n in notes if n])  # fmt: skip


def full_context(rep, doc, source):
    """The full-context steps per arm and pair (costs[].full_context_steps)."""
    rows = []
    for c in doc["costs"]:
        S, j = c["pair"]
        for arm, n in (c.get("full_context_steps") or {}).items():
            rows.append({"S": S, "j": j, "arm": arm, "full_context_steps": n})
    if not rows:
        rep.skip("b2_full_context", f"{source}'s costs hold no full_context_steps")
        return
    rep.table("b2_full_context", [Col("S", "$S$"), Col("j", "$j$"), Col("arm"),
                                  Col("full_context_steps", "full-context steps")], rows,
              caption="B2: steps drawn at full context per arm", role="descriptive",
              source=source, notes=["Reported per arm (b2_b4_design.full_context_steps).",
                                    P10_NOTE])  # fmt: skip


B2_SENS = (("sensitivity_excluding_unstable", "rule 1.4: unstable runs removed"),
           ("sensitivity_excluding_collapsed",
            "(a): collapsed runs removed"),
           ("sensitivity_excluding_unstable_or_collapsed",
            "(b): unstable or collapsed runs removed"))  # fmt: skip


def h4_sensitivity(rep, doc, source):
    """H4 in its sensitivity analyses (unstable runs removed; collapse sensitivity (a), collapsed
    runs removed; (b), unstable or collapsed runs removed) beside the main H4, from
    b2_summary.json's blocks: the excluded runs and pairs, the seed-t's mean
    r_s and p, the pooled r and its bootstrap p. An analysis that removed no rep or acc run is the
    main H4."""
    main = doc["h4"]
    rows = []

    def row(name, h4, excluded="none", pairs="none"):
        st = (h4 or {}).get("seed_t") or {}
        return {"analysis": name, "excluded_runs": excluded, "excluded_pairs": pairs,
                "seed_t_point": st.get("point"), "seed_t_p": st.get("p"),
                "r": (h4 or {}).get("r"), "p_bootstrap": (h4 or {}).get("p")}  # fmt: skip

    rows.append(row("main", main))
    for key, name in B2_SENS:
        sens = doc.get(key)
        if sens is None:
            continue
        ex = "; ".join(sens.get("excluded_runs") or []) or "none"
        prs = "; ".join(" + ".join(p) for p in sens.get("excluded_pairs") or []) or "none"
        rows.append(row(name, {**main, **sens["h4"]} if sens.get("h4") else
                        (main if ex == "none" or not any(r.split("/")[-2] in ("rep", "acc")
                                                         for r in sens.get("excluded_runs") or [])
                         else None), ex, prs))  # fmt: skip
    if len(rows) == 1:
        rep.skip("b2_h4_sensitivity", f"{source} has no sensitivity block")
        return
    cols = [Col("analysis"), Col("excluded_runs", "excluded runs"),
            Col("excluded_pairs", "excluded pairs"), Col("seed_t_point", "mean $r_s$"),
            Col("seed_t_p", "$p$ (seed-t)"), Col("r", "pooled $r$"),
            Col("p_bootstrap", "boot.\\ $p$")]  # fmt: skip
    rep.table("b2_h4_sensitivity", cols, rows, caption="B2: H4 in its sensitivity analyses",
              role="sensitivity", source=source,
              notes=[("Rule 1.4's sensitivity analysis and the collapse diagnostic's (a) and (b), "
                      "by rule 1.4's mechanics; read beside the main H4. An analysis "
                      "that removed no rep or acc run is the main H4; the seed-t's mean r_s and p "
                      "decide, the pooled r and its bootstrap p "
                      "are descriptive."), P10_NOTE])  # fmt: skip


def pairs(rep, h4, source):
    rows = []
    for p in h4["pairs"]:
        S, j = p["pair"]
        rows.append({"S": S, "j": j, "E_rep": p["E_rep"], "E_rep_ci_lo": p["E_rep_ci"][0],
                     "E_rep_ci_hi": p["E_rep_ci"][1], "E_acc": p["E_acc"],
                     "E_acc_ci_lo": p["E_acc_ci"][0], "E_acc_ci_hi": p["E_acc_ci"][1],
                     "c_stat": p["c_stat"], "c_stat_ci_lo": p["c_stat_ci"][0],
                     "c_stat_ci_hi": p["c_stat_ci"][1], "share_removed": p["share_removed"]})  # fmt: skip
    cols = [Col("S", "$S$"), Col("j", "$j$"), Col("E_rep", "$E_{j,\\mathrm{rep}}$"),
            Col("E_rep_ci_lo", show=False), Col("E_rep_ci_hi", show=False),
            Col("E_acc", "$E_{j,\\mathrm{acc}}$"), Col("E_acc_ci_lo", show=False),
            Col("E_acc_ci_hi", show=False), Col("c_stat", "$c_\\mathrm{stat}$"),
            Col("c_stat_ci_lo", "95\\% lo"), Col("c_stat_ci_hi", "95\\% hi"),
            Col("share_removed", "share removed")]  # fmt: skip
    notes = [(f"H4: r = {h4['r']:.4g} [{h4['ci'][0]:.4g}, {h4['ci'][1]:.4g}] against "
              f"{h4['null']}, p = {h4['p']:.4g} ({h4.get('ci_kind')}); {h4.get('role')}."),
             h4.get("definition", ""), h4.get("resampling", "")]  # fmt: skip
    st = h4.get("seed_t")
    if st and st.get("p") is not None:  # the seed-replicate t decides
        per = ", ".join(f"{v:.4g}" for v in st["per_seed"])
        notes[0] = (f"H4, deciding test: the seed-replicate t: "
                    f"r per seed {per}, mean {st['point']:.4g}, SE {st['se']:.3g}, "
                    f"t_{st['df']} = {st['t']:.3g} against {st['null']}, p = {st['p']:.4g}; "
                    f"{h4.get('role')}. Descriptive: the pooled r = {h4['r']:.4g} "
                    f"[{h4['ci'][0]:.4g}, {h4['ci'][1]:.4g}] and its bootstrap p = "
                    f"{h4['p']:.4g} ({h4.get('ci_kind')}).")  # fmt: skip
    notes.append(P10_NOTE)  # every B2 result
    rep.table("b2_h4_pairs", cols, rows, caption="B2: the added family's excess per arm and pair "
              "(Q_j, against f_P')", role="descriptive", source=source,
              notes=[n for n in notes if n])  # fmt: skip


def share_figure(rep, h4, source):
    """Each pair's share removed (point) and the pooled r with its CI, against r = 1/2."""
    fb, cats = style()
    labels = [f"{S} + {j}" for S, j in (p["pair"] for p in h4["pairs"])] + ["pooled r (H4)"]

    def draw(path):
        with plt.rc_context(rc()):
            fig, ax = plt.subplots(figsize=(3.4, 1.2 + 0.25 * len(labels)))
            fig.patch.set_facecolor(fb.SURFACE)
            ys = list(range(len(labels) - 1, 0, -1))
            for y, p in zip(ys, h4["pairs"]):
                ax.plot(p["share_removed"], y, "o", color=cats[0], ms=3.5,
                        label="pair, point estimate" if y == ys[0] else None)  # fmt: skip
            st = h4.get("seed_t") or {}
            seed_t = st.get("p") is not None  # the seed-replicate t decides
            ax.plot(h4["ci"], [0, 0], color=cats[1], lw=1.6)
            ax.plot(h4["r"], 0, "D", color=cats[1], ms=4.5,
                    label=f"pooled r, 95% CI ({h4.get('ci_kind')}"
                    + ("; joint bootstrap, descriptive)" if seed_t else ")"))  # fmt: skip
            if seed_t:
                ax.plot(st["point"], 0, "^", color=cats[2], ms=4.5,
                        label=f"mean of the per-seed r (seed-replicate t, {st['df']} df)")  # fmt: skip
            ax.axvline(h4["null"], color=fb.INK2, lw=0.8, ls=(0, (3, 2)))
            ax.text(h4["null"], 1.0, f" H0 boundary r = {h4['null']:g}",
                    transform=ax.get_xaxis_transform(), fontsize=5, color=fb.INK2, ha="left",
                    va="top")  # fmt: skip
            ax.set_yticks([*ys, 0], labels)
            ax.set_ylim(-0.7, len(labels) - 0.3)
            ax.set_xlabel("share of E_j,rep removed by accumulate", fontsize=7)
            p = f"p (seed-replicate t) = {st['p']:.3g}" if seed_t else f"p = {h4['p']:.3g}"
            ax.set_title(f"H4: {p}, {h4.get('role', '')}", fontsize=7, loc="left")
            handles, names = ax.get_legend_handles_labels()
            fig.legend(handles, names, fontsize=6, frameon=False, loc="lower center", ncol=2)
            fb._style(ax)
            fig.tight_layout(rect=(0, 0.12, 1, 1))
            fig.savefig(path)
            plt.close(fig)

    rep.figure("b2_h4_share", draw, caption="H4: share of the added family's excess removed "
               f"({P10_NOTE[:-1]})", role=_role(h4), source=source)  # fmt: skip


def deadline(rep, doc, source, full_failure=None):
    """b2_deadline from a B2 summary or B2's status record. full_failure: prior_summary.py's record
    of b2_summary.py's b2_full_failure.json (b2_input.full_failure), when the full analysis stopped
    on a check only it makes: a row and a note with the stop message."""
    d = doc["deadline"]
    rec = doc.get("deadline_record") or {}
    rows = [
        ("cutoff", d["cutoff"]),
        ("confirmatory", d["confirmatory"]),
        ("runs expected", d["n_expected"]),
        ("missing", d.get("missing") or "none"),
        ("incomplete", d.get("incomplete") or "none"),
        ("late", d.get("late") or "none"),
        ("failed checks", d.get("failed_checks") or "none"),
        ("training code the same", d.get("training_code_same")),
        ("record written at", rec.get("written_at")),
        ("record SHA-256", rec.get("sha256")),
        ("recheck agrees", (doc.get("deadline_recheck") or {}).get("confirmatory")
         == d["confirmatory"] if "deadline_recheck" in doc else None),
        ("seed mode", doc.get("seed_mode")),
        ("CI kind", doc.get("ci")),
        ("bootstrap resamples", doc.get("n_boot")),
        ("analysis commit", (doc.get("git") or {}).get("commit")),
    ]  # fmt: skip
    notes = [d["rule"]]
    failed = [r for r in doc.get("runs") or [] if r.get("failed")]
    if failed:  # runs that failed their checks count as unfinished
        notes.append(
            "Runs that failed their run checks, treated like unfinished runs (H4 not "
            "computable, exploratory, outside Holm): "
            + "; ".join(f"{r['run']} ({r['failed']})" for r in failed)
            + "."
        )
    if full_failure:  # B2's full analysis stopped on one of its own checks
        rows.append(("full analysis stopped",
                     f"{full_failure.get('check')}: {full_failure.get('run')}"))  # fmt: skip
        rows.append(("failure record SHA-256", full_failure.get("sha256")))
        notes.append(full_failure_note(full_failure))
    if doc.get("seed_mode_reading"):
        notes.append(doc["seed_mode_reading"])
    notes.append(P10_NOTE)
    rep.table("b2_deadline", [Col("quantity"), Col("value")],
              [{"quantity": q, "value": v} for q, v in rows],
              caption="B2: H4's deadline status and inputs", role="provenance", source=source,
              notes=notes)  # fmt: skip


def costs(rep, doc, source):
    rows = []
    for c in doc["costs"]:
        S, j = c["pair"]
        for k, v in c["by_set"].items():
            rows.append({"S": S, "j": j, "set": k, "role": c.get("role"),
                         **{key: v.get(key) for key in COST_KEYS}})  # fmt: skip
    cols = [Col("S", "$S$"), Col("j", "$j$"), Col("set"), Col("role", show=False),
            *[Col(k, show=k in ("E_rep", "E_acc", "c_stat", "c_gate", "c_comp", "V_k"))
              for k in COST_KEYS]]  # fmt: skip
    notes = [doc.get("costs_note", "")]
    if doc.get("missing"):
        notes.append(f"Not in b2_summary.json: {'; '.join(doc['missing'])}.")
    notes.append(P10_NOTE)
    rep.table("b2_costs", cols, rows, caption="B2: Prop. 4's costs per pair and set",
              role="descriptive", source=source, notes=[n for n in notes if n])  # fmt: skip


def costs_figure(rep, doc, source):
    """b2_costs_figure: the three costs (c_stat, c_gate, c_comp) per pair and set, each over
    the set's own Bayes risk R(f_k), as b2_summary.json's costs block records them (descriptive)."""
    fb, cats = style()
    rows = [(f"{c['pair'][0]} + {c['pair'][1]}: {k}", v) for c in doc["costs"]
            for k, v in c["by_set"].items()]  # fmt: skip
    keys = ("c_stat", "c_gate", "c_comp")

    def draw(path):
        with plt.rc_context(rc()):
            fig, ax = plt.subplots(figsize=(4.2, 0.8 + 0.28 * len(rows)))
            fig.patch.set_facecolor(fb.SURFACE)
            y = np.arange(len(rows))[::-1]
            h = 0.26
            for i, key in enumerate(keys):
                ax.barh(y + (1 - i) * h, [v[key] / v["R_fk"] for _, v in rows], h,
                        color=cats[i], label=key)  # fmt: skip
            ax.axvline(0, color=fb.INK2, lw=0.5)
            ax.set_yticks(y, [lab for lab, _ in rows], fontsize=5.5)
            ax.set_xlabel("cost / R(f_k)", fontsize=7)
            ax.legend(fontsize=5.5, frameon=False, loc="lower right")
            fb._style(ax)
            fig.tight_layout()
            fig.savefig(path)
            plt.close(fig)

    rep.figure("b2_costs_figure", draw, caption="B2: Prop. 4's costs c_stat, c_gate, c_comp per "
               f"pair and set, over the set's Bayes risk (descriptive; {P10_NOTE[:-1]})",
               role="descriptive", source=source)  # fmt: skip
