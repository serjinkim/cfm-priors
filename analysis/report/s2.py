"""Study 2's tables and figures from scripts/prior_summary.py --study s2's prior_summary.json,
written as s2_* and never mixed into Study 1's b1_* outputs.

Study 2 reuses Study 1's registered analysis (H2's TOST on the near pairs, H3's regression with
the singleton offset, the seed-replicate t, Holm, rule 1.4, the collapse diagnostic with
sensitivity analyses (a) and (b), the reading of each conclusion beside the collapse diagnostic,
the coverage rule), so most tables are b1.py's formatters run through S2Rep, which names every
output s2_* and says "Study 2" where b1.py says "B1". Study 2's own tables are s2_provenance (the
study block: the choice, the registered subset, the runs per part), s2_holm (Holm over
{H2, H3}; Study 2 has no H4 and no H1 row) and s2_registered_complete (Study 2's parts). Every
number is read from the JSON; nothing registered is recomputed here. Each caption carries the
tag of its role (tables.caption_tag); a run that is not the registered analysis
(registered_complete) has its hypothesis outputs written as exploratory (b1.Unregistered).
"""

import re

from . import b1
from .tables import Col

_PREFIX = re.compile(r"\bb1_")
_B1 = re.compile(r"\bB1\b")


def s2_text(x):
    """b1.py's wording for Study 2: output names b1_* as s2_*, "B1" as "Study 2"."""
    if not isinstance(x, str):
        return x
    return _B1.sub("Study 2", _PREFIX.sub("s2_", x))


def s2_name(name):
    if not name.startswith(("b1_", "s2_")):
        raise ValueError(f"a Study 2 output must be named s2_*, not {name!r}")
    return "s2_" + name[3:]


class S2Rep:
    """rep for Study 2: every table, figure and skip named s2_* (b1_* renamed), captions, notes and
    the role and note cells in Study 2's wording (s2_text)."""

    def __init__(self, rep):
        self._rep = rep

    def __getattr__(self, name):
        return getattr(self._rep, name)

    def table(self, name, cols, rows, *, caption, role, source, notes=()):
        rows = [{k: (s2_text(v) if k in ("role", "note") else v) for k, v in r.items()}
                for r in rows]  # fmt: skip
        return self._rep.table(s2_name(name), cols, rows, caption=s2_text(caption), role=role,
                               source=source, notes=[s2_text(n) for n in notes])  # fmt: skip

    def figure(self, name, draw, *, caption, role, source):
        return self._rep.figure(s2_name(name), draw, caption=s2_text(caption), role=role,
                                source=source)  # fmt: skip

    def skip(self, block, reason):
        return self._rep.skip(s2_name(block), s2_text(reason))


def check_study(summ, source):
    st = summ.get("study") if isinstance(summ, dict) else None
    if not isinstance(st, dict) or st.get("study") != "s2":
        raise SystemExit(f"--s2: {source} is not prior_summary.py --study s2's output (no study "
                         "block with study s2); Study 1's summary goes to --b1")  # fmt: skip
    return st


def render(rep, summ, source):
    """All Study 2 outputs from one prior_summary.json of prior_summary.py --study s2."""
    st = check_study(summ, source)
    s2rep = S2Rep(rep)
    rep.not_formatted += [f"s2:{k}" for k in
                          b1.not_formatted({k: v for k, v in summ.items() if k != "study"})]  # fmt: skip
    conf = summ.get("confirmatory")
    kind = conf["ci"] if conf else "joint"
    note = b1.unregistered_note(summ)
    hyp = b1.Unregistered(s2rep, note) if note and conf is not None else s2rep
    provenance(s2rep, summ, st, source, kind)
    b1.coverage_table(s2rep, summ, source)
    if "joint" in summ:
        b1.outcomes(s2rep, summ, source, kind)
    else:
        s2rep.skip("s2_outcomes", "prior_summary.json has no joint block (no analysed pair)")
    if conf is None:
        for block in ("s2_h2_tost", "s2_h3_regression", "s2_holm", "s2_line41"):
            s2rep.skip(block, "prior_summary.json has no confirmatory block")
    else:
        if "h2" in conf:
            explo = b1.h2_demoted(conf)
            b1.h2_table(hyp, conf, source, explo, summ)
            b1.h2_forest(hyp, summ, conf, source, explo)
            if "sign_reading" in conf["h2"]:
                b1.sign_reading(s2rep, conf["h2"]["sign_reading"], source)
        if "h3" in conf and conf["h3"].get("fit") is None:
            for block in ("s2_h3_regression", "s2_h3_outcome_vs_K", "s2_h3_family_term"):
                s2rep.skip(block, f"H3 not computed: {conf['h3'].get('note')}")
        elif "h3" in conf:
            b1.h3_table(hyp, conf, source, summ)
            b1.h3_figure(hyp, summ, conf, source)
            b1.family_term_table(hyp, conf, source, summ)
            b1.ai_split_table(s2rep, summ, source)
            b1.ai_split_by_K_table(s2rep, summ, source)
        holm_table(hyp, conf, source, summ)
        b1.line41_table(hyp, conf, source)
    b1.bayes_map_table(s2rep, summ, source)
    b1.collapse_table(s2rep, summ, source)
    b1.collapse_by_K_table(s2rep, summ, source)
    b1.sensitivity(s2rep, summ, source)
    if "registered_complete" in summ:
        registered_complete(s2rep, summ["registered_complete"], source, summ.get("analysis_spec"))


def provenance(rep, summ, st, source, kind):
    no = summ.get("network_outcome", {})
    unstable = [u["run"] for u in summ.get("stability", {}).get("unstable", [])]
    choice = st.get("choice") or {}
    design = st.get("design") or {}
    acc = st.get("runs_by_part") or {}
    rows = [
        ("study", st["study"]),
        ("pre-registration", st.get("prereg")),
        ("analysis commit", summ["git"]["commit"]),
        ("analysis tree dirty", summ["git"]["dirty"]),
        ("--allow-dirty", summ["git"].get("allow_dirty")),
        ("--testing-dirty-ok (a test device)", summ.get("testing_dirty_ok")),
        ("runs root", st.get("runs_root")),
        ("run names", st.get("run_names")),
        ("chosen setting", choice.get("chosen")),
        ("training keys of the choice", ", ".join(f"{k} {v}" for k, v in
                                                  sorted((choice.get("training") or {}).items()))),
        ("choice file SHA-256", choice.get("sha256")),
        ("registered subset", design.get("registered")),
        ("subset SHA-256", design.get("sha256")),
        ("design.json SHA-256", st.get("design_sha256")),
        ("B0 ci.csv SHA-256", (st.get("b0_ci") or {}).get("sha256")),
        ("training commits", summ["inputs"]["training_commits"]),
        ("runs", summ["inputs"]["n_runs"]),
        ("runs by part", "; ".join(f"{k} {v}" for k, v in acc.items())),
        ("seeds per prior", summ["seeds"]),
        ("pairs analysed", len(summ["pairs"])),
        ("pairs skipped", len(summ["skipped"])),
        ("network outcome", no.get("kind")),
        ("tail steps", no.get("steps")),
        ("rule 1.4: the five points before the final one", (st.get("rule_1_4") or {}).get(
            "previous_steps")),
        ("bootstrap resamples", summ["n_boot"]),
        ("bootstrap seed", summ["seed"]),
        ("seed mode", summ.get("joint", {}).get("seed_mode")),
        ("CI kind", kind),
        ("stated time", st.get("stated_time")),
        ("unstable runs (rule 1.4)", unstable or "none"),
    ]  # fmt: skip
    notes = [st.get("collapse_rows"), st.get("not_in_study_2"), st.get("operationalizations")]
    rep.table("s2_provenance", [Col("quantity"), Col("value")],
              [{"quantity": q, "value": v} for q, v in rows],
              caption="Study 2 analysis: inputs and settings", role="provenance", source=source,
              notes=[n for n in notes if n])  # fmt: skip


def holm_table(rep, conf, source, summ):
    """Holm over {H2, H3} as prior_summary.py --study s2 computed it:
    each member's p (the seed-replicate t's) and adjusted p, H3 outside the family when the
    coverage rule demoted it; no H4 and no H1 row (Study 2 has neither)."""
    holm = conf.get("holm") or {}
    h3_reg, h3_why = b1.h3_registered(summ, conf["h3"]) if "h3" in conf else (True, None)
    h2_reg, h2_why = b1.h2_registered(summ) if "h2" in conf else (True, None)
    rows = []
    for h, key in (("H2", "h2"), ("H3", "h3")):
        blk = conf.get(key)
        if blk is None:
            continue
        row = {"hypothesis": h, "p": blk.get("p")}
        if h in holm:
            row.update(role="confirmatory", in_holm_family=True, p=holm[h]["p"],
                       p_holm=holm[h]["p_holm"], reject=holm[h]["reject"])  # fmt: skip
            reg, why = (h2_reg, h2_why) if h == "H2" else (h3_reg, h3_why)
            if not reg:
                row.update(role="exploratory",
                           note=f"{b1.NOT_REGISTERED_H2 if h == 'H2' else b1.NOT_REGISTERED_H3}; "
                           f"{why}")  # fmt: skip
        else:
            row.update(role="exploratory", in_holm_family=False,
                       note=blk.get("role") or "not in the Holm family")  # fmt: skip
        if blk.get("seed_t"):
            row["test"] = b1._seed_t_test(blk["seed_t"])
            row["p_bootstrap"] = blk.get("p_bootstrap")
        else:
            row["test"] = b1.PRE_SEED_T
        l41 = ((conf.get("line41") or {}).get("by_hypothesis") or {}).get(h)
        if l41:
            row["line41"] = l41["case"]
        rows.append(row)
    cols = [Col("hypothesis"), Col("role"), Col("in_holm_family", "Holm family"),
            Col("test", "test"), Col("p", "$p$"), Col("p_holm", "Holm $p$"),
            Col("reject", "reject at 0.05"), Col("line41", "collapse check"),
            Col("p_bootstrap", show=False), Col("note", show=False)]  # fmt: skip
    notes = [("Holm over {H2, H3} at family-wise 0.05; Study 2 has no "
              "H4 (no B2 input) and no H1 row.")]  # fmt: skip
    if conf.get("inference") == "seed_t":
        notes.append("The p-values are the seed-replicate t's on seeds 10 to 17 (7 df): each "
                     "statistic on each seed number's runs, SE^2 = var(per seed)/8 + the task-only "
                     "bootstrap variance; the joint bootstrap's p-values are descriptive "
                     "(p_bootstrap in the CSV).")  # fmt: skip
    if conf.get("line41"):
        notes.append("Collapse check: the reading of each conclusion beside the collapse "
                     "diagnostic (unchanged for Study 2; s2_line41).")  # fmt: skip
    rep.table("s2_holm", cols, rows, caption="Study 2: Holm adjustment over H2 and H3",
              role="confirmatory", source=source, notes=notes)  # fmt: skip


def registered_complete(rep, rc_, source, spec=None):
    rows = [{"part": k, "present": v} for k, v in rc_["parts"].items()]
    notes = [f"Missing: {', '.join(rc_['missing'])}." if rc_["missing"]
             else "Every registered part is present."]  # fmt: skip
    if rc_.get("reading"):
        notes.append(f"Reading: {rc_['reading']}.")
    notes += [f"{n}." for n in rc_.get("notes") or []]
    if spec:
        notes.append(f"Analysis spec SHA-256 {spec['sha256']}; committed spec "
                     f"{spec.get('committed') or 'none'}"
                     + (f" (SHA-256 {spec['committed_sha256']})" if spec.get("committed") else "")
                     + f"; matches: {spec.get('matches_committed')}; registered (configs/s2, "
                     f"tracked, unmodified): {spec.get('registered')}.")  # fmt: skip
    rep.table("s2_registered_complete", [Col("part"), Col("present")], rows,
              caption="Study 2: registered parts in prior_summary.json", role="provenance",
              source=source, notes=notes)  # fmt: skip


# Study 2's pilot for the report: the selection rule's input, read from the selection job's
# choice.json (scripts/s2_select.py); not a Study 2 outcome. Display only.

PILOT_NOTE = ("the registered selection rule's input, read from the "
              "selection job's choice.json; not a Study 2 outcome")  # fmt: skip
TRAINING_KEYS = ("learning_rate", "grad_clip_norm", "adam_beta2")


def _training_label(row):
    """A setting's training keys as one short LaTeX cell, e.g. "lr $3\\times10^{-4}$, clip 1"."""

    def num(x):
        m, e = f"{x:.0e}".split("e")
        e = int(e)
        return f"${m}\\times10^{{{e}}}$" if m != "1" else f"$10^{{{e}}}$"

    parts = [f"lr {num(row['learning_rate'])}"] if row.get("learning_rate") is not None else []
    if row.get("grad_clip_norm") is not None:
        parts.append(f"clip {row['grad_clip_norm']:g}")
    if row.get("adam_beta2") is not None:
        parts.append(f"$\\beta_2$ {row['adam_beta2']:g}")
    return ", ".join(parts)


def collapse_label(t):
    """A setting's collapsed runs over its finished runs: collapse is known only for a finished
    run, so a setting with unfinished runs at the selection says so ("0/20 finished")."""
    lab = f"{t['n_collapsed']}/{t['n_finished']}"
    return lab if t["n_finished"] == t["n_runs"] else lab + " finished"


def pilot(rep, choice, source, status=None):
    """s2_pilot_settings, s2_pilot_priors and the figure s2_pilot from choice.json's table.

    status: {setting: text} replacing the computed status (chosen; eligible; not eligible with
    the finished count at selection), each override named in the table's notes."""
    import matplotlib.pyplot as plt
    import numpy as np

    from .tables import rc, style

    table, chosen = choice["table"], choice["chosen"]
    status = dict(status or {})
    unknown = sorted(set(status) - set(table))
    if unknown:
        raise SystemExit(f"--s2-pilot-status names settings not in the choice: {unknown}")
    rows = []
    for s, t in table.items():
        row = {"setting": s, **{k: t["training"].get(k) for k in TRAINING_KEYS},
               "n_runs": t["n_runs"], "n_finished": t["n_finished"],
               "n_collapsed": t["n_collapsed"], "collapse_rate": t["n_collapsed"] / t["n_finished"],
               "pooled_sd": t["pooled_sd"], "median_tail3": t["median_tail3"],
               "chosen": s == chosen}  # fmt: skip
        if s == chosen:
            row["status"] = "chosen"
        elif t["n_finished"] < t["n_runs"]:
            row["status"] = (f"not eligible ({t['n_finished']} of {t['n_runs']} finished at "
                             "selection)")  # fmt: skip
        else:
            row["status"] = "eligible"
        row["status"] = status.get(s, row["status"])
        rows.append(row)
    for row in rows:
        row["training"] = _training_label(row)
    cols = [Col("setting"), Col("training", render=lambda v: v),
            Col("learning_rate", "lr", show=False), Col("grad_clip_norm", "clip", show=False),
            Col("adam_beta2", "$\\beta_2$", show=False), Col("n_runs", "runs", show=False),
            Col("n_finished", "finished"), Col("n_collapsed", "collapsed"),
            Col("collapse_rate", "rate", digits=3, show=False),
            Col("pooled_sd", "pooled SD", digits=3), Col("median_tail3", "median tail-3", digits=4),
            Col("status", render=lambda v: f"\\parbox[t]{{3.0cm}}{{\\raggedright {v}}}")]  # fmt: skip
    n_each = ", ".join(sorted({str(t["n_runs"]) for t in table.values()}))
    notes = [f"Each setting has {n_each} runs (all priors and seeds read).",
             f"Chosen: {chosen}. " + "; ".join(choice.get("reasons", [])) + ".",
             (f"Path {choice.get('path')}, fallback {choice.get('fallback')}, seeds "
              f"{choice.get('seeds_read')}; written {choice.get('written_at')}.")]  # fmt: skip
    notes += [f"The status of {k} given at the report: {v}." for k, v in status.items()]
    rep.table("s2_pilot_settings", cols, rows, caption="Study 2's pilot: collapse rate, pooled SD "
              f"and median tail-3 stratified ratio per setting ({PILOT_NOTE})",
              role="descriptive", source=source, notes=notes)  # fmt: skip
    prow = []
    for s, t in table.items():
        by = {}
        for r in t["runs"]:
            by.setdefault(r["prior"], []).append(r)
        for p, rs in by.items():
            tails = [r["tail3_stratified"] for r in rs if r.get("tail3_stratified") is not None]
            prow.append({"setting": s, "prior": p, "n_runs": len(rs),
                         "n_collapsed": sum(bool(r.get("collapsed")) for r in rs),
                         "median_tail3": float(np.median(tails)) if tails else None})  # fmt: skip
    rep.table("s2_pilot_priors", [Col("setting"), Col("prior"), Col("n_runs", "runs"),
              Col("n_collapsed", "collapsed"), Col("median_tail3", "median tail-3", digits=4)],
              prow, caption=f"Study 2's pilot per setting and prior ({PILOT_NOTE})",
              role="descriptive", source=source)  # fmt: skip
    fb, cats = style()
    settings = list(table)

    def draw(path):
        with plt.rc_context(rc()):
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.2))
            fig.patch.set_facecolor(fb.SURFACE)
            x = np.arange(len(settings))
            rate = [table[s]["n_collapsed"] / table[s]["n_finished"] for s in settings]
            a1.bar(
                x, rate, width=0.6, color=[cats[1] if s == chosen else cats[0] for s in settings]
            )
            for xi, s, v in zip(x, settings, rate):
                a1.text(xi, v, collapse_label(table[s]), ha="center",
                        va="bottom", fontsize=6, color=fb.INK2)  # fmt: skip
            a1.set_xticks(x, settings)
            a1.set_ylabel("share of finished runs collapsed", fontsize=7)
            a1.set_ylim(0, max(max(rate) * 1.3, 0.05))
            for xi, s in zip(x, settings):
                rs = table[s]["runs"]
                ok = [r["tail3_stratified"] for r in rs if r.get("tail3_stratified") is not None
                      and not r.get("collapsed")]  # fmt: skip
                bad = [r["tail3_stratified"] for r in rs if r.get("tail3_stratified") is not None
                       and r.get("collapsed")]  # fmt: skip
                jit = np.linspace(-0.15, 0.15, max(len(ok), 1))[: len(ok)]
                a2.scatter(xi + jit, ok, s=8, color=cats[0], label="run" if xi == 0 else None)
                if bad:
                    a2.scatter([xi] * len(bad), bad, s=12, marker="x", color=cats[2],
                               label="collapsed run" if xi == 0 else None)  # fmt: skip
            a2.set_xticks(x, settings)
            a2.set_yscale("log")
            a2.set_ylabel("tail-3 stratified ratio", fontsize=7)
            a2.legend(fontsize=6, frameon=False)
            for ax in (a1, a2):
                fb._style(ax)
            fig.tight_layout()
            fig.savefig(path)
            plt.close(fig)

    rep.figure("s2_pilot", draw, caption=f"Study 2's pilot: collapsed share per setting (the chosen "
               f"one, {chosen}, highlighted) and every run's tail-3 stratified ratio ({PILOT_NOTE})",
               role="descriptive", source=source)  # fmt: skip
