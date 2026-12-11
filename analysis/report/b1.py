"""B1's tables and figures from scripts/prior_summary.py's output JSON (and H4's numbers from a B2
summary when given).

Every number is read from the JSON; nothing registered is recomputed here. The only arithmetic is
a unit conversion (a point value divided by its measure's fixed unit R(f_Q), as prior_exp's
*_over_unit keys do) and the per-K means in the H3 figure, drawn as a visual guide only.

H2 and H3 are confirmatory and form the Holm family, with H4 only when it is confirmatory (the
deadline rule); the named contrasts are descriptive; the analyses without unstable or collapsed
runs are sensitivity analyses. Where prior_summary.py records H2 as demoted by the power rule or
H3 as exploratory under the incomplete-B1 rule, the report formats that reading and Holm family
as given and never applies Holm itself. With the seed-replicate t, its statistic, SE, t, df and p
are shown as deciding and the joint bootstrap's intervals and p as descriptive. Also formatted:
H3's family term, O2, H2's sign reading, the named (S, V4e1.6) contrast, the power and seed
rules, coverage, the collapse diagnostic and registered_complete.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .tables import Col, fmt, rc, style, tex_escape

MEASURE_TEX = {"Pp": "$P'$", "Qj": "$Q_j$", "S": "$S$"}
CI_KEY = {"joint": "ci", "corrected": "ci_seed_corrected"}
H4_THRESHOLD = 0.5  # H4 (registered): the share removed r above 1/2

# what this module formats; anything else in the JSON is listed in the manifest (not_formatted)
KNOWN = {
    "": {"git", "versions", "inputs", "evalsets", "sets", "design", "design_rng", "n_boot",
         "seed", "seeds", "network_outcome", "stability", "pairs", "skipped", "joint",
         "confirmatory", "sensitivity_excluding_unstable", "descriptive", "seed_rule",
         "registered_complete", "h2_power", "analysis_spec", "coverage",
         "collapse", "sensitivity_excluding_collapsed",
         "sensitivity_excluding_unstable_or_collapsed",
         # dirty-tree testing flag, the B2 input record, pairs outside H3
         "testing_dirty_ok", "b2_input", "outside_h3"},
    "confirmatory": {"ci", "h2", "h3", "estimates", "contrasts", "h4", "holm", "holm_note",
                     "inference", "seed_t", "line41"},
    "confirmatory.h2": {"near_pairs", "near_rule", "margin", "combine", "by_measure", "p", "note",
                        "sign_reading", "confirmatory", "role", "inference", "seed_t",
                        "p_bootstrap", "by_measure_role"},
    "confirmatory.h3": {"outcome", "covariates", "coefficient", "side", "fit", "p", "cluster",
                        "family_term", "sensitivity", "singletons", "note", "confirmatory",
                        "role", "inference", "seed_t", "p_bootstrap", "n_pairs",
                        "n_pairs_analysed", "computed"},
    "descriptive": {"named_contrast", "bayes_map"},
    "sensitivity_excluding_unstable": {"rule", "excluded_runs", "excluded_pairs", "joint",
                                       "confirmatory", "excluded_from_h3_only", "b2_h4_record",
                                       "b2_excluded_runs", "h3_coverage"},
    # the collapse diagnostic and sensitivity analyses (a), (b)
    "collapse": {"rule", "reference", "band", "first_step", "n_runs", "n_collapsed", "runs",
                 "by_prior_size", "by_seed", "sets_used", "interpretation"},
    "sensitivity_excluding_collapsed": {"rule", "excluded_runs", "excluded_pairs",
                                        "excluded_pairs_by_K", "joint", "confirmatory",
                                        "excluded_from_h3_only", "b2_h4_record",
                                        "b2_excluded_runs", "h3_coverage"},
    "sensitivity_excluding_unstable_or_collapsed": {"rule", "excluded_runs", "excluded_pairs",
                                                    "excluded_pairs_by_K", "joint",
                                                    "confirmatory", "excluded_from_h3_only",
                                                    "b2_h4_record", "b2_excluded_runs",
                                                    "h3_coverage"},
}  # fmt: skip


def not_formatted(summ):
    out = []
    for path, keys in KNOWN.items():
        node = summ
        for part in filter(None, path.split(".")):
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict):
            out += [f"{path}.{k}" if path else k for k in node if k not in keys]
    return out


def _measure(v):
    return MEASURE_TEX.get(v) or fmt(v)


def _pair(S, j):
    return f"{'+'.join(S) if isinstance(S, list) else S} + {j}"


def _split_outcome(outcome):
    m, _, key = outcome.partition(".")
    scaled = key.endswith("_over_unit")
    return m, key.removesuffix("_over_unit"), scaled


def h2_exploratory(power):
    """The power rule's registered reading (--power) records H2 as exploratory."""
    return bool(power and (power.get("decision") or {}).get("h2_exploratory"))


def h2_demoted(conf):
    """The power rule's demotion as prior_summary.py records it (--h2-power): h2.confirmatory
    false."""
    return ((conf or {}).get("h2") or {}).get("confirmatory") is False


def h3_demoted(conf):
    """The incomplete-B1 rule as prior_summary.py records it: h3.confirmatory false, with its role
    (below the coverage thresholds)."""
    h3 = (conf or {}).get("h3") or {}
    return h3.get("confirmatory") is False and bool(h3.get("role"))


RECORD_KEYS = ("path", "sha256")  # what prior_summary.py adds to the --power output it read


def power_record(summ, power, power_source=None):
    """The power rule's output the report reads: prior_summary.json's h2_power (the --h2-power
    record it read) when it holds one, else the --power file. Both given: they must be the same
    record, or the report would mix two power rules; it refuses."""
    rec = summ.get("h2_power")
    if rec is None:
        return power
    if power is not None:
        own = {k: v for k, v in rec.items() if k not in RECORD_KEYS}
        if own != power:
            raise SystemExit(f"--power: {power_source or 'the power file'} is not the power record "
                             f"prior_summary.json read (h2_power, from {rec.get('path')}); give "
                             "the --h2-power file of that run, or no --power")  # fmt: skip
    return rec


def _is_h2(h):
    return h == "H2" or h.startswith("H2_")  # combine "each": H2_<measure>


def check_power_rule(summ, power, source=None):
    """When the power rule (--power) records H2 as exploratory, H2 leaves the Holm family, and
    the adjusted p-values of the remaining family are registered quantities that
    prior_summary.py computes (--h2-power). A prior_summary.json run
    without --h2-power still has H2 in its family: the report does not apply Holm again in a
    second place, it refuses."""
    if h2_exploratory(power) and summ.get("h2_power") is None:
        name = source or "the B1 summary"
        raise SystemExit(f"--power records H2 as exploratory, but {name} was written "
                         "without --h2-power, so its Holm family still "
                         "holds H2; re-run scripts/prior_summary.py with --h2-power <that power "
                         "file> (it records the demotion and its own Holm family) and give the "
                         "new prior_summary.json")  # fmt: skip


def check_b2_input(summ, b2_sha, b2_source=None):
    """The --b2 file must be the B2 summary (or status record) prior_summary.py read: the same
    SHA-256 as its b2_input record. A summary written before the
    record falls back to check_h4's comparison of r and p."""
    rec = summ.get("b2_input")
    if rec is None or b2_sha is None:
        return
    if rec.get("sha256") != b2_sha:
        raise SystemExit(f"--b2: {b2_source or 'the B2 file'} (SHA-256 {b2_sha[:12]}) is not the "
                         f"B2 {rec.get('kind')} prior_summary.json read ({rec.get('path')}, "
                         f"SHA-256 {str(rec.get('sha256'))[:12]}); give that file")  # fmt: skip


UNREGISTERED_NOTE = (
    "Exploratory: prior_summary.json's registered_complete records this run as not the registered "
    "analysis (reading: {reading}; missing: {missing}); no reading in this output is confirmatory"
)
UNREGISTERED_ROW = "exploratory (not the registered analysis, b1_registered_complete)"


def unregistered_note(summ):
    """The not-registered note when registered_complete.registered_analysis is not true, else
    None."""
    rc_ = (summ or {}).get("registered_complete")
    if rc_ is None or rc_.get("registered_analysis") is True:
        return None
    return UNREGISTERED_NOTE.format(reading=rc_.get("reading") or "none recorded",
                                    missing="; ".join(rc_.get("missing") or []) or "none")  # fmt: skip


class Unregistered:
    """rep for the hypothesis outputs of a run that is not the registered analysis: a
    confirmatory table or figure is written as exploratory, every row role that starts with
    "confirmatory" reads UNREGISTERED_ROW, and the note naming registered_complete's reading and
    missing parts comes first."""

    def __init__(self, rep, note):
        self._rep, self._note = rep, note

    def __getattr__(self, name):
        return getattr(self._rep, name)

    def table(self, name, cols, rows, *, caption, role, source, notes=()):
        rows = [{**r, "role": UNREGISTERED_ROW}
                if str(r.get("role") or "").startswith("confirmatory") else r for r in rows]  # fmt: skip
        return self._rep.table(name, cols, rows, caption=caption,
                               role="exploratory" if role == "confirmatory" else role,
                               source=source, notes=[self._note, *notes])  # fmt: skip

    def figure(self, name, draw, *, caption, role, source):
        if role == "confirmatory":
            caption, role = caption + " (exploratory: not the registered analysis)", "exploratory"
        return self._rep.figure(name, draw, caption=caption, role=role, source=source)


def render(rep, summ, source, b2=None, seed_rule=None, power=None, power_source=None,
           b2_sha=None, b2_source=None):  # fmt: skip
    """All B1 outputs from one prior_summary.json (b2: the parsed h4 block of a B2 summary;
    seed_rule: (the --seed-rule output, its name), checked against the summary's own rule;
    power: the --power output, checked against the summary's h2_power when it holds one, and
    read for the power rule only when it does not; b2_sha: the --b2 file's SHA-256, checked
    against the summary's b2_input). Returns True when the power table was written from the
    summary's h2_power. A summary whose registered_complete records it as not the registered
    analysis has every hypothesis output written as exploratory (Unregistered)."""
    rep.not_formatted += not_formatted(summ)
    conf = summ.get("confirmatory")
    kind = conf["ci"] if conf else "joint"
    check_h4(conf, b2)
    check_b2_input(summ, b2_sha, b2_source)
    note = unregistered_note(summ)
    hyp = Unregistered(rep, note) if note and conf is not None else rep
    power = power_record(summ, power, power_source)
    check_power_rule(summ, power, source)
    explo = h2_demoted(conf) or h2_exploratory(power)
    provenance(rep, summ, source, kind)
    coverage_table(rep, summ, source)
    rule = summ.get("seed_rule")
    if rule is not None and seed_rule is not None:
        check_seed_rule(rule, seed_rule[0], seed_rule[1])
    if rule is not None:
        seed_rule_table(rep, rule, source)
    elif seed_rule is not None:
        seed_rule_table(rep, *seed_rule)
    if "joint" in summ:
        outcomes(rep, summ, source, kind)
    else:
        rep.skip("b1_outcomes", "prior_summary.json has no joint block (fewer than two seeds or "
                 "no analysed pair)")  # fmt: skip
    if conf is None:
        for block in ("b1_h2_tost", "b1_h3_regression", "b1_holm", "b1_contrasts"):
            rep.skip(block, "prior_summary.json has no confirmatory block (run without "
                     "--analysis)")  # fmt: skip
    else:
        if "h2" in conf:
            h2_table(hyp, conf, source, explo, summ)
            h2_forest(hyp, summ, conf, source, explo)
            if "sign_reading" in conf["h2"]:
                sign_reading(rep, conf["h2"]["sign_reading"], source)
        else:
            rep.skip("b1_h2_tost", "the analysis spec has no h2")
        if "h3" in conf and conf["h3"].get("fit") is None:
            for block in ("b1_h3_regression", "b1_h3_outcome_vs_K", "b1_h3_family_term"):
                rep.skip(block, f"H3 not computed: {conf['h3'].get('note')}")
        elif "h3" in conf:
            h3_table(hyp, conf, source, summ)
            h3_figure(hyp, summ, conf, source)
            family_term_table(hyp, conf, source, summ)
            ai_split_table(rep, summ, source)
            ai_split_by_K_table(rep, summ, source)  # appendix
            ai_split_figure(rep, summ, source)  # display only
        else:
            rep.skip("b1_h3_regression", "the analysis spec has no h3")
        if conf.get("estimates"):
            estimates_table(rep, conf, source, summ)
        holm_table(hyp, conf, source, summ, explo)
        line41_table(hyp, conf, source)
        confirmatory_summary(hyp, conf, source)  # display only
        contrasts(rep, conf, source)
    named_contrast(rep, summ, source)
    bayes_map_table(rep, summ, source)
    bayes_map_scatter(rep, summ, source)  # display only
    h4_table(hyp, conf, source, b2)
    collapse_table(rep, summ, source)  # collapse to a constant predictor
    collapse_by_K_table(rep, summ, source)  # appendix
    sensitivity(rep, summ, source)
    sensitivity_compare(rep, summ, source)  # display only
    power_realised(rep, summ, source, power)  # display only
    if "registered_complete" in summ:
        registered_complete(rep, summ["registered_complete"], source, summ.get("analysis_spec"))
    if "h2_power" in summ:
        power_table(rep, summ["h2_power"], source)
        return True
    return False


def provenance(rep, summ, source, kind):
    no = summ.get("network_outcome", {})
    unstable = [u["run"] for u in summ.get("stability", {}).get("unstable", [])]
    rows = [
        ("analysis commit", summ["git"]["commit"]),
        ("analysis tree dirty", summ["git"]["dirty"]),
        ("--allow-dirty", summ["git"].get("allow_dirty")),
        # the test device flag and the B2 input read
        ("--testing-dirty-ok (a test device)", summ.get("testing_dirty_ok")),
        ("B2 input", None if summ.get("b2_input") is None
         else f"{summ['b2_input'].get('kind')}: {summ['b2_input'].get('path')}"),
        ("B2 input SHA-256", (summ.get("b2_input") or {}).get("sha256")),
        # B2's full analysis stopped on its own checks
        *([("B2 full-analysis failure", (summ["b2_input"]["full_failure"] or {}).get("path")),
           ("B2 full-analysis failure SHA-256",
            (summ["b2_input"]["full_failure"] or {}).get("sha256"))]
          if "full_failure" in (summ.get("b2_input") or {}) else []),
        ("training commits", summ["inputs"]["training_commits"]),
        ("runs", summ["inputs"]["n_runs"]),
        ("seeds per prior", summ["seeds"]),
        ("pairs analysed", len(summ["pairs"])),
        ("pairs skipped", len(summ["skipped"])),
        ("network outcome", no.get("kind")),
        ("tail steps", no.get("steps")),
        ("bootstrap resamples", summ["n_boot"]),
        ("bootstrap seed", summ["seed"]),
        ("seed mode", summ.get("joint", {}).get("seed_mode")),
        ("CI kind", kind),
        ("unstable runs (rule 1.4)", unstable or "none"),
        ("design RNG", None if summ.get("design_rng") is None
         else ", ".join(f"{k} {v}" for k, v in summ["design_rng"].items())),
    ]  # fmt: skip
    rep.table("b1_provenance", [Col("quantity"), Col("value")],
              [{"quantity": q, "value": v} for q, v in rows],
              caption="B1 analysis: inputs and settings", role="provenance", source=source)  # fmt: skip


def coverage_table(rep, summ, source):
    """The analysed design pairs over the design's per K and overall, as prior_summary.py records
    them (coverage, the incomplete-B1 rule), with
    the threshold of H3's coverage rule for each row and whether it is met, and the skipped pairs.
    Nothing is recomputed: the shares, thresholds and decisions are the JSON's."""
    cov = summ.get("coverage")
    if cov is None:
        rep.skip("b1_coverage", "prior_summary.json has no coverage block (written by an earlier "
                 "version of prior_summary.py)")  # fmt: skip
        return
    h3 = cov["h3"]
    rows = [{"K": k, "analysed": v["analysed"], "total": v["total"], "share": v["share"],
             "in_h3": v.get("in_h3", v["analysed"]), "min_share": h3["min_share_per_K"],
             "meets": k not in h3["failing_K"], "skipped": v["skipped"],
             "outside_h3": v.get("outside_h3")} for k, v in cov["by_K"].items()]  # fmt: skip
    rows.append({"K": "all", "analysed": cov["n_analysed"], "total": cov["n_design_pairs"],
                 "share": cov["share"], "in_h3": cov.get("n_in_h3", cov["n_analysed"]),
                 "min_share": h3["min_share"], "meets": h3["meets_overall"], "skipped": None,
                 "outside_h3": None})  # fmt: skip
    cols = [Col("K", "$K$"), Col("analysed"), Col("total"), Col("share"),
            Col("in_h3", "in H3's fit"), Col("min_share", "H3 threshold"), Col("meets", "met"),
            Col("skipped", show=False), Col("outside_h3", show=False)]  # fmt: skip
    if cov.get("complete") and cov.get("stated_time_reading"):
        # a complete B1: the stated time does not apply
        when = (f"Analysis time {cov['analysis_time']} (prior_summary.py's clock). "
                f"{cov['stated_time_reading']}. {cov['reading']}.")  # fmt: skip
    else:
        when = (f"Analysis time {cov['analysis_time']} (prior_summary.py's clock); at or after "
                f"the stated time: {'yes' if cov['at_or_after_stated_time'] else 'no'}. "
                f"{cov['reading']}.")  # fmt: skip
    notes = [f"{cov['rule']}.",
             f"H3 confirmatory under the coverage rule: {'yes' if h3['meets'] else 'no'}"
             + (f" (counted on {h3['counted_on']})." if h3.get("counted_on") else "."),
             f"Stated time: {cov['stated_time_note']}.", when,
             (f"Unfinished runs (no eval_summary.json; --skip-missing "
              f"{'given' if cov.get('skip_missing') else 'not given'}): "
              f"{', '.join(cov['unfinished_runs']) or 'none'}.")]  # fmt: skip
    outside = [s for v in cov["by_K"].values() for s in v.get("outside_h3") or []]
    if outside:  # analysed for H2 and O2, outside H3's offset fit
        notes.append(f"Analysed, outside H3's singleton-offset fit ({len(outside)}; their "
                     f"singleton prior lacks a seed): {'; '.join(outside)}.")  # fmt: skip
    skipped = [s for v in cov["by_K"].values() for s in v["skipped"]]
    if skipped:
        notes.append(f"Skipped pairs ({len(skipped)}; reasons in prior_summary.json's skipped): "
                     f"{'; '.join(skipped)}.")  # fmt: skip
    hp = cov.get("h2_power_realised")
    if hp is not None:
        notes.append("H2's power rule on the realised near set: " + (
            f"{hp['applied']} ({len(hp['near_pairs'])} of {hp['n_near_design']} near pairs "
            "analysed)." if hp.get("computed") else f"{hp['note']}."))  # fmt: skip
    rep.table("b1_coverage", cols, rows, caption="B1 design pairs analysed, per K",
              role="provenance", source=source, notes=notes)  # fmt: skip


def outcomes(rep, summ, source, kind):
    """The primary outcomes per design pair (OUTCOMES["primary"]): E_j on Q_j against f_P', and
    the existing families' gap and change on S, with the joint-bootstrap CIs of the registered
    kind."""
    J = summ["joint"]
    feats = {(tuple(p["features"]["S"]), p["features"]["j"]): p["features"] for p in summ["pairs"]}
    ck = CI_KEY[kind]
    rows = []
    for o in J["pairs"]:
        f = feats[(tuple(o["S"]), o["j"])]
        pt, ci, u = o["point"], o[ck], o["unit"]
        rows.append({
            "S": "+".join(o["S"]), "j": o["j"], "K": f["K"],
            "E_j": pt["Qj"]["G_Pp"], "E_j_ci_lo": ci["Qj"]["G_Pp"][0],
            "E_j_ci_hi": ci["Qj"]["G_Pp"][1], "E_j_over_unit": pt["Qj"]["G_Pp"] / u["Qj"],
            "S_gap": pt["S"]["gap"], "S_gap_ci_lo": ci["S"]["gap"][0],
            "S_gap_ci_hi": ci["S"]["gap"][1], "S_gap_over_unit": pt["S"]["gap"] / u["S"],
            "S_change": pt["S"]["delta_N"], "S_change_ci_lo": ci["S"]["delta_N"][0],
            "S_change_ci_hi": ci["S"]["delta_N"][1], "unit_Qj": u["Qj"], "unit_S": u["S"],
        })  # fmt: skip
    cols = [Col("S"), Col("j"), Col("K", "$K$"), Col("E_j", "$E_j$"),
            Col("E_j_ci_lo", "lo"), Col("E_j_ci_hi", "hi"),
            Col("E_j_over_unit", "$E_j/R_{Q_j}(f_j)$"), Col("S_gap", "gap on $S$"),
            Col("S_gap_ci_lo", "lo"), Col("S_gap_ci_hi", "hi"), Col("S_gap_over_unit", show=False),
            Col("S_change", "change on $S$", show=False), Col("S_change_ci_lo", show=False),
            Col("S_change_ci_hi", show=False), Col("unit_Qj", show=False),
            Col("unit_S", show=False)]  # fmt: skip
    rep.table("b1_outcomes", cols, rows, caption="B1 primary outcomes per design pair",
              role="descriptive", source=source,
              notes=[(f"95% CIs from the joint bootstrap ({kind}); the outcomes H2 and H3 test. "
                      "Per-pair CIs are descriptive; the registered tests are in b1_h2_tost and "
                      "b1_h3_regression.")])  # fmt: skip


# the start of prior_summary.py's registered_complete key for H2's TOST (all three measures, IUT)
H2_PART = "H2 TOST per measure"
NOT_REGISTERED_H2 = "not the registered H2 statement (b1_registered_complete)"
H2_UNREG_ROLE = "exploratory (not the registered H2 statement, b1_registered_complete)"


def h2_registered(summ):
    """(registered, reason): whether the summary's H2 is the registered statement, by
    prior_summary.py's own record (its registered_complete part "H2 TOST per measure (Pp, Qj, S),
    IUT"). A summary without that record is not labelled registered. Analogous to
    h3_registered."""
    parts = ((summ or {}).get("registered_complete") or {}).get("parts") or {}
    rec = [v for k, v in parts.items() if k.startswith(H2_PART)]
    if not rec:
        return False, "prior_summary.json holds no registered_complete record of H2"
    if not rec[0]:
        return False, "registered_complete records H2's TOST as not the registered statement"
    return True, None


SEED_T_TEST = "seed-replicate t"  # b1_holm's "test" when the seed-replicate t decides
PRE_SEED_T = "joint bootstrap (before the seed-replicate t)"  # prior_summary.PRE_SEED_T


def _seed_t_test(st):
    """The "test" label of a hypothesis tested by the seed-replicate t, with the df of its own
    seed_t block (3 for H2 and H3 on B1's four seeds, 2 for H4 on B2's three); without a df,
    the bare name."""
    df = (st or {}).get("df")
    return SEED_T_TEST if df is None else f"{SEED_T_TEST} ({df} df)"


def _per_seed(values):
    """A seed-t's per-seed values as one CSV cell, full precision ("v0; v1; v2")."""
    return None if values is None else "; ".join(repr(float(v)) for v in values)


H2_SEED_T_COLS = [
    Col("measure", "measure", render=_measure), Col("n_near_pairs", "near pairs"),
    Col("point", "pooled gap$/R(f_Q)$"), Col("se", "SE"), Col("df", "df"),
    Col("ci_lo", "90\\% $t$ lo"), Col("ci_hi", "90\\% $t$ hi"), Col("margin", show=False),
    Col("t_lower", show=False), Col("t_upper", show=False), Col("p_lower", "$p_-$"),
    Col("p_upper", "$p_+$"), Col("p", "$p$"), Col("equivalent", "equivalent"),
    Col("boot_ci_lo", "boot.\\ lo"), Col("boot_ci_hi", "boot.\\ hi"),
    Col("p_bootstrap", show=False), Col("var_seed", show=False), Col("var_task", show=False),
    Col("per_seed", show=False), Col("ci_kind", show=False), Col("boot_ci_kind", show=False),
    Col("role", show=False), Col("note", show=False),
]  # fmt: skip


def _h2_seed_t_rows(h2, st, rows, kind):
    """b1_h2_tost's rows under the seed-replicate t: per measure the seed-t TOST (deciding) with
    the joint bootstrap's 90% interval and p beside it (descriptive); the summary row's p is H2's
    (the seed-t IUT) with the bootstrap IUT p beside it."""
    out = []
    for r in rows:
        m = r["measure"]
        t = st["by_measure"].get(m)
        if t is None:  # the summary row
            out.append({**r, "ci_kind": "seed_t", "p_bootstrap": h2.get("p_bootstrap"),
                        "df": st.get("df"), "boot_ci_kind": kind})  # fmt: skip
            continue
        ci = t.get("ci") or [None, None]
        out.append({**r, "point": t.get("point"), "se": t.get("se"), "df": t.get("df"),
                    "ci_lo": ci[0], "ci_hi": ci[1], "t_lower": t.get("t_lower"),
                    "t_upper": t.get("t_upper"), "p_lower": t.get("p_lower"),
                    "p_upper": t.get("p_upper"), "p": t.get("p"),
                    "equivalent": t.get("equivalent"), "boot_ci_lo": r["ci_lo"],
                    "boot_ci_hi": r["ci_hi"], "p_bootstrap": r["p"], "var_seed": t.get("var_seed"),
                    "var_task": t.get("var_task"), "per_seed": _per_seed(t.get("per_seed")),
                    "ci_kind": "seed_t", "boot_ci_kind": kind,
                    "note": t.get("note")})  # fmt: skip
    return out


def h2_table(rep, conf, source, explo=False, summ=None):
    h2 = conf["h2"]
    reg, why = h2_registered(summ)
    role = "exploratory" if explo or not reg else "confirmatory"
    row_role = role if reg else H2_UNREG_ROLE
    rows = []
    for m, r in h2["by_measure"].items():
        rows.append({"measure": m, "n_near_pairs": r["n_pairs"], "point": r["point"],
                     "ci_lo": r["ci"][0], "ci_hi": r["ci"][1], "margin": r["margin"],
                     "p_lower": r["p_lower"], "p_upper": r["p_upper"], "p": r["p"],
                     "equivalent": r["equivalent"], "ci_kind": r["kind"],
                     "role": row_role, "note": None})  # fmt: skip
    iut = h2["combine"] == "iut"
    # with combine "each" every measure is its own hypothesis in Holm (H2_<measure>), so the
    # summary row carries no p of its own
    rows.append({"measure": "H2 (all measures)" if iut else "H2 (each measure separately)",
                 "n_near_pairs": len(h2["near_pairs"]), "p": h2["p"] if iut else None,
                 "margin": h2["margin"], "ci_kind": conf["ci"], "role": row_role,
                 "note": h2.get("note")})  # fmt: skip
    cols = [Col("measure", "measure", render=_measure), Col("n_near_pairs", "near pairs"),
            Col("point", "pooled gap$/R(f_Q)$"), Col("ci_lo", "90\\% lo"), Col("ci_hi", "90\\% hi"),
            Col("margin", show=False), Col("p_lower", "$p_-$"), Col("p_upper", "$p_+$"),
            Col("p", "$p$"), Col("equivalent", "equivalent"), Col("ci_kind", show=False),
            Col("role", show=False), Col("note", show=False)]  # fmt: skip
    st = h2.get("seed_t")
    if st:  # the seed-replicate t decides; the bootstrap describes
        rows, cols = _h2_seed_t_rows(h2, st, rows, conf["ci"]), H2_SEED_T_COLS
    near = ", ".join(_pair(S, j) for S, j in h2["near_pairs"]) or "none"
    notes = [(f"TOST at margin +/-{h2['margin']} R(f_Q) per measure, pooled over the near pairs; "
              f"combine: {h2['combine']} (the IUT p is the largest measure p); CI kind "
              f"{conf['ci']}."), f"Near pairs ({h2.get('near_rule', 'B0 ci.csv')}): {near}."]  # fmt: skip
    if st:
        notes[0] = (f"Deciding test: the seed-replicate t. Per "
                    "measure, the pooled gap/R(f_Q) over the near pairs is computed on each seed "
                    "number's runs; SE^2 = var(per seed)/n + the task-only bootstrap variance; TOST "
                    f"at margin +/-{h2['margin']} R(f_Q) on {st.get('df')} df, its 90% t interval "
                    f"the equivalence interval; combine: {h2['combine']} (the IUT p is the largest "
                    "measure p). The joint bootstrap's 90% interval and p (boot. lo, hi; CI kind "
                    f"{conf['ci']}) are descriptive.")  # fmt: skip
    if h2.get("note"):
        notes.append(h2["note"])
    if explo and "realised near set" in (h2.get("role") or ""):
        # demoted on the realised near set, after B1's data
        notes.append("Exploratory: the power rule recomputed on the realised near set (the "
                     "analysed near pairs; b1_coverage) "
                     "records H2 as exploratory; H2 is not in the Holm family.")  # fmt: skip
    elif explo:
        notes.append("Exploratory: the power rule (b1_h2_power) records H2 as "
                     "exploratory before any B1 data; H2 is not in the Holm family.")  # fmt: skip
    if h2.get("role"):
        notes.append(f"prior_summary.json: {h2['role']}.")
    notes += line41_notes(conf, "H2")
    if not reg:
        notes.insert(0, f"Exploratory: {NOT_REGISTERED_H2}; {why}.")
    rep.table("b1_h2_tost", cols, rows, caption="H2: equivalence of the network and Bayes gains "
              "on near pairs", role=role, source=source, notes=notes)  # fmt: skip


def h2_forest(rep, summ, conf, source, explo=False):
    """One panel per measure: each near pair's gap/R(f_Q) with its 95% joint CI (descriptive)
    and the pooled statistic with its 90% TOST interval, against the +/- margin. Under the
    seed-replicate t the pooled row is its 90% t interval and p
    (deciding), with the joint bootstrap's pooled 90% interval just below it (descriptive)."""
    h2 = conf["h2"]
    if not h2["near_pairs"] or not h2["by_measure"]:
        rep.skip("b1_h2_forest", h2.get("note") or "H2 has no near pair")
        return
    if "joint" not in summ:
        rep.skip("b1_h2_forest", "prior_summary.json has no joint block")
        return
    fb, cats = style()
    ck = CI_KEY[conf["ci"]]
    index = {("+".join(o["S"]), o["j"]): o for o in summ["joint"]["pairs"]}
    pairs = [index[(S, j)] for S, j in h2["near_pairs"]]
    labels = [_pair(o["S"], o["j"]) for o in pairs] + ["pooled (TOST)"]
    measures = list(h2["by_measure"])
    margin = h2["margin"]

    def draw(path):
        with plt.rc_context(rc()):
            fig, axes = plt.subplots(1, len(measures), sharey=True, squeeze=False,
                                     figsize=(2.2 * len(measures) + 0.9, 1.5 + 0.22 * len(labels)))  # fmt: skip
            fig.patch.set_facecolor(fb.SURFACE)
            ys = np.arange(len(pairs), 0, -1)  # pairs top-down, the pooled row at 0
            for ax, m in zip(axes[0], measures):
                for y, o in zip(ys, pairs):
                    u = o["unit"][m]
                    lo, hi = (v / u for v in o[ck][m]["gap"])
                    ax.plot([lo, hi], [y, y], color=cats[0], lw=1.0)
                    ax.plot(o["point"][m]["gap"] / u, y, "o", color=cats[0], ms=3.5,
                            label=f"near pair, 95% CI (joint bootstrap, {conf['ci']})"
                            if y == ys[0] else None)  # fmt: skip
                r = h2["by_measure"][m]
                st = (h2.get("seed_t") or {}).get("by_measure", {}).get(m)
                if st and st.get("ci"):  # the deciding interval (seed-replicate t)
                    ax.plot(r["ci"], [-0.25, -0.25], color=cats[2], lw=1.0)
                    ax.plot(r["point"], -0.25, "s", color=cats[2], ms=3,
                            label="pooled, 90% CI (joint bootstrap, descriptive)")  # fmt: skip
                    r = st
                ax.plot(r["ci"], [0, 0], color=cats[1], lw=1.6)
                ax.plot(r["point"], 0, "D", color=cats[1], ms=4.5,
                        label=("pooled over near pairs, 90% t interval (seed-replicate t, "
                               f"{st['df']} df, deciding)" if st and st.get("ci")
                               else "pooled over near pairs, 90% CI (TOST)"))  # fmt: skip
                for sgn in (-1, 1):
                    ax.axvline(sgn * margin, color=fb.INK2, lw=0.8, ls=(0, (3, 2)),
                               label=f"TOST margin \u00b1{margin:g} R(f_Q)" if sgn > 0 else None)  # fmt: skip
                # solid, in ink: the gridlines use fb.GRID, so the zero line must not
                ax.axvline(0, color=fb.INK2, lw=0.6, zorder=1, label="zero gap")
                lo, hi = ax.get_xlim()  # both margin lines inside the limits, off the spines
                pad = 0.08 * (max(hi, margin) - min(lo, -margin))
                ax.set_xlim(min(lo, -margin - pad), max(hi, margin + pad))
                eq = "equivalent" if r["equivalent"] else "not equivalent"
                ax.set_title(f"{MEASURE_TEX.get(m, m)}\n{eq}, p = {r['p']:.3g}", fontsize=7,
                             loc="left")  # fmt: skip
                ax.set_xlabel("gap / R(f_Q)", fontsize=7)
                ax.set_ylim(-0.7, len(pairs) + 0.7)
                fb._style(ax)
            axes[0][0].set_yticks([*ys, 0], labels)
            handles, names = axes[0][0].get_legend_handles_labels()
            fig.legend(handles, names, fontsize=6, frameon=False, loc="lower center", ncol=3)
            fig.tight_layout(rect=(0, 0.1, 1, 1))
            fig.savefig(path)
            plt.close(fig)

    reg, _ = h2_registered(summ)
    caption = "H2: near pairs and the pooled TOST per measure"
    if not reg:
        caption += f" (exploratory: {NOT_REGISTERED_H2})"
    rep.figure("b1_h2_forest", draw, caption=caption,
               role="exploratory" if explo or not reg else "confirmatory", source=source)  # fmt: skip


# the start of prior_summary.py's registered_complete key for H3
H3_PART = "H3 is the registered statement"
NOT_REGISTERED_H3 = "not the registered H3 statement (b1_registered_complete)"
# H3 below the incomplete-B1 rule's coverage thresholds
H3_DEMOTED_ROW = "exploratory (H3's test, outside Holm: B1 incomplete)"
H3_DEMOTED_CAPTION = ("H3: B1's registered regression (exploratory: below the coverage "
                      "thresholds)")  # fmt: skip


def h3_registered(summ, h3):
    """(registered, reason): whether the summary's H3 is the registered statement. The judgment is
    prior_summary.py's own (its registered_complete part "H3 is the registered statement ...",
    which compares H3 with its REGISTERED_H3), and the covariates must also be
    prior_exp.REGISTERED_COVARIATES; nothing registered is restated here. A summary without that
    record is not labelled registered."""
    from cpfn.eval import prior_exp

    parts = ((summ or {}).get("registered_complete") or {}).get("parts") or {}
    rec = [v for k, v in parts.items() if k.startswith(H3_PART)]
    if not rec:
        return False, "prior_summary.json holds no registered_complete record of H3"
    if not rec[0]:
        return False, "registered_complete records H3 as not the registered statement"
    if list(h3.get("covariates") or []) != list(prior_exp.REGISTERED_COVARIATES):
        return False, (f"H3's covariates ({', '.join(h3.get('covariates') or [])}) are not "
                       f"the registered ones ({', '.join(prior_exp.REGISTERED_COVARIATES)})")  # fmt: skip
    return True, None


def h3_table(rep, conf, source, summ=None):
    h3 = conf["h3"]
    reg, why = h3_registered(summ, h3)
    demoted = h3_demoted(conf)  # the incomplete-B1 rule
    fit, cl = h3["fit"], h3["cluster"]
    rows = []
    for term in fit["coef"]:
        tested = term == h3["coefficient"]
        if reg and demoted:
            role = H3_DEMOTED_ROW if tested else "registered model term"
        elif reg:
            role = (
                f"confirmatory (H3, one-sided {h3['side']})" if tested else "registered model term"
            )
        else:
            role = (
                "exploratory (H3's test, not the registered statement)" if tested else "model term"
            )
        rows.append({"term": term, "coef": fit["coef"][term], "ci_lo": fit["ci"][term][0],
                     "ci_hi": fit["ci"][term][1], "p_greater": fit["p_greater"][term],
                     "p_less": fit["p_less"][term], "cluster_ci_lo": cl["ci"][term][0],
                     "cluster_ci_hi": cl["ci"][term][1],
                     "p_registered": h3["p"] if tested else None, "role": role,
                     "rank": fit.get("rank"), "n_params": fit.get("n_params")})  # fmt: skip
    cols = [Col("term", "term", render=_term), Col("coef", "coefficient"),
            Col("ci_lo", "95\\% lo"), Col("ci_hi", "95\\% hi"), Col("p_greater", "$p_>$"),
            Col("p_less", "$p_<$"), Col("cluster_ci_lo", "cluster lo"),
            Col("cluster_ci_hi", "cluster hi"), Col("p_registered", show=False),
            Col("role", show=False), Col("rank", show=False), Col("n_params", show=False)]  # fmt: skip
    st = h3.get("seed_t")
    if st:  # the seed-replicate t decides; the bootstrap describes
        for r in rows:
            tested = r["term"] == h3["coefficient"]
            r.update({k: (st.get(v) if tested else None) for k, v in
                      (("seed_t_point", "point"), ("seed_t_se", "se"), ("seed_t_t", "t"),
                       ("seed_t_df", "df"), ("var_seed", "var_seed"), ("var_task", "var_task"))})  # fmt: skip
            r["per_seed"] = _per_seed(st.get("per_seed")) if tested else None
        cols = [Col("term", "term", render=_term), Col("coef", "coefficient"),
                Col("seed_t_se", "SE"), Col("seed_t_t", "$t$"), Col("seed_t_df", "df"),
                Col("p_registered", "$p$"), Col("ci_lo", "boot.\\ lo"), Col("ci_hi", "boot.\\ hi"),
                Col("p_greater", "boot.\\ $p_>$"), Col("p_less", "boot.\\ $p_<$"),
                Col("cluster_ci_lo", "cluster lo"), Col("cluster_ci_hi", "cluster hi"),
                Col("seed_t_point", show=False), Col("var_seed", show=False),
                Col("var_task", show=False), Col("per_seed", show=False), Col("role", show=False),
                Col("rank", show=False), Col("n_params", show=False)]  # fmt: skip
    notes = [(f"Outcome {h3['outcome']} on {', '.join(map(_term_text, h3['covariates']))}; "
              f"{fit['n']} design "
              f"pairs; joint bootstrap ({conf['ci']}, {fit['n_boot']} resamples, conditional on "
              f"the bank and the design). H3 reads b_{h3['coefficient']}, one-sided "
              f"{h3['side']}: p = {h3['p']:.3g}."),
             (f"Cluster bootstrap by {cl['cluster']} ({cl['n_clusters']} clusters) reported "
              "alongside, not tested.")]  # fmt: skip
    if st:
        p = "not tested" if st.get("p") is None else f"p = {st['p']:.3g}"
        notes[0] = (f"Outcome {h3['outcome']} on {', '.join(map(_term_text, h3['covariates']))}; "
                    f"{fit['n']} design pairs. Deciding test: the seed-replicate t"
                    ": b_" + h3["coefficient"] + " fitted on "
                    "each seed number's runs, SE^2 = var(per seed)/n + the task-only bootstrap "
                    f"variance, t on {st.get('df')} df, one-sided {h3['side']}: {p}. The joint "
                    f"bootstrap's 95% interval and p ({conf['ci']}, {fit['n_boot']} resamples; "
                    "boot.) are descriptive.")  # fmt: skip
    if h3.get("family_term"):
        notes.append(f"Family term: {h3['family_term']}; the fixed-effect and no-term fits are "
                     "in b1_h3_family_term.")  # fmt: skip
    if fit.get("offset"):
        notes.append(f"Offset: {fit['offset']}.")
    if "rank" in fit:
        notes.append(f"Fit rank {fit['rank']} of {fit['n_params']} parameters"
                     + (" (rank deficient: not identified)." if fit.get("rank_deficient")
                        else " (identified).") )  # fmt: skip
    if h3.get("note"):
        notes.append(h3["note"])
    if st and st.get("rank_by_seed"):  # every seed's fit
        ranks = ", ".join(f"seed {k}: {v}" for k, v in st["rank_by_seed"].items())
        bad = st.get("rank_deficient_seeds") or []
        notes.append(f"Seed-t fits' rank of {st.get('n_params')} parameters per seed: {ranks}"
                     + (f"; rank deficient on seed(s) {bad}: not identified." if bad else "."))  # fmt: skip
    if h3.get("n_pairs") is not None and h3.get("n_pairs") != h3.get("n_pairs_analysed"):
        notes.append(f"H3's singleton-offset fit uses {h3['n_pairs']} of the "
                     f"{h3['n_pairs_analysed']} analysed pairs (the others lack their singleton "
                     "prior's runs; they stay in H2 and O2).")  # fmt: skip
    notes.append("A/I split of E_j: b1_h3_ai_split (per pair, descriptive).")
    notes += line41_notes(conf, "H3")
    if not reg:
        notes.insert(0, f"Exploratory: {NOT_REGISTERED_H3}; {why}.")
    caption = ("H3: B1's registered regression" if reg
               else "H3's regression (exploratory: not the registered H3 statement)")  # fmt: skip
    if demoted:  # prior_summary.py's role, as given (b1_coverage)
        notes.insert(0, f"Role: {h3['role']} (b1_coverage).")
        if reg:
            caption = H3_DEMOTED_CAPTION
    rep.table("b1_h3_regression", cols, rows, caption=caption,
              role="confirmatory" if reg and not demoted else "exploratory", source=source,
              notes=notes)  # fmt: skip


# the registered covariates by their registered names (prior_exp.REGISTERED_COVARIATES); other terms keep their code names, escaped
TERM_TEX = {"K": "$K$", "intercept": "intercept", "log_novelty": "log novelty",
            "d_rel": r"$d_\mathrm{rel}$", "spread_k2": r"spread ($K\geq2$)",
            "in_range_k2": r"inside range ($K\geq2$)",
            "spread_x_in_k2": r"spread $\times$ inside"}  # fmt: skip


# the same names in plain text, for the notes (which are escaped)
TERM_TEXT = {"log_novelty": "log novelty", "d_rel": "signed relative difficulty d_rel",
             "spread_k2": "spread (K >= 2)", "in_range_k2": "inside range (K >= 2)",
             "spread_x_in_k2": "spread x inside"}  # fmt: skip


def _term(t):
    return TERM_TEX.get(t, tex_escape(t))


def _term_text(t):
    return TERM_TEXT.get(t, t)


OUTCOME_LABEL = {"G_Pp": "E_j", "gap": r"\mathrm{gap}", "delta_N": r"\mathrm{change}"}
UNIT_LABEL = {"Qj": "R_{Q_j}(f_j)"}  # other measures: R(f_Q)
MEASURE_MATH = {"Pp": "P'", "Qj": "Q_j", "S": "S"}


def _outcome_label(m, key, scaled):
    """An axis label (mathtext) for an outcome key such as Qj.G_Pp_over_unit."""
    base = OUTCOME_LABEL.get(key, rf"\mathrm{{{key.replace('_', '-')}}}")
    unit = rf"\,/\,{UNIT_LABEL.get(m, 'R(f_Q)')}" if scaled else ""
    on = "" if (m, key) == ("Qj", "G_Pp") else rf"\ \mathrm{{on}}\ {MEASURE_MATH.get(m, m)}"
    return f"${base}{unit}{on}$"


def h3_figure(rep, summ, conf, source):
    """H3's outcome per design pair against K (95% joint CIs), with the per-K mean as a guide
    and b_K with its CI from the fit in the title. Under the singleton family term
    the points are E_j per pair, not H3's outcome E_j(K) - E_j(alone): prior_summary.json holds
    no per-pair offset. The figure is then descriptive and its y label says "not offset"; only the
    title's b_K belongs to the registered fit."""
    if "joint" not in summ:
        rep.skip("b1_h3_outcome_vs_K", "prior_summary.json has no joint block")
        return
    h3 = conf["h3"]
    m, key, scaled = _split_outcome(h3["outcome"])
    ck = CI_KEY[conf["ci"]]
    feats = {(tuple(p["features"]["S"]), p["features"]["j"]): p["features"] for p in summ["pairs"]}
    pts = []
    for o in summ["joint"]["pairs"]:
        u = o["unit"][m] if scaled else 1.0
        K = feats[(tuple(o["S"]), o["j"])]["K"]
        pts.append((K, o["point"][m][key] / u, *(v / u for v in o[ck][m][key])))
    fb, cats = style()
    c = h3["coefficient"]
    fit = h3["fit"]
    offset = h3.get("family_term") == "singleton"
    reg, _ = h3_registered(summ, h3)
    ylabel = _outcome_label(m, key, scaled) + (" (not offset)" if offset else "")

    def draw(path):
        with plt.rc_context(rc()):
            fig, ax = plt.subplots(figsize=(3.4, 2.4))
            fig.patch.set_facecolor(fb.SURFACE)
            Ks = sorted({p[0] for p in pts})
            for K in Ks:
                sel = [p for p in pts if p[0] == K]
                xs = K + (np.linspace(-0.25, 0.25, len(sel)) if len(sel) > 1 else np.zeros(1))
                for x, (_, y, lo, hi) in zip(xs, sel):
                    ax.plot([x, x], [lo, hi], color=cats[0], lw=0.6, alpha=0.7)
                ax.plot(xs, [p[1] for p in sel], "o", color=cats[0], ms=3,
                        label="design pair, 95% CI" if K == Ks[0] else None)  # fmt: skip
                ax.plot([K - 0.35, K + 0.35], [np.mean([p[1] for p in sel])] * 2, color=cats[1],
                        lw=1.6, label="mean per K (guide)" if K == Ks[0] else None)  # fmt: skip
            ax.axhline(0, color=fb.INK2, lw=0.6, label="zero excess" if key == "G_Pp" else "zero")
            ax.set_xticks(Ks)
            ax.set_xlabel("K (families in the parent prior)", fontsize=7)
            ax.set_ylabel(ylabel, fontsize=7)
            lo, hi = fit["ci"][c]
            term = f" ({h3['family_term']} fit)" if h3.get("family_term") else ""
            test = f"seed-replicate t, {h3['seed_t']['df']} df, " if h3.get("seed_t") else ""
            boot = "boot. " if h3.get("seed_t") else ""
            ax.set_title(f"b_{c}{term} = {fit['coef'][c]:.3g} {boot}[{lo:.3g}, {hi:.3g}]\n"
                         f"p ({test}{h3['side']}) = {h3['p']:.3g}", fontsize=7, loc="left")  # fmt: skip
            ax.legend(fontsize=6, frameon=False, loc="best")
            fb._style(ax)
            fig.tight_layout()
            fig.savefig(path)
            plt.close(fig)

    # prior_summary.json holds no singleton's E_j(alone) per pair, so the points are E_j; the
    # slope in the title is H3's fit (with the offset when family_term is singleton), called
    # registered only when h3_registered says so
    fit_name = "the registered fit" if reg else f"the fit ({NOT_REGISTERED_H3})"
    caption = "H3's outcome against K" + ("" if reg else f" ({NOT_REGISTERED_H3})")
    if offset:
        caption = ("E_j per design pair against K (descriptive: the points and the per-K means "
                   f"are not offset by E_j(alone); the title's b_K is {fit_name} of "
                   "E_j(K) - E_j(alone), whose per-pair offsets are not in prior_summary.json)")  # fmt: skip
    if h3_demoted(conf):  # the incomplete-B1 rule: H3 is outside the Holm family
        reg = False
        caption += " (H3 exploratory: below the coverage thresholds)"
    role = "descriptive" if offset else "confirmatory" if reg else "exploratory"
    rep.figure("b1_h3_outcome_vs_K", draw, caption=caption, role=role, source=source)


def _h4_record(conf, b2):
    """H4's record: prior_summary's confirmatory.h4 (read by it from b2_summary.json) when it
    holds r, else the B2 summary's h4 block given with --b2."""
    h4 = (conf or {}).get("h4")
    if h4 is not None and "r" in h4:
        return h4, "prior_summary.json confirmatory.h4"
    if b2 is not None:
        return b2, "b2_summary.json h4"
    return h4, "prior_summary.json confirmatory.h4"


def check_h4(conf, b2):
    """The B2 summary given with --b2 must be the one prior_summary.py read: the same r, and the
    same p of the spec's CI kind, or, under the seed-replicate t, the same seed-t p. Otherwise the report would mix two analyses; it refuses."""
    h4 = (conf or {}).get("h4")
    if h4 is None or "r" not in h4 or b2 is None:
        return
    p = (b2.get("p_by_kind") or {}).get(conf["ci"], b2.get("p"))
    which = f"p of ci {conf['ci']}"
    if h4.get("seed_t") is not None:  # the seed-replicate t decides
        p, which = (b2.get("seed_t") or {}).get("p"), "p of the seed-replicate t"
    r = b2.get("r", b2.get("share_removed"))
    if r != h4["r"] or p != h4["p"]:
        raise SystemExit(f"--b2: H4 in this b2_summary.json (r {r}, {which} {p}) differs from the "
                         f"H4 prior_summary.json read (r {h4['r']}, p {h4['p']}, from "
                         f"{h4.get('source')}); give the b2_summary.json that prior_summary.py "
                         "read")  # fmt: skip


def full_failure_note(full):
    """The note on B2's full analysis stopping on a check only it makes, from prior_summary.py's
    record of b2_summary.py's b2_full_failure.json (b1_h4 and b2_deadline)."""
    return (f"B2's full analysis (scripts/b2_summary.py) stopped on a check only it makes "
            f"({full.get('check')}, run {full.get('run')}): {full.get('message')}. B1's analysis "
            "proceeds without a B2 summary, on B2's deadline record, and H4 is not computable, "
            "exploratory, outside Holm.")  # fmt: skip


def h4_table(rep, conf, source, b2):
    """H4's slot: whether it is in the Holm family (the deadline rule) and the share removed r
    with its CI against 1/2, from prior_summary's confirmatory.h4 (H4 from scripts/b2_summary.py)
    or from a B2 summary given alone."""
    if conf is None and b2 is None:
        return
    holm = (conf or {}).get("holm")
    in_family = bool(holm) and "H4" in holm
    awaiting = conf is not None and holm is None and bool(conf.get("holm_note"))
    rec, origin = _h4_record(conf, b2)
    rec = rec or {}
    deadline = rec.get("deadline") or {}
    ci = rec.get("ci") or [None, None]
    confirmatory = rec.get("confirmatory")
    row = {"hypothesis": "H4", "in_holm_family": in_family or awaiting, "awaiting_p": awaiting,
           "r": rec.get("r", rec.get("share_removed")), "ci_lo": ci[0], "ci_hi": ci[1],
           "p": holm["H4"]["p"] if in_family else rec.get("p"),
           "threshold": rec.get("null", H4_THRESHOLD),
           "ci_kind": rec.get("ci_kind", (conf or {}).get("ci")),
           "confirmatory": confirmatory, "deadline_met": deadline.get("confirmatory"),
           "record": rec.get("record", origin if rec else None),
           "n_pairs": rec.get("n_pairs"), "role": rec.get("role"),
           "note": (conf or {}).get("holm_note")}  # fmt: skip
    cols = [Col("hypothesis"), Col("in_holm_family", "in Holm family"),
            Col("awaiting_p", show=False), Col("r", "$r$"), Col("ci_lo", "95\\% lo"),
            Col("ci_hi", "95\\% hi"), Col("threshold", "against"), Col("p", "$p$"),
            Col("ci_kind", show=False), Col("confirmatory", "confirmatory"),
            Col("deadline_met", show=False), Col("record", show=False),
            Col("n_pairs", "B2 pairs"), Col("role", show=False), Col("note", show=False)]  # fmt: skip
    # not confirmatory: "reported as exploratory" (the deadline rule).
    # With a B1 summary the role follows its Holm family, as b1_holm's H4 row does; the B2
    # record's flag stays in the "confirmatory" (deadline met) column. With
    # --b2 alone there is no Holm family yet, and the B2 record's deadline flag decides.
    role = ("confirmatory" if (in_family or awaiting or (conf is None and confirmatory))
            else "exploratory")  # fmt: skip
    notes = [("H4 is confirmatory only if every registered B2 run finished by the cutoff "
              f"{deadline.get('cutoff', 'Dec 1, 2026, 12:00 EST')}; r, "
              "its CI and p come from scripts/b2_summary.py, B2's own joint bootstrap.")]  # fmt: skip
    st = rec.get("seed_t")
    if st:  # the seed-replicate t of the per-seed r decides
        row.update(p=holm["H4"]["p"] if in_family else st.get("p"),
                   p_bootstrap=rec.get("p_bootstrap", rec.get("p")), seed_t_point=st.get("point"),
                   seed_t_se=st.get("se"), seed_t_t=st.get("t"), seed_t_df=st.get("df"),
                   per_seed=_per_seed(st.get("per_seed")), test=_seed_t_test(st))  # fmt: skip
        cols = [Col("hypothesis"), Col("in_holm_family", "in Holm family"),
                Col("awaiting_p", show=False), Col("seed_t_point", "mean $r_s$"),
                Col("seed_t_se", "SE"), Col("seed_t_t", "$t$"), Col("seed_t_df", "df"),
                Col("threshold", "against"), Col("p", "$p$"), Col("r", "pooled $r$"),
                Col("ci_lo", "boot.\\ lo"), Col("ci_hi", "boot.\\ hi"),
                Col("p_bootstrap", show=False), Col("per_seed", show=False),
                Col("test", show=False), Col("ci_kind", show=False),
                Col("confirmatory", "confirmatory"), Col("deadline_met", show=False),
                Col("record", show=False), Col("n_pairs", "B2 pairs"), Col("role", show=False),
                Col("note", show=False)]  # fmt: skip
        notes[0] = ("H4 is confirmatory only if every registered B2 run finished by the cutoff "
                    f"{deadline.get('cutoff', 'Dec 1, 2026, 12:00 EST')}. "
                    "Deciding test: the seed-replicate t: r_s "
                    "on each seed number's B2 runs, SE^2 = var(r_s)/n + the task-only bootstrap "
                    f"variance, one-sided t of r > 1/2 on {st.get('df')} df. The pooled r, its 95% "
                    "interval and its bootstrap p (B2's own joint bootstrap, "
                    "scripts/b2_summary.py; boot.) are descriptive.")  # fmt: skip
    if st and rec.get("point") is not None:  # the registered point is the mean of r_s
        notes.append("H4's point is the mean of the per-seed r_s (mean r_s), the "
                     "registered estimate; the pooled r is a descriptive "
                     "estimate.")  # fmt: skip
    if rec.get("role"):
        notes.append(f"Role: {rec['role']}.")
    if rec.get("rule"):
        notes.append(rec["rule"] + ".")
    if rec.get("failed_runs"):  # failed B2 runs count as unfinished
        row["failed_runs"] = "; ".join(f["run"] for f in rec["failed_runs"])
        cols.append(Col("failed_runs", show=False))
        notes.append(
            "B2 runs that failed their run checks, treated like unfinished runs (H4 not "
            "computable): "
            + "; ".join(f"{f['run']} ({f['why']})" for f in rec["failed_runs"])
            + "."
        )
    full = rec.get("full_failure")
    if full:  # B2's full analysis stopped on its own checks
        row.update(full_failure_check=full.get("check"), full_failure_run=full.get("run"))
        cols += [Col("full_failure_check", show=False), Col("full_failure_run", show=False)]
        notes.append(full_failure_note(full))
    notes.append(P10_NOTE)  # every B2 result
    notes += line41_notes(conf, "H4")
    rep.table("b1_h4", cols, [row], caption="H4: share of the added family's excess removed "
              "(K = 1, B2's arms)", role=role, source=source, notes=notes)  # fmt: skip


def holm_table(rep, conf, source, summ=None, explo=False):
    holm = conf.get("holm")  # prior_summary.py's family and adjusted p-values, as given
    h3_reg, h3_why = h3_registered(summ, conf["h3"]) if "h3" in conf else (True, None)
    h2_reg, h2_why = h2_registered(summ) if "h2" in conf else (True, None)
    rows = []
    if holm:
        for h in sorted(holm):
            r = holm[h]
            row = {"hypothesis": h, "role": "confirmatory", "in_holm_family": True,
                   "p": r["p"], "p_holm": r["p_holm"], "reject": r["reject"]}  # fmt: skip
            if h == "H3" and not h3_reg:  # in prior_summary.py's family as given, but not H3
                row.update(role="exploratory", note=f"{NOT_REGISTERED_H3}; {h3_why}")
            if _is_h2(h) and not h2_reg:  # likewise for H2
                row.update(role="exploratory", note=f"{NOT_REGISTERED_H2}; {h2_why}")
            rows.append(row)
    explo_note = "exploratory by the power rule (b1_h2_power); not in the Holm family"
    demoted = h2_demoted(conf)
    if demoted and conf["h2"].get("role"):
        explo_note = conf["h2"]["role"]
    # an empty family (every hypothesis demoted) is a family, not "Holm waits"
    if holm is not None and demoted and not any(_is_h2(h) for h in holm):  # as recorded
        rows.append({"hypothesis": "H2", "role": "exploratory", "in_holm_family": False,
                     "p": conf["h2"]["p"], "note": explo_note})  # fmt: skip
    h3_out = h3_demoted(conf)  # the incomplete-B1 rule, as prior_summary.py recorded
    if holm is not None and h3_out and "H3" not in holm:
        rows.append({"hypothesis": "H3", "role": "exploratory", "in_holm_family": False,
                     "p": conf["h3"]["p"], "note": conf["h3"]["role"]})  # fmt: skip
    if holm is None:  # Holm waits for H4's p (holm_note): the family's members and their raw p
        for h, key in (("H2", "h2"), ("H3", "h3")):
            if key in conf:
                out = (h == "H2" and explo) or (h == "H3" and h3_out)
                note = (explo_note if h == "H2" else conf["h3"]["role"]) if out else conf.get(
                    "holm_note")  # fmt: skip
                unreg = (h == "H3" and not h3_reg) or (h == "H2" and not h2_reg)
                if unreg:
                    note = (f"{NOT_REGISTERED_H3}; {h3_why}" if h == "H3"
                            else f"{NOT_REGISTERED_H2}; {h2_why}")  # fmt: skip
                rows.append({"hypothesis": h,
                             "role": "exploratory" if out or unreg else "confirmatory",
                             "in_holm_family": not out, "p": conf[key]["p"], "note": note})  # fmt: skip
    if not any(r["hypothesis"] == "H4" for r in rows):
        awaiting = holm is None and conf.get("holm_note")
        h4 = conf.get("h4") or {}
        note = (conf.get("holm_note") if awaiting else
                f"{h4['role']}: reported as exploratory" if h4.get("role") else
                "not confirmatory in this analysis spec: reported as exploratory (the "
                "deadline rule)")  # fmt: skip
        rows.append({"hypothesis": "H4", "role": "confirmatory" if awaiting else "exploratory",
                     "in_holm_family": bool(awaiting), "p": h4.get("p"), "note": note})  # fmt: skip
    rows.append(
        {
            "hypothesis": "H1",
            "role": "descriptive",
            "in_holm_family": False,
            "note": "B0 Bayes-side result, (K + 1) Delta_B(P')",
        }
    )
    for name, e in (conf.get("estimates") or {}).items():
        rows.append({"hypothesis": name, "role": "descriptive", "in_holm_family": False,
                     "note": f"{e.get('role', 'registered estimate')} (b1_estimates)"})  # fmt: skip
    for c in conf.get("contrasts", []):
        rows.append({"hypothesis": c["name"], "role": "descriptive", "in_holm_family": False,
                     "note": "named contrast (b1_contrasts); not in the Holm family"})  # fmt: skip
    nc = ((summ or {}).get("descriptive") or {}).get("named_contrast") or {}
    if nc.get("status") == "computed":
        rows.append({"hypothesis": nc["name"], "role": "descriptive", "in_holm_family": False,
                     "note": f"{nc['role']} (b1_named_contrast)"})  # fmt: skip
    # the test behind each hypothesis' p (the seed-replicate t; in summaries of the earlier spec
    # form, the joint bootstrap), with the joint bootstrap's p beside a seed-t p (descriptive)
    for r in rows:
        key = {"H2": "h2", "H3": "h3", "H4": "h4"}.get("H2" if _is_h2(r["hypothesis"])
                                                    else r["hypothesis"])  # fmt: skip
        if key is None:
            continue
        blk = conf.get(key) or {}
        r["test"] = _seed_t_test(blk["seed_t"]) if blk.get("seed_t") else PRE_SEED_T
        if blk.get("seed_t"):
            r["p_bootstrap"] = blk.get("p_bootstrap")
        h = "H2" if _is_h2(r["hypothesis"]) else r["hypothesis"]
        l41 = ((conf.get("line41") or {}).get("by_hypothesis") or {}).get(h)
        if l41:  # the line41 block: each conclusion's reading beside the collapse diagnostic
            r["line41"] = l41["case"]
    cols = [
        Col("hypothesis"),
        Col("role"),
        Col("in_holm_family", "Holm family"),
        Col("test", "test"),
        Col("p", "$p$"),
        Col("p_holm", "Holm $p$"),
        Col("reject", "reject at 0.05"),
        Col("line41", "collapse check"),
        Col("p_bootstrap", show=False),
        Col("note", show=False),
    ]
    notes = [n for n in (conf.get("holm_note"),) if n]
    if conf.get("line41"):
        notes.append("Collapse check: the reading of each conclusion beside the collapse "
                     "diagnostic (b1_line41): no_collapsed_run, robust, "
                     "withheld or exploratory.")  # fmt: skip
    if conf.get("inference") == "seed_t":
        notes.append("The p-values are the seed-replicate t's (each statistic on each seed "
                     "number's runs, t on n - 1 df); the family and levels are unchanged; the "
                     "joint bootstrap's p-values are descriptive (p_bootstrap in the CSV).")  # fmt: skip
    rep.table("b1_holm", cols, rows, caption="Holm adjustment over the confirmatory family",
              role="confirmatory", source=source, notes=notes)  # fmt: skip


def contrasts(rep, conf, source):
    cs = conf.get("contrasts", [])
    if not cs:
        rep.skip("b1_contrasts", "the analysis spec names no contrast")
        return
    rows = [{"name": c["name"], "a": _pair(*c["a"]), "b": _pair(*c["b"]), "outcome": c["outcome"],
             "point": c["point"], "ci_lo": c["ci"][0], "ci_hi": c["ci"][1],
             "p_greater": c["p_greater"], "p_less": c["p_less"], "ci_kind": c["kind"],
             "role": c.get("role")} for c in cs]  # fmt: skip
    cols = [
        Col("name"),
        Col("a"),
        Col("b"),
        Col("outcome", show=False),
        Col("point", "a $-$ b"),
        Col("ci_lo", "95\\% lo"),
        Col("ci_hi", "95\\% hi"),
        Col("p_greater", "$p_>$"),
        Col("p_less", "$p_<$"),
        Col("ci_kind", show=False),
        Col("role", show=False),
    ]
    rep.table("b1_contrasts", cols, rows, caption="Named contrasts of design pairs",
              role="descriptive", source=source,
              notes=["On the same joint resamples; descriptive, not in the Holm family."])  # fmt: skip


COLLAPSE_SKIP = ("prior_summary.json has no {key} block (prior_summary.py run without "
                 "--collapse-ref, or by an earlier version of it)")  # fmt: skip
# the sensitivity analyses (key, table, caption, reason to skip, note when nothing is removed):
# rule 1.4's, and the collapse rule's (a) without collapsed and (b) without unstable or collapsed
SENSITIVITY = (
    ("sensitivity_excluding_unstable", "b1_sensitivity",
     "Rule 1.4 sensitivity analysis: unstable runs removed",
     "prior_summary.json has no sensitivity block",
     "No unstable run: the sensitivity analysis is the main analysis.", "unstable"),
    ("sensitivity_excluding_collapsed", "b1_sensitivity_collapsed",
     "Sensitivity analysis (a), collapsed runs removed",
     COLLAPSE_SKIP.format(key="sensitivity_excluding_collapsed"),
     "No collapsed run: sensitivity analysis (a) is the main analysis.", "collapsed"),
    ("sensitivity_excluding_unstable_or_collapsed", "b1_sensitivity_unstable_or_collapsed",
     "Sensitivity analysis (b), unstable or collapsed runs removed",
     COLLAPSE_SKIP.format(key="sensitivity_excluding_unstable_or_collapsed"),
     "No unstable or collapsed run: sensitivity analysis (b) is the main analysis.",
     "unstable or collapsed"),
)  # fmt: skip


def sensitivity(rep, summ, source):
    """The sensitivity tables, one per analysis of SENSITIVITY that prior_summary.json holds:
    b1_sensitivity (rule 1.4), and with --collapse-ref b1_sensitivity_collapsed (a) and
    b1_sensitivity_unstable_or_collapsed (b), whose rows add the excluded pairs per K and whose
    notes add the collapse block's interpretation sentences."""
    for key, name, caption, why, none_note, what in SENSITIVITY:
        sens = summ.get(key)
        if sens is None:
            rep.skip(name, why)
            continue
        _sensitivity_table(rep, summ, sens, source, name, caption, none_note, what)


def _h3_identified(h3):
    """An H3 block's identification: its joint-bootstrap fit and, under the seed-replicate t,
    every seed's fit; None without a fit."""
    if not h3 or "fit" not in h3 or h3["fit"] is None:
        return None
    st = h3.get("seed_t")
    return not h3["fit"].get("rank_deficient") and (st is None or bool(st.get("identified")))


def _sensitivity_table(rep, summ, sens, source, name, caption, none_note, what="unstable"):
    main, alt = summ.get("confirmatory") or {}, sens.get("confirmatory") or {}
    by_K = [{"quantity": f"excluded pairs, K = {k}", "main": None,
             "sensitivity": f"{v['excluded']} of {v['total']}"}
            for k, v in (sens.get("excluded_pairs_by_K") or {}).items()]  # fmt: skip
    rows = [{"quantity": "excluded runs", "main": None,
             "sensitivity": "; ".join(sens["excluded_runs"]) or "none"},
            {"quantity": "excluded pairs", "main": None,
             "sensitivity": "; ".join(_pair(S, j) for S, j in sens["excluded_pairs"]) or "none"},
            *by_K,
            {"quantity": "pairs analysed", "main": len(summ.get("joint", {}).get("pairs", [])),
             "sensitivity": len(sens["joint"]["pairs"]) if "joint" in sens else None}]  # fmt: skip
    if sens.get("excluded_from_h3_only"):  # out of H3's offset fit only
        rows.append({"quantity": "pairs outside H3's offset fit only", "main": None,
                     "sensitivity": "; ".join(_pair(S, j) for S, j in
                                              sens["excluded_from_h3_only"])})  # fmt: skip
    if "b2_excluded_runs" in sens:  # B2's removed runs, behind H4
        rows.append({"quantity": "excluded B2 runs (H4)", "main": None,
                     "sensitivity": "; ".join(sens["b2_excluded_runs"]) or "none"})  # fmt: skip
    # under the seed-replicate t its point and p decide and are shown together; the joint
    # bootstrap's beside them, labelled descriptive
    if "h2" in main:
        a2 = alt.get("h2") or {}
        if main["h2"].get("seed_t"):
            rows += [{"quantity": "H2 p (seed-replicate t, deciding)", "main": main["h2"]["p"],
                      "sensitivity": a2.get("p")},
                     {"quantity": "H2 p (joint bootstrap, descriptive)",
                      "main": main["h2"].get("p_bootstrap"),
                      "sensitivity": a2.get("p_bootstrap")}]  # fmt: skip
        else:
            rows.append({"quantity": "H2 p", "main": main["h2"]["p"], "sensitivity": a2.get("p")})
    if "h3" in main and main["h3"].get("fit") is not None:
        c = main["h3"]["coefficient"]
        a3 = alt.get("h3") or {}
        coef = (a3.get("fit") or {}).get("coef", {}).get(c)
        if main["h3"].get("seed_t"):
            rows += [{"quantity": f"H3 b_{c} (seed-replicate t: mean of per-seed fits, deciding)",
                      "main": main["h3"]["seed_t"].get("point"),
                      "sensitivity": (a3.get("seed_t") or {}).get("point")},
                     {"quantity": "H3 p (seed-replicate t, deciding)", "main": main["h3"]["p"],
                      "sensitivity": a3.get("p")},
                     {"quantity": f"H3 b_{c} (joint bootstrap, descriptive)",
                      "main": main["h3"]["fit"]["coef"][c], "sensitivity": coef},
                     {"quantity": "H3 p (joint bootstrap, descriptive)",
                      "main": main["h3"].get("p_bootstrap"),
                      "sensitivity": a3.get("p_bootstrap")}]  # fmt: skip
        else:
            rows += [{"quantity": f"H3 b_{c}", "main": main["h3"]["fit"]["coef"][c],
                      "sensitivity": coef},
                     {"quantity": "H3 p", "main": main["h3"]["p"], "sensitivity": a3.get("p")}]  # fmt: skip
        if "rank_deficient" in main["h3"]["fit"]:
            rows.append({"quantity": "H3 identified", "main": _h3_identified(main["h3"]),
                         "sensitivity": _h3_identified(a3)})  # fmt: skip
    if (main.get("h4") or {}).get("p") is not None:
        a4 = alt.get("h4") or {}
        if main["h4"].get("seed_t"):
            rows += [{"quantity": "H4 point (mean of per-seed r, deciding)",
                      "main": main["h4"]["seed_t"].get("point"),
                      "sensitivity": (a4.get("seed_t") or {}).get("point")},
                     {"quantity": "H4 p (seed-replicate t, deciding)", "main": main["h4"]["p"],
                      "sensitivity": a4.get("p")},
                     {"quantity": "H4 pooled r (descriptive)", "main": main["h4"].get("r"),
                      "sensitivity": a4.get("r")},
                     {"quantity": "H4 p (joint bootstrap, descriptive)",
                      "main": main["h4"].get("p_bootstrap"),
                      "sensitivity": a4.get("p_bootstrap")}]  # fmt: skip
        else:
            rows.append({"quantity": "H4 p", "main": main["h4"]["p"], "sensitivity": a4.get("p")})
        rows.append({"quantity": "H4 record", "main": main["h4"].get("record"),
                     "sensitivity": a4.get("record")})  # fmt: skip
    hc = sens.get("h3_coverage")
    if hc is not None:  # H3's coverage rule re-applied in the sensitivity analysis
        mc = (summ.get("coverage") or {}).get("h3") or {}
        rows += [{"quantity": "H3 coverage rule met (re-applied)", "main": mc.get("meets"),
                  "sensitivity": hc.get("meets")},
                 {"quantity": "pairs in H3's fit over design pairs",
                  "main": (summ.get("coverage") or {}).get("n_in_h3"),
                  "sensitivity": f"{hc.get('n_in_h3')} of {hc.get('n_design_pairs')}"}]  # fmt: skip
        if hc.get("failing_K"):
            rows.append({"quantity": "K below 50% in H3's fit", "main": None,
                         "sensitivity": ", ".join(map(str, hc["failing_K"]))})  # fmt: skip
    main_holm = main.get("holm")  # prior_summary.py's own Holm in both analyses, as given
    alt_holm = alt.get("holm") or {}
    for h, r in sorted((main_holm or {}).items()):
        rows.append({"quantity": f"Holm p {h}", "main": r["p_holm"],
                     "sensitivity": alt_holm.get(h, {}).get("p_holm")})  # fmt: skip
    notes = [sens["rule"]]
    if (alt.get("h3") or {}).get("note"):
        notes.append(f"H3 in the sensitivity analysis: {alt['h3']['note']}.")
    if hc is not None:  # H3's coverage re-applied; H2's power rule is not
        notes.append(f"{hc['reapplied']}. H2's power rule: {hc['h2_power_rule']}.")
    b2_out = sens.get("b2_excluded_runs") or []
    if not sens["excluded_runs"] and b2_out:  # only B2's H4 changed
        notes.append(f"No {what} B1 run: B1's part is the main analysis; H4 is B2's sensitivity "
                     f"analysis without its {what} runs ({sens.get('b2_h4_record')}).")  # fmt: skip
    elif not sens["excluded_runs"]:
        notes.append(none_note)
    if b2_out:
        notes.append(f"Excluded B2 runs (H4): {'; '.join(b2_out)}.")
    if name != "b1_sensitivity":  # (a) and (b): read beside the main analysis
        notes += list((summ.get("collapse") or {}).get("interpretation") or [])
    rep.table(name, [Col("quantity"), Col("main"), Col("sensitivity")], rows, caption=caption,
              role="sensitivity", source=source, notes=notes)  # fmt: skip


def collapse_table(rep, summ, source, name="b1_collapse", label="B1"):
    """The collapse diagnostic as prior_summary.py (or b2_summary.py) records it: the runs and
    collapsed runs by prior size (number of families) and by seed number, then each collapsed run with its collapsed steps and sets, its
    tail-3 ratio on each own set and whether rule 1.4 flags it. The notes carry the rule, the
    reference and the two interpretation sentences. Nothing is recomputed."""
    col = summ.get("collapse")
    if col is None:
        rep.skip(name, f"{source} has no collapse block (run without --collapse-ref, or written "
                 "by an earlier version)")  # fmt: skip
        return
    rows = [{"group": "prior size", "key": k, "runs": v["runs"], "collapsed": v["collapsed"]}
            for k, v in col["by_prior_size"].items()]  # fmt: skip
    rows += [{"group": "seed", "key": k, "runs": v["runs"], "collapsed": v["collapsed"]}
             for k, v in col["by_seed"].items()]  # fmt: skip
    for r in col["runs"]:
        tail = "; ".join(f"{k} {v}" for k, v in (r.get("tail3_ratio") or {}).items())
        rows.append({"group": "collapsed run", "key": r["run"],
                     "steps": "; ".join(str(s) for s in r["steps"]), "sets": "; ".join(r["sets"]),
                     "tail3_ratio": tail, "unstable_rule_1_4": r.get("unstable")})  # fmt: skip
    ref = col.get("reference") or {}
    count = (f"{col['n_collapsed']} of {col['n_runs']} runs collapsed. Reference "
             f"{ref.get('path')} (SHA-256 {str(ref.get('sha256'))[:12]}); band {col['band']} R0, "
             f"from step {col['first_step']}. Reported for every run; no run is dropped from the "
             "main analysis.")  # fmt: skip
    notes = [col["rule"], count, *col.get("interpretation", [])]
    cols = [Col("group"), Col("key", "prior size, seed or run"), Col("runs"), Col("collapsed"),
            Col("steps", "collapsed steps"), Col("sets", "sets"),
            Col("tail3_ratio", "tail-3 ratio"), Col("unstable_rule_1_4", "rule 1.4")]  # fmt: skip
    rep.table(name, cols, rows, caption=f"{label}: collapse to a constant predictor, collapsed runs "
              "by prior size and seed", role="diagnostic",
              source=source, notes=notes)  # fmt: skip


# Family term, estimates, sign reading, named contrast, seed and power rules ----------------------


def _fit_rows(fit, family_term, role, extra=None):
    out = []
    for term in fit["coef"]:
        out.append({**(extra or {}), "family_term": family_term, "term": term,
                    "coef": fit["coef"][term], "ci_lo": fit["ci"][term][0],
                    "ci_hi": fit["ci"][term][1], "p_greater": fit["p_greater"][term],
                    "p_less": fit["p_less"][term], "role": role, "rank": fit.get("rank"),
                    "n_params": fit.get("n_params"),
                    "rank_deficient": fit.get("rank_deficient"),
                    "reference_family": fit.get("reference_family")})  # fmt: skip
    return out


FIT_COLS = [Col("family_term", "family term", render=tex_escape), Col("term", "term", render=_term),
            Col("coef", "coefficient"), Col("ci_lo", "95\\% lo"), Col("ci_hi", "95\\% hi"),
            Col("p_greater", "$p_>$"), Col("p_less", "$p_<$"), Col("role", "role"),
            Col("rank", show=False), Col("n_params", show=False),
            Col("rank_deficient", show=False), Col("reference_family", show=False)]  # fmt: skip


def family_term_table(rep, conf, source, summ=None):
    """H3's family term: the registered primary fit
    (the family term of the spec, the singleton offset) next to the two sensitivity fits that
    prior_summary.py always reports (the family fixed effect, and no family term)."""
    h3 = conf["h3"]
    if "sensitivity" not in h3:
        rep.skip("b1_h3_family_term", "prior_summary.json's h3 has no sensitivity fits (written "
                 "by an earlier version)")  # fmt: skip
        return
    reg, why = h3_registered(summ, h3)
    demoted = h3_demoted(conf)  # the incomplete-B1 rule
    # per-term roles in the primary fit, as in b1_h3_regression: only H3's coefficient is the
    # confirmatory test
    rows = _fit_rows(h3["fit"], h3.get("family_term"), None)
    for r in rows:
        tested = r["term"] == h3["coefficient"]
        if reg and demoted:
            r["role"] = (f"{H3_DEMOTED_ROW}; primary fit" if tested
                         else "registered model term (primary fit)")  # fmt: skip
        elif reg:
            r["role"] = (f"confirmatory (H3, one-sided {h3['side']})" if tested
                         else "registered model term (primary fit)")  # fmt: skip
        else:
            r["role"] = ("exploratory (H3's test, not the registered statement; primary fit)"
                         if tested else "model term (primary fit)")  # fmt: skip
    for ft, fit in h3["sensitivity"].items():
        rows += _fit_rows(fit, ft, "sensitivity")
    notes = [(f"Outcome {h3['outcome']}; H3 reads b_{h3['coefficient']} of the primary fit. "
              "Sensitivity: the family fixed effect (one indicator per added family j but the "
              "reference) and the model without a family term.")]  # fmt: skip
    if h3["fit"].get("offset"):
        notes.append(f"Offset: {h3['fit']['offset']}.")
    if h3.get("singletons"):
        notes.append(f"Singleton priors read: {', '.join(h3['singletons'])}.")
    fe = h3["sensitivity"].get("fixed_effect")
    if fe and "rank" in fe:
        notes.append(f"Fixed effect: reference family {fe['reference_family']}, rank {fe['rank']} "
                     f"of {fe['n_params']} parameters"
                     + (" (rank deficient: minimum-norm coefficients, not identified)."
                        if fe.get("rank_deficient") else "."))  # fmt: skip
    if not reg:
        notes.insert(0, f"Exploratory: {NOT_REGISTERED_H3}; {why}.")
    if demoted:
        notes.insert(0, f"Role: {h3['role']} (b1_coverage).")
    # the table's first rows are H3's primary fit, so the table is confirmatory when H3 is the
    # registered statement and in the Holm family (exploratory otherwise); each row has its role
    rep.table("b1_h3_family_term", FIT_COLS, rows, caption="H3's family term: the primary fit "
              "and the sensitivity fits (role per row)",
              role="confirmatory" if reg and not demoted else "exploratory", source=source,
              notes=notes)  # fmt: skip


def estimates_table(rep, conf, source, summ=None):
    """The estimates (O2: gap(S)/unit on the registered covariates), with CIs and no test, and
    their sensitivity fits. O2 is labelled registered only when prior_summary.py's
    registered_complete records it so."""
    parts = ((summ or {}).get("registered_complete") or {}).get("parts") or {}
    o2_reg = any(v for k, v in parts.items() if k.startswith("O2 regression"))
    rows, notes = [], []
    all_reg = True
    for name, e in conf["estimates"].items():
        extra = {"name": name, "outcome": e["outcome"]}
        reg = name == "O2" and o2_reg
        all_reg &= reg
        role = ("registered estimate (primary)" if reg else
                "estimate (primary, not the registered O2)" if name == "O2" else
                "estimate (primary)")  # fmt: skip
        rows += _fit_rows(e["fit"], e.get("family_term"), role, extra)
        for ft, fit in (e.get("sensitivity") or {}).items():
            rows += _fit_rows(fit, ft, "sensitivity", extra)
        notes.append(f"{name}: {e['outcome']} on {', '.join(map(_term_text, e['covariates']))}; "
                     f"{e.get('role', 'registered estimate')}"
                     + ("." if reg or name != "O2" else
                        " (prior_summary.json's role); but not the registered O2: its "
                        "registered_complete records O2 as missing (b1_registered_complete)."))  # fmt: skip
    cols = [Col("name"), Col("outcome", show=False), *FIT_COLS]
    caption = "Registered estimates (no test)" if all_reg else "Estimates (no test)"
    rep.table("b1_estimates", cols, rows, caption=caption, role="descriptive", source=source,
              notes=notes)  # fmt: skip


def sign_reading(rep, sr, source):
    """H2's sign reading: the pooled gap/unit on single-twin near pairs (novelty_bh < single_twin_max) by K = 1 and K >= 2,
    against the two sharing models; the other near pairs are jointly covered. Descriptive."""
    rows = []
    for g, by in sr["by_group"].items():
        for m, r in by.items():
            ci = r.get("ci") or [None, None]
            pred, inside = r.get("predictions") or {}, r.get("inside_ci") or {}
            rows.append({"group": g, "measure": m, "n_pairs": r["n_pairs"], "point": r.get("point"),
                         "ci_lo": ci[0], "ci_hi": ci[1], "pred_shared": pred.get("shared"),
                         "pred_separate": pred.get("separate"),
                         "shared_inside_ci": inside.get("shared"),
                         "separate_inside_ci": inside.get("separate")})  # fmt: skip
    cols = [Col("group", "group", render=lambda v: "$" + v.replace(">=", r"\geq ") + "$"),
            Col("measure", "measure", render=_measure), Col("n_pairs", "pairs"),
            Col("point", "gap$/R(f_Q)$"), Col("ci_lo", "95\\% lo"), Col("ci_hi", "95\\% hi"),
            Col("pred_shared", "shared"), Col("pred_separate", "separate"),
            Col("shared_inside_ci", "shared in CI"),
            Col("separate_inside_ci", "separate in CI")]  # fmt: skip
    twins = ", ".join(_pair(S, j) for S, j in sr["single_twin_pairs"]) or "none"
    joint = ", ".join(_pair(S, j) for S, j in sr["jointly_covered_pairs"]) or "none"
    notes = [(f"Single twins (near pairs with novelty_bh < {sr['single_twin_max']}): {twins}. "
              f"Near pairs jointly covered (no model prediction): {joint}."),
             (f"Sharing-model predictions with equal constants, c = {sr['anchor_c']} (the T1 "
              "anchor). 'In CI' is a descriptive device, not a test."),
             sr["role"]]  # fmt: skip
    rep.table("b1_h2_sign_reading", cols, rows, caption="H2's sign reading on single-twin near "
              "pairs", role="descriptive", source=source, notes=notes)  # fmt: skip
    per_k = [{"K": k, "Qj_gap_over_unit": v} for k, v in sr.get("per_K_Qj_all_near", {}).items()]
    rep.table("b1_h2_per_K", [Col("K", "$K$"), Col("Qj_gap_over_unit", "gap on $Q_j/R$")], per_k,
              caption="H2: the gap on Q_j per K over every near pair", role="descriptive",
              source=source, notes=["Point estimates; no test."])  # fmt: skip
    have = [r for r in rows if r["n_pairs"]]
    if not have:
        rep.skip("b1_h2_sign_reading_figure", "no single-twin near pair (novelty_bh < "
                 f"{sr['single_twin_max']}): the sign is read on no pair")  # fmt: skip
        return
    fb, cats = style()
    measures = list(dict.fromkeys(r["measure"] for r in rows))
    groups = list(sr["by_group"])

    def draw(path):
        with plt.rc_context(rc()):
            fig, axes = plt.subplots(1, len(measures), sharey=True, squeeze=False,
                                     figsize=(2.2 * len(measures) + 0.6, 2.2))  # fmt: skip
            fig.patch.set_facecolor(fb.SURFACE)
            for ax, m in zip(axes[0], measures):
                for x, g in enumerate(groups):
                    r = next(r for r in rows if r["measure"] == m and r["group"] == g)
                    if not r["n_pairs"]:
                        continue
                    ax.plot([x, x], [r["ci_lo"], r["ci_hi"]], color=cats[0], lw=1.0)
                    ax.plot(x, r["point"], "o", color=cats[0], ms=4,
                            label="single twins, pooled, 95% CI")  # fmt: skip
                    ax.plot(x + 0.18, r["pred_shared"], "^", color=cats[1], ms=4,
                            label="shared model")  # fmt: skip
                    ax.plot(x + 0.18, r["pred_separate"], "s", color=cats[2], ms=3.5,
                            label="separate model")  # fmt: skip
                ax.axhline(0, color=fb.INK2, lw=0.6, label="zero gap")
                ax.set_xticks(range(len(groups)), groups)
                ax.set_xlim(-0.5, len(groups) - 0.5)
                ax.set_title(MEASURE_TEX.get(m, m), fontsize=7, loc="left")
                fb._style(ax)
            axes[0][0].set_ylabel("gap / R(f_Q)", fontsize=7)
            handles, names = [], []
            for ax in axes[0]:
                for h, n in zip(*ax.get_legend_handles_labels()):
                    if n not in names:
                        handles.append(h)
                        names.append(n)
            fig.legend(handles, names, fontsize=6, frameon=False, loc="lower center", ncol=4)
            fig.tight_layout(rect=(0, 0.1, 1, 1))
            fig.savefig(path)
            plt.close(fig)

    rep.figure("b1_h2_sign_reading_figure", draw, caption="H2's sign reading: single twins "
               "against the two sharing models", role="descriptive", source=source)  # fmt: skip


def named_contrast(rep, summ, source):
    """The named contrast ({S}, V4e1.6) against ({V4e1.6}, S) on the joint draws, from design.json's
    named_descriptive_pairs; descriptive, not in the Holm family."""
    nc = (summ.get("descriptive") or {}).get("named_contrast")
    if nc is None:
        rep.skip("b1_named_contrast", "prior_summary.json has no descriptive.named_contrast")
        return
    if nc.get("status") != "computed":
        rep.skip("b1_named_contrast", f"named contrast {nc.get('status')}")
        return
    rows = [{"name": nc["name"], "outcome": o, "a": _pair(*c["a"]), "b": _pair(*c["b"]),
             "point": c["point"], "ci_lo": c["ci"][0], "ci_hi": c["ci"][1],
             "p_greater": c["p_greater"], "p_less": c["p_less"], "ci_kind": c["kind"]}
            for o, c in nc["by_outcome"].items()]  # fmt: skip
    cols = [Col("name", show=False), Col("outcome", "outcome", render=tex_escape), Col("a"),
            Col("b"), Col("point", "a $-$ b"), Col("ci_lo", "95\\% lo"),
            Col("ci_hi", "95\\% hi"), Col("p_greater", "$p_>$"), Col("p_less", "$p_<$"),
            Col("ci_kind", show=False)]  # fmt: skip
    rep.table("b1_named_contrast", cols, rows, caption=f"Named descriptive contrast: {nc['name']}",
              role="descriptive", source=source,
              notes=[f"{nc['role']}.", (f"Pairs from {nc.get('source', 'design.json')}; CI kind "
                                        f"{nc.get('kind')}.")])  # fmt: skip


def registered_complete(rep, rc_, source, spec=None):
    rows = [{"part": k, "present": v} for k, v in rc_["parts"].items()]
    notes = [f"Missing: {', '.join(rc_['missing'])}." if rc_["missing"]
             else "Every registered part is present."]  # fmt: skip
    if rc_.get("reading"):  # prior_summary.py's reading
        notes.append(f"Reading: {rc_['reading']}.")
    notes += [f"{n}." for n in rc_.get("notes") or []]  # prior_summary.py's own notes
    if spec:  # prior_summary.py's analysis_spec record
        notes.append(f"Analysis spec SHA-256 {spec['sha256']}; committed spec "
                     f"{spec.get('committed') or 'none'}"
                     + (f" (SHA-256 {spec['committed_sha256']})" if spec.get("committed") else "")
                     + f"; matches: {spec.get('matches_committed')}"
                     + f"; registered (configs/b1, tracked, unmodified): "
                     f"{spec.get('registered')}.")  # fmt: skip
    rep.table("b1_registered_complete", [Col("part"), Col("present")], rows,
              caption="Registered parts in prior_summary.json", role="provenance", source=source,
              notes=notes)  # fmt: skip


P10_NOTE = "P10 not converged within S."
LINE41_CASES = ("no_collapsed_run", "robust", "withheld", "exploratory", "not_assessed")


def line41_notes(conf, h):
    """The line41 case of hypothesis h for its table's notes."""
    rec = (((conf or {}).get("line41") or {}).get("by_hypothesis") or {}).get(h)
    if not rec:
        return []
    runs = ", ".join(rec.get("counted_collapsed_runs") or []) or "none"
    return [
        (
            f"Collapse check: {rec['case']}; counted collapsed "
            f"runs: {runs}; main conclusion {rec.get('main_conclusion')}, in sensitivity analysis "
            f"(a) {rec.get('sensitivity_a_conclusion')} (b1_line41)."
        )
    ]


def line41_table(rep, conf, source):
    """Each confirmatory conclusion read beside the collapse diagnostic: per confirmatory
    hypothesis the case (no_collapsed_run, robust, withheld, exploratory; not_assessed without the
    collapse block), the counted collapsed runs, the main conclusion and the one in sensitivity
    analysis (a) with Holm recomputed inside it, as prior_summary.py records them."""
    l41 = (conf or {}).get("line41")
    if not l41:
        rep.skip("b1_line41", "prior_summary.json has no confirmatory.line41 block (written by an "
                 "earlier version)")  # fmt: skip
        return
    rows = []
    for h, r in l41["by_hypothesis"].items():
        ha = r.get("holm_in_a") or {}
        rows.append({"hypothesis": h, "case": r["case"],
                     "counted_collapsed_runs": "; ".join(r.get("counted_collapsed_runs") or [])
                     or "none", "main_conclusion": r.get("main_conclusion"),
                     "sensitivity_a_conclusion": r.get("sensitivity_a_conclusion"),
                     "p_holm_in_a": ha.get("p_holm"), "note": r.get("note")})  # fmt: skip
    cols = [Col("hypothesis"), Col("case"), Col("counted_collapsed_runs", "counted collapsed runs"),
            Col("main_conclusion", "main"), Col("sensitivity_a_conclusion", "in (a)"),
            Col("p_holm_in_a", "Holm $p$ in (a)"), Col("note", show=False)]  # fmt: skip
    rep.table("b1_line41", cols, rows, caption="Collapse check: the confirmatory conclusions "
              "beside the collapse diagnostic", role="confirmatory", source=source,
              notes=[l41["rule"] + ".", l41.get("holm_in_a_rule", "") + "."])  # fmt: skip


def bayes_map_table(rep, summ, source):
    """The descriptive Bayes-map readings: Spearman(Delta_N, Delta_B) and the share of design pairs with |gap| < 0.1 R, on P' and
    S, as prior_summary.py records them."""
    bm = (summ.get("descriptive") or {}).get("bayes_map")
    if bm is None:
        rep.skip("b1_bayes_map", "prior_summary.json has no descriptive.bayes_map (written by an "
                 "earlier version)")  # fmt: skip
        return
    rows = [{"measure": m, "n_pairs": r["n_pairs"], "spearman": r["spearman"],
             "spearman_over_unit": r.get("spearman_over_unit"),
             "n_abs_gap_below": r["n_abs_gap_below"],
             "share_abs_gap_below": r["share_abs_gap_below"]}
            for m, r in bm["by_measure"].items()]  # fmt: skip
    cols = [Col("measure", "measure", render=_measure), Col("n_pairs", "pairs"),
            Col("spearman", "Spearman($\\Delta_N$, $\\Delta_B$)"),
            Col("spearman_over_unit", "per unit"),
            Col("n_abs_gap_below", f"$|$gap$| < {bm['threshold']:g} R$"),
            Col("share_abs_gap_below", "share")]  # fmt: skip
    rep.table("b1_bayes_map", cols, rows, caption="Do training-free Bayes quantities predict the "
              "network's gain? (descriptive)", role="descriptive", source=source,
              notes=[bm["rule"] + ".", bm["definitions"] + "."])  # fmt: skip


def ai_split_table(rep, summ, source):
    """The A and I split of E_j per design pair, reported with H3: on Q_j against f_P', E_j = G_P'
    (R(net_P') - R(f_P')), A_j = E[(net_P' - f_P')^2] and I_j = 2 E[(net_P' - f_P')(f_P' - f_j)],
    pair_summary's point values (A_Pp, I_Pp of the Qj measure), each also over R(f_j)."""
    rows = []
    for p in summ.get("pairs") or []:
        q = p.get("Qj") or {}
        if "A_Pp" not in q:
            continue
        u = q["unit"]
        rows.append({"S": "+".join(p["features"]["S"]), "j": p["features"]["j"],
                     "K": p["features"]["K"], "E_j": q["G_Pp"], "A_j": q["A_Pp"],
                     "I_j": q["I_Pp"], "A_plus_I": q["A_Pp"] + q["I_Pp"],
                     "E_j_over_unit": q["G_Pp"] / u, "A_j_over_unit": q["A_Pp"] / u,
                     "I_j_over_unit": q["I_Pp"] / u})  # fmt: skip
    if not rows:
        rep.skip("b1_h3_ai_split", "prior_summary.json's pairs hold no A and I terms on Q_j")
        return
    cols = [Col("S"), Col("j"), Col("K", "$K$"), Col("E_j", "$E_j$"), Col("A_j", "$A_j$"),
            Col("I_j", "$I_j$"), Col("A_plus_I", "$A_j + I_j$"),
            Col("E_j_over_unit", "$E_j/R$"), Col("A_j_over_unit", "$A_j/R$"),
            Col("I_j_over_unit", "$I_j/R$")]  # fmt: skip
    rep.table("b1_h3_ai_split", cols, rows, caption="H3: the A and I split of E_j per design pair "
              "(descriptive)", role="descriptive", source=source,
              notes=[("T1 is stated for the amortization error A, while "
                      "E_j = A_j + I_j; the split is reported with H3 (point values per pair, "
                      "descriptive; H3's test reads E_j with the singleton offset)."),
                     ("I_j uses the family expert f_j in place of tau, so A_j + I_j equals E_j in "
                      "expectation over the tasks, not exactly on the set.")])  # fmt: skip


# Appendix tables, display only, from the summary's own per-pair values and collapse block;
# nothing is recomputed or changed.

APPENDIX_NOTE = (
    "Appendix table, display only: it regroups values that "
    "prior_summary.json already records and changes no registered result."
)


def collapse_by_K_table(rep, summ, source):
    """The collapsed runs counted by the K of the design pairs: per K, the distinct P' runs and P
    runs of the pairs with that K, how many of each are in the collapse block's run list, and the
    pairs with at least one collapsed run; an "all" row over the distinct runs of every pair. A
    run whose prior is in pairs of several K is counted in each of those rows."""
    col = summ.get("collapse")
    pairs = summ.get("pairs") or []
    if col is None or not pairs:
        rep.skip("b1_collapse_by_K", f"{source} has no collapse block or no analysed pair")
        return
    collapsed = {r["run"] for r in col["runs"]}
    groups = {}
    for p in pairs:
        runs = {role: {f"{p['runs'][role]}/seed{s}" for s in p["seeds"][role]}
                for role in ("Pp", "P")}  # fmt: skip
        hit = bool((runs["Pp"] | runs["P"]) & collapsed)
        for key in (p["features"]["K"], "all"):
            g = groups.setdefault(key, {"Pp": set(), "P": set(), "pairs": 0, "hit": 0})
            g["Pp"] |= runs["Pp"]
            g["P"] |= runs["P"]
            g["pairs"] += 1
            g["hit"] += hit
    keys = sorted(k for k in groups if k != "all") + ["all"]
    rows = [{"K": k, "pairs": g["pairs"], "Pp_runs": len(g["Pp"]),
             "Pp_collapsed": len(g["Pp"] & collapsed), "P_runs": len(g["P"]),
             "P_collapsed": len(g["P"] & collapsed), "pairs_with_collapsed": g["hit"]}
            for k, g in ((k, groups[k]) for k in keys)]  # fmt: skip
    cols = [Col("K", "$K$"), Col("pairs"), Col("Pp_runs", "$P'$ runs"),
            Col("Pp_collapsed", "collapsed"), Col("P_runs", "$P$ runs"),
            Col("P_collapsed", "collapsed"), Col("pairs_with_collapsed", "pairs with a collapsed run")]  # fmt: skip
    notes = [
        APPENDIX_NOTE,
        (
            "Collapsed runs from prior_summary.py's collapse block: "
            f"{col['n_collapsed']} of {col['n_runs']} loaded runs. A run is counted once per "
            "row; a prior in pairs of several K appears in each of those rows, so the K rows do "
            "not add up to the all row."
        ),
        ("P' runs are the larger prior of a pair (S plus j), P runs the smaller (S); K = |S|."),
    ]
    rep.table(
        "b1_collapse_by_K",
        cols,
        rows,
        caption="B1: collapsed runs by the K of the design pairs (appendix, display only)",
        role="diagnostic",
        source=source,
        notes=notes,
    )


def ai_split_by_K_table(rep, summ, source):
    """The A and I split of E_j pooled by K: the number of design pairs, the medians of E_j/R,
    A_j/R, I_j/R and I_j/(A_j + I_j), and the pairs with I_j < 0, from the per-pair values of
    b1_h3_ai_split (Qj's G_Pp, A_Pp, I_Pp over R(f_j)); an "all" row pools every pair."""
    groups = {}
    for p in summ.get("pairs") or []:
        q = p.get("Qj") or {}
        if "A_Pp" not in q:
            continue
        u = q["unit"]
        rec = (q["G_Pp"] / u, q["A_Pp"] / u, q["I_Pp"] / u, q["I_Pp"] / (q["A_Pp"] + q["I_Pp"]))
        for key in (p["features"]["K"], "all"):
            groups.setdefault(key, []).append(rec)
    if not groups:
        rep.skip("b1_h3_ai_split_by_K", "prior_summary.json's pairs hold no A and I terms on Q_j")
        return
    names = ("E_j_over_unit", "A_j_over_unit", "I_j_over_unit", "I_share")
    rows = []
    for k in sorted(k for k in groups if k != "all") + ["all"]:
        a = np.array(groups[k])
        row = {"K": k, "pairs": len(a), "I_negative": int((a[:, 2] < 0).sum())}
        row.update({f"median_{n}": float(np.median(a[:, i])) for i, n in enumerate(names)})
        rows.append(row)
    cols = [Col("K", "$K$"), Col("pairs"), Col("median_E_j_over_unit", "median $E_j/R$"),
            Col("median_A_j_over_unit", "median $A_j/R$"),
            Col("median_I_j_over_unit", "median $I_j/R$"),
            Col("median_I_share", "median $I_j/(A_j + I_j)$"),
            Col("I_negative", "pairs with $I_j < 0$")]  # fmt: skip
    notes = [
        APPENDIX_NOTE,
        (
            "Per-pair values as in b1_h3_ai_split: on Q_j against f_P', "
            "E_j = G_P', A_j = E[(net_P' - f_P')^2], I_j = 2 E[(net_P' - f_P')(f_P' - f_j)], each "
            "over R(f_j); point values on the set, pooled over seeds as prior_summary.py "
            "records them. Medians of ratios, not ratios of medians."
        ),
    ]
    rep.table(
        "b1_h3_ai_split_by_K",
        cols,
        rows,
        caption="H3: the A and I split of E_j, medians by K (appendix, display only)",
        role="descriptive",
        source=source,
        notes=notes,
    )


def check_seed_rule(rule, other, other_source):
    """The --seed-rule file and the rule prior_summary.py recorded (--f12) must agree."""
    keys = ("seed_mode", "ci", "median_diff", "threshold")
    if any(rule.get(k) != other.get(k) for k in keys):
        raise SystemExit(f"--seed-rule: the seed rule in {other_source} "
                         f"({', '.join(f'{k} {other.get(k)}' for k in keys)}) differs from the seed "
                         f"rule prior_summary.json recorded "
                         f"({', '.join(f'{k} {rule.get(k)}' for k in keys)})")  # fmt: skip


def seed_rule_table(rep, rule, source):
    """The seed inference from the same-seed correlation check (prior_exp.seed_rule_from_f12),
    with the synthetic coverage the report states either way."""
    rows = [
        ("seed mode", rule["seed_mode"]),
        ("CI kind", rule["ci"]),
        ("median same - different", rule["median_diff"]),
        ("threshold", rule["threshold"]),
        ("threshold label", rule.get("label")),
        ("cells", rule.get("n_cells")),
        ("synthetic coverage", rule.get("coverage")),
        ("rule", rule.get("rule")),
        ("correlation check input", rule.get("f12")),
    ]
    rep.table("b1_seed_rule", [Col("quantity"), Col("value")],
              [{"quantity": q, "value": v} for q, v in rows],
              caption="Seed inference: the rule from the same-seed correlation check",
              role="provenance", source=source,
              notes=["Applied before any B1 data.",
                     ("Under the seed-replicate t the rule sets only "
                      "the seed mode of the descriptive joint bootstrap; H2, H3 and H4 are tested "
                      "by the seed-replicate t.")])  # fmt: skip


def power_table(rep, pw, source):
    """H2's power rule, applied before any B1 data: the expected 90% half-width per measure and between-pair SD
    tau at the design's K mix of near pairs, against the registered margin."""
    dec = pw["decision"]
    seed_t = pw.get("deciding") == "seed_t"  # deciding quantile: seed-replicate t
    rows = []
    for m, b in pw["by_measure"].items():
        for tau, hw in b["half_width"].items():
            rows.append({"measure": m, "tau": tau, "half_width": hw,
                         "exceeds_margin": b["exceeds_margin"][tau], "seed_term": b["seed_term"],
                         "a": b["a"], "p": b["p"], "decision_tau": tau == dec["tau"]})  # fmt: skip
            if seed_t:  # the earlier z rule's half-width, kept under z_nov24, not deciding
                rows[-1]["hw_z_nov24"] = pw["z_nov24"]["by_measure"][m]["half_width"][tau]
    q_tex = f"$t_{{{pw['df']}}}$ 0.95" if seed_t else "$z$ 0.95"
    cols = [Col("measure", "measure", render=_measure), Col("tau", "$\\tau/R$"),
            Col("half_width", f"90\\% half-width$/R$ ({q_tex})"),
            Col("exceeds_margin", "above margin"), Col("seed_term", "seed term"), Col("a", "$a$"),
            Col("p", "$p$"), Col("decision_tau", "registered reading")]  # fmt: skip
    if seed_t:
        cols.append(Col("hw_z_nov24", "$z$ 0.95, original z rule (not deciding)"))
    mix = ", ".join(f"K = {k}: {n}" for k, n in pw["K_mix"].items()) or "none"
    notes = [(f"H2 exploratory: {'yes' if dec['h2_exploratory'] else 'no'} (the registered reading "
              f"at tau = {dec['tau']}). {dec['rule']}."),
             (f"{pw['n_near']} near pairs ({mix}), {pw['n_seeds']} seeds, margin {pw['margin']} R; "
              "per-run SD a (K + 1)^p per measure."), pw.get("note", "")]  # fmt: skip
    if seed_t:
        notes.insert(1, (f"Deciding quantile: t on {pw['df']} df at 0.95, {pw['quantile']:.4g} (the "
                         f"seed-replicate t); rho {pw['rho']:g}, var_task {pw['var_task']:g} R^2. "
                         "The original z rule's z_0.95 half-width is beside it, not deciding."))  # fmt: skip
    else:
        notes.insert(1, "Deciding quantile: z at 0.95 (the original z rule).")
    bes = pw.get("beside")
    if bes:  # reported beside the deciding half-width, not deciding
        names = list(bes["quantiles"])
        for r in rows:
            for q in names:
                r[f"hw_{q}"] = bes["by_measure"][r["measure"]][q][r["tau"]]
        label = {"z_0.975": "95\\% $z$"}
        for q in names:
            if q.startswith("t"):
                df, level = q[1:].split("_")
                label[q] = f"$t_{{{df}}}$ {float(level):g}"
        cols = [*cols, *(Col(f"hw_{q}", f"{label[q]} (beside)") for q in names)]
        notes.append("Beside, not deciding: " + bes["role"] + "; quantiles "
                     + ", ".join(f"{q} {v:.4g}" for q, v in bes["quantiles"].items()) + ".")  # fmt: skip
    rep.table("b1_h2_power", cols, rows, caption="H2's power rule: expected half-widths",
              role="provenance", source=source, notes=[n for n in notes if n])  # fmt: skip


# Report figures and tables, display only: every number read from prior_summary.json's keys;
# nothing recomputed or changed.

MEASURES = ("Pp", "Qj", "S")
MEASURE_TEXT = {"Pp": "P'", "Qj": "Q_j", "S": "S"}
SENS_BLOCKS = (("main", None),
               ("rule 1.4: unstable runs removed", "sensitivity_excluding_unstable"),
               ("(a): collapsed runs removed", "sensitivity_excluding_collapsed"),
               ("(b): unstable or collapsed runs removed",
                "sensitivity_excluding_unstable_or_collapsed"))  # fmt: skip


def _decision(conf, h, reject):
    l41 = ((conf.get("line41") or {}).get("by_hypothesis") or {}).get(h) or {}
    if l41.get("main_conclusion"):
        return l41["main_conclusion"], l41.get("case")
    if h == "H2":
        return ("equivalent" if reject else "not equivalent"), None
    return ("rejected" if reject else "not rejected"), None


def confirmatory_summary(rep, conf, source):
    """b1_confirmatory_summary: H2 per measure and its IUT, H3's b_K and H4's mean per-seed r, each
    with the deciding test's point, SE, df, t and p (the seed-replicate t when the summary holds
    it, else the joint bootstrap), the bootstrap p beside it, Holm's adjusted p and decision, and
    the line41 case."""
    holm = conf.get("holm") or {}
    rows = []
    h2 = conf.get("h2")
    if h2 and h2.get("by_measure"):
        st = (h2.get("seed_t") or {}).get("by_measure") or {}
        for m in MEASURES:
            if m not in h2["by_measure"]:
                continue
            b, s = h2["by_measure"][m], st.get(m)
            rows.append({"hypothesis": "H2", "term": m,
                         "test": f"seed-replicate t ({s['df']} df)" if s else "joint bootstrap",
                         "point": s["point"] if s else b.get("point"),
                         "se": s["se"] if s else None, "df": s["df"] if s else None,
                         "t": None, "p": s["p"] if s else b.get("p"),
                         "p_bootstrap": b.get("p"),
                         "decision": ("equivalent" if (s or b).get("equivalent")
                                      else "not equivalent")})  # fmt: skip
        dec, case = _decision(conf, "H2", (holm.get("H2") or {}).get("reject"))
        rows.append({"hypothesis": "H2", "term": "IUT over P', Q_j, S", "test": "IUT (max p)",
                     "p": h2.get("p"), "p_bootstrap": h2.get("p_bootstrap"),
                     "p_holm": (holm.get("H2") or {}).get("p_holm"),
                     "reject": (holm.get("H2") or {}).get("reject"), "decision": dec,
                     "line41": case})  # fmt: skip
    for h, key, term in (("H3", "h3", "b_K"), ("H4", "h4", "mean per-seed r")):
        rec = conf.get(key)
        if not rec or rec.get("p") is None:
            continue
        s = rec.get("seed_t") or {}
        if s.get("point") is not None:
            point, se, df, t, test = (
                s["point"],
                s["se"],
                s["df"],
                s["t"],
                f"seed-replicate t ({s['df']} df)",
            )
        else:
            point = rec["fit"]["coef"]["K"] if key == "h3" else rec.get("r")
            se = df = t = None
            test = "joint bootstrap"
        dec, case = _decision(conf, h, (holm.get(h) or {}).get("reject"))
        rows.append({"hypothesis": h, "term": term, "test": test, "point": point, "se": se,
                     "df": df, "t": t, "p": rec["p"], "p_bootstrap": rec.get("p_bootstrap"),
                     "p_holm": (holm.get(h) or {}).get("p_holm"),
                     "reject": (holm.get(h) or {}).get("reject"), "decision": dec,
                     "line41": case})  # fmt: skip
    if not rows:
        rep.skip("b1_confirmatory_summary", "prior_summary.json has no H2, H3 or H4 record")
        return
    cols = [Col("hypothesis"), Col("term", render=lambda v: MEASURE_TEX.get(v) or fmt(v)),
            Col("test"), Col("point", digits=3), Col("se", "SE", digits=3), Col("df"),
            Col("t", "$t$", digits=3), Col("p", "$p$", digits=3),
            Col("p_bootstrap", "$p$ (boot.)", digits=3), Col("p_holm", "Holm $p$", digits=3),
            Col("reject", show=False), Col("decision"), Col("line41", "collapse check")]  # fmt: skip
    notes = [("H2: TOST at the +/-0.1 R margin per measure, intersection-union over P', Q_j, S; "
             "H3: b_K > 0 one-sided; H4: r > 1/2 one-sided. The seed-replicate t decides; the "
             "joint bootstrap's p is descriptive. Holm over the confirmatory family; the collapse "
             "check compares the main conclusion with sensitivity analysis (a).")]  # fmt: skip
    rep.table("b1_confirmatory_summary", cols, rows, caption="B1: the confirmatory results "
              "(H2, H3, H4), Holm and the collapse check", role="confirmatory", source=source,
              notes=notes)  # fmt: skip


def _h2_point(h2, m):
    s = ((h2.get("seed_t") or {}).get("by_measure") or {}).get(m)
    b = (h2.get("by_measure") or {}).get(m) or {}
    if s:
        return s["point"], s["se"], s.get("ci")
    return b.get("point"), None, b.get("ci")


def _h3_point(h3):
    s = h3.get("seed_t") or {}
    if s.get("point") is not None:
        return s["point"], s["se"]
    fit = h3.get("fit") or {}
    return (fit.get("coef") or {}).get("K"), None


def sensitivity_compare(rep, summ, source):
    """b1_sensitivity_compare (one row per analysis: main, rule 1.4, (a), (b)) and
    b1_sensitivity_forest (H2's 90% interval per measure and H3's point +/- 1 SE per analysis)."""
    blocks = [(a, summ if k is None else summ.get(k)) for a, k in SENS_BLOCKS]
    blocks = [(a, b) for a, b in blocks if b and b.get("confirmatory")]
    if len(blocks) < 2:
        rep.skip("b1_sensitivity_compare", "prior_summary.json has no sensitivity analysis")
        return
    rows = []
    for a, blk in blocks:
        c = blk["confirmatory"]
        row = {"analysis": a, "runs_removed": 0 if blk is summ else len(blk["excluded_runs"]),
               "b2_runs_removed": 0 if blk is summ else len(blk.get("b2_excluded_runs") or [])}  # fmt: skip
        if "h2" in c:
            for m in MEASURES:
                row[f"h2_{m}"], row[f"h2_{m}_se"], _ = _h2_point(c["h2"], m)
            row["h2_p"] = c["h2"].get("p")
        if "h3" in c:
            row["h3_b_K"], row["h3_se"] = _h3_point(c["h3"])
            row["h3_p"] = c["h3"].get("p")
        if c.get("h4"):
            h4 = c["h4"]
            row["h4_point"] = h4.get("point", (h4.get("seed_t") or {}).get("point", h4.get("r")))
            row["h4_p"] = h4.get("p")
        row["holm_rejections"] = sum(bool(v.get("reject")) for v in (c.get("holm") or {}).values())
        rows.append(row)
    cols = [Col("analysis"), Col("runs_removed", "B1 runs removed"),
            Col("b2_runs_removed", "B2 runs removed"),
            *[c for m in MEASURES for c in (Col(f"h2_{m}", f"H2 gap {MEASURE_TEX[m]}", digits=3),
                                            Col(f"h2_{m}_se", "SE", digits=3))],
            Col("h2_p", "H2 $p$", digits=3), Col("h3_b_K", "H3 $b_K$", digits=3),
            Col("h3_se", "SE", digits=3), Col("h3_p", "H3 $p$", digits=3),
            Col("h4_point", "H4 point", digits=3), Col("h4_p", "H4 $p$", digits=3),
            Col("holm_rejections", "Holm rejections")]  # fmt: skip
    notes = [("The registered sensitivity analyses (rule 1.4, and (a) and (b) of the "
             "collapse diagnostic), read beside the main analysis, not in place of it; a "
             "removal concentrated in some K can bias (a) and (b). Points and SEs are the "
             "seed-replicate t's (the joint bootstrap's when the summary has no seed-t). H4's "
             "point changes only when B2 acc or rep runs are removed.")]  # fmt: skip
    rep.table("b1_sensitivity_compare", cols, rows, caption="B1: the main analysis and the three "
              "registered sensitivity analyses side by side", role="sensitivity", source=source,
              notes=notes)  # fmt: skip
    fb, cats = style()
    margin = (summ["confirmatory"].get("h2") or {}).get("margin", 0.1)

    def draw(path):
        with plt.rc_context(rc()):
            fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=True)
            fig.patch.set_facecolor(fb.SURFACE)
            ys = list(range(len(blocks) - 1, -1, -1))
            for ax, m in zip(axes[:3], MEASURES):
                ax.axvspan(-margin, margin, color=fb.GRID, lw=0, label="_margin")
                ax.axvline(0, color=fb.INK2, lw=0.5)
                for y, (a, blk) in zip(ys, blocks):
                    p, _, ci = _h2_point(blk["confirmatory"].get("h2") or {}, m)
                    if ci:
                        ax.plot(ci, [y, y], color=cats[0], lw=1.2, label=f"_ci {a} {m}")
                    if p is not None:
                        ax.plot(p, y, "o", color=cats[0], ms=3, label=f"_pt {a} {m}")
                ax.set_title(f"H2 gap/R on {MEASURE_TEXT[m]}", fontsize=7, loc="left")
                ax.set_xlabel("90% interval; grey: +/-margin", fontsize=6)
                fb._style(ax)
            ax = axes[3]
            ax.axvline(0, color=fb.INK2, lw=0.5)
            for y, (a, blk) in zip(ys, blocks):
                b, se = _h3_point(blk["confirmatory"].get("h3") or {})
                if b is None:
                    continue
                if se is not None:
                    ax.plot([b - se, b + se], [y, y], color=cats[1], lw=1.2, label=f"_se {a}")
                ax.plot(b, y, "D", color=cats[1], ms=3, label=f"_pt {a}")
            ax.set_title("H3 b_K", fontsize=7, loc="left")
            ax.set_xlabel("point +/- 1 SE", fontsize=6)
            fb._style(ax)
            axes[0].set_yticks(ys, [a.split(":")[0] for a, _ in blocks])
            fig.tight_layout()
            fig.savefig(path)
            plt.close(fig)

    rep.figure("b1_sensitivity_forest", draw, caption="B1: H2's gap per measure (90% seed-t "
               "intervals, grey band the +/-0.1 R margin) and H3's b_K (+/- 1 SE) in the main "
               "analysis and the registered sensitivity analyses", role="sensitivity",
               source=source)  # fmt: skip


def _k_colors(Ks, fb):
    from matplotlib.colors import LinearSegmentedColormap

    _, cats = style()
    cmap = LinearSegmentedColormap.from_list("k", ["#c9d6e8", cats[0]])
    lo, hi = min(Ks), max(Ks)
    return {K: cmap(0.15 + 0.85 * (K - lo) / max(hi - lo, 1)) for K in Ks}


def bayes_map_scatter(rep, summ, source):
    """b1_bayes_map_scatter: Delta_N/R against Delta_B/R per design pair on P' and S, coloured by K, the near pairs ringed, with the identity line and the |gap| < 0.1 R
    band; the title carries prior_summary.py's Spearman and share."""
    bm = (summ.get("descriptive") or {}).get("bayes_map")
    pairs = summ.get("pairs") or []
    if bm is None or not pairs:
        rep.skip("b1_bayes_map_scatter", "prior_summary.json has no descriptive.bayes_map")
        return
    near = {
        tuple(x) for x in ((summ.get("confirmatory") or {}).get("h2") or {}).get("near_pairs", [])
    }
    fb, _ = style()
    Ks = sorted({p["features"]["K"] for p in pairs})
    col = _k_colors(Ks, fb)
    thr = bm["threshold"]

    def draw(path):
        with plt.rc_context(rc()):
            fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.8))
            fig.patch.set_facecolor(fb.SURFACE)
            for ax, m in zip(axes, ("Pp", "S")):
                xy = {K: [] for K in Ks}
                ring = []
                for p in pairs:
                    pt = (p[m]["delta_B"] / p[m]["unit"], p[m]["delta_N"] / p[m]["unit"])
                    xy[p["features"]["K"]].append(pt)
                    if ("+".join(p["features"]["S"]), p["features"]["j"]) in near:
                        ring.append(pt)
                lim = max(abs(v) for pts in xy.values() for pt in pts for v in pt) * 1.2
                grid = np.linspace(-lim, lim, 400)
                ax.fill_between(grid, grid - thr, grid + thr, color=fb.GRID, lw=0,
                                label=f"|gap| < {thr:g} R")  # fmt: skip
                ax.plot(grid, grid, color=fb.INK2, lw=0.6, label="Delta_N = Delta_B")
                for K in Ks:
                    if xy[K]:
                        a = np.array(xy[K])
                        ax.scatter(a[:, 0], a[:, 1], s=12, color=col[K], label=f"K = {K}",
                                   zorder=3)  # fmt: skip
                if ring:
                    a = np.array(ring)
                    ax.scatter(a[:, 0], a[:, 1], s=34, facecolors="none", edgecolors=fb.INK,
                               lw=0.6, label="near pair (H2)", zorder=4)  # fmt: skip
                ax.set_xscale("symlog", linthresh=0.1)
                ax.set_yscale("symlog", linthresh=0.1)
                r = bm["by_measure"][m]
                ax.set_title(f"{MEASURE_TEXT[m]}: Spearman {r['spearman']:.3f}; share |gap| < "
                             f"{thr:g} R {r['share_abs_gap_below']:.3f} ({r['n_abs_gap_below']}/"
                             f"{r['n_pairs']})", fontsize=6.5, loc="left")  # fmt: skip
                ax.set_xlabel("Delta_B / R (Bayes gain, symlog)", fontsize=7)
                ax.set_ylabel("Delta_N / R (network gain, symlog)", fontsize=7)
                fb._style(ax)
            handles, names = axes[0].get_legend_handles_labels()
            fig.legend(handles, names, fontsize=5.5, frameon=False, loc="lower center",
                       ncol=5)  # fmt: skip
            fig.tight_layout(rect=(0, 0.14, 1, 1))
            fig.savefig(path)
            plt.close(fig)

    rep.figure("b1_bayes_map_scatter", draw, caption="Do training-free Bayes quantities predict "
               "the network's gain? Delta_N against Delta_B per design pair on P' and S "
               "(points only, no test)", role="descriptive",
               source=source)  # fmt: skip


def ai_split_figure(rep, summ, source):
    """b1_h3_ai_split_figure: A_j/R against E_j/R per design pair (identity line), and I_j/R by K,
    from the Qj measure's A_Pp, I_Pp, G_Pp over R(f_j) (as b1_h3_ai_split)."""
    pts = [(p["features"]["K"], p["Qj"]["G_Pp"] / p["Qj"]["unit"], p["Qj"]["A_Pp"] / p["Qj"]["unit"],
            p["Qj"]["I_Pp"] / p["Qj"]["unit"]) for p in summ.get("pairs") or []
           if "A_Pp" in (p.get("Qj") or {})]  # fmt: skip
    if not pts:
        rep.skip("b1_h3_ai_split_figure", "prior_summary.json's pairs hold no A and I terms on Q_j")
        return
    fb, _ = style()
    Ks = sorted({p[0] for p in pts})
    col = _k_colors(Ks, fb)

    def draw(path):
        with plt.rc_context(rc()):
            fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4))
            fig.patch.set_facecolor(fb.SURFACE)
            ax = axes[0]
            pos = [v for p in pts for v in (p[1], p[2]) if v > 0]
            lo, lim = min(pos) / 1.3, max(pos) * 1.3
            ax.plot([lo, lim], [lo, lim], color=fb.INK2, lw=0.6, label="A_j = E_j")
            for K in Ks:
                a = np.array([(p[1], p[2]) for p in pts if p[0] == K])
                ax.scatter(a[:, 0], a[:, 1], s=12, color=col[K], label=f"K = {K}", zorder=3)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("E_j / R(f_j)", fontsize=7)
            ax.set_ylabel("A_j / R(f_j)", fontsize=7)
            ax.legend(fontsize=5.5, frameon=False, loc="upper left")
            fb._style(ax)
            ax = axes[1]
            ax.axhline(0, color=fb.INK2, lw=0.5)
            a = np.array([(p[0], p[3]) for p in pts])
            ax.scatter(a[:, 0], a[:, 1], s=10, color=fb.INK2, label="pair", zorder=3)
            ax.set_xticks(Ks)
            ax.set_xlabel("K", fontsize=7)
            ax.set_ylabel("I_j / R(f_j)", fontsize=7)
            fb._style(ax)
            fig.tight_layout()
            fig.savefig(path)
            plt.close(fig)

    rep.figure("b1_h3_ai_split_figure", draw, caption="The A and I split of E_j per design pair "
               ": A_j against E_j, and I_j by K; I_j uses f_j in place of "
               "tau, so A_j + I_j equals E_j in expectation over the tasks, not exactly on the set",
               role="descriptive", source=source)  # fmt: skip


def power_realised(rep, summ, source, power=None):
    """b1_h2_power_realised (table and figure): per measure, the planned SE and half-width of the
    power rule at tau = 0 (the h2_power record) against the realised seed-t SE and 90% half-width,
    in the main analysis and in sensitivity analysis (b)."""
    pw = summ.get("h2_power") or power
    h2 = (summ.get("confirmatory") or {}).get("h2") or {}
    st = (h2.get("seed_t") or {}).get("by_measure")
    if pw is None or not st:
        rep.skip("b1_h2_power_realised", "no power record or no seed-replicate t for H2")
        return
    b = (summ.get("sensitivity_excluding_unstable_or_collapsed") or {}).get("confirmatory") or {}
    bst = ((b.get("h2") or {}).get("seed_t") or {}).get("by_measure") or {}
    rows = []
    for m in MEASURES:
        if m not in st or m not in pw["by_measure"]:
            continue
        r = {"measure": m, "planned_se": pw["by_measure"][m]["se"]["0"],
             "planned_half_width": pw["by_measure"][m]["half_width"]["0"],
             "realised_se": st[m]["se"], "realised_half_width": (st[m]["ci"][1] - st[m]["ci"][0]) / 2,
             "margin": h2.get("margin")}  # fmt: skip
        if m in bst:
            r["b_se"] = bst[m]["se"]
            r["b_half_width"] = (bst[m]["ci"][1] - bst[m]["ci"][0]) / 2
        r["ratio"] = r["realised_half_width"] / r["planned_half_width"]
        rows.append(r)
    cols = [Col("measure", render=_measure), Col("planned_se", "planned SE", digits=3),
            Col("planned_half_width", "planned half-width", digits=3),
            Col("realised_se", "realised SE", digits=3),
            Col("realised_half_width", "realised half-width", digits=3),
            Col("b_se", "SE in (b)", digits=3), Col("b_half_width", "half-width in (b)", digits=3),
            Col("ratio", "realised/planned", digits=3), Col("margin", "margin", digits=2)]  # fmt: skip
    notes = [(f"Planned: the power rule's record at tau = 0 ({pw.get('quantile_name')}, n_near "
             f"{pw.get('n_near')}, {pw.get('n_seeds')} seeds). Realised: half of the 90% "
             "seed-replicate t interval in prior_summary.json, in the main analysis and in sensitivity analysis (b). The power rule checks the expected "
             "half-width against the margin; it is not the probability of concluding "
             "equivalence.")]  # fmt: skip
    rep.table("b1_h2_power_realised", cols, rows, caption="H2: the planned half-width against the "
              "realised one", role="descriptive", source=source, notes=notes)  # fmt: skip
    fb, cats = style()

    def draw(path):
        with plt.rc_context(rc()):
            fig, ax = plt.subplots(figsize=(3.6, 2.6))
            fig.patch.set_facecolor(fb.SURFACE)
            x = np.arange(len(rows))
            w = 0.27
            ax.bar(x - w, [r["planned_half_width"] for r in rows], w, color=fb.MUTED,
                   label="planned (power rule)")  # fmt: skip
            ax.bar(x, [r["realised_half_width"] for r in rows], w, color=cats[0],
                   label="realised, main analysis")  # fmt: skip
            if all("b_half_width" in r for r in rows):
                ax.bar(x + w, [r["b_half_width"] for r in rows], w, color=cats[1],
                       label="realised, (b)")  # fmt: skip
            ax.axhline(rows[0]["margin"], color=fb.INK2, lw=0.7, ls=(0, (3, 2)),
                       label=f"margin {rows[0]['margin']:g} R")  # fmt: skip
            ax.set_yscale("log")
            top = max(max(r["realised_half_width"], r.get("b_half_width") or 0) for r in rows)
            ax.set_ylim(0.01, top * 2)
            for c in ax.containers:
                for rect in c.patches:
                    ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                            f"{rect.get_height():.3g}", ha="center", va="bottom", fontsize=5,
                            color=fb.INK2)  # fmt: skip
            ax.set_xticks(x, [MEASURE_TEXT[r["measure"]] for r in rows])
            ax.set_ylabel("90% half-width (R, log)", fontsize=7)
            handles, names = ax.get_legend_handles_labels()
            fig.legend(handles, names, fontsize=5.5, frameon=False, loc="lower center", ncol=2)
            fb._style(ax)
            fig.tight_layout(rect=(0, 0.16, 1, 1))
            fig.savefig(path)
            plt.close(fig)

    rep.figure("b1_h2_power_realised_figure", draw, caption="H2: the planned 90% half-width "
               "against the realised one, main analysis and sensitivity analysis (b)",
               role="descriptive", source=source)  # fmt: skip


def operations_table(rep, runs_check, backup, sources):
    """b1_operations: how many B1 runs were resumed after a requeue or a time limit (the analysis
    day's run check, b1_runs_check.json "requeued") and the final-prediction backup's counts. The
    check's own "ok" field (false when a run was never requeued) is not a run failure and is not
    shown."""
    rows = []
    if runs_check is not None:
        n = runs_check["runs"]
        rows += [{"quantity": "runs", "value": n, "source": sources["runs_check"]},
                 {"quantity": "runs resumed after a requeue or time limit",
                  "value": f"{runs_check['requeued']} of {n}", "source": sources["runs_check"]},
                 {"quantity": "runs that ran without a resume", "value": n - runs_check["requeued"],
                  "source": sources["runs_check"]}]  # fmt: skip
    if backup is not None:
        rows += [{"quantity": "backup: runs", "value": backup["n_runs"], "source": sources["backup"]},
                 {"quantity": "backup: files", "value": backup["n_files"], "source": sources["backup"]},
                 {"quantity": "backup: bytes", "value": backup["bytes"], "source": sources["backup"]},
                 {"quantity": "backup: incomplete runs", "value": len(backup["incomplete"]),
                  "source": sources["backup"]},
                 {"quantity": "backup: SHA256SUMS SHA-256", "value": backup["sha256sums_sha256"],
                  "source": sources["backup"]}]  # fmt: skip
    rep.table("b1_operations", [Col("quantity"), Col("value"), Col("source", show=False)], rows,
              caption="B1 operations: resumed runs and the final-prediction backup",
              role="descriptive", source=", ".join(sources.values()),
              notes=[("A run counts as resumed when its meta.json records a resume (requeue after "
                     "preemption, or the chained resubmission after a time limit); every run "
                     "finished its step budget.")])  # fmt: skip
