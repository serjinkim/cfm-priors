"""Write the report's result tables and figures, with a manifest of inputs and outputs.

Usage: python analysis/make_report.py [--b0-a STAGE_A_TABLE] [--b0-b STAGE_B_TABLE]
           [--b0-b-summary STAGE_B_SUMMARY.json] [--b1 PRIOR_SUMMARY.json] [--b2 B2_SUMMARY.json]
           [--power H2_POWER.json] [--seed-rule SEED_RULE.json]
           [--collapse-scan BLOCK=PATH ...] [--collapse-ref REF] [--f14 PER_SEED_CURVES.json]
           [--gate-diagnose DIAGNOSE.json] [--curve-examples DIR] [--p10-check P10]
           [--b4-lr-pick LR] [--out DIR] [--clean]
       python analysis/make_report.py --s2 PRIOR_SUMMARY.json [--s2-pilot CHOICE.json] --out DIR

Every input is optional; a missing one skips its outputs. Tables are written as NAME.csv (full
precision) and NAME.tex (booktabs), figures as NAME.pdf, under --out with a manifest.json of
input and output SHA-256s, roles, git state and package versions. The script formats numbers
from prior_summary.json, b2_summary.json and analysis/fig_b0.py; it recomputes nothing
registered. A run clears the outputs its earlier manifest lists and refuses other report files
in --out unless --clean. --s2 and --s2-pilot (Study 2) refuse every Study 1 input. PDFs are
reproducible: SOURCE_DATE_EPOCH defaults to 0.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import fontTools
import matplotlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import b0, b1, b2, b2b4, collapse, s2, tables
from report.tables import ROLES, Report, sha256

from cpfn.utils import paths, run_meta

BLOCKS = ("b0_a", "b0_b", "b1", "b2", "power", "seed_rule")
__all__ = ["ROLES", "collapse", "main", "parse_args", "sha256", "tables"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].replace("\n", " "))
    ap.add_argument("--b0-a", help="B0 stage a table (table.csv or table.csv.gz)")
    ap.add_argument("--b0-b", help="B0 stage b point table (table.csv.gz)")
    ap.add_argument("--b0-b-summary", help="fig_b0.py --stage b --summary output (P23 to P25), "
                    "used as given; without it the readings are computed by fig_b0.descriptive")  # fmt: skip
    ap.add_argument("--b1", help="scripts/prior_summary.py's prior_summary.json")
    ap.add_argument("--b2", help="scripts/b2_summary.py's b2_summary.json (H4)")
    ap.add_argument("--power", help="prior_summary.py --power's output (H2's power rule)")
    ap.add_argument("--seed-rule", help="prior_summary.py --seed-rule's output (the seed rule)")
    ap.add_argument(
        "--s2-pilot",
        help="the Study 2 selection job's choice.json: the pilot summary (s2_pilot_*)",
    )
    ap.add_argument("--s2-pilot-status", action="append", default=[], metavar="SETTING=TEXT",
                    help="replace a pilot setting's status in s2_pilot_settings (repeatable; "
                    "recorded in the table's notes), e.g. a fact after the selection")  # fmt: skip
    ap.add_argument("--s2", help="scripts/prior_summary.py --study s2's prior_summary.json (Study "
                    "2's s2_* tables, written alone)")  # fmt: skip
    ap.add_argument("--collapse-scan", action="append", default=[], metavar="BLOCK=PATH",
                    help="a collapse scan (scripts/collapse_ref.py scan) of block b1, b2, b3 or b4; "
                    "repeat per block")  # fmt: skip
    ap.add_argument("--collapse-ref", help="results/b1/collapse_ref.json (R0 per set)")
    ap.add_argument("--f14", help="the gate cell's per-seed curves (f14_per_seed_curves.json)")
    ap.add_argument("--gate-diagnose", help="the gate cell's diagnose file at step 110,000 (the "
                    "plateau line of collapse_example_gate), results/run0/run0_k1_strong_L8/"
                    "diagnose_conf_s00.1_strong_step110000.json")  # fmt: skip
    ap.add_argument("--curve-examples", help="results/b1/curve_examples: the B1 runs the "
                    "selection rule names, each <prior>/seed<k>/eval_curve.jsonl")  # fmt: skip
    ap.add_argument("--p10-check", help="configs/b3/p10_check.json")
    ap.add_argument("--b4-lr-pick", help="configs/b4/lr_pick.json")
    ap.add_argument("--out", default=str(paths.data_root() / "report"),
                    help="output directory (default $CPFN_DATA/report)")  # fmt: skip
    ap.add_argument("--clean", action="store_true",
                    help="remove .csv, .tex and .pdf files in --out that no earlier manifest "
                    "lists (otherwise the run refuses them)")  # fmt: skip
    return ap.parse_args(argv)


def versions():
    """run_meta's package versions plus the PDF renderers (matplotlib, fontTools)."""
    return {**run_meta.package_versions(), "matplotlib": matplotlib.__version__,
            "fontTools": fontTools.version}  # fmt: skip


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    # fontTools warns that a unix-epoch font timestamp "seems very low"; harmless
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    rep = Report(args.out, clean=args.clean)
    commit, status = run_meta.git_state()
    extra = {
        "what": "Report tables and figures",
        "command": ["python", "analysis/make_report.py", *(argv if argv is not None
                                                           else sys.argv[1:])],
        "git": {"commit": commit, "dirty": bool(status)},
        "versions": versions(),
    }  # fmt: skip
    try:
        build(rep, args)
    except BaseException as e:  # SystemExit too: record what was written, then stop
        rep.fail(extra, e.code if isinstance(e, SystemExit) else repr(e))
        raise
    man = rep.finish(extra)
    print(f"wrote {len(man['outputs'])} outputs to {rep.out}; skipped "
          f"{', '.join(s['block'] for s in man['skipped']) or 'nothing'}")  # fmt: skip
    for w in man["warnings"]:
        print("warning:", w)
    if man["not_formatted"]:
        print("not formatted (listed in manifest.json):", ", ".join(man["not_formatted"]))
    return man


def build(rep, args):
    # Study 2's outputs are written alone, never mixed with Study 1's
    if args.s2 or args.s2_pilot:
        given = [f"--{k.replace('_', '-')}" for k in BLOCKS if getattr(args, k) is not None]
        given += ["--b0-b-summary"] if args.b0_b_summary else []
        if given:
            raise SystemExit(f"--s2 and --s2-pilot write Study 2's tables alone: drop "
                             f"{', '.join(given)}, or run Study 1's report into another --out")  # fmt: skip
        if args.s2:
            s2.render(rep, rep.read_json("s2", args.s2), Path(args.s2).name)
        if args.s2_pilot:
            status = {}
            for item in args.s2_pilot_status:
                k, sep, v = item.partition("=")
                if not sep or not v:
                    raise SystemExit(f"--s2-pilot-status wants SETTING=TEXT, got {item!r}")
                status[k] = v
            s2.pilot(rep, rep.read_json("s2_pilot", args.s2_pilot), Path(args.s2_pilot).name,
                     status=status)  # fmt: skip
        return
    for k in BLOCKS:
        if getattr(args, k) is None and not (k == "b0_b" and args.b0_b_summary):
            rep.skip(k, "input not given")

    if args.b0_a:
        b0.stage_a(rep, rep.input_file("b0_a", args.b0_a))
    if args.b0_b or args.b0_b_summary:
        summ, name = None, None
        if args.b0_b_summary:
            summ = rep.read_json("b0_b_summary", args.b0_b_summary)
            name = Path(args.b0_b_summary).name
        table = rep.input_file("b0_b", args.b0_b) if args.b0_b else None
        b0.stage_b(rep, table, summ, name)

    h4, status_doc = None, None
    if args.b2:
        doc = rep.read_json("b2", args.b2)
        h4 = doc.get("h4") if isinstance(doc, dict) else None
        if not isinstance(h4, dict):
            h4 = None
            rep.skip("b2", f"{Path(args.b2).name} has no 'h4' block (the report reads h4.r or "
                     "h4.share_removed, h4.ci, h4.p, h4.confirmatory)")  # fmt: skip
            if isinstance(doc, dict) and isinstance(doc.get("deadline"), dict):
                # B2's status record (prior_summary.py --b2-status): its deadline, with the
                # missing, late and failed runs, written after the B1 outputs
                status_doc = doc
    power = rep.read_json("power", args.power) if args.power else None
    rule = None
    if args.seed_rule:
        rule = (rep.read_json("seed_rule", args.seed_rule), Path(args.seed_rule).name)
    if args.b1:
        summ = rep.read_json("b1", args.b1)
        # the --b2 file must be the one prior_summary.py read: its SHA-256
        own_power = b1.render(rep, summ, Path(args.b1).name, h4, rule, power,
                              Path(args.power).name if args.power else None,
                              b2_sha=sha256(args.b2) if args.b2 else None,
                              b2_source=Path(args.b2).name if args.b2 else None)  # fmt: skip
    else:
        if h4 is not None:
            b1.h4_table(rep, None, Path(args.b2).name, h4)
        if rule is not None:
            b1.seed_rule_table(rep, *rule)
    if h4 is not None:
        b2.render(rep, doc, Path(args.b2).name)
    if status_doc is not None:
        # B2's full analysis stopped on a check only it makes: the failure as prior_summary.py
        # recorded it
        full = (
            (summ.get("b2_input") or {}).get("full_failure")
            if args.b1 and isinstance(summ, dict)
            else None
        )
        b2.deadline(rep, status_doc, Path(args.b2).name, full_failure=full)
    if power is not None and not (args.b1 and own_power):
        b1.power_table(rep, power, Path(args.power).name)
    extras(rep, args, summ if args.b1 else None)


def _scans(rep, entries):
    scans, sources = {}, {}
    for e in entries:
        block, sep, path = e.partition("=")
        if not sep or block not in collapse.BLOCK_ORDER:
            raise SystemExit(f"--collapse-scan {e!r}: expected BLOCK=PATH with BLOCK in "
                             f"{', '.join(collapse.BLOCK_ORDER)}")  # fmt: skip
        scans[block] = rep.read_json(f"collapse_scan_{block}", path)
        sources[block] = Path(path).name
    return scans, sources


def extras(rep, args, summ):
    """Display-only figures and tables: collapse across blocks, the gate cell's per-seed curves,
    the B1 curve examples, B3's P10 check and B4's learning-rate pick. Each runs only when its
    inputs are given."""
    scans, sources = _scans(rep, args.collapse_scan)
    ref = rep.read_json("collapse_ref", args.collapse_ref) if args.collapse_ref else None
    if scans:
        collapse.rates(rep, scans, sources, summ)
    if "b1" in scans:
        collapse.size_seed(rep, scans["b1"], sources["b1"])
        collapse.timing(rep, scans["b1"], sources["b1"])
    for block in ("b3", "b4"):
        if block in scans:
            collapse.scan_table(rep, scans[block], sources[block], block)
    if args.f14:
        if ref is None:
            raise SystemExit("--f14 needs --collapse-ref (R0 for the plateau line)")
        diag = None
        if args.gate_diagnose:
            diag = rep.read_json("gate", args.gate_diagnose)
        f14 = rep.read_json("f14", args.f14)
        collapse.example_gate(rep, f14, ref, diag, Path(args.f14).name)
    if args.curve_examples:
        if ref is None or "b1" not in scans:
            raise SystemExit("--curve-examples needs --collapse-ref and --collapse-scan b1=...")
        collapse.example_b1(rep, args.curve_examples, scans["b1"], ref,
                            "results/b1/curve_examples")  # fmt: skip
    if args.p10_check:
        b2b4.p10_check(rep, rep.read_json("p10_check", args.p10_check), Path(args.p10_check).name)
    if args.b4_lr_pick:
        b2b4.lr_pick(rep, rep.read_json("b4_lr_pick", args.b4_lr_pick), Path(args.b4_lr_pick).name)


if __name__ == "__main__":
    main()
