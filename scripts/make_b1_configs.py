"""Write B1's space-filling design and its config cells.

Usage: python scripts/make_b1_configs.py [--bank A,B,...] [--n-priors 300] [--kmax 6]
           [--k-extra 7:0.5,8:0.5] [--seed 0] [--force-b2 B2_MANIFEST] [--force A+B:j,...]
           [--near-quota 1:4,2:4,...] [--curve-predictions all|tail] [--out configs/b1]
           [--overwrite]
           (--risks FILE [--near FILE] | --evalsets DIR [--risk-tasks N] [--workers N]
            [--risks-out FILE] [--near-out FILE])
           [--design-log FILE]
       python scripts/make_b1_configs.py --check DIR (--risks FILE [--near FILE] | --evalsets DIR) ...

The registered design (cpfn.eval.b1_design): design seed 0; ranks within K of log novelty, the
signed relative difficulty d_rel and spread (K >= 2); a cap on repeats of j; every singleton
prior; the B2 anchor pairs ({W}, S) and ({M}, S), B2's pairs (--force-b2, K = 1 only) and the
named descriptive pairs ({S}, V4e1.6) and ({V4e1.6}, S) forced in; a near-pair quota per K
(b1_design.REGISTERED_NEAR_QUOTA) and K = 7 to 8 weights b1_design.registered_k_extra(n_priors).
A candidate is near when lemma_ub < 0.1 R_Pp_fPp. --evalsets computes the Bayes risks R_P(f_P)
and the near columns from the bank's eval sets (written to --risks-out and --near-out); --risks
and --near read them back. Without risks the difficulty axis is log s_j and the design is
PROVISIONAL. design.json lists every departure from the registered rule in rule_departures;
registered_rule is true only when there is none. --force adds further pairs (not the rule).

Writes OUT/design.json and one cell per prior (OUT/00.json, ...): the K = 1 gate cell with the
FamilyMixture prior over the cell's families, S training steps, a snapshot every ceil(S/4)
steps, the bank's eval sets with the stratified risk, eval.curve_sets (b1_design.curve_sets) and
eval.curve_predictions ("all" keeps every curve point's per-task predictions, "tail" the last
three). Cells carry no seed. Cells are numbered continuation priors first, then singletons, then
each prior where the draw first needs it, so any prefix of the job array is mixed in K. --out
must be empty unless --overwrite (which deletes the numbered cells). Every design is appended to
--design-log. --check DIR regenerates DIR from its recorded arguments and compares the SHA-256
of design.json and every cell.
"""

import argparse
import gzip
import json
import re
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from cpfn.eval import b1_design, bayes_map
from cpfn.eval.curves import K1_GATE
from cpfn.priors.families import candidate_pool
from cpfn.utils import paths, run_meta
from cpfn.utils.run_meta import REPO


def cell(base, base_name, families, bank, S, curve_sets=None, curve_predictions=None):
    ev = {"sets": [f"fam_{k}" for k in bank], "risk": "stratified"}
    if curve_sets is not None:
        ev["curve_sets"] = list(curve_sets)
    if curve_predictions is not None:
        ev["curve_predictions"] = curve_predictions
    return {
        "exp": "b1",
        "run_name": "b1/" + "+".join(families),
        "_comment": (
            f"B1, written by scripts/make_b1_configs.py from {base_name}: "
            "a uniform prior over the listed pool families (cpfn.priors.families), replace at "
            f"S = {S} steps, a snapshot every ceil(S/4) steps, scored on the bank's family sets "
            "with the stratified risk (the FamilyMixture task). eval.curve_sets lists the "
            "families of the eval curve under the curve contract (b1_design.curve_sets); a "
            "trainer without the contract scores every eval.sets set on the curve. The final "
            "evaluation scores every set."
        ),
        "task": {
            "setting": "family_mixture",
            "families": list(families),
            "weights": "uniform",
            "bank": list(bank),
            "mix_level": base["task"]["mix_level"],
            "target": base["task"]["target"],
        },
        "model": dict(base["model"]),
        "training": {
            **base["training"],
            "train_steps": S,
            "keep_every_steps": b1_design.keep_every_steps(S),
        },
        "eval": ev,
    }


def k_weights(kmax, k_extra):
    weights = {K: 1.0 for K in range(1, kmax + 1)}
    for item in filter(None, k_extra.split(",")):
        K, w = item.split(":")
        weights[int(K)] = float(w)
    return weights


def forced_pairs(force, bank, kmax, force_b2=()):
    """The B2 anchors whose families are in the bank, B2's pairs (force_b2, from its manifest),
    the named descriptive pairs whose families are in the bank (b1_design.named_pairs; both
    directions of (S, V4e1.6)), then --force "A+B:j,...": each S (families
    joined by +) and its j. b1_design.space_filling_design drops repeats."""
    out = b1_design.anchor_pairs(bank, kmax)
    out += [(tuple(p["S"]), p["j"]) for p in force_b2]
    out += b1_design.named_pairs(bank, kmax)
    for item in filter(None, force.split(",")):
        S, j = item.split(":")
        out.append((tuple(S.split("+")), j))
    return out


def parse_quota(text):
    """ "1:4,2:4" -> {"1": 4, "2": 4} (string keys, as design.json stores them); "" -> None."""
    out = {}
    for item in filter(None, text.split(",")):
        K, q = item.split(":")
        out[str(int(K))] = int(q)
    return out or None


def read_b2_manifest_status(path):
    """(pairs, {rule_registered, rule_status}) from B2's manifest: rule_registered is true only
    when the manifest says so (make_b2_configs.py writes b2_b4_design.B2_RULE_REGISTERED; a
    manifest without the field counts as not registered)."""
    man = json.loads(Path(path).read_text())
    status = {"rule_registered": man.get("rule_registered") is True,
              "rule_status": man.get("rule_status")}  # fmt: skip
    return read_b2_manifest(path), status


def read_b2_manifest(path):
    """B2's pairs [{"S": [k], "j": j}, ...] from its manifest; refuses any K = |S| other than 1."""
    pairs = json.loads(Path(path).read_text())["pairs"]
    out = []
    for p in pairs:
        S = list(p["S"])
        if len(S) != 1:
            raise ValueError(f"{path}: B2 pair ({'+'.join(S)}, {p['j']}) has K = {len(S)}; "
                             "B2's K range is K = 1 (H4 at K = 1)")  # fmt: skip
        out.append({"S": S, "j": p["j"]})
    return out


def rule_departures(args, design):
    """Every departure of a design from the registered design rule; empty for the registered rule."""
    out = []
    if list(args["bank"]) != list(b1_design.BANK):
        out.append("bank is not b1_design.BANK")
    if args["seed"] != 0:
        out.append(f"seed {args['seed']} (the registered design seed is 0)")
    # the registered K range; K = 7, 8 come only from --k-extra
    if args["kmax"] != b1_design.REGISTERED_KMAX:
        out.append(f"kmax {args['kmax']} (the registered K range is 1 to "
                   f"{b1_design.REGISTERED_KMAX}, with K = 7, 8 only by the registered "
                   "--k-extra)")  # fmt: skip
    if design["provisional"]:
        out.append("no Bayes risks (log s_j axis)")
    if args["no_j_cap"]:
        out.append("no cap on repeats of j")
    for a in design["anchors_missing"]:
        out.append(f"B2 anchor ({{{'+'.join(a['S'])}}}, {a['j']}) missing")
    # both directions of (S, V4e1.6) are forced in
    have = {(tuple(p["S"]), p["j"]) for p in design["pairs"]}
    for S, j in b1_design.NAMED_DESCRIPTIVE_PAIRS:
        if (tuple(S), j) not in have:
            out.append(f"named descriptive pair ({{{'+'.join(S)}}}, {j}) missing")
    if not args.get("force_b2"):
        out.append("no B2 pairs from B2's manifest (--force-b2)")
    if args.get("force"):
        out.append("--force pairs (not from B2's manifest)")
    # the near marker, the near-pair quota and the K = 7 to 8 weights
    if design.get("near") is None:
        out.append(f"no near-pair marker ({b1_design.NEAR_MARKER}; --near or --evalsets)")
    q = args.get("near_quota") or None
    qs = "none" if q is None else str(q)
    reg = b1_design.REGISTERED_NEAR_QUOTA
    if reg is None:
        out.append("near-pair quota per K is not registered; "
                   f"this design uses {qs}")  # fmt: skip
    elif q != {str(K): int(v) for K, v in reg.items()}:
        out.append(f"near-pair quota {qs} is not the registered "
                   f"{ {str(K): int(v) for K, v in reg.items()} }")  # fmt: skip
    ke = args.get("k_extra", "")
    if b1_design.REGISTERED_K_EXTRA is None:
        out.append("K = 7 to 8 weights are not registered; "
                   f"this design uses --k-extra '{ke}'")  # fmt: skip
    else:
        want = b1_design.REGISTERED_K_EXTRA(args["n_priors"])
        if k_weights(args["kmax"], ke) != k_weights(args["kmax"], want):
            out.append(f"--k-extra '{ke}' is not the registered '{want}' for "
                       f"{args['n_priors']} priors")  # fmt: skip
    if args.get("force_b2") and args.get("force_b2_rule_registered") is not True:
        out.append("B2 manifest's selection rule is not registered "
                   f"(rule_status: {args.get('force_b2_rule_status')})")  # fmt: skip
    return out


def read_risks(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)


def write_risks(risks, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write((json.dumps(risks, indent=0) + "\n").encode())


def compute_near(evalsets, bank, kmax, n_tasks, workers):
    """The near columns lemma_ub and R_Pp_fPp from the bank's eval sets (b1_design.near_columns)."""
    sets, pool, man = bayes_map.load_sets(evalsets, bank)
    near = b1_design.near_columns(sets, pool, bank, kmax=kmax, n_tasks=n_tasks, workers=workers)
    near["sets_sha256"] = {e["family"]: e["sha256"] for e in man["sets"] if e["family"] in bank}
    return near


def compute_risks(evalsets, bank, kmax, n_tasks, workers):
    """Bayes risks R_P(f_P) from the bank's eval sets (SHA-256 checked by load_sets)."""
    sets, pool, man = bayes_map.load_sets(evalsets, bank)
    ours = candidate_pool()
    differ = [k for k in bank if pool[k] != ours[k]]
    if differ:
        raise ValueError(f"{evalsets}: {differ} differ from families.candidate_pool")
    risks = b1_design.bayes_risks(sets, pool, bank, kmax=kmax, n_tasks=n_tasks, workers=workers)
    risks["sets_sha256"] = {e["family"]: e["sha256"] for e in man["sets"] if e["family"] in bank}
    return risks


CONTINUATION_JS = 4  # four added families j


def continuation_priors(design, n_j=CONTINUATION_JS):
    """The priors of H3's under-training check, chosen from the design's pairs only, never from
    an outcome: rank the added families j by the largest K among their design pairs (descending),
    then by their number of design pairs (descending), then bank order; take the first n_j j
    that have a K = 1 design pair; for each, the P' of its first K = 1 pair and the P' of its
    first largest-K pair in design["pairs"] order (a P' chosen twice is kept once). These
    priors' runs are continued to 2S after the cutoff (exploratory, outside H3's analysis set)."""
    pos = {k: n for n, k in enumerate(design["bank"])}
    by_j = {}
    for p in design["pairs"]:
        by_j.setdefault(p["j"], []).append(p)

    def rank(j):
        return (-max(p["K"] for p in by_j[j]), -len(by_j[j]), pos.get(j, len(pos)))

    js, pairs, priors = [], [], []
    for j in sorted(by_j, key=rank):
        k1 = [p for p in by_j[j] if p["K"] == 1]
        if not k1:
            continue
        top = max(p["K"] for p in by_j[j])
        first_top = next(p for p in by_j[j] if p["K"] == top)
        js.append(j)
        for p in (k1[0], first_top):
            row = {"S": list(p["S"]), "j": j, "K": p["K"], "Pp": list(p["Pp"])}
            if row not in pairs:
                pairs.append(row)
            if list(p["Pp"]) not in priors:
                priors.append(list(p["Pp"]))
        if len(js) == n_j:
            break
    return {"rule": "selection by design features only", "js": js,
            "pairs": pairs, "priors": priors}  # fmt: skip


def cell_priors(design):
    """The design's priors in cell order: design["continuation"]["priors"] first (so the runs
    continued to 2S finish early), then the singletons in bank order, then each prior of
    design["pairs"] (S, then P') where it first appears, then any other prior in design order
    (none for a design from space_filling_design). Any prefix of the cells is thus mixed in K."""
    priors = [tuple(p) for p in design["priors"]]
    known, seen, out = set(priors), set(), []

    def add(p):
        p = tuple(p)
        if p not in known:
            raise ValueError(f"design pair prior {'+'.join(p)} is not in design.json's priors")
        if p not in seen:
            seen.add(p)
            out.append(list(p))

    for p in (design.get("continuation") or {}).get("priors", []):
        add(p)
    pos = {k: n for n, k in enumerate(design["bank"])}
    for p in sorted((p for p in priors if len(p) == 1), key=lambda p: pos.get(p[0], len(pos))):
        add(p)
    for pair in design["pairs"]:
        add(pair["S"])
        add(pair["Pp"])
    for p in priors:
        add(p)
    return out


NUMBERED = re.compile(r"^[0-9]+\.json$")


def prepare_out(out, overwrite):
    """Refuse an --out that already holds a design (design.json or numbered cells) unless
    overwrite, which deletes the numbered cells (a smaller design written over a larger one
    would leave stale cells)."""
    out = Path(out)
    if not out.is_dir():
        return
    cells = sorted(p for p in out.iterdir() if NUMBERED.match(p.name))
    if not cells and not (out / "design.json").exists():
        return
    if not overwrite:
        sys.exit(f"{out} already holds a design ({len(cells)} numbered cells"
                 f"{', design.json' if (out / 'design.json').exists() else ''}); a new design "
                 "written there would leave stale cells that the array job runs. Give an empty --out, "
                 "or --overwrite to delete the numbered cells first")  # fmt: skip
    for c in cells:
        c.unlink()


def write_design(args, risks, out, near=None):
    """Write design.json and the cells for these arguments; returns the design."""
    args = {"force_b2": [], "force_b2_sha256": None, "force_b2_rule_registered": None,
            "force_b2_rule_status": None, "near_quota": None, "curve_predictions": None,
            **args}  # older designs' args  # fmt: skip
    weights = k_weights(args["kmax"], args["k_extra"])
    forced = forced_pairs(args["force"], args["bank"], max(weights), args["force_b2"])
    design = b1_design.space_filling_design(
        args["bank"], candidate_pool(), args["n_priors"], seed=args["seed"], k_weights=weights,
        risks=risks, forced=forced, j_cap=not args["no_j_cap"], near=near,
        near_quota=args["near_quota"],
    )  # fmt: skip
    design["args"] = dict(args)
    have = {(tuple(p["S"]), p["j"]) for p in design["pairs"]}
    design["named_descriptive_pairs"] = [
        {"S": list(S), "j": j, "in_design": (tuple(S), j) in have}
        for S, j in b1_design.NAMED_DESCRIPTIVE_PAIRS
    ]
    design["continuation"] = continuation_priors(design)
    design["rule_departures"] = rule_departures(args, design)
    design["registered_rule"] = not design["rule_departures"]
    base = json.loads((REPO / K1_GATE["cell"]).read_text())
    S = b1_design.step_budget()
    out.mkdir(parents=True, exist_ok=True)
    (out / "design.json").write_text(json.dumps(design, indent=1) + "\n")
    for i, fams in enumerate(cell_priors(design)):
        cfg = cell(base, K1_GATE["cell"], fams, args["bank"], S,
                   curve_sets=b1_design.curve_sets(design, fams),
                   curve_predictions=args["curve_predictions"])  # fmt: skip
        (out / f"{i:02d}.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    return design


def log_design(log, design, out, argv):
    commit, status = run_meta.git_state()
    row = {
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "dirty": bool(status),
        "argv": argv,
        "args": design["args"],
        "out": str(out),
        "design_sha256": run_meta.sha256_file(out / "design.json"),
        "risks_sha256": design["risks_sha256"],
        "near_sha256": None if design["near"] is None else design["near"]["sha256"],
        "n_priors_requested": design["n_priors_requested"],
        "n_priors_realised": design["n_priors_realised"],
        "registered_rule": design["registered_rule"],
        "rule_departures": design["rule_departures"],
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(row) + "\n")


def _files(d):
    """design.json and the numbered cells: what the arguments write (other files, such as
    configs/b1/analysis_spec.json, are not compared)."""
    return {p.name: run_meta.sha256_file(p) for p in sorted(Path(d).glob("*.json"))
            if p.name == "design.json" or NUMBERED.match(p.name)}  # fmt: skip


def check(directory, cli):
    """Regenerate `directory` from its recorded arguments; exit non-zero on any difference."""
    directory = Path(directory)
    design = json.loads((directory / "design.json").read_text())
    args = design["args"]
    risks = None
    if design["risks_sha256"] is not None:
        risks = get_risks(cli, args["bank"], max(k_weights(args["kmax"], args["k_extra"])),
                          args["risk_tasks"])  # fmt: skip
        if risks is None or b1_design.risks_sha256(risks) != design["risks_sha256"]:
            sys.exit(f"{directory}: the risks given differ from the design's (risks_sha256 "
                     f"{design['risks_sha256']})")  # fmt: skip
    near = None
    if design.get("near") is not None:
        near = get_near(cli, args["bank"], max(k_weights(args["kmax"], args["k_extra"])),
                        args["risk_tasks"])  # fmt: skip
        if near is None or b1_design.risks_sha256(near) != design["near"]["sha256"]:
            sys.exit(f"{directory}: the near columns given differ from the design's (near sha256 "
                     f"{design['near']['sha256']}; give --near or --evalsets)")  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        write_design(args, risks, Path(tmp), near)
        want, have = _files(tmp), _files(directory)
    bad = sorted(n for n in set(want) | set(have) if want.get(n) != have.get(n))
    if bad:
        sys.exit(f"{directory} differs from its recorded arguments in: {', '.join(bad)}")
    print(f"{directory} matches its recorded arguments ({len(want)} files; design.json "
          f"{want['design.json']})")  # fmt: skip


def get_near(cli, bank, kmax, n_tasks):
    if cli.near:
        return read_risks(cli.near)
    if cli.evalsets:
        return compute_near(cli.evalsets, bank, kmax, n_tasks, cli.workers)
    return None


def get_risks(cli, bank, kmax, n_tasks):
    if cli.risks:
        return read_risks(cli.risks)
    if cli.evalsets:
        return compute_risks(cli.evalsets, bank, kmax, n_tasks, cli.workers)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=",".join(b1_design.BANK))
    ap.add_argument("--n-priors", type=int, default=300)
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--k-extra", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force-b2", default=None, help="B2's manifest.json: force its pairs in")
    ap.add_argument("--force", default="", help="further forced pairs, A+B:j,... (not the rule)")
    ap.add_argument("--no-j-cap", action="store_true", help="no cap on j (not the rule)")
    ap.add_argument("--risks", help="Bayes risks written by an earlier --evalsets run")
    ap.add_argument("--evalsets", help="compute the Bayes risks from the bank's eval sets")
    ap.add_argument("--risk-tasks", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--risks-out", default=None)
    ap.add_argument("--near", help="near columns written by an earlier --evalsets run")
    ap.add_argument("--near-out", default=None)
    ap.add_argument("--near-quota", default="", help="K:q,...: near-marked pairs per stratum")
    ap.add_argument(
        "--curve-predictions",
        choices=("all", "tail"),
        default="all",
        help="eval.curve_predictions of every cell",
    )
    ap.add_argument("--out", default=str(REPO / "configs" / "b1"))
    ap.add_argument("--design-log", default=str(paths.data_root() / "b1_design" /
                                                "design_log.jsonl"))  # fmt: skip
    ap.add_argument("--check", default=None, help="verify a design directory")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="--out may hold an earlier design: its numbered cells are deleted first",
    )
    cli = ap.parse_args()
    if cli.risks and cli.evalsets:
        sys.exit("give --risks or --evalsets, not both")
    if cli.near and cli.evalsets:
        sys.exit("give --near or --evalsets, not both")
    if cli.check:
        check(cli.check, cli)
        return
    prepare_out(cli.out, cli.overwrite)  # before any risks are computed
    args = {
        "bank": cli.bank.split(","),
        "n_priors": cli.n_priors,
        "kmax": cli.kmax,
        "k_extra": cli.k_extra,
        "seed": cli.seed,
        "force": cli.force,
        "force_b2": [],
        "force_b2_sha256": None,
        "no_j_cap": cli.no_j_cap,
        "risk_tasks": cli.risk_tasks,
        "force_b2_rule_registered": None,
        "force_b2_rule_status": None,
        "near_quota": parse_quota(cli.near_quota),
        "curve_predictions": cli.curve_predictions,
    }
    if cli.force_b2:
        try:
            args["force_b2"], status = read_b2_manifest_status(cli.force_b2)
        except ValueError as e:
            sys.exit(str(e))
        args["force_b2_sha256"] = run_meta.sha256_file(cli.force_b2)
        args["force_b2_rule_registered"] = status["rule_registered"]
        args["force_b2_rule_status"] = status["rule_status"]
    if args["near_quota"] and not (cli.near or cli.evalsets):
        sys.exit("--near-quota needs the near columns (--near or --evalsets)")
    K = max(k_weights(cli.kmax, cli.k_extra))
    risks = get_risks(cli, args["bank"], K, cli.risk_tasks)
    near = get_near(cli, args["bank"], K, cli.risk_tasks)
    if cli.evalsets:
        rout = Path(cli.risks_out or paths.data_root() / "b1_design" / f"risks_k{K}.json.gz")
        write_risks(risks, rout)
        print(f"wrote the Bayes risks of {len(risks['R_P'])} priors to {rout}")
        nout = Path(cli.near_out or paths.data_root() / "b1_design" / f"near_k{K}.json.gz")
        write_risks(near, nout)
        print(f"wrote the near columns of {len(near['lemma_ub'])} candidate pairs to {nout}")
    out = Path(cli.out)
    design = write_design(args, risks, out, near)
    log_design(Path(cli.design_log), design, out, sys.argv[1:])
    if design["provisional"]:
        print("PROVISIONAL design: no Bayes risks given, so the difficulty axis is log s_j; "
              "this is not the registered rule", file=sys.stderr)  # fmt: skip
    if cli.seed != 0:
        print(f"design seed {cli.seed}: the registered design seed is 0; this design is "
              "logged as not the registered rule", file=sys.stderr)  # fmt: skip
    if design["rule_departures"]:
        print("not the registered rule: "
              + "; ".join(design["rule_departures"]), file=sys.stderr)  # fmt: skip
    print(f"wrote design.json and {len(design['priors'])} cells to {out} "
          f"({design['n_priors_requested']} requested, {design['n_priors_realised']} realised; "
          f"{len(design['pairs'])} analysis pairs; logged in {cli.design_log})")  # fmt: skip


if __name__ == "__main__":
    main()
