"""Study 2's interim analysis (an amendment to the plan; not registered).

Usage: python scripts/prior_summary.py --study s2 --s2-interim --runs ROOT [--runs ROOT ...]
           [--extra-runs BUNDLE ...]
           --cutoff 2026-12-03T18:00:00-05:00 --design configs/s2/main/design.json
           --b0-ci results/b0/stage_b/ci.csv --collapse-ref results/b1/collapse_ref.json --out DIR
           [--evalsets DIR] [--n-boot 2000] [--seed 0] [--s1-pair-seeds CSV]
           [--s1-collapse JSON] [--pilot-choice JSON] [--allow-dirty]

Data: every main run (the design's 48 priors, seeds 10 to 17, under each --runs root or
--extra-runs bundle) finished by the cutoff (eval_summary.json's finished_at, else its
modification time). A pair enters when its S, S + j and {j} cells share at least 4 finished
seeds, and uses that common set. Reported in this order, whatever the values: (i) the collapse
rate in the main runs (Wilson 95% intervals), with Study 1's 39/396 and the pilot's rate; (ii)
the per-pair seed SD of E_j / R(f_j) and the pooled SD, beside Study 1's on the same pairs; (iii)
H2 and H3 point estimates with 95% t intervals by the registered seed-replicate estimators, with
no tests and no Holm; (iv) coverage by K. The estimators come from the committed
configs/s2/analysis_spec.json and prior_summary.py's own functions (run checks, rule 1.4, the
collapse diagnostic, per_seed_joint). A bundle is an extracted tar of run folders whose
MANIFEST.sha256 and PACK.json cutoff are checked before it is read. Writes OUT/s2_interim.json
only; the analysis choices are listed in OPERATIONALIZATIONS, written into the JSON.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import t as student_t

from cpfn.eval import bayes_map, prior_exp
from cpfn.eval.curves import K1_GATE
from cpfn.utils import paths, run_meta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b2_summary  # finished_at: Study 1's B2 deadline rule for a run's finishing time
import prior_summary as ps

REPO = Path(__file__).resolve().parents[1]  # this checkout (its committed inputs)
MODE, ROLE = "s2_interim", "interim"
LABEL = "interim (amended, not registered)"
INTERIM_CUTOFF = "2026-12-03T18:00:00-05:00"  # the amendment's cutoff, 18:00 EST
INTERIM_MIN_SEEDS = 4  # the amendment's ">=4"
LEVEL = 0.95
S1_COLLAPSE = REPO / "results" / "collapse" / "b1.json"  # Study 1's scan: 39 of 396
S1_PAIR_SEEDS = REPO / "results" / "explore" / "b1_data" / "pair_seed_values.csv"
PILOT_CHOICE = REPO / "results" / "s2" / "selection" / "choice.json"
E_J = "Qj.G_Pp_over_unit"  # E_j / R(f_j): H3's registered outcome before the singleton offset
ORDER = ["collapse", "seed_sd", "estimates", "coverage"]  # the amendment's (i) to (iv)
OUT_NAME = "s2_interim.json"

# The files this mode reads in a run folder (globs relative to <prior>/seed<k>): prior_summary's
# RUN_FILES (check_run), a resume's config (check_run), the curve rows (the tail, rule 1.4 and the
# collapse diagnostic) and the tail predictions (PriorRuns.preds). A run bundle packs exactly
# these files.
RUN_READ_PATTERNS = (*ps.RUN_FILES, "config.resume*.json", "eval_curve.jsonl",
                     "curve/pred_fam_*_step*.npy")  # fmt: skip
DECIDING_FILE = "eval_summary.json"  # the file whose finished_at, else mtime, decides "finished"
MANIFEST, PACK_RECORD = "MANIFEST.sha256", "PACK.json"  # a bundle's record files
ZONES = {"EST": "-05:00", "EDT": "-04:00", "UTC": "+00:00", "GMT": "+00:00"}

PER_SEED_STATISTIC = (
    "each seed's statistic over the entered pairs whose common seed set holds that seed (the "
    "registered seed-replicate t's mechanics for pairs that lack a seed, as in its sensitivity "
    "analyses: prior_summary.per_seed_joint with the other pairs' runs of that seed dropped); the "
    "seeds are every seed some entered pair uses; point = mean of the per-seed statistics, se^2 = "
    "var(T_s, ddof 1)/n + the task-only bootstrap variance of their mean, 95% interval point +- "
    "t_{0.975, n - 1} se. Every pair and singleton enters every seed's bootstrap call, so the task "
    "draws per family set are the same for every seed"
)
OPERATIONALIZATIONS = [
    "Operationalizations of the interim analysis (an amendment, not registered):",
    "(1) the per-seed statistic with unequal seed sets: " + PER_SEED_STATISTIC + "; the "
    "alternative, the seeds every entered pair shares, would drop seeds when the two parts' "
    "halves are unequal",
    (
        "(2) a run is finished by the cutoff by Study 1's B2 deadline rule (b2_summary.finished_at): "
        "eval_summary.json's finished_at if the trainer wrote one, else that file's modification time, "
        "compared with the cutoff; so a copy of runs must keep file times (rsync -a); each "
        "run's source is recorded"
    ),
    (
        "(3) the singleton {j}: the amendment's common set includes {j}'s finished seeds, so a pair "
        "whose {j} lacks finished seeds enters only with the seeds {j} has (and not at all below 4); "
        "the registered rule's alternative (a pair without {j} stays in H2 and leaves only H3) is not "
        "used, and the pairs that {j} kept out are listed (coverage.singleton_excluded); every entered "
        "pair has {j}'s run on each of its seeds, so H3's singleton offset never drops an entered pair"
    ),
    (
        "(4) H3's b_K uses the seeds whose per-seed fit (the registered model with the singleton "
        "offset) has full rank; a rank-deficient seed is listed and left out (its pseudo-inverse "
        "coefficient is not the registered estimator)"
    ),
    (
        "(5) E_j for the seed SD is Qj.G_Pp_over_unit (E_j / R(f_j), H3's outcome before the singleton "
        "offset) at the tail-3 outcome; the pooled SD is the square root of the df-weighted mean of "
        "the per-pair variances; Study 1's per-seed values are results/explore/b1_data/"
        "pair_seed_values.csv (B1's four seeds, collapsed runs included; without them beside), pairs "
        "matched as family sets"
    ),
    (
        "(6) the collapse rate counts every finished main run of the 48 priors (and, beside it, the "
        "runs the entered pairs use); Wilson 95% intervals; the pilot's rate is n_collapsed over the "
        "runs finished at the selection (choice.json), the chosen setting marked"
    ),
    (
        "(7) only seeds 10 to 17 are main runs; any other seed folder is listed and not read; a "
        "(prior, seed) under two --runs roots stops the analysis"
    ),
    (
        "(8) the cutoff must be the amendment's (2026-12-03T18:00:00-05:00); the analysis may run "
        "before it (a rehearsal), and analysis_time and at_or_after_cutoff are recorded"
    ),
    (
        "(9) part_b's runs may come as a bundle: the pack applies run_status, the same predicate, at the "
        "same cutoff and holds only RUN_READ_PATTERNS' files with their file times; --extra-runs "
        "checks its MANIFEST.sha256 (every listed file present with its SHA-256, no unlisted file) "
        "and its PACK.json cutoff, then reads it under the same rule as every --runs root; the "
        "runs the pack left out are listed in runs.excluded with the pack's reason; a modification "
        "time counts to the second (b2_summary.finished_at's ISO time), on both sides"
    ),
]


def _now():
    """The analysis time (a function, so the tests can set the clock)."""
    return datetime.now(UTC)


def wilson(k, n, level=LEVEL):
    """The Wilson score interval of k successes in n trials; (None, None) without trials."""
    if not n:
        return (None, None)
    z = NormalDist().inv_cdf(0.5 + level / 2)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # exact ends at 0 of n and n of n (c - h and c + h are 0 and 1 there up to rounding)
    return (0.0 if k == 0 else max(0.0, c - h), 1.0 if k == n else min(1.0, c + h))


def _rate(k, n):
    lo, hi = wilson(k, n)
    return {"n_collapsed": int(k), "n_runs": int(n), "rate": (k / n) if n else None,
            "wilson95": [lo, hi], "wilson95_lo": lo, "wilson95_hi": hi}  # fmt: skip


def _file(path):
    return {"path": str(path), "sha256": run_meta.sha256_file(path)}


def _sha256(path):
    """A file's SHA-256, read now (no cache: a bundle's manifest check)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse(argv):
    ap = argparse.ArgumentParser(prog="prior_summary.py --study s2 --s2-interim",
                                 description="Study 2's interim analysis (amended, "
                                 "not registered)")  # fmt: skip
    ap.add_argument("--study", required=True)
    ap.add_argument("--s2-interim", action="store_true", required=True)
    ap.add_argument("--runs", action="append", required=True,
                    help="a runs root holding <prior>/seed<s> (s2_main); repeatable")  # fmt: skip
    ap.add_argument("--extra-runs", action="append", default=[],
                    help="an extracted run bundle (MANIFEST.sha256 checked); "
                    "read beside the --runs roots under the same rule; repeatable")  # fmt: skip
    ap.add_argument("--cutoff", required=True,
                    help=f"the amendment's cutoff, {INTERIM_CUTOFF} (or '2026-12-03 18:00 EST')")  # fmt: skip
    ap.add_argument("--design", required=True, help="Study 2's design.json (main_cells)")
    ap.add_argument("--b0-ci", required=True, help="B0's ci.csv (H2's near set)")
    ap.add_argument("--collapse-ref", required=True, help="results/b1/collapse_ref.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--evalsets", default=None)
    ap.add_argument("--n-boot", type=int, default=ps.REGISTERED_N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--s1-pair-seeds", default=str(S1_PAIR_SEEDS))
    ap.add_argument("--s1-collapse", default=str(S1_COLLAPSE))
    ap.add_argument("--pilot-choice", default=str(PILOT_CHOICE))
    ap.add_argument("--allow-dirty", action="store_true")
    args, unknown = ap.parse_known_args(argv)
    if args.study != ps.STUDY_S2:
        sys.exit("--s2-interim is a Study 2 mode: it needs --study s2")
    if unknown:
        sys.exit(f"--s2-interim does not take {' '.join(unknown)} (the interim analysis reads the "
                 "registered estimators from configs/s2/analysis_spec.json; no analysis spec, no "
                 "seeds, no B2 input)")  # fmt: skip
    return args


def parse_cutoff(text):
    """A cutoff with its zone: ISO 8601 with an offset (2026-12-03T18:00:00-05:00, ...Z), or
    "YYYY-MM-DD HH:MM[:SS] ZONE" with ZONE in ZONES (2026-12-03 18:00 EST). ValueError otherwise,
    and for a time without a zone."""
    t = str(text).strip()
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}(?::\d{2})?)\s+([A-Za-z]+)", t)
    if m:
        zone = m[3].upper()
        if zone not in ZONES:
            raise ValueError(f"cutoff {text!r}: zone {m[3]} is not one of {', '.join(ZONES)}")
        hms = m[2] if m[2].count(":") == 2 else m[2] + ":00"
        t = f"{m[1]}T{hms}{ZONES[zone]}"
    try:
        cut = datetime.fromisoformat(t)
    except ValueError:
        raise ValueError(f"cutoff {text!r} is neither ISO 8601 with an offset nor "
                         "'YYYY-MM-DD HH:MM ZONE'") from None  # fmt: skip
    if cut.tzinfo is None:
        raise ValueError(f"cutoff {text!r} has no zone (give an offset, or EST, EDT, UTC)")
    return cut


def _cutoff(text):
    try:
        cut = parse_cutoff(text)
    except ValueError as e:
        sys.exit(f"--cutoff: {e}")
    if cut != datetime.fromisoformat(INTERIM_CUTOFF):
        sys.exit(f"--cutoff {text!r} is not the amendment's cutoff {INTERIM_CUTOFF}")
    return cut


# One run's status and files -------------------------------------------------------------------


def run_status(rd, cutoff):
    """{status, finished_at, finished_at_source, reason} of a run folder: "finished" when its
    eval_summary.json's finished_at (if written, else the file's modification time;
    b2_summary.finished_at, Study 1's B2 rule) is at or before the cutoff, "late" after it,
    "unfinished" without eval_summary.json. The one predicate of the interim and of the pack."""
    rd = Path(rd)
    f = rd / DECIDING_FILE
    if not f.exists():
        return {"status": "unfinished", "finished_at": None, "finished_at_source": None,
                "reason": f"unfinished (no {DECIDING_FILE})"}  # fmt: skip
    try:
        summ = json.loads(f.read_text())
    except ValueError as e:
        sys.exit(f"{rd}: {DECIDING_FILE} cannot be read ({e})")
    when, source = b2_summary.finished_at(rd, summ if isinstance(summ, dict) else None)
    t = datetime.fromisoformat(when)
    if t.tzinfo is None:
        sys.exit(f"{rd}: finished_at {when!r} has no UTC offset")
    late = t > cutoff
    return {"status": "late" if late else "finished", "finished_at": when,
            "finished_at_source": source,
            "reason": f"finished after the cutoff ({when}, {source})" if late else None}  # fmt: skip


def run_files(rd):
    """The files of RUN_READ_PATTERNS present in a run folder, sorted."""
    rd = Path(rd)
    return sorted({f for p in RUN_READ_PATTERNS for f in rd.glob(p) if f.is_file()})


def missing_files(rd):
    """The files a finished run must hold for this mode (prior_summary's RUN_FILES, the curve and
    at least one tail prediction) that are absent."""
    rd = Path(rd)
    out = [f for f in (*ps.RUN_FILES, "eval_curve.jsonl") if not (rd / f).is_file()]
    if not list(rd.glob("curve/pred_fam_*_step*.npy")):
        out.append("curve/pred_fam_*_step*.npy")
    return out


def verify_bundle(root, cutoff):
    """An --extra-runs root (an extracted run bundle): with MANIFEST.sha256, every
    listed file present with its SHA-256 and no unlisted file (else the analysis stops); with
    PACK.json, its cutoff must be this one. Returns the record for the JSON."""
    root = Path(root)
    m = root / MANIFEST
    rec = {"path": str(root.resolve()), "manifest": None, "pack": None}
    if not root.is_dir():
        sys.exit(f"--extra-runs {root} is not a directory")
    if not m.exists():
        return rec
    listed = {}
    for ln in m.read_text().splitlines():
        if not ln.strip():
            continue
        h, sep, name = ln.partition("  ")
        if not sep or not re.fullmatch(r"[0-9a-f]{64}", h) or not name:
            sys.exit(f"{m}: line {ln!r} is not in sha256sum format; MANIFEST refused")
        listed[name] = h
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {MANIFEST}
    if missing := sorted(set(listed) - present):
        sys.exit(f"{root}: {len(missing)} file(s) of MANIFEST.sha256 missing ({missing[0]}, ...)")
    if extra := sorted(present - set(listed)):
        sys.exit(f"{root}: {len(extra)} file(s) not in MANIFEST.sha256 ({extra[0]}, ...)")
    if bad := sorted(n for n, h in listed.items() if _sha256(root / n) != h):
        sys.exit(f"{root}: SHA-256 differs from MANIFEST.sha256 for {len(bad)} file(s) "
                 f"({bad[0]}, ...)")  # fmt: skip
    rec["manifest"] = {"path": str(m.resolve()), "sha256": _sha256(m),
                       "n_files": len(listed)}  # fmt: skip
    if (root / PACK_RECORD).exists():
        pack = json.loads((root / PACK_RECORD).read_text())
        if parse_cutoff(pack.get("cutoff", "")) != cutoff:
            sys.exit(f"{root}: packed at the cutoff {pack.get('cutoff')}, not this analysis' "
                     f"{cutoff.isoformat()}")  # fmt: skip
        rec["pack"] = {k: pack.get(k) for k in ("cutoff", "cutoff_given", "packed_at", "git",
                                                "runs_root", "patterns")}  # fmt: skip
        rec["pack"]["n_included"] = len(pack.get("included", []))
        rec["pack"]["excluded"] = pack.get("excluded", [])
    return rec


# The runs -----------------------------------------------------------------------------------


def find_runs(roots, priors, cutoff, kinds=None):
    """[run record] of every <root>/<prior>/seed<s> of the design's priors, and the ignored seed
    folders. A run record: run ("<prior>/seed<s>"), prior, seed, root, root_kind ("runs" or
    "extra-runs"), dir, status (run_status: "finished" at or before the cutoff, "late",
    "unfinished"), finished_at, its source and the reason a run is not used. The same rule for
    every root. A (prior, seed) under two roots stops the analysis."""
    seen, recs, ignored = {}, [], []
    main = set(ps.S2_REGISTERED_SEEDS)
    kinds = kinds or ["runs"] * len(roots)
    for root, kind in zip(roots, kinds, strict=True):
        for prior in priors:
            name = "+".join(prior)
            for rd in sorted((Path(root) / name).glob("seed*")):
                if not rd.is_dir() or not rd.name[4:].isdigit():
                    continue
                s = int(rd.name[4:])
                if s not in main:
                    ignored.append({"run": f"{name}/{rd.name}", "root": str(root),
                                    "why": "not a main seed (10 to 17)"})  # fmt: skip
                    continue
                if (name, s) in seen:
                    sys.exit(f"{name}/seed{s} is in two run roots: {seen[(name, s)]} and {root}; "
                             "each (prior, seed) must come from one run root")  # fmt: skip
                seen[(name, s)] = str(root)
                recs.append({"run": f"{name}/seed{s}", "prior": name, "seed": s,
                             "root": str(root), "root_kind": kind, "dir": str(rd),
                             **run_status(rd, cutoff)})  # fmt: skip
    return recs, ignored


def excluded_runs(recs, bundles, priors):
    """Every main run of the design's priors that the interim does not use, with its reason: the
    roots' late and unfinished runs (run_status) and the runs each bundle's pack left out (its
    PACK.json, the same predicate applied when the bundle was packed)."""
    names = {"+".join(p) for p in priors}
    main = set(ps.S2_REGISTERED_SEEDS)
    out = [{"run": r["run"], "root": r["root"], "root_kind": r["root_kind"], "status": r["status"],
            "reason": r["reason"], "finished_at": r["finished_at"],
            "finished_at_source": r["finished_at_source"]}
           for r in recs if r["status"] != "finished"]  # fmt: skip
    for b in bundles:
        for e in (b.get("pack") or {}).get("excluded", []):
            prior, _, seed = e["run"].rpartition("/seed")
            if prior in names and seed.isdigit() and int(seed) in main:
                out.append({"run": e["run"], "root": b["path"], "root_kind": "extra-runs",
                            "status": "not packed", "reason": e["reason"],
                            "source": "the bundle's PACK.json"})  # fmt: skip
    return sorted(out, key=lambda e: e["run"])


class InterimPriorRuns(ps.PriorRuns):
    """prior_summary.PriorRuns over the finished runs of one prior, found in any of the roots:
    the same run checks (check_run) and predictions (preds: the tail-3 outcome)."""

    def __init__(self, prior, found, ctx):  # found: [(seed, run dir)] sorted by seed
        self.prior, self.ctx = tuple(prior), ctx
        self.dirs = [rd for _, rd in found]
        self.seeds = [s for s, _ in found]
        self.runs = [(rd, *ps.check_run(rd, self.prior, s, ctx)) for s, rd in found]
        self._preds, self.tail = {}, None


def _expand(arr, seeds, want):
    """arr's rows (one per seed of `seeds`) laid out on the seed list `want`; a seed the prior
    lacks takes its first row as a placeholder (dropped wherever it would be read)."""
    at = {s: i for i, s in enumerate(seeds)}
    return np.stack([arr[at.get(s, 0)] for s in want])


# The statistics -------------------------------------------------------------------------------


def _interval(parts):
    q = float(student_t.ppf(0.5 + LEVEL / 2, parts["df"]))
    return [parts["point"] - q * parts["se"], parts["point"] + q * parts["se"]], q


def _estimate(vals, draws, used, base):
    if len(used) < 2:
        return {**base, "computed": False, "seeds_used": used,
                "note": "fewer than two seeds have the statistic: no interval"}  # fmt: skip
    parts = ps._seed_parts(vals, np.mean(draws, axis=0))
    ci, q = _interval(parts)
    return {**base, "computed": True, "seeds_used": used, "label": LABEL,
            "point": parts["point"], "ci95": ci, "t_quantile": q, "se": parts["se"],
            "df": parts["df"], "n_seeds": parts["n_seeds"], "var_seed": parts["var_seed"],
            "var_task": parts["var_task"],
            "per_seed": {str(s): v for s, v in zip(used, parts["per_seed"])}}  # fmt: skip


def estimates(spec, per, near, features, seeds):
    """(iii): H2 per measure (T_s = the mean over the near pairs seed s keeps of gap/R(f_Q)) and
    H3's coefficient (T_s from the registered fit on seed s's pairs, the singleton offset), each
    with its 95% interval; no test."""
    out = {"label": LABEL, "level": LEVEL, "per_seed_statistic": PER_SEED_STATISTIC,
           "seeds": list(seeds), "h2": {"by_measure": {},
                                        "statistic": "the mean over the near pairs of gap / "
                                        "R(f_Q) on each measure (the registered H2 TOST's "
                                        "statistic)"}}  # fmt: skip
    for m in spec["h2"]["measures"]:
        vals, draws, used, npairs = [], [], [], {}
        for s in seeds:
            keep, J = per[s]
            mask = np.array([near[i] for i in keep], dtype=bool)
            npairs[str(s)] = int(mask.sum())
            if J is None or not mask.any():
                continue
            pts, d = prior_exp.outcome_draws(J, f"{m}.gap_over_unit", "joint")
            vals.append(float(pts[mask].mean()))
            draws.append(d[mask].mean(axis=0))
            used.append(s)
        base = {"outcome": f"{m}.gap_over_unit", "n_pairs_per_seed": npairs}
        out["h2"]["by_measure"][m] = _estimate(vals, draws, used, base)
    f, c = spec["h3"], spec["h3"]["coefficient"]
    vals, draws, used, ranks, npairs, deficient, n_params = [], [], [], {}, {}, [], None
    for s in seeds:
        keep, J = per[s]
        got = None if J is None else ps._coef_draws(J, [features[i] for i in keep], f, c)
        npairs[str(s)] = 0 if got is None else got[4]
        if got is None:
            continue
        pt, d, rank, n_params, _ = got
        ranks[str(s)] = rank
        if rank != n_params:
            deficient.append(s)
            continue
        vals.append(pt)
        draws.append(d)
        used.append(s)
    base = {"coefficient": c, "outcome": f["outcome"], "covariates": list(f["covariates"]),
            "family_term": f["family_term"], "n_params": n_params, "rank_by_seed": ranks,
            "rank_deficient_seeds_left_out": deficient, "n_pairs_per_seed": npairs}  # fmt: skip
    out["h3"] = _estimate(vals, draws, used, base)
    return out


def _pooled(rows, sd_key, n_key):
    num = sum((r[n_key] - 1) * r[sd_key] ** 2 for r in rows if r[sd_key] is not None)
    den = sum(r[n_key] - 1 for r in rows if r[sd_key] is not None)
    return math.sqrt(num / den) if den > 0 else None


def read_s1_pair_seeds(path):
    """{(frozenset S, j): [(seed, E_j / R(f_j), collapsed)]} from Study 1's pair_seed_values.csv
    (the Qj rows; a run is collapsed when its P or P' run is)."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["measure"] != "Qj":
                continue
            key = (frozenset(r["S"].split("+")), r["j"])
            bad = r.get("collapsed_P") == "True" or r.get("collapsed_Pp") == "True"
            out.setdefault(key, []).append((int(r["seed"]), float(r["G_Pp_over_unit"]), bad))
    return out


def _sd(vals):
    return float(np.std(vals, ddof=1)) if len(vals) >= 2 else None


def seed_sd(entered, per, seeds, s1, collapsed):
    """(ii): per entered pair the SD over its seeds of E_j / R(f_j), the pooled SD, and Study 1's
    on the same pairs (where they exist), pooled on the shared pairs; beside, both without
    collapsed runs (Study 2: a seed whose S, S + j or {j} run collapsed)."""
    by = {i: {} for i in range(len(entered))}
    for s in seeds:
        keep, J = per[s]
        if J is None:
            continue
        pts, _ = prior_exp.outcome_draws(J, E_J, "joint")
        for i, v in zip(keep, pts, strict=True):
            by[i][s] = float(v)
    rows = []
    for i, p in enumerate(entered):
        vals = [by[i][s] for s in p["seeds_used"]]
        ok = [by[i][s] for s in p["seeds_used"]
              if not ({(p["P"], s), (p["Pp"], s), (p["j"], s)} & collapsed)]  # fmt: skip
        s1v = s1.get((frozenset(p["S"]), p["j"]))
        s1_vals = [v for _, v, _ in sorted(s1v)] if s1v else []
        s1_ok = [v for _, v, b in sorted(s1v) if not b] if s1v else []
        rows.append({"S": "+".join(p["S"]), "j": p["j"], "K": p["K"], "near": p["near"],
                     "n_seeds": len(vals), "seeds": p["seeds_used"],
                     "per_seed": {str(s): by[i][s] for s in p["seeds_used"]}, "sd": _sd(vals),
                     "n_seeds_without_collapsed": len(ok), "sd_without_collapsed": _sd(ok),
                     "s1_n_seeds": len(s1_vals), "s1_sd": _sd(s1_vals),
                     "s1_n_seeds_without_collapsed": len(s1_ok),
                     "s1_sd_without_collapsed": _sd(s1_ok)})  # fmt: skip
    shared = [r for r in rows if r["s1_sd"] is not None]
    pooled = {
        "study2_interim": _pooled(rows, "sd", "n_seeds"),
        "study2_interim_without_collapsed": _pooled(rows, "sd_without_collapsed",
                                                    "n_seeds_without_collapsed"),
        "n_pairs": len(rows),
        "n_shared_pairs": len(shared),
        "study2_interim_shared": _pooled(shared, "sd", "n_seeds"),
        "study1_shared": _pooled(shared, "s1_sd", "s1_n_seeds"),
        "study1_shared_without_collapsed": _pooled(shared, "s1_sd_without_collapsed",
                                                   "s1_n_seeds_without_collapsed"),
        "formula": "sqrt(sum (n_i - 1) s_i^2 / sum (n_i - 1)) over the pairs with an SD",
    }  # fmt: skip
    return {"outcome": E_J, "what": "E_j / R(f_j) on Q_j (G_P' over the family expert's risk), the "
            "tail-3 outcome, per seed; SD over the pair's seeds (ddof 1)", "pairs": rows,
            "pooled": pooled, "study1_source": "results/explore/b1_data/pair_seed_values.csv "
            "(Study 1's B1, seeds 0 to 3, Qj rows)"}  # fmt: skip


def collapse_part(block, used_runs, s1_doc, choice):
    """(i): the rate among every finished main run, among the entered pairs' runs, Study 1's and
    the pilot's per setting."""
    collapsed = {r["run"] for r in block["runs"]}
    s1_rate = s1_doc["n_collapsed"] / s1_doc["n_runs"]
    hi = _rate(block["n_collapsed"], block["n_runs"])["wilson95_hi"]
    pilot = []
    for name, t in (choice.get("table") or {}).items():
        n = t.get("n_finished", t["n_runs"])
        pilot.append({"setting": name, "training": t.get("training"), **_rate(t["n_collapsed"], n),
                      "n_runs_planned": t["n_runs"], "chosen": name == choice.get("chosen")})  # fmt: skip
    return {
        "rule": "the collapse rule (collapse_ref.collapsed_points through "
        "prior_summary.collapse_block, with --collapse-ref; probe rows against their own R_zero)",
        "study2_interim": _rate(block["n_collapsed"], block["n_runs"]),
        "study2_interim_used": _rate(sum(r in collapsed for r in used_runs), len(used_runs)),
        "study1": {**_rate(s1_doc["n_collapsed"], s1_doc["n_runs"]),
                   "source": "results/collapse/b1.json (B1's scan of all 396 runs)"},
        "pilot": pilot,
        "pilot_chosen": choice.get("chosen"),
        # the interim's reporting convention: "collapse reduced" iff the interim rate's Wilson
        # 95% interval lies entirely below Study 1's 39/396
        "against_study1": {"study1_rate": s1_rate, "interim_wilson95_hi": hi,
                           "wilson95_entirely_below_study1": hi is not None and hi < s1_rate},
        "block": block,
    }  # fmt: skip


# The analysis -------------------------------------------------------------------------------


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parse(argv)
    commit, status = run_meta.git_state()
    if status and not args.allow_dirty:
        sys.exit("prior_summary.py --s2-interim refuses a tree with uncommitted changes "
                 "(--allow-dirty to override; the flag is recorded)")  # fmt: skip
    cutoff = _cutoff(args.cutoff)
    out = Path(args.out).resolve()
    if out.is_relative_to(REPO):
        sys.exit(f"--out {out} is inside the checkout (outputs go under $CPFN_DATA)")
    design = json.loads(Path(args.design).read_text())
    if design.get("study") != ps.STUDY_S2 or not isinstance(design.get("choice"), dict):
        sys.exit(f"--s2-interim needs Study 2's design.json (make_s2_configs.py main); "
                 f"{args.design} is not one")  # fmt: skip
    spec_path = REPO / "configs" / "s2" / "analysis_spec.json"  # the committed spec
    spec = json.loads(Path(spec_path).read_text())
    ps.check_spec(spec, study=ps.STUDY_S2)
    order = {k: i for i, k in enumerate(design["bank"])}
    priors = [tuple(sorted(p, key=order.__getitem__)) for p in design["priors"]]
    pairs = ps.s2_design_pairs(design)
    near = ps.near_from_b0(args.b0_ci, pairs)
    ref = ps.collapse_ref.load(args.collapse_ref)
    s1_doc = json.loads(Path(args.s1_collapse).read_text())
    choice = json.loads(Path(args.pilot_choice).read_text())
    s1 = read_s1_pair_seeds(args.s1_pair_seeds)

    # the runs and their finishing times (run_status, the same rule for every root); the bundles'
    # manifests are checked first
    bundles = [verify_bundle(r, cutoff) for r in args.extra_runs]
    roots = [*args.runs, *args.extra_runs]
    kinds = ["runs"] * len(args.runs) + ["extra-runs"] * len(args.extra_runs)
    recs, ignored = find_runs(roots, priors, cutoff, kinds)
    fin = {}
    for r in recs:
        if r["status"] == "finished":
            fin.setdefault(r["prior"], []).append((r["seed"], Path(r["dir"])))
    fin = {k: sorted(v) for k, v in fin.items()}
    seeds_of = {k: {s for s, _ in v} for k, v in fin.items()}

    # pair inclusion: the common finished seeds of S, S + j and {j}
    pair_recs, entered = [], []
    for p, nr in zip(pairs, near, strict=True):
        P, Pp, j = "+".join(p["S"]), "+".join(p["Pp"]), p["j"]
        a, b, c = (seeds_of.get(x, set()) for x in (P, Pp, j))
        common, two = sorted(a & b & c), sorted(a & b)
        ok = len(common) >= INTERIM_MIN_SEEDS
        if ok:
            why = (f"S, S + j and {{j}} share {len(common)} finished seeds (at least "
                   f"{INTERIM_MIN_SEEDS})")  # fmt: skip
        elif len(two) >= INTERIM_MIN_SEEDS:
            why = (f"the singleton {{{j}}} has finished seeds {sorted(c)}: with it the common set "
                   f"is {common}, below {INTERIM_MIN_SEEDS} (S and S + j alone share {two})")  # fmt: skip
        else:
            why = (
                f"S, S + j and {{j}} share {len(common)} finished seeds, below {INTERIM_MIN_SEEDS}"
            )
        rec = {"S": list(p["S"]), "j": j, "K": p["K"], "Pp": list(p["Pp"]), "near": bool(nr),
               "finished_seeds": {"S": sorted(a), "Pp": sorted(b), "j": sorted(c)},
               "common_seeds": common, "common_seeds_without_singleton": two, "entered": ok,
               "seeds_used": common if ok else [], "why": why}  # fmt: skip
        pair_recs.append(rec)
        if ok:
            entered.append({**rec, "P": P, "Pp_name": Pp, "S": tuple(p["S"]),
                            "Pp": tuple(p["Pp"])})  # fmt: skip
    for e in entered:
        e["Pp"], e["Pp_tuple"] = e.pop("Pp_name"), e["Pp"]

    # the run checks of every finished run (prior_summary.check_run), as the registered analysis
    fams = sorted({k for p in pairs for k in p["Pp"]})
    evalsets = Path(args.evalsets) if args.evalsets else paths.evalsets_dir()
    try:
        sets, pool, man = bayes_map.load_sets(evalsets, families=fams)
    except ValueError as e:
        sys.exit(str(e))
    ctx = {"bank": design["bank"], "gate": json.loads((REPO / K1_GATE["cell"]).read_text()),
           "S": ps.b1_design.step_budget(), "designs": ps.set_designs(evalsets, man, fams),
           "seeds": None, "sha": {e["family"]: e["sha256"] for e in man["sets"]},
           "outcome": spec["network_outcome"]["kind"],
           "final_on_curve": bool(spec["network_outcome"].get("final_on_curve")),
           "skip_missing": False, "unfinished": set(), "study": ps.STUDY_S2,
           "s2": {"training": design["choice"].get("training") or {},
                  "chosen": design["choice"].get("chosen")},
           "n_tasks": {k: len(sets[k]["tau"]) for k in fams}}  # fmt: skip
    cache = {}
    try:
        for prior in priors:
            name = "+".join(prior)
            if fin.get(name):
                cache[name] = InterimPriorRuns(prior, fin[name], ctx)
    except ValueError as e:
        sys.exit(f"SHA-256 or run check failed: {e}")
    used = list(cache.values())
    commits = sorted({seg["git_hash"] for pr in used for *_, segs in pr.runs for seg in segs})
    for h in commits[1:]:
        same = ps.training_code_same(commits[0], h)
        if same is None:
            sys.exit(f"cannot verify the training code of commit {h} against {commits[0]} "
                     "(unknown to this repository); refusing mixed commits")  # fmt: skip
        if not same:
            sys.exit(f"the runs mix training code: commits {commits[0]} and {h} differ in "
                     f"{' or '.join(ps.TRAINING_CODE)}")  # fmt: skip

    # the entered pairs' inputs on the union of their seeds (placeholders dropped per seed)
    seeds = sorted({s for e in entered for s in e["seeds_used"]})
    expanded = {}

    def arr(name, k):
        if (name, k) not in expanded:
            pr = cache[name]
            try:
                expanded[(name, k)] = _expand(pr.preds(k), pr.seeds, seeds)
            except ValueError as e:
                sys.exit(f"SHA-256 or run check failed: {e}")
        return expanded[(name, k)]

    inputs, features, dropped = [], [], {}
    for n, e in enumerate(entered):
        preds = {"P": {k: arr(e["P"], k) for k in e["Pp_tuple"]},
                 "Pp": {k: arr(e["Pp"], k) for k in e["Pp_tuple"]}}  # fmt: skip
        per_set, measures = prior_exp.pair_inputs(sets, pool, e["S"], e["j"], preds)
        g = {"P": f"{e['P']}|pair{n}", "Pp": f"{e['Pp']}|pair{n}"}
        lack = set(seeds) - set(e["seeds_used"])
        dropped[g["P"]], dropped[g["Pp"]] = lack, lack
        inputs.append({"S": e["S"], "j": e["j"], "per_set": per_set, "measures": measures,
                       "seeds": {"P": seeds, "Pp": seeds}, "groups": g})  # fmt: skip
        features.append(prior_exp.pair_features(sets, pool, e["S"], e["j"]))
    singles = []
    for j in sorted({e["j"] for e in entered}):
        singles.append(prior_exp.singleton_input(sets, pool, j, arr(j, j), seeds))
        dropped[j] = set(seeds) - seeds_of[j]
    tails = {tuple(pr.tail) for pr in used if pr.tail is not None}
    if len(tails) > 1:
        sys.exit(f"the priors' curves end at different steps: {sorted(tails)}")

    # rule 1.4 (for the collapse records' flag) and (i) the collapse diagnostic of every finished run
    stability = []
    for pr in used:
        for rd, *_ in pr.runs:
            try:
                st = prior_exp.run_stability(rd, pr.prior)
            except (OSError, ValueError, KeyError, TypeError) as e:
                sys.exit(f"SHA-256 or run check failed: {rd}: rule 1.4's check cannot read "
                         f"eval_summary.json or eval_curve.jsonl ({e!r})")  # fmt: skip
            stability.append({"run": f"{'+'.join(pr.prior)}/{rd.name}", **st})
    block, collapsed_runs = ps.collapse_block(used, ref, args.collapse_ref, stability)
    collapsed = set(collapsed_runs)
    used_runs = sorted({f"{x}/seed{s}" for e in entered for s in e["seeds_used"]
                        for x in (e["P"], e["Pp"], e["j"])})  # fmt: skip

    # (ii) and (iii): each seed's statistics (prior_summary.per_seed_joint)
    per = {s: ps.per_seed_joint(inputs, singles, s, args.n_boot, args.seed, dropped)
           for s in seeds}  # fmt: skip
    near_in = [e["near"] for e in entered]
    est = (estimates(spec, per, near_in, features, seeds) if len(seeds) else
           {"label": LABEL, "level": LEVEL, "note": "no pair entered", "seeds": []})  # fmt: skip

    # (iv) coverage by K
    by_K = {}
    for p in pair_recs:
        d = by_K.setdefault(str(p["K"]), {"total": 0, "entered": 0, "near_total": 0,
                                          "near_entered": 0, "seeds_used": [], "not_entered": []})  # fmt: skip
        d["total"] += 1
        d["near_total"] += p["near"]
        if p["entered"]:
            d["entered"] += 1
            d["near_entered"] += p["near"]
            d["seeds_used"].append(["+".join(p["S"]), p["j"], p["seeds_used"]])
        else:
            d["not_entered"].append(["+".join(p["S"]), p["j"], p["why"]])
    by_K = dict(sorted(by_K.items(), key=lambda kv: int(kv[0])))
    status_n = Counter(r["status"] for r in recs)
    split = {acc: set(v) for acc, v in ps.S2_SEED_SPLIT.items()}
    coverage = {
        "n_pairs": len(pair_recs), "n_entered": len(entered),
        "n_near": int(sum(near)), "n_near_entered": int(sum(near_in)),
        "min_seeds": INTERIM_MIN_SEEDS, "by_K": by_K,
        "seeds_per_pair": [["+".join(e["S"]), e["j"], e["K"], e["seeds_used"]] for e in entered],
        "singleton_excluded": [["+".join(p["S"]), p["j"]] for p in pair_recs if not p["entered"]
                               and len(p["common_seeds_without_singleton"]) >= INTERIM_MIN_SEEDS],
        "runs_used": len(used_runs),
    }  # fmt: skip
    now = _now()
    doc = {
        "study": ps.STUDY_S2, "mode": MODE, "role": ROLE, "label": LABEL,
        "what": "Study 2's interim analysis (an amendment, not registered): (i) collapse, (ii) seed SD of E_j, (iii) H2 and H3 estimates with 95% "
        "intervals, (iv) coverage; no tests, no Holm",
        "order": ORDER,
        "git": {"commit": commit, "dirty": bool(status), "allow_dirty": args.allow_dirty},
        "versions": run_meta.package_versions(),
        "command": ["python", "scripts/prior_summary.py", *argv],
        "cutoff": cutoff.isoformat(), "cutoff_given": args.cutoff,
        "cutoff_rule": "the same for every root (--runs read directly, --extra-runs extracted "
        "bundles): run_status, eval_summary.json's finished_at if written, else its modification "
        "time, at or before the cutoff",
        "analysis_time": now.isoformat(timespec="seconds"),
        "at_or_after_cutoff": now >= cutoff,
        "inputs": {
            "runs_roots": [{"path": str(Path(r).resolve())} for r in args.runs],
            "extra_runs_roots": bundles,
            "design": _file(args.design), "b0_ci": _file(args.b0_ci),
            "collapse_ref": _file(args.collapse_ref), "spec": _file(spec_path),
            "s1_collapse": _file(args.s1_collapse), "s1_pair_seeds": _file(args.s1_pair_seeds),
            "pilot_choice": _file(args.pilot_choice), "evalsets": str(evalsets),
            "sets": [{"family": k, "sha256": ctx["sha"][k]} for k in fams],
            "training_commits": commits,
        },
        "n_boot": args.n_boot, "bootstrap_seed": args.seed,
        "network_outcome": {"kind": ctx["outcome"], "final_on_curve": ctx["final_on_curve"],
                            "steps": list(next(iter(tails))) if tails else None},
        "runs": {
            "n_found": len(recs), "n_expected": len(priors) * len(ps.S2_REGISTERED_SEEDS),
            "n_finished_by_cutoff": status_n["finished"], "n_late": status_n["late"],
            "n_unfinished": status_n["unfinished"],
            "finished_by_part": {acc: sum(r["status"] == "finished" and r["seed"] in v
                                             for r in recs) for acc, v in split.items()},
            "finished_at_sources": dict(Counter(r["finished_at_source"] for r in recs
                                                if r["finished_at_source"])),
            "rule": "b2_summary.finished_at (Study 1's B2 deadline rule): eval_summary.json's "
            "finished_at if written, else its modification time; finished at or before the cutoff",
            "records": [{k: v for k, v in r.items() if k != "dir"} for r in recs],
            "excluded": excluded_runs(recs, bundles, priors),
            "ignored": ignored,
        },
        "pairs": pair_recs,
        "collapse": collapse_part(block, used_runs, s1_doc, choice),
        "seed_sd": (seed_sd(entered, per, seeds, s1, {(p, s) for p, s in collapsed})
                    if entered else {"outcome": E_J, "pairs": [], "pooled": {}}),
        "estimates": est,
        "coverage": coverage,
        "stability_unstable": [s["run"] for s in stability if s["unstable"]],
        "operationalizations": OPERATIONALIZATIONS,
    }  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / OUT_NAME).write_text(json.dumps(doc, indent=1, default=ps._json))
    print(f"interim: {len(entered)} of {len(pair_recs)} pairs entered, {status_n['finished']} runs "
          f"finished by {args.cutoff}; wrote {out / OUT_NAME}")  # fmt: skip
    return doc
