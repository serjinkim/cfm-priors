"""B1G-00, the gate of every exploratory B1 analysis.

[descriptive, exploratory] Reads the B1 runs (eval_curve.jsonl, eval_summary.json,
train_log.jsonl) and rebuilds, per design pair, measure and seed, the quantities of
src/cpfn/eval/prior_exp.py (delta_N, delta_B, gap, G_P, G_Pp and their unit R(f_Q)) from the curve
rows, by the registered definitions:

- the network outcome is the tail-3 mean of R_net at steps 105,000, 107,500 and 109,375: the mean
  over checkpoints of the per-set risk, which is the registered mean of prior_exp._net_err over
  tasks because both are linear;
- R(f_P) on set k is the P run's curve R_bayes on fam_k (the trainer scores f_P, the prior's Bayes
  estimator, on every curve set), R(f_P') the P' run's; the unit is R(f_P') on "Pp" and R_k(f_k)
  (eval_summary.json's bayes_risk) on "Qj" and "S";
- the measures are pair_inputs': "Pp" the sets of S + j with weights 1/(K + 1), "Qj" fam_j
  alone, "S" S's sets with their P' weights 1/(K + 1);
- the seed-mean point averages each arm over its kept seeds (joint_bootstrap's point; under (b)
  each arm loses its own excluded runs, as drop_runs does).

The gate (gate()) checks the rebuilt values against the registered files: results/b1/summary/
pairs.csv and prior_summary.json's main joint points (main), the joint points of
sensitivity_excluding_unstable_or_collapsed ((b)), H3's singleton-offset fit coefficients in
both, and the seed-replicate t's per-seed statistics (H2 per measure, H3) in both. A and I need
per-task predictions; they are not rebuilt here (pairs.csv carries the registered main values).

Repeated steps (a resumed segment rewrites the steps since its last save) keep their last row,
as run0._curve does. Repeated eval_curve rows must be equal but for the wall time (they are, in
these runs); repeated train_log rows are reported with their differences, not refused (in these
runs some differ: see dedup_report).

Usage: python analysis/explore/b1_data.py [--runs DIR] [--out DIR] [--results DIR]
"""

import csv
import gzip
import hashlib
import io
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cpfn.eval import prior_exp
from cpfn.utils import paths

REPO = Path(__file__).resolve().parents[2]
TAIL_STEPS = (105000, 107500, 109375)  # the registered tail steps (= prior_summary's)
SEEDS = (0, 1, 2, 3)  # B1's four seeds per prior
MEASURES = ("Pp", "Qj", "S")
SENS_B = "sensitivity_excluding_unstable_or_collapsed"  # (b): unstable and collapsed runs removed
CURVE_IGNORE = ("train_wall_seconds",)
TRAIN_IGNORE = ("t_sample_ms", "t_compute_ms")
GATE_TOL = 1e-9
DESIGN = REPO / "configs" / "b1" / "design.json"
PAIRS_CSV = REPO / "results" / "b1" / "summary" / "pairs.csv"
SUMMARY = REPO / "results" / "b1" / "summary" / "prior_summary.json"
COLLAPSE = REPO / "results" / "collapse" / "b1.json"
KEYS = ("delta_B", "delta_N", "gap", "G_P", "G_Pp")  # prior_exp.JOINT_KEYS
CAPTION = "[descriptive, exploratory]"


def default_runs_root():
    """The synced B1 runs: $CPFN_DATA/explore/b1_runs (cpfn.utils.paths)."""
    return paths.data_root() / "explore" / "b1_runs"


def default_out_root():
    return paths.data_root() / "explore" / "out" / "b1_data"


class DuplicateMismatch(ValueError):
    """A repeated row whose values differ, where equal rows are required."""


def _diff(a, b, ignore):
    keys = (set(a) | set(b)) - set(ignore)
    diffs = []
    for k in keys:
        x, y = a.get(k), b.get(k)
        if x == y:
            continue
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            diffs.append(
                (k, abs(float(x) - float(y)), abs(float(x) - float(y)) / max(abs(y), 1e-300))
            )
        else:
            diffs.append((k, math.inf, math.inf))
    return diffs


def read_jsonl_dedup(path, key, ignore=(), strict=True):
    """(rows in first-appearance order with each key's last row, duplicate records) of a JSONL
    file. key: the fields that identify a row. A repeated key keeps its last row (run0._curve's
    rule). Each repeat is recorded {key, equal, fields, max_abs_diff, max_rel_diff}, comparing
    every field but `ignore`; with strict, an unequal repeat raises DuplicateMismatch."""
    rows, dups = {}, []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = tuple(r[x] for x in key)
        if k in rows:
            d = _diff(rows[k], r, ignore)
            rec = {
                "key": list(k),
                "equal": not d,
                "fields": sorted(x[0] for x in d),
                "max_abs_diff": max((x[1] for x in d), default=0.0),
                "max_rel_diff": max((x[2] for x in d), default=0.0),
            }
            if d and strict:
                raise DuplicateMismatch(
                    f"{path}: repeated {dict(zip(key, k))} differs in {rec['fields']}"
                )
            dups.append(rec)
        rows[k] = r
    return list(rows.values()), dups


@dataclass
class Run:
    """One synced B1 run: its curve rows by (step, set), eval summary, and (lazily) train log."""

    prior: tuple
    seed: int
    dir: Path
    curve: dict
    summary: dict
    curve_dups: list
    _train: tuple = field(default=None, repr=False)

    @property
    def name(self):
        return "+".join(self.prior)

    @property
    def K(self):
        return len(self.prior)

    @property
    def run(self):
        return f"{self.name}/seed{self.seed}"

    def _rows(self, family):
        name = f"fam_{family}"
        out = []
        for st in TAIL_STEPS:
            if (st, name) not in self.curve:
                raise ValueError(f"{self.run}: no curve row for {name} at tail step {st}")
            out.append(self.curve[(st, name)])
        return out

    def tail3(self, family):
        """The registered network outcome on fam_family: mean R_net over TAIL_STEPS."""
        return float(np.mean([r["R_net"] for r in self._rows(family)]))

    def r_bayes(self, family):
        """R(f_prior) on fam_family, the curve's R_bayes (equal at every tail step)."""
        v = {r["R_bayes"] for r in self._rows(family)}
        if len(v) != 1:
            raise ValueError(f"{self.run}: R_bayes of fam_{family} differs across the tail: {v}")
        return v.pop()

    def own_risk(self, family):
        """R_k(f_k), the set's own expert risk (eval_summary.json's bayes_risk)."""
        return float(self.summary["eval"][f"fam_{family}"]["bayes_risk"])

    def train_log(self):
        """(rows by step, keeping the last of a repeated step; duplicate records)."""
        if self._train is None:
            self._train = read_jsonl_dedup(
                self.dir / "train_log.jsonl", ("step",), ignore=TRAIN_IGNORE, strict=False
            )
        return self._train


def load_runs(root=None):
    """{(prior name, seed): Run} of every <root>/<prior>/seed<k> with an eval_curve.jsonl."""
    root = Path(root) if root is not None else default_runs_root()
    out = {}
    for rd in sorted(root.glob("*/seed*")):
        if not (rd / "eval_curve.jsonl").exists():
            continue
        rows, dups = read_jsonl_dedup(
            rd / "eval_curve.jsonl", ("step", "evalset"), ignore=CURVE_IGNORE, strict=True
        )
        curve = {(r["step"], r["evalset"]): r for r in rows}
        summ = json.loads((rd / "eval_summary.json").read_text())
        name, seed = rd.parent.name, int(rd.name[4:])
        out[(name, seed)] = Run(tuple(name.split("+")), seed, rd, curve, summ, dups)
    return out


def dedup_report(runs):
    """The repeated rows of every run's eval_curve.jsonl and train_log.jsonl."""
    rep = {}
    for kind in ("eval_curve", "train_log"):
        per, n_rows, n_bad, mx_abs, mx_rel = {}, 0, 0, 0.0, 0.0
        for (name, s), r in sorted(runs.items()):
            dups = r.curve_dups if kind == "eval_curve" else r.train_log()[1]
            if not dups:
                continue
            bad = [d for d in dups if not d["equal"]]
            n_rows += len(dups)
            n_bad += len(bad)
            rec = {"repeated_rows": len(dups), "unequal_rows": len(bad)}
            if bad:
                rec.update(
                    steps=[d["key"][0] for d in bad],
                    fields=sorted({f for d in bad for f in d["fields"]}),
                    max_abs_diff=max(d["max_abs_diff"] for d in bad),
                    max_rel_diff=max(d["max_rel_diff"] for d in bad),
                )
                mx_abs = max(mx_abs, rec["max_abs_diff"])
                mx_rel = max(mx_rel, rec["max_rel_diff"])
            per[f"{name}/seed{s}"] = rec
        rep[kind] = {
            "runs_with_repeats": len(per),
            "repeated_rows": n_rows,
            "unequal_rows": n_bad,
            "runs_with_unequal": sum(1 for v in per.values() if v["unequal_rows"]),
            "max_abs_diff": mx_abs,
            "max_rel_diff": mx_rel,
            "runs": per,
        }
    rep["rule"] = (
        "a repeated step keeps its last row (run0._curve); eval_curve repeats must be "
        "equal but for train_wall_seconds; train_log repeats are compared without "
        f"{list(TRAIN_IGNORE)} and reported"
    )
    return rep


# The registered run flags -----------------------------------------------------------------------


def _parse_run(s):
    name, _, seed = s.rpartition("/seed")
    return name, int(seed)


def run_flags(collapse_path=COLLAPSE, summary_path=SUMMARY):
    """{"collapsed", "unstable", "excluded_b": sets of (prior name, seed), "collapse_steps":
    {(prior, seed): steps}} from results/collapse/b1.json and prior_summary.json ((b)'s list is
    sensitivity_excluding_unstable_or_collapsed.excluded_runs)."""
    coll = json.loads(Path(collapse_path).read_text())
    summ = json.loads(Path(summary_path).read_text())
    collapsed = {_parse_run(r["run"]): r.get("steps", []) for r in coll["runs"]}
    return {
        "collapsed": set(collapsed),
        "collapse_steps": collapsed,
        "unstable": {_parse_run(r["run"]) for r in summ["stability"]["unstable"]},
        "excluded_b": {_parse_run(r) for r in summ[SENS_B]["excluded_runs"]},
    }


# The pair x measure x seed table ----------------------------------------------------------------


def measures(S, j):
    """pair_inputs' measures: {name: ([(set, weight)], "Pp" | "own")}."""
    Pp = (*S, j)
    al = 1.0 / len(Pp)
    return {
        "Pp": ([(k, al) for k in Pp], "Pp"),
        "Qj": ([(j, 1.0)], "own"),
        "S": ([(k, al) for k in S], "own"),
    }


def pair_seed_table(runs, design, flags=None, near=None):
    """One row per design pair, measure and seed: the arms' tail-3 risks, the Bayes risks, the
    unit, the per-seed delta_N, delta_B, gap, G_P, G_Pp (and _over_unit), and the run flags
    (collapsed, unstable, excluded under (b)) of each arm. near: {(S name, j)} (H2's near set)."""
    out = []
    for p in design["pairs"]:
        S, j = tuple(p["S"]), p["j"]
        P, Pp = "+".join(S), "+".join(p["Pp"])
        if j in S or sorted(p["Pp"]) != sorted((*S, j)):  # Pp is in bank order (prior_summary)
            raise ValueError(f"design pair {p}: Pp is not S + j")
        for m, (items, fq) in measures(S, j).items():
            for s in SEEDS:
                rP, rPp = runs[(P, s)], runs[(Pp, s)]
                nP = sum(w * rP.tail3(k) for k, w in items)
                nPp = sum(w * rPp.tail3(k) for k, w in items)
                fP = sum(w * rP.r_bayes(k) for k, w in items)
                fPp = sum(w * rPp.r_bayes(k) for k, w in items)
                u = fPp if fq == "Pp" else sum(w * rPp.own_risk(k) for k, w in items)
                v = {
                    "delta_B": fP - fPp,
                    "delta_N": nP - nPp,
                    "gap": nP - nPp - fP + fPp,
                    "G_P": nP - fP,
                    "G_Pp": nPp - fPp,
                }
                row = {
                    "S": P,
                    "j": j,
                    "K": len(S),
                    "measure": m,
                    "seed": s,
                    "run_P": rP.run,
                    "run_Pp": rPp.run,
                    "R_net_P": nP,
                    "R_net_Pp": nPp,
                    "R_f_P": fP,
                    "R_f_Pp": fPp,
                    "unit": u,
                    **v,
                    **{f"{k}_over_unit": v[k] / u for k in KEYS},
                }
                if flags is not None:
                    for arm, nm in (("P", P), ("Pp", Pp)):
                        row[f"collapsed_{arm}"] = (nm, s) in flags["collapsed"]
                        row[f"unstable_{arm}"] = (nm, s) in flags["unstable"]
                        row[f"excluded_b_{arm}"] = (nm, s) in flags["excluded_b"]
                if near is not None:
                    row["near"] = (P, j) in near
                out.append(row)
    return out


def pair_points(table, exclude=None):
    """{(S name, j): {measure: {key: point}}}: each arm's risks averaged over its kept seeds
    (joint_bootstrap's point; exclude: {(prior name, seed)} as drop_runs), then the registered
    differences. A pair whose arm keeps no seed is left out (as in the registered sensitivity
    analysis)."""
    exclude = exclude or set()
    by = {}
    for r in table:
        by.setdefault((r["S"], r["j"]), {}).setdefault(r["measure"], []).append(r)
    out = {}
    for key, ms in by.items():
        res = {}
        for m, rows in ms.items():
            kP = [r for r in rows if _parse_run(r["run_P"]) not in exclude]
            kPp = [r for r in rows if _parse_run(r["run_Pp"]) not in exclude]
            if not kP or not kPp:
                res = None
                break
            nP = float(np.mean([r["R_net_P"] for r in kP]))
            nPp = float(np.mean([r["R_net_Pp"] for r in kPp]))
            fP, fPp = rows[0]["R_f_P"], rows[0]["R_f_Pp"]
            u = rows[0]["unit"]
            v = {
                "delta_B": fP - fPp,
                "delta_N": nP - nPp,
                "gap": nP - nPp - fP + fPp,
                "G_P": nP - fP,
                "G_Pp": nPp - fPp,
            }
            res[m] = {
                "R_net_P": nP,
                "R_net_Pp": nPp,
                "R_f_P": fP,
                "R_f_Pp": fPp,
                "unit": u,
                "n_seeds_P": len(kP),
                "n_seeds_Pp": len(kPp),
                **v,
                **{f"{k}_over_unit": v[k] / u for k in KEYS},
            }
        if res is not None:
            out[key] = res
    return out


def singleton_offsets(runs, js, flags=None):
    """Per added family j and seed: E_j(alone) = R_j(net_{j}) - R_j(f_j) (tail 3 on fam_j), its
    unit R_j(f_j) and E_j(alone)/unit; flags as pair_seed_table's."""
    out = []
    for j in sorted(js):
        for s in SEEDS:
            r = runs[(j, s)]
            u = r.own_risk(j)
            if not math.isclose(u, r.r_bayes(j), rel_tol=1e-12):
                raise ValueError(f"{r.run}: R_j(f_j) {u} differs from the curve's R_bayes")
            e = r.tail3(j) - u
            row = {
                "j": j,
                "seed": s,
                "run": r.run,
                "R_net": r.tail3(j),
                "unit": u,
                "E_alone": e,
                "E_alone_over_unit": e / u,
            }
            if flags is not None:
                row.update(
                    collapsed=(j, s) in flags["collapsed"],
                    unstable=(j, s) in flags["unstable"],
                    excluded_b=(j, s) in flags["excluded_b"],
                )
            out.append(row)
    return out


def singleton_points(rows, exclude=None):
    """{j: {"point", "unit", "n_seeds"}}: E_j(alone) averaged over the kept seeds (joint_bootstrap's
    singleton point); a singleton without a kept seed is left out."""
    exclude = exclude or set()
    by = {}
    for r in rows:
        if (r["j"], r["seed"]) not in exclude:
            by.setdefault(r["j"], []).append(r)
    return {
        j: {
            "point": float(np.mean([r["R_net"] for r in v])) - v[0]["unit"],
            "unit": v[0]["unit"],
            "n_seeds": len(v),
        }
        for j, v in by.items()
    }


# Curve and train-log tables ---------------------------------------------------------------------


def curve_table(runs):
    """One row per run, step and curve set (the stratified row included): R_net, R_bayes, ratio,
    the stratified ratio at that step, and whether the set is one of the prior's own."""
    out = []
    for (name, s), r in sorted(runs.items()):
        strat = {st: row["ratio"] for (st, nm), row in r.curve.items() if nm == "stratified"}
        own = {f"fam_{k}" for k in r.prior}
        for (st, nm), row in sorted(r.curve.items()):
            out.append(
                {
                    "prior": name,
                    "seed": s,
                    "K": r.K,
                    "step": st,
                    "set": nm,
                    "own_set": nm in own,
                    "R_net": row["R_net"],
                    "R_bayes": row["R_bayes"],
                    "ratio": row["ratio"],
                    "stratified_ratio": strat.get(st),
                }
            )
    return out


def train_table(runs):
    """One row per run and train_log step (the last row of a repeated step)."""
    out = []
    for (name, s), r in sorted(runs.items()):
        for row in r.train_log()[0]:
            out.append(
                {
                    "prior": name,
                    "seed": s,
                    "K": r.K,
                    "step": row["step"],
                    "loss": row["loss"],
                    "n_points": row.get("n_points"),
                }
            )
    return out


def write_csv(path, rows, gz=False):
    """CSV with repr floats (no precision lost); gz writes it gzipped without a time stamp."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    data = buf.getvalue().encode("utf-8")
    if gz:
        with gzip.GzipFile(path, "wb", mtime=0) as f:
            f.write(data)
    else:
        path.write_bytes(data)


# The gate ---------------------------------------------------------------------------------------


def _ols_coef(X, y, which=None):
    beta = np.linalg.pinv(X) @ y
    return beta if which is None else beta[which]


def _h3_rows(feats, keys, pts, single, cov):
    """(X, y) of H3's singleton-offset fit on the pairs in keys with a singleton point."""
    use = [k for k in keys if k[1] in single]
    y = np.array(
        [pts[k]["Qj"]["G_Pp_over_unit"] - single[k[1]]["point"] / single[k[1]]["unit"] for k in use]
    )
    for k in use:
        if not math.isclose(single[k[1]]["unit"], pts[k]["Qj"]["unit"], rel_tol=1e-9):
            raise ValueError(f"singleton {k[1]}'s unit differs from the pair's Q_j unit")
    X = np.column_stack([np.ones(len(use)), *[[float(feats[k][c]) for k in use] for c in cov]])
    return X, y, use


def _seed_stats(table, offs, feats, keys, near, cov, excl):
    """Per seed: H3's b_K (singleton offset) and H2's near-pair mean of gap/unit per measure, on the
    pairs whose arms (and, for H3, singleton) keep that seed (seed_t_analysis' per-seed T_s)."""
    h3, h2 = [], {m: [] for m in MEASURES}
    for s in SEEDS:
        rows = [r for r in table if r["seed"] == s]
        pts = pair_points(rows, exclude=excl)
        single = singleton_points([o for o in offs if o["seed"] == s], exclude=excl)
        kept = [k for k in keys if k in pts]
        X, y, _ = _h3_rows(feats, kept, pts, single, cov)
        h3.append(float(_ols_coef(X, y, 1 + cov.index("K"))))
        for m in MEASURES:
            v = [pts[k][m]["gap_over_unit"] for k in kept if k in near]
            h2[m].append(float(np.mean(v)))
    return h3, h2


def _maxdev(pairs):
    return max((abs(a - b) for a, b in pairs), default=0.0)


def gate(
    runs_root=None,
    design_path=DESIGN,
    pairs_csv=PAIRS_CSV,
    summary_path=SUMMARY,
    collapse_path=COLLAPSE,
    runs=None,
):
    """Rebuild the registered B1 values from the synced curves and compare (B1G-00). Returns the
    deviations (main and (b)), the counts, the tables and `passed` (every deviation < 1e-9)."""
    runs = load_runs(runs_root) if runs is None else runs
    design = json.loads(Path(design_path).read_text())
    summ = json.loads(Path(summary_path).read_text())
    flags = run_flags(collapse_path, summary_path)
    near = {
        ("+".join(S) if isinstance(S, list) else S, j)
        for S, j in summ["confirmatory"]["h2"]["near_pairs"]
    }
    table = pair_seed_table(runs, design, flags=flags, near=near)
    js = sorted({p["j"] for p in design["pairs"]})
    offs = singleton_offsets(runs, js, flags=flags)
    keys = [("+".join(p["S"]), p["j"]) for p in design["pairs"]]
    with open(pairs_csv) as f:
        reg_csv = {(r["S"], r["j"], r["measure"]): r for r in csv.DictReader(f)}
    feats = {k: reg_csv[(*k, "Qj")] for k in keys}
    cov = list(summ["confirmatory"]["h3"]["covariates"])
    out = {
        "caption": f"{CAPTION} B1G-00: the registered B1 values rebuilt from the synced curves",
        "n_runs": len(runs),
        "n_pairs": len(keys),
        "tolerance": GATE_TOL,
    }

    # main: pairs.csv, prior_summary.json's pairs[] and joint points
    main = pair_points(table)
    devs, by_key = [], {}
    csv_keys = (
        "delta_B",
        "delta_N",
        "gap",
        "G_P",
        "G_Pp",
        "unit",
        "gap_over_unit",
        "G_Pp_over_unit",
    )
    for k in keys:
        for m in MEASURES:
            reg = reg_csv[(*k, m)]
            for c in csv_keys:
                d = abs(main[k][m][c] - float(reg[c]))
                by_key[f"pairs.csv:{c}"] = max(by_key.get(f"pairs.csv:{c}", 0.0), d)
                devs.append(d)
            for c, got in (
                ("ratio_P", main[k][m]["R_net_P"] / main[k][m]["R_f_P"]),
                ("ratio_Pp", main[k][m]["R_net_Pp"] / main[k][m]["R_f_Pp"]),
            ):
                d = abs(got - float(reg[c]))
                by_key[f"pairs.csv:{c}"] = max(by_key.get(f"pairs.csv:{c}", 0.0), d)
                devs.append(d)
    for p in summ["pairs"]:
        k = ("+".join(p["features"]["S"]), p["features"]["j"])
        for m in MEASURES:
            for c in ("R_f_P", "R_f_Pp", "R_net_P", "R_net_Pp", "unit"):
                d = abs(main[k][m][c] - p[m][c])
                by_key[f"pairs[]:{c}"] = max(by_key.get(f"pairs[]:{c}", 0.0), d)
                devs.append(d)
    for o in summ["joint"]["pairs"]:
        k = ("+".join(o["S"]), o["j"])
        for m in MEASURES:
            for c, v in [*o["point"][m].items(), ("unit", o["unit"][m])]:
                d = abs(main[k][m][c] - v)
                by_key[f"joint:{c}"] = max(by_key.get(f"joint:{c}", 0.0), d)
                devs.append(d)

    # (b): the joint points of sensitivity_excluding_unstable_or_collapsed
    excl = flags["excluded_b"]
    bpts = pair_points(table, exclude=excl)
    b_by, b_devs = {}, []
    sb = summ[SENS_B]
    for o in sb["joint"]["pairs"]:
        k = ("+".join(o["S"]), o["j"])
        for m in MEASURES:
            for c, v in [*o["point"][m].items(), ("unit", o["unit"][m])]:
                d = abs(bpts[k][m][c] - v)
                b_by[f"joint:{c}"] = max(b_by.get(f"joint:{c}", 0.0), d)
                b_devs.append(d)
    b_pairs = {("+".join(o["S"]), o["j"]) for o in sb["joint"]["pairs"]}

    # H3's pooled fit (singleton offset) and the seed-replicate t's per-seed statistics
    def h3_coef(pts, single, use_keys):
        X, y, _ = _h3_rows(feats, use_keys, pts, single, cov)
        beta = _ols_coef(X, y)
        return dict(zip(["intercept", *cov], beta.tolist(), strict=True))

    blocks = {"main": (main, set(), summ["confirmatory"]), "b": (bpts, excl, sb["confirmatory"])}
    res = {}
    for name, (pts, ex, conf) in blocks.items():
        single = singleton_points(offs, exclude=ex)
        use = [k for k in keys if k in pts]
        coef = h3_coef(pts, single, use)
        reg = conf["h3"]["fit"]["coef"]
        h3dev = _maxdev((coef[c], reg[c]) for c in reg)
        h3s, h2s = _seed_stats(table, offs, feats, keys, near, cov, ex)
        st = conf["h3"]["seed_t"]["per_seed"]
        sdev = [_maxdev(zip(h3s, st, strict=True))]
        h2_reg = conf["h2"]["seed_t"]["by_measure"]
        for m in MEASURES:
            sdev.append(_maxdev(zip(h2s[m], h2_reg[m]["per_seed"], strict=True)))
        res[name] = {
            "h3_coef": coef,
            "h3_coef_max_abs_dev": h3dev,
            "h3_per_seed": h3s,
            "h2_per_seed": h2s,
            "seed_t_max_abs_dev": max(sdev),
        }
    out["main"] = {
        "max_abs_dev": max(devs),
        "max_abs_dev_by_source_key": by_key,
        "n_compared": len(devs),
        **res["main"],
    }
    out["b"] = {
        "max_abs_dev": max(b_devs),
        "max_abs_dev_by_source_key": b_by,
        "n_compared": len(b_devs),
        "n_excluded_runs": len(excl),
        "n_pairs": len(b_pairs),
        "pairs_equal_registered": b_pairs == set(bpts),
        **res["b"],
    }
    own = {}
    for r in runs.values():
        for nm, e in r.summary["eval"].items():
            if nm.startswith("fam_"):
                own.setdefault(nm, set()).add(e["bayes_risk"])
    out["own_risk_spread_max"] = max(max(v) - min(v) for v in own.values())
    checks = [
        out["main"]["max_abs_dev"],
        out["b"]["max_abs_dev"],
        out["main"]["h3_coef_max_abs_dev"],
        out["b"]["h3_coef_max_abs_dev"],
        out["main"]["seed_t_max_abs_dev"],
        out["b"]["seed_t_max_abs_dev"],
    ]
    out["passed"] = bool(all(c < GATE_TOL for c in checks) and out["b"]["pairs_equal_registered"])
    out["_table"], out["_offsets"], out["_flags"] = table, offs, flags
    return out


# Writing the outputs ----------------------------------------------------------------------------


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args):
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _json(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, set):
        return sorted(x)
    raise TypeError(f"not JSON serializable: {type(x)}")


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--runs",
        type=Path,
        default=None,
        help="synced B1 runs (default $CPFN_DATA/explore/b1_runs)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="full outputs (default $CPFN_DATA/explore/out/b1_data)",
    )
    ap.add_argument("--results", type=Path, default=REPO / "results" / "explore" / "b1_data")
    args = ap.parse_args(argv)
    root = args.runs or default_runs_root()
    out = args.out or default_out_root()
    res = args.results
    out.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root)
    g = gate(runs=runs)
    table, offs, flags = g.pop("_table"), g.pop("_offsets"), g.pop("_flags")
    rep = dedup_report(runs)
    run_rows = [
        {
            "run": r.run,
            "prior": r.name,
            "seed": r.seed,
            "K": r.K,
            "collapsed": (r.name, r.seed) in flags["collapsed"],
            "unstable": (r.name, r.seed) in flags["unstable"],
            "excluded_b": (r.name, r.seed) in flags["excluded_b"],
            "collapse_steps": " ".join(map(str, flags["collapse_steps"].get((r.name, r.seed), []))),
        }
        for r in sorted(runs.values(), key=lambda r: (r.name, r.seed))
    ]
    written = {}
    written["pair_seed_values.csv"] = res / "pair_seed_values.csv"
    write_csv(written["pair_seed_values.csv"], table)
    written["singleton_offsets.csv"] = res / "singleton_offsets.csv"
    write_csv(written["singleton_offsets.csv"], offs)
    written["run_flags.csv"] = res / "run_flags.csv"
    write_csv(written["run_flags.csv"], run_rows)
    (res / "gate.json").write_text(json.dumps(g, indent=1, default=_json))
    written["gate.json"] = res / "gate.json"
    (res / "dedup_report.json").write_text(json.dumps(rep, indent=1, default=_json))
    written["dedup_report.json"] = res / "dedup_report.json"
    big = {"b1_curve_rows.csv.gz": curve_table(runs), "b1_train_log.csv.gz": train_table(runs)}
    for nm, rows in big.items():
        write_csv(out / nm, rows, gz=True)
        written[f"out/{nm}"] = out / nm
        if (out / nm).stat().st_size < 1_000_000:  # small enough for results/explore
            write_csv(res / nm, rows, gz=True)
            written[nm] = res / nm
    inputs = {str(p.relative_to(REPO)): _sha(p) for p in (DESIGN, PAIRS_CSV, SUMMARY, COLLAPSE)}
    run_files = sorted(Path(root).glob("*/seed*/*"))
    h = hashlib.sha256()
    for p in run_files:
        if p.is_file():
            h.update(str(p.relative_to(root)).encode() + b"\0" + _sha(p).encode() + b"\n")
    manifest = {
        "caption": f"{CAPTION} B1G-00: the gate and the "
        "per-seed tables of every exploratory B1 analysis",
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "inputs": inputs,
        "runs_root": str(root),
        "runs_files_sha256": h.hexdigest(),
        "n_run_files": sum(1 for p in run_files if p.is_file()),
        "outputs": {
            k: {"path": str(v), "sha256": _sha(v), "bytes": v.stat().st_size}
            for k, v in written.items()
        },
        "gate_passed": g["passed"],
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cpfn_prior_exp": prior_exp.__file__,
    }
    (res / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(
        json.dumps(
            {"passed": g["passed"], "main": g["main"]["max_abs_dev"], "b": g["b"]["max_abs_dev"]}
        )
    )
    return g


if __name__ == "__main__":
    main()
