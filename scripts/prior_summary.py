"""Pair analysis of Study 1 (B1) and Study 2 from saved predictions.

Usage: python scripts/prior_summary.py --runs DIR --design DESIGN.json [--evalsets DIR]
           [--analysis SPEC.json --b0-ci CI.csv] [--b2-summary B2.json | --b2-status ST.json
           [--b2-failure FAIL.json]] [--f12 SEED_CHECK.json] [--h2-power POWER.json]
           [--committed-spec SPEC.json] [--collapse-ref REF.json] [--skip-missing]
           [--seeds 0,1,2,3] [--outcome tail3|final] [--seed-mode shared|independent]
           [--n-boot 2000] [--seed 0] [--out DIR] [--allow-dirty]
       python scripts/prior_summary.py --power --design DESIGN.json --b0-ci CI.csv
           --sd Pp=A:P --sd Qj=A:P --sd S=A:P [--taus 0,0.1,0.2] --out POWER.json
       python scripts/prior_summary.py --seed-rule SEED_CHECK.json --out RULE.json
       python scripts/prior_summary.py --study s2 --runs DIR --design S2_DESIGN.json
           --analysis configs/s2/analysis_spec.json --b0-ci CI.csv --collapse-ref REF.json [...]
       python scripts/prior_summary.py --study s2 --s2-interim ...   (scripts/s2_interim.py)

--runs holds one directory per prior, named by its families joined with "+" (W+S/seed0/). Every
pair (S, S + j) of --design, and no other, is analysed on the family sets of --evalsets (SHA-256
checked against pool_manifest.json). Each run is checked before it enters: its config is the
registered cell, every training segment ran the same training code from a clean tree, its prior
has the registered seeds, and it scored those very eval sets; a failed check stops the analysis.
With --skip-missing, pairs whose runs are absent or unfinished are skipped and listed, and the
coverage rule decides whether H3 stays confirmatory (at least 90% of the design pairs and at
least 50% of the pairs in every K analysed).

The network outcome is a run's mean risk at its last three eval-curve points (tail3). Every pair
enters a joint bootstrap over tasks and seeds (prior_exp.joint_bootstrap), conditional on the bank
and the design. With --analysis (the registered spec) the script computes H2 (TOST on the gap per
measure P', Q_j, S over the near pairs of --b0-ci, combined by the intersection-union test), H3
(the added family's excess regressed on K and the registered covariates, with the singleton
offset; other family terms as sensitivity fits), O2 and named contrasts, and reads H4 from B2's
summary (scripts/b2_summary.py). Each hypothesis is decided by the seed-replicate t: the statistic
once per seed number, SE^2 = var(T_s)/n + the task-only bootstrap variance of their mean, t on
n - 1 df; the joint bootstrap's p is reported beside it. Holm adjusts the confirmatory family (H2,
H3, and H4 when confirmatory).

The instability rule (rule 1.4) flags a run whose final ratio is at least 1.2 times the median of
the five curve points before it, on any own family set or the stratified risk; --collapse-ref
flags a run whose risk collapses to that of a constant predictor (|R_net - R0| <= 0.01 R0 from
step 27,500). Neither drops a run from the main analysis; sensitivity analyses rerun it without
the unstable runs, without the collapsed runs (a), and without both (b). registered_complete lists
which registered parts the output holds; the registered analysis is the run with none missing.

Writes OUT/prior_summary.json and OUT/pairs.csv (one row per pair and measure); OUT defaults to
--runs. --power writes H2's expected half-widths at the design's near pairs; --seed-rule writes
the seed mode chosen from the pilot's seed-correlation check. --study s2 runs Study 2's registered
analysis (seeds 10 to 17, H2 and H3 only, its own spec and run names).

When B2 has no H4 (a run unfinished or failing its checks, or b2_summary.py's full analysis
stopped), --b2-status reads B2's deadline record instead of --b2-summary (with --b2-failure for a
stopped full analysis): H4 is then not computable, exploratory and outside Holm.
"""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import spearmanr
from scipy.stats import t as student_t

from cpfn.eval import b1_design, b2_b4_design, bayes_map, prior_exp, stats
from cpfn.eval.curves import K1_GATE, UNSTABLE_WINDOW, _curve
from cpfn.utils import paths, run_meta
from cpfn.utils.run_meta import RESUME_MAY_CHANGE, changed_paths

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collapse_ref  # the collapse reference and diagnostic
import make_s2_configs as s2c  # Study 2's cells, subset rule and seeds

CSV_KEYS = ("delta_B", "delta_N", "gap", "capture", "ratio_P", "ratio_Pp", "G_P", "G_Pp",
            "gap_over_unit", "G_Pp_over_unit", "A_P", "I_P", "A_Pp", "I_Pp", "unit")  # fmt: skip
RUN_FILES = ("config.json", "meta.json", "resolved_task.json", "eval_summary.json")
TRAINING_CODE = run_meta.TRAINING_CODE  # what defines a training run; one definition
NEAR_MAX = 0.1  # H2's near set: the upper end of Delta_B(P')'s CI below 0.1 R(f_P')
# the registered run parts registered_complete checks:
REGISTERED_TAIL_STEPS = (105000, 107500, 109375)  # the tail-3 outcome's curve steps
REGISTERED_N_BOOT = 2000  # bootstrap resamples
# B1's seeds: four per prior; --seeds defaults to them
REGISTERED_SEEDS = (0, 1, 2, 3)
SEEDS_PART = "seeds 0, 1, 2, 3 for every prior"
# B2 keeps its own three seeds (b2_b4_design.SEEDS["b2"], their one definition): load_b2 checks
# B2's summary against them, and H4's seed-replicate t is on their n - 1 = 2 df
B2_REGISTERED_SEEDS = tuple(b2_b4_design.SEEDS["b2"])
COMMITTED_SPEC = run_meta.REPO / "configs" / "b1" / "analysis_spec.json"
H2_MEASURES = ("Pp", "Qj", "S")  # H2 needs equivalence on each
# H3's registered statement and O2's registered estimate; registered_complete checks the output
# against them
REGISTERED_H3 = {"outcome": "Qj.G_Pp_over_unit", "covariates": list(prior_exp.REGISTERED_COVARIATES),
                 "coefficient": "K", "side": "greater", "family_term": "singleton"}  # fmt: skip
REGISTERED_O2 = {"outcome": "S.gap_over_unit", "covariates": list(prior_exp.REGISTERED_COVARIATES)}
# The coverage rule for an incomplete B1 at the analysis: H3 stays confirmatory only at or above
# both shares; an incomplete B1 is analysed at or after the stated time.
COVERAGE_PART = "every design pair analysed"
H3_MIN_SHARE = 0.9  # of the design pairs
H3_MIN_SHARE_PER_K = 0.5  # of the design pairs in every K
# B1's cutoff, the coverage rule's stated time; H4's cutoff (prior_exp.H4_CUTOFF) is separate and
# is read by load_b2
B1_CUTOFF = "2026-12-02T12:00:00-05:00"  # 12:00 EST
STATED_TIME = B1_CUTOFF
# The seed-replicate t: the spec's "inference": "seed_t"; a spec without the key keeps the joint
# bootstrap's tests, which registered_complete names as missing (SEED_T_PART)
SEED_T = "seed_t"
PRE_SEED_T = "joint bootstrap (before the seed-replicate t)"
# H2 and H3 on B1's four seeds (3 df), H4 on B2's three (2 df); seed_t_registered reads the df
# from REGISTERED_SEEDS and B2_REGISTERED_SEEDS
SEED_T_PART = ("seed-replicate t on 3 df for H2's TOST and H3's b_K (B1's four seeds), on 2 df "
               "for H4's r (B2's three seeds)")  # fmt: skip
COVERAGE_RULE = (
    "the registered analysis runs on every design pair only when every prior has its registered seeds; "
    "otherwise it runs, at the stated time, on the complete pairs (both priors with every registered "
    "seed finished), the skipped pairs listed as analysed/total per K; item 11's power rule is "
    "recomputed on the realised near set; H3 is confirmatory only if at least 90% of the design "
    "pairs and at least 50% of the pairs in every K are analysed"
)
STATED_TIME_NOTE = (
    "Dec 2, 2026, 12:00 EST, B1's cutoff; the analysis time is the clock when prior_summary.py "
    "runs, and a pair is complete when its runs have eval_summary.json then"
)
H3_COVERAGE_DEMOTED = (
    "exploratory: the incomplete-B1 rule keeps H3 confirmatory "
    "only if at least 90% of the design pairs and at least 50% of the pairs in every K are analysed "
    "(coverage.h3); reported in full, not in the Holm family"
)
H2_REALISED_DEMOTED = (
    "exploratory: item 11's power rule recomputed on the realised near set (the analysed near "
    "pairs; coverage.h2_power_realised) records H2 as "
    "exploratory; reported in full, not in the Holm family"
)
# The collapse diagnostic and its sensitivity analyses: --collapse-ref; registered_complete names
# COLLAPSE_PART missing without them
COLLAPSE_PART = "collapse diagnostic and sensitivity analyses (a), (b)"
SENS_UNSTABLE = "sensitivity_excluding_unstable"
SENS_COLLAPSED = "sensitivity_excluding_collapsed"  # (a)
SENS_UNION = "sensitivity_excluding_unstable_or_collapsed"  # (b)
SENS_RULES = {
    SENS_UNSTABLE: "every unstable run removed, and "
    "any pair left without a stable run in one of its priors",
    SENS_COLLAPSED: "sensitivity analysis (a): "
    "every collapsed run removed (a curve point from step 27,500 on, on one of the run's own family "
    "sets, with |R_net - R0| <= 0.01 R0), and any pair left without a run in one of its priors, by "
    "the mechanics of rule 1.4's sensitivity analysis; read beside the main analysis",
    SENS_UNION: "sensitivity analysis (b): the "
    "union of rule 1.4's unstable runs and the collapsed runs removed, and any pair left without a "
    "run in one of its priors, by the mechanics of rule 1.4's sensitivity analysis; read beside the "
    "main analysis",
}  # fmt: skip
# what each sensitivity analysis removes, as b2_sensitivity_h4 names B2's main H4 in its place
SENS_WORDS = {SENS_UNSTABLE: "unstable", SENS_COLLAPSED: "collapsed",
              SENS_UNION: "unstable or collapsed"}  # fmt: skip

# Study 2 (registered): --study s2. Study 1 (B1) is the default and its behaviour is unchanged
STUDY_B1, STUDY_S2 = "b1", "s2"
S2_REGISTERED_SEEDS = tuple(s2c.MAIN_SEEDS)  # 10 to 17: df 7
S2_SEED_SPLIT = {
    k: tuple(v) for k, v in s2c.SEED_SPLIT.items()
}  # seeds 10-13 in part_a, 14-17 in part_b
S2_STATED_TIME = "2026-12-03T15:00:00-05:00"  # 15:00 EST, Study 2's registered stated time
S2_COMMITTED_SPEC = run_meta.REPO / "configs" / "s2" / "analysis_spec.json"
S2_B1_DESIGN = run_meta.REPO / "configs" / "b1" / "design.json"  # the subset rule's source
# the registered SHA-256 of the subset ({"pairs": [[S, j, K], ...], "priors": [...]}, compact JSON)
S2_SUBSET_SHA256 = "760f2c66fb017d488eae331ccb5af546a3b63783415159da03aac3729b962835"
S2_SEED_MODE, S2_CI = "independent", "corrected"  # registered (Study 1's seed rule carried over)
S2_RUN_PREFIX = "s2_main"  # run names s2_main/<prior>
# the training keys a Study 2 cell changes in its B1 cell (make_s2_configs.S2_CHANGES; the eval
# keys are what a resume may change anyway, and _comment, exp and run_name are outside model and
# training); their values must be the choice file's (design.json's choice.training)
S2_TRAINING_PATHS = tuple(p for p in s2c.S2_CHANGES if p.startswith("training."))
S2_SEEDS_PART = "seeds 10 to 17 for every prior"
S2_SPEC_PART = ("the analysis spec is configs/s2/analysis_spec.json, tracked and unmodified "
                "(SHA-256)")  # fmt: skip
S2_SEED_T_PART = "seed-replicate t on 7 df for H2's TOST and H3's b_K"
S2_H2_PART = "H2 confirmatory and in Holm"
S2_HOLM_PART = "Holm over {H2, H3}, no H4"
S2_LINE41_PART = "the reading of each conclusion beside the collapse diagnostic"
S2_SEED_MODE_PART = "seed mode independent, ci corrected"
S2_SUBSET_PART = "the design is the registered subset of configs/b1/design.json"
S2_CLEAN_PART = ("a clean tree: the analysis written without uncommitted changes and without "
                 "--allow-dirty")  # fmt: skip
S2_COVERAGE_PART = "every design pair analysed"
S2_COVERAGE_RULE = (
    "the registered analysis runs on every design pair only when every prior has seeds 10 to 17; otherwise it "
    "runs, at the stated time, on the complete pairs (both priors with every registered seed "
    "finished), the skipped pairs listed as analysed/total per K; H3 is confirmatory only if at "
    "least 90% of the design pairs and at least 50% of the pairs in every K are analysed; Study 2 "
    "registers no power rule, so H2 keeps the spec's role"
)
S2_STATED_TIME_NOTE = (
    "Dec 3, 2026, 15:00 EST, Study 2's stated time for an incomplete Study 2; the analysis time "
    "is the clock when prior_summary.py runs, and a pair is complete when its runs have "
    "eval_summary.json then"
)
S2_STATED_TIME_N_A = (
    "every design pair complete: the stated time does not apply; analysis_time here is "
    "prior_summary.py's clock"
)
S2_H3_COVERAGE_DEMOTED = (
    "exploratory: the coverage rule keeps H3 confirmatory only if at least 90% of the design pairs and at least 50% of the "
    "pairs in every K are analysed (coverage.h3); reported in full, not in the Holm family"
)
S2_NO_POWER_RULE = "not recomputed: Study 2 registers no power rule; H2's role is the spec's"
S2_NOT_IN_STUDY = "Study 2 has no H4 and no B2 input, no power rule and no seed-correlation input"


def _now():
    """The analysis time (a function, so the tests can set the clock)."""
    return datetime.now(UTC)


class RunError(ValueError):
    """A run that may not enter the analysis."""


class SkipPair(Exception):
    """A pair whose priors do not have the registered seeds (listed, not analysed)."""


# --allow-dirty also accepts runs trained from a dirty tree or without git (e.g. a source zip)
ALLOW_DIRTY_RUNS = False


def training_code_same(h1, h2, repo=run_meta.REPO):
    """True if commits h1 and h2 have the same training code (src/, scripts/train.py), False if
    not, None if it cannot be checked (a commit unknown to the repository)."""
    if h1 == h2:
        return True
    r = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", h1, h2, "--", *TRAINING_CODE],
                       capture_output=True, check=False)  # fmt: skip
    return {0: True, 1: False}.get(r.returncode)


def set_designs(evalsets_dir, man, fams):
    """{family: DesignSpec dict} from each set's design_json."""
    out = {}
    for e in man["sets"]:
        if e["family"] in fams:
            with np.load(Path(evalsets_dir) / e["file"]) as E:
                out[e["family"]] = json.loads(str(E["design_json"]))
    return out


def _allowed(p):
    return any(p == a or p.startswith(a + ".") for a in RESUME_MAY_CHANGE)


def expected_task(prior, bank, gate):
    return {"setting": "family_mixture", "families": list(prior), "weights": "uniform",
            "bank": list(bank), "mix_level": gate["task"]["mix_level"],
            "target": gate["task"]["target"]}  # fmt: skip


def read_run_json(rd, name):
    """A run file's JSON object; a file that cannot be read or parsed, or is not a JSON object, is
    a run-check failure naming the run and the file."""
    try:
        out = json.loads((rd / name).read_text())
    except (OSError, ValueError) as e:
        raise RunError(f"{rd}: {name} cannot be read ({e})") from None
    if not isinstance(out, dict):
        raise RunError(f"{rd}: {name} is not a JSON object")
    return out


def curve_rows(rd, name):
    """run0._curve's rows of one eval set ({} without eval_curve.jsonl); a corrupt eval_curve.jsonl
    is a run-check failure naming the run and the file."""
    if not (rd / "eval_curve.jsonl").exists():
        return {}
    try:
        return _curve(rd, name)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise RunError(f"{rd}: eval_curve.jsonl cannot be read ({e!r})") from None


def load_pred(rd, path):
    """A prediction file of a finished run (a run with eval_summary.json). A missing or unreadable
    file is a run-check failure naming the run and the file, never a missing run: --skip-missing
    treats only an absent run directory or a run without eval_summary.json as missing."""
    try:
        return np.load(path)
    except (OSError, ValueError, EOFError) as e:
        raise RunError(f"{rd}: prediction file {Path(path).relative_to(rd)} cannot be read "
                       f"({type(e).__name__}: {e}); a finished run's predictions must exist") from None  # fmt: skip


def eval_sha(rd, summ, k):
    """eval_summary.json's eval.fam_<k>.evalset_sha256; a missing key is a run-check failure."""
    try:
        return summ["eval"][f"fam_{k}"]["evalset_sha256"]
    except (KeyError, TypeError):
        raise RunError(f"{rd}: eval_summary.json has no eval.fam_{k}.evalset_sha256") from None


def check_run(rd, prior, seed, ctx):
    """(latest config, eval_summary, training segments) of a run, after the run checks."""
    from cpfn.pfns.tasks import build_task  # torch-backed

    if missing := [f for f in RUN_FILES if not (rd / f).exists()]:
        raise RunError(f"{rd}: no {', '.join(missing)}")
    cfg, meta, resolved, summ = (read_run_json(rd, f) for f in RUN_FILES)
    s2 = ctx.get("study") == STUDY_S2  # Study 2: exp s2, s2_main/<prior>
    exp, name = ((STUDY_S2, f"{S2_RUN_PREFIX}/" + "+".join(prior)) if s2
                 else ("b1", "b1/" + "+".join(prior)))  # fmt: skip
    if cfg.get("exp") != exp:
        raise RunError(f"{rd}: config.json has exp {cfg.get('exp')!r}, not {exp!r}")
    if cfg.get("run_name") != name or meta.get("run_name") != name:
        raise RunError(f"{rd}: run_name {cfg.get('run_name')!r} (config) / "
                       f"{meta.get('run_name')!r} (meta.json), not {name!r}")  # fmt: skip
    if meta.get("seed") != seed:
        raise RunError(f"{rd}: meta.json names seed {meta.get('seed')}, not {seed}")
    want = expected_task(prior, ctx["bank"], ctx["gate"])
    if cfg.get("task") != want:
        bad = changed_paths({"task": want}, {"task": cfg.get("task")})
        raise RunError(f"{rd}: config.json's task is not {'Study 2' if s2 else 'B1'}'s task for "
                       f"{name} ({', '.join(bad)})")  # fmt: skip
    base = {"model": ctx["gate"]["model"], "training": ctx["gate"]["training"]}
    # Study 2: also the training keys of make_s2_configs.S2_CHANGES (their values: _check_s2_cell)
    may = (lambda p: _allowed(p) or p in S2_TRAINING_PATHS) if s2 else _allowed
    bad = [p for p in changed_paths(base, {"model": cfg.get("model"),
                                           "training": cfg.get("training")}) if not may(p)]  # fmt: skip
    if bad:
        raise RunError(f"{rd}: config.json differs from the gate cell in {', '.join(bad)}")
    latest = cfg
    for c in sorted(rd.glob("config.resume*.json")):
        new = read_run_json(rd, c.name)
        if bad := [p for p in changed_paths(cfg, new) if not _allowed(p)]:
            raise RunError(f"{rd}: {c.name} differs from config.json in {', '.join(bad)}")
        latest = new
    if s2:
        for c in (cfg, latest) if latest is not cfg else (cfg,):
            _check_s2_cell(rd, c, ctx)
    if resolved != json.loads(json.dumps(build_task(cfg["task"]).resolved())):
        raise RunError(f"{rd}: resolved_task.json differs from the task its config resolves to")
    for k, d in ctx["designs"].items():
        if d != resolved.get("design"):
            raise RunError(f"{rd}: the set of {k} was built with another DesignSpec ({d}) than "
                           f"the run's ({resolved.get('design')})")  # fmt: skip
    if summ.get("steps_done") != ctx["S"]:
        raise RunError(f"{rd}: steps_done {summ.get('steps_done')} is not "
                       f"{'Study 2' if s2 else 'B1'}'s S = {ctx['S']}")  # fmt: skip
    segments = [meta, *meta.get("resumes", [])]
    if not all(isinstance(seg, dict) for seg in segments):
        raise RunError(f"{rd}: meta.json's resumes are not JSON objects")
    if not ALLOW_DIRTY_RUNS and any(seg.get("git_dirty") for seg in segments):
        raise RunError(f"{rd}: a training segment ran from a dirty tree (--allow-dirty accepts it)")
    if not ALLOW_DIRTY_RUNS and any(not seg.get("git_hash") for seg in segments):
        raise RunError(f"{rd}: a training segment has no git commit (--allow-dirty accepts it)")
    if not isinstance(summ.get("eval"), dict):
        raise RunError(f"{rd}: eval_summary.json has no eval block")
    if not isinstance(cfg.get("training"), dict):
        raise RunError(f"{rd}: config.json has no training block")
    return latest, summ, segments


def _check_s2_cell(rd, cfg, ctx):
    """A Study 2 run's cell beyond the gate comparison: its
    training keys of make_s2_configs.TRAINING_KEYS are the choice file's (design.json's
    choice.training; a key the choice lacks is absent), its curve is Study 2's
    (make_s2_configs.CURVE: probes on 2,000 tasks, full rows at the tail, tail predictions), and
    its eval interval the gate cell's (2,500 steps, the collapse diagnostic's grid)."""
    want, chosen = ctx["s2"]["training"], ctx["s2"]["chosen"]
    tr, ev = cfg.get("training") or {}, cfg.get("eval") or {}
    for k in s2c.TRAINING_KEYS:
        if tr.get(k) != want.get(k):
            raise RunError(f"{rd}: config.json's training.{k} is {tr.get(k)!r}, not the chosen "
                           f"setting {chosen}'s {want.get(k)!r} (the choice file)")  # fmt: skip
    for k, v in s2c.CURVE.items():
        if ev.get(k) != v:
            raise RunError(f"{rd}: config.json's eval.{k} is {ev.get(k)!r}, not Study 2's {v!r}")
    every = ctx["gate"]["training"]["eval_every_steps"]
    if tr.get("eval_every_steps") != every:
        raise RunError(f"{rd}: config.json's training.eval_every_steps is "
                       f"{tr.get('eval_every_steps')!r}, not {every} (the curve grid of Study 1)")  # fmt: skip


class PriorRuns:
    """The checked runs of one prior and their predictions per family set (loaded once)."""

    def __init__(self, runs, prior, ctx):
        self.prior, self.ctx = tuple(prior), ctx
        name = "+".join(prior)
        root = Path(runs) / name
        self.dirs = sorted(root.glob("seed*"), key=lambda p: int(p.name[4:]))
        # --skip-missing: a run still training has no eval_summary.json yet (the trainer writes it last); it is missing, like
        # an absent run, so its prior lacks a registered seed and its pairs are skipped
        unfinished = []
        if ctx.get("skip_missing"):
            unfinished = [rd for rd in self.dirs if not (rd / "eval_summary.json").exists()]
            ctx.setdefault("unfinished", set()).update(f"{name}/{rd.name}" for rd in unfinished)
            self.dirs = [rd for rd in self.dirs if rd not in unfinished]
        why = (" (unfinished, no eval_summary.json: "
               f"{', '.join(f'{name}/{rd.name}' for rd in unfinished)})" if unfinished else "")  # fmt: skip
        if not self.dirs:
            raise FileNotFoundError(f"no {'finished ' if unfinished else ''}runs for {name} in "
                                    f"{runs}{why}")  # fmt: skip
        self.seeds = [int(rd.name[4:]) for rd in self.dirs]
        if self.seeds != ctx["seeds"]:
            raise SkipPair(f"{name} has seeds {self.seeds}, not the registered seeds "
                           f"{ctx['seeds']}{why}")  # fmt: skip
        self.runs = [(rd, *check_run(rd, prior, s, ctx)) for rd, s in zip(self.dirs, self.seeds)]
        self._preds, self.tail = {}, None

    def preds(self, k):
        if k in self._preds:
            return self._preds[k]
        sha = self.ctx["sha"][k]
        out = []
        for rd, cfg, summ, _ in self.runs:
            got = eval_sha(rd, summ, k)
            if got != sha:
                raise RunError(f"{rd}: fam_{k} SHA-256 {str(got)[:12]} differs from the manifest")
            if self.ctx["outcome"] == "final":
                out.append(load_pred(rd, rd / f"pred_fam_{k}.npy"))
                continue
            rows = curve_rows(rd, f"fam_{k}")
            every = cfg["training"].get("eval_every_steps")
            if not rows or not every:
                raise RunError(f"{rd}: no eval curve for fam_{k}; the cell's curve sets must "
                               "hold it (the curve contract)")  # fmt: skip
            try:
                steps = prior_exp.tail_steps(rows, summ["steps_done"], every,
                                             require_final=self.ctx["final_on_curve"])  # fmt: skip
            except ValueError as e:
                raise RunError(f"{rd}: the curve of fam_{k}: {e}") from None
            if self.tail is None:
                self.tail = steps
            elif steps != self.tail:
                raise RunError(f"{rd}: the curve of fam_{k} ends at steps {steps}, other runs of "
                               f"{'+'.join(self.prior)} at {self.tail}")  # fmt: skip
            for st in steps:
                if rows[st].get("evalset_sha256") != sha:
                    raise RunError(f"{rd}: fam_{k} SHA-256 at curve step {st} differs from the "
                                   "manifest")  # fmt: skip
                if self.ctx.get("study") == STUDY_S2:  # Study 2's tail rows score every task
                    n, want = rows[st].get("n_tasks"), self.ctx["n_tasks"][k]
                    if n != want:
                        raise RunError(f"{rd}: fam_{k} at tail step {st} scored {n} tasks, not "
                                       f"every task ({want}; Study 2's full rows)")  # fmt: skip
            out.append(np.stack([load_pred(rd, rd / "curve" / f"pred_fam_{k}_step{st}.npy")
                                 for st in steps]))  # fmt: skip
        self._preds[k] = np.stack(out)
        return self._preds[k]


def near_from_b0(path, pairs):
    """H2's near set from B0's ci.csv: dB_Pp_hi < NEAR_MAX x R_Pp_fPp, per design pair."""
    with open(path) as f:
        rows = {(r["S"], r["j"]): r for r in csv.DictReader(f)}
    mask = []
    for p in pairs:
        key = ("+".join(p["S"]), p["j"])
        if key not in rows:
            sys.exit(f"{path} lacks the design pair {key[0]} + {key[1]}")
        r = rows[key]
        mask.append(float(r["dB_Pp_hi"]) < NEAR_MAX * float(r["R_Pp_fPp"]))
    return mask


# An incomplete B1 at the analysis: the coverage rule ---------------------------------------------


def _pair_name(S, j):
    return f"{'+'.join(S)} + {j}"


def coverage_rule(by_K):
    """H3's coverage rule: at least H3_MIN_SHARE of the design pairs
    and at least H3_MIN_SHARE_PER_K of the pairs in every K analysed ("at least": a share equal to
    the threshold meets it; compared as exact fractions). by_K: {K: {"analysed", "total"}}."""
    a = sum(v["analysed"] for v in by_K.values())
    t = sum(v["total"] for v in by_K.values())
    overall = bool(t) and Fraction(a, t) >= Fraction(str(H3_MIN_SHARE))
    failing = [k for k, v in by_K.items()
               if Fraction(v["analysed"], v["total"]) < Fraction(str(H3_MIN_SHARE_PER_K))]  # fmt: skip
    return {"min_share": H3_MIN_SHARE, "min_share_per_K": H3_MIN_SHARE_PER_K,
            "share": a / t if t else None, "meets_overall": overall,
            "failing_K": sorted(failing, key=int), "meets": overall and not failing,
            "rule": "H3 is confirmatory only if at least 90% of the design pairs and at least 50% "
            "of the pairs in every K are analysed; otherwise "
            "it is reported as exploratory and leaves the Holm family"}  # fmt: skip


H3_COUNTED_ON = (
    "the pairs in H3's singleton-offset fit: the analysed pairs whose singleton prior {j} has "
    "every registered seed"
)
STATED_TIME_N_A = (
    "every design pair complete: the stated time does not apply; the analysis time of a complete "
    "B1 is the time its completeness was confirmed (b1_complete_at.txt); analysis_time here is "
    "prior_summary.py's clock"
)


def coverage_record(design, analysed, unfinished, skip_missing, now, in_h3=None, study=None):
    """The analysed design pairs over the design's, overall and per K (K = |S|), with the skipped
    pairs per K, the unfinished runs, the analysis time against STATED_TIME, and H3's coverage
    rule. analysed: the (S, j) keys of the analysed pairs; in_h3: those in H3's singleton-offset
    fit (default all analysed). H3's coverage rule counts in_h3, and the design is complete only
    when every pair is analysed and in H3's fit (a missing singleton prior makes B1 incomplete);
    pairs_complete is every pair analysed (the realised power rule's test). A complete B1 records
    that the stated time does not apply. study STUDY_S2: Study 2's stated time and wording; any
    other value is B1's."""
    if study == STUDY_S2:
        return _coverage_record_s2(design, analysed, unfinished, skip_missing, now, in_h3)
    in_h3 = set(analysed) if in_h3 is None else set(in_h3)
    by_K = {}
    for p in design["pairs"]:
        d = by_K.setdefault(str(len(p["S"])), {"analysed": 0, "total": 0, "skipped": [],
                                                "in_h3": 0, "outside_h3": []})  # fmt: skip
        d["total"] += 1
        key = (tuple(p["S"]), p["j"])
        if key in analysed:
            d["analysed"] += 1
            if key in in_h3:
                d["in_h3"] += 1
            else:
                d["outside_h3"].append(_pair_name(p["S"], p["j"]))
        else:
            d["skipped"].append(_pair_name(p["S"], p["j"]))
    by_K = dict(sorted(by_K.items(), key=lambda kv: int(kv[0])))
    for d in by_K.values():
        d["share"] = d["analysed"] / d["total"]
        d["share_in_h3"] = d["in_h3"] / d["total"]
    a = sum(d["analysed"] for d in by_K.values())
    n_h3 = sum(d["in_h3"] for d in by_K.values())
    t = len(design["pairs"])
    pairs_complete = a == t
    complete = pairs_complete and n_h3 == t
    after = now >= datetime.fromisoformat(STATED_TIME)
    if complete:
        reading = "every design pair analysed: the analysis covers the whole design"
    elif after:
        reading = ("B1 incomplete, analysed at or after the stated time: the registered analysis "
                   "on the complete pairs, the skipped pairs listed per K")  # fmt: skip
    else:
        reading = ("B1 incomplete before the stated time: not the registered analysis (it runs "
                   "on the complete pairs at or after the stated time)")  # fmt: skip
    h3 = coverage_rule({k: {"analysed": v["in_h3"], "total": v["total"]} for k, v in by_K.items()})
    h3["counted_on"] = H3_COUNTED_ON
    if complete:
        stated = STATED_TIME_N_A
    else:
        stated = (f"B1 incomplete: the registered analysis on the complete pairs runs at or after "
                  f"the stated time {STATED_TIME}; at or after it: "
                  f"{'yes' if after else 'no'}")  # fmt: skip
    return {"rule": COVERAGE_RULE, "n_design_pairs": t, "n_analysed": a,
            "share": a / t if t else None, "complete": complete,
            "pairs_complete": pairs_complete, "n_in_h3": n_h3, "by_K": by_K,
            "unfinished_runs": sorted(unfinished), "skip_missing": bool(skip_missing),
            "stated_time": STATED_TIME, "stated_time_note": STATED_TIME_NOTE,
            "stated_time_applies": not complete, "stated_time_reading": stated,
            "analysis_time": now.isoformat(timespec="seconds"),
            "analysis_time_source": "prior_summary.py's clock",
            "at_or_after_stated_time": after, "reading": reading, "h3": h3}  # fmt: skip


def _coverage_record_s2(design, analysed, unfinished, skip_missing, now, in_h3=None):
    """coverage_record for Study 2 (Study 1's rule with the stated time S2_STATED_TIME): the same
    record and H3 rule, Study 2's stated time and wording. Built on the
    B1 record (the counts per K are the same function of the design and the analysed pairs)."""
    rec = coverage_record(design, analysed, unfinished, skip_missing, now, in_h3)
    after = now >= datetime.fromisoformat(S2_STATED_TIME)
    if rec["complete"]:
        reading = "every design pair analysed: the analysis covers the whole design"
        stated = S2_STATED_TIME_N_A
    else:
        reading = ("Study 2 incomplete, analysed at or after the stated time: the registered "
                   "analysis on the complete pairs, the skipped pairs listed per K" if after else
                   "Study 2 incomplete before the stated time: not the registered analysis "
                   "(it runs on the complete pairs at or after the stated time)")  # fmt: skip
        stated = (f"Study 2 incomplete: the registered analysis on the complete pairs runs at or "
                  f"after the stated time {S2_STATED_TIME}; at or after "
                  f"it: {'yes' if after else 'no'}")  # fmt: skip
    return {**rec, "rule": S2_COVERAGE_RULE, "stated_time": S2_STATED_TIME,
            "stated_time_note": S2_STATED_TIME_NOTE, "stated_time_reading": stated,
            "at_or_after_stated_time": after, "reading": reading}  # fmt: skip


def h2_realised(spec, rec, design_pairs, analysed, b0_ci, complete, study=None):
    """H2's power rule recomputed on the realised near set: the analysed near pairs' K mix, with
    the --h2-power record's per-measure SD models (a, p), taus and seeds, on the seed-replicate t
    (h2_power_seed_t; the registered reading at tau = 0) with the record's rho and var_task (1 and
    0, the original seed term, when the record has none). "demotes" is true when the spec has H2
    confirmatory and the recomputed rule records it as exploratory. The recomputation can demote
    H2, never promote an H2 the spec demoted (a demotion in the spec was fixed before the data).
    study STUDY_S2: Study 2 registers no power rule, so nothing is recomputed and H2 keeps the
    spec's role."""
    if study == STUDY_S2:
        return {"computed": False, "demotes": False, "note": S2_NO_POWER_RULE}
    if complete:
        return {"computed": False, "demotes": False,
                "note": "every design pair analysed: the realised near set is the design's, and the "
                "--h2-power record applies as it is"}  # fmt: skip
    if rec is None:
        return {"computed": False, "demotes": False,
                "note": "not recomputed: no --h2-power record (registered_complete names it "
                "missing); H2's role is the spec's"}  # fmt: skip
    near = near_from_b0(b0_ci, design_pairs)
    real = [p for p, n in zip(design_pairs, near)
            if n and (tuple(p["S"]), p["j"]) in analysed]  # fmt: skip
    models = {m: {"a": b["a"], "p": b["p"]} for m, b in rec["by_measure"].items()}
    Ks, taus = [len(p["S"]) for p in real], [float(t) for t in rec["taus"]]
    rho, var_task = rec.get("rho", 1.0), rec.get("var_task", 0.0)  # the seed-t rule's inputs
    power = h2_power_seed_t(Ks, models, taus, rec["n_seeds"], rho=rho, var_task=var_task)
    power["beside"] = power_beside(Ks, models, taus, rec["n_seeds"])  # reported, not deciding
    explo = power["decision"]["h2_exploratory"]
    demotes = bool(spec["h2"]["confirmatory"] and explo)
    if not spec["h2"]["confirmatory"]:
        applied = ("H2 stays exploratory: the spec's h2.confirmatory is false (item 11's power rule "
                   "on the design's near set, before any B1 data); the recomputation can demote "
                   "H2, it never promotes it (an operationalization)")  # fmt: skip
    elif demotes:
        applied = "H2 demoted: the recomputed power rule records it as exploratory"
    else:
        applied = "H2 stays confirmatory: the recomputed power rule records it as confirmatory"
    return {"computed": True, "demotes": demotes, "applied": applied,
            "n_near_design": int(sum(near)),
            "near_pairs": [["+".join(p["S"]), p["j"]] for p in real],
            "inputs": {"h2_power": rec.get("path"), "h2_power_sha256": rec.get("sha256")},
            "power": power}  # fmt: skip


# The seed-replicate t --------------------------------------------------------------------------


def _t_of(diff, se):
    """diff / se; with se = 0, +-inf for a nonzero diff and nan (no evidence) for diff = 0."""
    if se > 0:
        return diff / se
    return math.copysign(math.inf, diff) if diff else math.nan


def _t_tail(t, df, side):
    """P(T_df >= t) for side "greater", P(T_df <= t) for "less"; an undefined t gives 1."""
    if math.isnan(t):
        return 1.0
    if side == "greater":
        return float(student_t.sf(t, df))
    if side == "less":
        return float(student_t.cdf(t, df))
    raise ValueError(f"side must be 'greater' or 'less', not {side!r}")


def _seed_parts(per_seed, task_draws):
    v = np.asarray(per_seed, dtype=float)
    n = len(v)
    if n < 2:
        raise ValueError(f"the seed-replicate t needs at least two seeds, got {n}")
    var_seed = float(np.var(v, ddof=1) / n)
    var_task = float(np.var(np.asarray(task_draws, dtype=float), ddof=1))
    return {"point": float(v.mean()), "per_seed": [float(x) for x in v], "n_seeds": n,
            "df": n - 1, "var_seed": var_seed, "var_task": var_task,
            "se": math.sqrt(var_seed + var_task)}  # fmt: skip


def seed_t_test(per_seed, task_draws, null=0.0, side="greater"):
    """The seed-replicate t of one statistic. per_seed: the
    statistic computed on each seed number's runs (n values); task_draws: the task-only bootstrap
    draws of their mean (tasks resampled per family set, seeds fixed). point = mean(per_seed),
    var_seed = var(per_seed, ddof 1)/n, var_task = var(task_draws, ddof 1), se = sqrt(var_seed +
    var_task), df = n - 1, t = (point - null)/se, p = P(T_df >= t) (side "greater") or
    P(T_df <= t) ("less"). With se = 0 at the null, p = 1."""
    r = _seed_parts(per_seed, task_draws)
    t = _t_of(r["point"] - null, r["se"])
    return {**r, "null": null, "side": side, "t": t, "p": _t_tail(t, r["df"], side)}


def seed_t_tost(per_seed, task_draws, margin, alpha=0.05):
    """H2's TOST on one measure by the seed-replicate t (seed_t_test's point and se): H0-: theta
    <= -margin, t_lower = (point + margin)/se, p_lower = P(T_df >= t_lower); H0+: theta >= margin,
    t_upper = (point - margin)/se, p_upper = P(T_df <= t_upper); p = max, equivalent = p < alpha;
    ci = point -/+ t_{1 - alpha, df} se (the 90% t interval at alpha 0.05, inside the margins
    exactly when equivalent)."""
    if margin <= 0:
        raise ValueError("the equivalence margin must be positive")
    r = _seed_parts(per_seed, task_draws)
    tl, tu = _t_of(r["point"] + margin, r["se"]), _t_of(r["point"] - margin, r["se"])
    pl, pu = _t_tail(tl, r["df"], "greater"), _t_tail(tu, r["df"], "less")
    q = float(student_t.ppf(1 - alpha, r["df"]))
    p = max(pl, pu)
    return {**r, "margin": float(margin), "alpha": alpha, "t_lower": tl, "t_upper": tu,
            "p_lower": pl, "p_upper": pu, "p": p, "equivalent": bool(p < alpha),
            "ci": [r["point"] - q * r["se"], r["point"] + q * r["se"]], "t_quantile": q}  # fmt: skip


def per_seed_joint(inputs, singles, s, n_boot, seed, dropped=None, active=None):
    """(kept pair indices, joint_bootstrap of seed number s restricted to them, or None if no pair
    is kept).

    Each arm's run of seed s enters twice, under replicate labels 0 and 1, in the shared seed mode:
    resampling seeds over two identical rows is a no-op, so the draws (both kinds) are the
    task-only bootstrap of seed s's statistics, with the task indices drawn per family set and
    shared by every pair that scores it, as in the joint bootstrap (an implementation device:
    joint_bootstrap needs two seeds). dropped: {run name: seeds} (the instability rule's
    sensitivity analysis and the collapse sensitivity analyses (a), (b); the names are the pairs'
    "groups", the singletons' j); active: the indices of inputs in the analysis (default all).

    Every pair of inputs and every singleton enter the call for every seed, whatever pairs a seed
    keeps: the family sets, and so the task indices drawn per
    family set, are the same for every seed number, as in the main analysis (calls with the same
    inputs, n_boot and seed draw the same task indices). The dropped runs' rows still exist in the
    inputs; they enter only the left-out pairs, whose statistics are not returned. The kept pairs
    are those in active whose two arms keep seed s; a lost singleton run does not remove a pair:
    it only leaves the returned singletons, so H3's singleton-offset fit
    (_with_singletons) leaves that pair out for seed s, and H2 keeps it."""
    dropped = dropped or {}
    active = range(len(inputs)) if active is None else active
    memo = {}

    def twice(arr, i):
        key = (id(arr), i)
        if key not in memo:
            a = np.asarray(arr)[i]
            memo[key] = (np.stack([a, a]), arr)  # keep arr alive: its id keys the memo
        return memo[key][0]

    sg = [{**x, "net": twice(x["net"], [int(v) for v in x["seeds"]].index(s)), "seeds": [0, 1]}
          for x in singles or ()]  # fmt: skip
    pairs = []
    for p in inputs:
        rows = {a: [int(v) for v in p["seeds"][a]].index(s) for a in ("P", "Pp")}
        per_set = {k: {**d, "net_P": twice(d["net_P"], rows["P"]),
                       "net_Pp": twice(d["net_Pp"], rows["Pp"])}
                   for k, d in p["per_set"].items()}  # fmt: skip
        pairs.append({**p, "per_set": per_set, "seeds": {"P": [0, 1], "Pp": [0, 1]}})
    keep = []
    for n in active:
        p = inputs[n]
        names = p.get("groups") or {"P": "+".join(p["S"]), "Pp": "+".join((*p["S"], p["j"]))}
        if not any(s in dropped.get(names[a], ()) for a in ("P", "Pp")):
            keep.append(n)
    if not keep:
        return keep, None
    J = prior_exp.joint_bootstrap(pairs, [0, 1], n_boot=n_boot, seed=seed, seed_mode="shared",
                                  singletons=sg)  # fmt: skip
    J = {**J, "pairs": [J["pairs"][n] for n in keep],
         "singletons": [o for o in J.get("singletons", []) if s not in dropped.get(o["j"], ())]}  # fmt: skip
    return keep, J


def _with_singletons(J, features):
    """(J restricted to the pairs whose added family j has singleton runs in J, their features,
    their positions in J's pairs): the pairs H3's singleton-offset fit can use (a pair without its
    singleton's runs stays in H2 and O2)."""
    have = {o["j"] for o in J.get("singletons", [])}
    idx = [i for i, o in enumerate(J["pairs"]) if o["j"] in have]
    return {**J, "pairs": [J["pairs"][i] for i in idx]}, [features[i] for i in idx], idx


def _coef_draws(J, features, f, coefficient):
    """(point, task-only draws (B,), rank, n_params, n_pairs) of one coefficient of a registered
    fit (its family term as family_term_fit builds it) on one seed's joint_bootstrap: OLS is linear
    in y, so the coefficient's draws are its pinv row times the outcome draws. Under the singleton
    term the fit uses the pairs whose singleton {j} has seed s's run (_with_singletons); None when
    no pair is left."""
    term = f["family_term"]
    if term == "singleton":
        J, features, _ = _with_singletons(J, features)
        if not J["pairs"]:
            return None
        pts, draws = prior_exp.singleton_offset_draws(J, f["outcome"], "joint")
    else:
        pts, draws = prior_exp.outcome_draws(J, f["outcome"], "joint")
    rows = [{**x, f["outcome"]: v} for x, v in zip(features, pts, strict=True)]
    cov = list(f["covariates"])
    if term == "fixed_effect":
        rows, names, _ = prior_exp.family_dummies(rows)
        cov += names
    X, y = prior_exp._design_matrix(rows, f["outcome"], cov)
    row = np.linalg.pinv(X)[1 + cov.index(coefficient)]
    return float(row @ y), row @ draws, int(np.linalg.matrix_rank(X)), X.shape[1], len(rows)


SEED_T_RULE = (
    "H2's TOST, H3's b_K and H4's r are each computed once per seed number (every prior's run of that "
    "seed), SE^2 = var(T_s over seeds)/n + the task-only bootstrap variance of their mean (tasks "
    "resampled per family set as in the joint bootstrap, seeds fixed), t on n - 1 df; the joint "
    "bootstrap is descriptive output; Holm reads these p-values"
)
SEED_T_DEVICE = (
    "each seed's statistics come from prior_exp.joint_bootstrap on that seed's runs alone, each "
    "run entered twice in the shared seed mode, so that its draws are the task-only bootstrap "
    "(scripts/prior_summary.py per_seed_joint); every pair and singleton enters every seed's call, "
    "so the seeds' calls draw the same task indices per family set whatever pairs a seed keeps "
    "(task_draws_shared_across_seeds)"
)


def seed_t_analysis(spec, inputs, singles, features, near, seeds, n_boot, seed, dropped=None,
                    active=None):  # fmt: skip
    """The seed-replicate t of H2 and H3 from joint_bootstrap's inputs:
    per seed number s, per_seed_joint (seed s's runs, task-only draws), then
    - H2 per measure m: T_s = the mean over the near pairs of gap/R(f_Q) on m (pooled_tost's
      statistic on seed s's runs), its seed_t_tost at the spec's margin, H2's p the largest
      measure p (the IUT);
    - H3: T_s = the spec's coefficient of its registered fit (family term included) on seed s's
      pairs, seed_t_test with null 0 and the spec's side.
    In the main analysis every analysed pair has every seed (the coverage rule), so each
    T_s is over the same pairs and the mean of the T_s is the pooled point. In the sensitivity
    analyses (dropped; active, the pairs kept in that analysis), seed s's statistics leave out the
    pairs whose arm lost seed s, and H3's singleton-offset fit also the pairs whose singleton {j}
    lost it; a statistic that fewer than two seeds can compute is not tested (computed false).
    Each block records the df it used (the seeds that computed it, minus one), and H3 every seed's
    rank and pair count; df_registered is n_seeds - 1."""
    per = {s: per_seed_joint(inputs, singles, s, n_boot, seed, dropped, active) for s in seeds}
    fams = {tuple(J["families"]) for _, J in per.values() if J is not None}
    out = {"rule": SEED_T_RULE, "device": SEED_T_DEVICE, "seeds": list(seeds),
           "n_seeds": len(seeds), "df_registered": len(seeds) - 1, "n_boot": n_boot,
           "bootstrap_seed": seed, "task_draws_shared_across_seeds": len(fams) <= 1,
           "pairs_per_seed": {str(s): len(per[s][0]) for s in seeds}}  # fmt: skip
    if "h2" in spec and near is not None and any(near):
        by = {}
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
            n_near = int(sum(near[i] for i in (range(len(near)) if active is None else active)))
            base = {"outcome": f"{m}.gap_over_unit", "seeds_used": used,
                    "n_pairs": n_near, "n_pairs_per_seed": npairs}  # fmt: skip
            if len(used) < 2:
                by[m] = {**base, "computed": False, "p": None,
                         "note": "fewer than two seeds have a near pair: not tested"}  # fmt: skip
                continue
            r = seed_t_tost(vals, np.mean(draws, axis=0), spec["h2"]["margin"])
            by[m] = {**base, "computed": True, **r}
        ok = all(r["computed"] for r in by.values())
        dfs = {m: r["df"] for m, r in by.items() if r["computed"]}
        out["h2"] = {"by_measure": by, "combine": spec["h2"]["combine"],
                     "p": max(r["p"] for r in by.values()) if ok else 1.0, "computed": ok,
                     "df": min(dfs.values()) if dfs else None, "df_by_measure": dfs}  # fmt: skip
        if not ok:
            out["h2"]["note"] = "a measure is not tested by fewer than two seeds: H2's p is 1"
    if "h3" in spec:
        f, c = spec["h3"], spec["h3"]["coefficient"]
        vals, draws, used, ident = [], [], [], True
        ranks, npairs, n_params = {}, {}, None
        for s in seeds:
            keep, J = per[s]
            got = None if J is None else _coef_draws(J, [features[i] for i in keep], f, c)
            npairs[str(s)] = 0 if got is None else got[4]
            if got is None:
                continue
            pt, d, rank, n_params, _ = got
            ranks[str(s)] = rank
            ident &= rank == n_params
            vals.append(pt)
            draws.append(d)
            used.append(s)
        deficient = [int(s) for s, r in ranks.items() if r != n_params]
        base = {"coefficient": c, "outcome": f["outcome"], "family_term": f["family_term"],
                "seeds_used": used, "rank": min(ranks.values()) if ranks else None,
                "n_params": n_params, "rank_by_seed": ranks, "rank_deficient_seeds": deficient,
                "n_pairs_per_seed": npairs}  # fmt: skip
        if len(used) < 2:
            out["h3"] = {**base, "computed": False, "identified": False, "p": None,
                         "note": "fewer than two seeds have a fit: not tested"}  # fmt: skip
        else:
            r = seed_t_test(vals, np.mean(draws, axis=0), null=0.0, side=f["side"])
            out["h3"] = {**base, "computed": True, "identified": bool(ident), **r}
            if deficient:
                out["h3"]["note"] = (f"rank deficient on seed(s) {deficient}: the seed-replicate "
                                     "t is not identified")  # fmt: skip
    return out


def _cis(J, level=0.95):
    out = []
    for o in J["pairs"]:
        out.append({
            "S": o["S"], "j": o["j"], "point": o["point"], "unit": o["unit"],
            **{name: {m: {key: stats.percentile_ci(o[kind][m][key], level) for key in o[kind][m]}
                      for m in o[kind]}
               for name, kind in (("ci", "joint"), ("ci_seed_corrected", "corrected"))},
        })  # fmt: skip
    return {"n_boot": J["n_boot"], "seeds": J["seeds"], "seed_mode": J["seed_mode"],
            "seed_groups": J["seed_groups"], "dropped_runs": J["dropped_runs"],
            "single_seed_priors": J["single_seed_priors"], "families": J["families"],
            "analysis_set": "design pairs", "pairs": out}  # fmt: skip


SPEC_KEYS = {
    "h2": ("measures", "margin", "combine", "confirmatory"),
    "h3": ("outcome", "covariates", "coefficient", "side"),
}


def check_spec(spec, args=None, study=None):
    """The analysis spec has no defaults: every key the registered tests read must be given, and
    the command line may not contradict the outcome and seed mode it pins. study STUDY_S2 (Study
    2): the spec names "study": "s2" and has no h4; a B1 analysis refuses a spec that names
    "study": "s2".

    The keys:
    - "h2": {"measures", "margin", "combine": "iut", "confirmatory"}: TOST on the gap in units of
      R(f_Q) per measure, pooled over the near pairs (Delta_B(P')'s CI upper end below NEAR_MAX x
      R(f_P') in --b0-ci); H2's p is the largest measure p; margin is prior_exp.H2_MARGIN;
    - "h3": {"outcome", "covariates", "coefficient", "side", "family_term"}: the regression on the
      joint draws (with the cluster bootstrap by j beside it); family_term "singleton" (the
      registered one: the outcome E_j(K) - E_j(alone)), "fixed_effect" (one indicator per j) or
      "none", the other two always reported as sensitivity fits;
    - "estimates" (optional): registered estimates with CIs and no test (O2);
    - "h4": {"source": "b2_summary"} (read from --b2-summary or --b2-status) or {"confirmatory",
      "p"} (an explicit value);
    - "inference": "seed_t" (the seed-replicate t decides; without it the joint bootstrap does);
    - "ci": "joint" | "corrected" (the S/(S - 1) seed correction); "seed_mode": "shared" |
      "independent"; "network_outcome": {"kind": "tail3" | "final", "final_on_curve"};
    - "contrasts" (optional): named contrasts of two analysed pairs, with CIs and one-sided
      p-values, outside Holm."""
    if study == STUDY_S2:
        if spec.get("study") != STUDY_S2:
            sys.exit(f"analysis spec: Study 2's spec names \"study\": \"s2\" "
                     f"(configs/s2/analysis_spec.json), not {spec.get('study')!r}")  # fmt: skip
        if "h4" in spec:
            sys.exit("analysis spec: Study 2 has no H4; the spec may not hold h4")  # fmt: skip
    elif spec.get("study", STUDY_B1) != STUDY_B1:
        sys.exit(f"analysis spec: \"study\": {spec.get('study')!r} is not B1's; Study 2's spec "
                 "runs with prior_summary.py --study s2")  # fmt: skip
    if spec.get("ci") not in ("joint", "corrected"):
        sys.exit(f"analysis spec: ci must be 'joint' or 'corrected', not {spec.get('ci')!r}")
    if "network_outcome" not in spec:
        sys.exit("analysis spec: network_outcome missing")
    no = spec["network_outcome"]
    if no.get("kind") not in ("tail3", "final"):
        sys.exit(f"analysis spec: network_outcome.kind must be 'tail3' or 'final', not "
                 f"{no.get('kind')!r}")  # fmt: skip
    if no["kind"] == "tail3" and not isinstance(no.get("final_on_curve"), bool):
        sys.exit("analysis spec: network_outcome.final_on_curve (true or false) missing")
    if spec.get("seed_mode") not in prior_exp.SEED_MODES:
        sys.exit(f"analysis spec: seed_mode must be one of {prior_exp.SEED_MODES}, not "
                 f"{spec.get('seed_mode')!r}")  # fmt: skip
    if "inference" in spec and spec["inference"] != SEED_T:
        sys.exit(f"analysis spec: inference must be {SEED_T!r} (the seed-replicate t) or absent (the joint bootstrap's tests, "
                 f"{PRE_SEED_T}), not {spec['inference']!r}")  # fmt: skip
    if args is not None:
        if args.outcome != no["kind"]:
            sys.exit(f"--outcome {args.outcome} differs from the spec's network_outcome "
                     f"{no['kind']}")  # fmt: skip
        if args.seed_mode != spec["seed_mode"]:
            sys.exit(f"--seed-mode {args.seed_mode} differs from the spec's seed_mode "
                     f"{spec['seed_mode']}")  # fmt: skip
    for h, keys in SPEC_KEYS.items():
        if h in spec and (missing := [k for k in keys if k not in spec[h]]):
            sys.exit(f"analysis spec: {', '.join(f'{h}.{k}' for k in missing)} missing")
    if "h2" in spec and spec["h2"]["margin"] != prior_exp.H2_MARGIN:
        sys.exit(f"analysis spec: h2.margin {spec['h2']['margin']!r} is not the registered TOST "
                 f"margin {prior_exp.H2_MARGIN} R(f_Q)")  # fmt: skip
    if "h2" in spec and spec["h2"]["combine"] != "iut":
        sys.exit(f"analysis spec: h2.combine must be 'iut' (H2 is one hypothesis, the IUT over its "
                 f"measures), not {spec['h2']['combine']!r}")  # fmt: skip
    if "h2" in spec and not isinstance(spec["h2"]["confirmatory"], bool):
        sys.exit(f"analysis spec: h2.confirmatory must be true or false (item 11's power rule), "
                 f"not {spec['h2']['confirmatory']!r}")  # fmt: skip
    for i, c in enumerate(spec.get("contrasts", [])):
        if missing := [k for k in ("name", "a", "b", "outcome") if k not in c]:
            sys.exit(f"analysis spec: {', '.join(f'contrasts[{i}].{k}' for k in missing)} missing")
    if "h3" in spec and spec["h3"]["side"] not in ("greater", "less"):
        sys.exit(f"analysis spec: h3.side must be 'greater' or 'less', not {spec['h3']['side']!r}")
    fits = ([("h3", spec["h3"])] if "h3" in spec else []) + [
        (f"estimates[{i}]", e) for i, e in enumerate(spec.get("estimates", []))
    ]
    for i, e in enumerate(spec.get("estimates", [])):
        if missing := [k for k in ("name", "outcome", "covariates") if k not in e]:
            sys.exit(f"analysis spec: {', '.join(f'estimates[{i}].{k}' for k in missing)} missing")
    for where, f in fits:
        if f.get("family_term") not in prior_exp.FAMILY_TERMS:
            sys.exit(f"analysis spec: {where}.family_term must be one of "
                     f"{prior_exp.FAMILY_TERMS}, not {f.get('family_term')!r}")  # fmt: skip
        if f["family_term"] == "singleton" and not f["outcome"].startswith("Qj.G_Pp"):
            sys.exit(f"analysis spec: {where}: the singleton offset is defined for E_j "
                     f"('Qj.G_Pp[_over_unit]'), not {f['outcome']!r}")  # fmt: skip
    h4 = spec.get("h4")
    if h4 is not None and h4.get("source", "b2_summary") != "b2_summary":
        sys.exit(f"analysis spec: h4.source must be 'b2_summary', not {h4.get('source')!r}")
    if h4 is not None and "source" not in h4 and not isinstance(h4.get("confirmatory"), bool):
        sys.exit("analysis spec: h4 needs source 'b2_summary' or confirmatory (true or false)")


def singleton_needed(spec):
    """Whether a registered fit uses H3's singleton offset."""
    fits = ([spec["h3"]] if "h3" in spec else []) + list(spec.get("estimates", []))
    return any(f.get("family_term") == "singleton" for f in fits)


def load_h2_power(path, spec, design_path, b0_ci_path=None, n_seeds=None):
    """H2's power rule against the spec's
    h2.confirmatory: H2 leaves the Holm family only through that rule, so a spec with
    h2.confirmatory false needs the --power output (--h2-power) that says exploratory, and a spec
    with h2.confirmatory true is refused when the given output says exploratory. The output must
    be the one computed for this design.json and this B0 ci.csv (their SHA-256: the near set, and
    so the K mix, comes from ci.csv) and for the analysis' number of seeds. Returns the record or
    None. A registered run gives it (registered_complete names it when it is missing)."""
    if "h2" not in spec:
        return None
    if path is None:
        if not spec["h2"]["confirmatory"]:
            sys.exit("the spec's h2.confirmatory false needs --h2-power (prior_summary.py --power's "
                     "output): H2 is demoted only by item 11's power rule")  # fmt: skip
        return None
    rec = json.loads(Path(path).read_text())
    want = rec.get("inputs", {}).get("design_sha256")
    if want != run_meta.sha256_file(design_path):
        sys.exit(f"{path} was computed for another design (design_sha256 {want!r} is not "
                 f"{design_path}'s)")  # fmt: skip
    if b0_ci_path is not None:
        want = rec.get("inputs", {}).get("b0_ci_sha256")
        if want != run_meta.sha256_file(b0_ci_path):
            sys.exit(f"{path} was computed for another B0 ci.csv (b0_ci_sha256 {want!r} is not "
                     f"{b0_ci_path}'s): the near set, and so H2's K mix, comes from it")  # fmt: skip
    if n_seeds is not None and rec.get("n_seeds") != n_seeds:
        sys.exit(f"{path} was computed for n_seeds {rec.get('n_seeds')!r}, not this analysis' "
                 f"{n_seeds} seeds (--seeds)")  # fmt: skip
    if spec.get("inference") == SEED_T and rec.get("deciding") != POWER_SEED_T:
        sys.exit(f"{path} was not decided on the seed-replicate t (no \"deciding\": \"seed_t\"; a "
                 "record of the z rule): under the spec's inference 'seed_t' item 11's power rule "
                 "decides on the seed-t; recompute it with prior_summary.py --power")  # fmt: skip
    exploratory = rec.get("decision", {}).get("h2_exploratory")
    if not isinstance(exploratory, bool):
        sys.exit(f"{path} has no decision.h2_exploratory (prior_summary.py --power's output)")
    if spec["h2"]["confirmatory"] == exploratory:
        sys.exit(f"the spec's h2.confirmatory {spec['h2']['confirmatory']} contradicts the power "
                 f"rule in {path} (decision.h2_exploratory {exploratory})")  # fmt: skip
    return {"path": str(path), "sha256": run_meta.sha256_file(path), **rec}


def _b2_common(path, b2, allow_dirty):
    """The checks the B2 summary and B2's status record share: the registered cutoff, a clean tree
    (a dirty or --allow-dirty file only with this run's --allow-dirty), B2's registered selection
    rule and B2's registered seeds."""
    cut = (b2.get("deadline") or {}).get("cutoff")
    if cut != prior_exp.H4_CUTOFF:
        sys.exit(f"{path}: deadline cutoff {cut!r} is not the registered {prior_exp.H4_CUTOFF}")
    git = b2.get("git") or {}
    if (git.get("dirty") or git.get("allow_dirty")) and not allow_dirty:
        sys.exit(f"{path} was written from a tree with uncommitted changes or with --allow-dirty "
                 "(git.dirty, git.allow_dirty); --allow-dirty here to read it anyway (recorded)")  # fmt: skip
    if b2.get("rule_registered") is not True:
        sys.exit(f"{path}: B2's manifest has rule_registered {b2.get('rule_registered')!r}, not "
                 "true (B2's selection rule)")  # fmt: skip
    if sorted(int(s) for s in b2.get("seeds", [])) != sorted(B2_REGISTERED_SEEDS):
        sys.exit(f"{path}: B2's seeds {b2.get('seeds')} are not B2's registered seeds "
                 f"{sorted(B2_REGISTERED_SEEDS)} (b2_b4_design.SEEDS['b2'])")  # fmt: skip


def deadline_final(deadline, written_at):
    """Whether a B2 deadline status written at written_at can no longer change: every run finished
    by the cutoff, a run finished after it, or written at or after it (b2_summary.record_final's
    rule, restated here because b2_summary.py imports this module)."""
    try:
        when = datetime.fromisoformat(written_at)
    except (TypeError, ValueError):
        return False
    return bool(deadline.get("confirmatory") or deadline.get("late")
                or when >= datetime.fromisoformat(deadline["cutoff"]))  # fmt: skip


def load_b2(path, spec, allow_dirty=False):
    """H4's record from scripts/b2_summary.py's output, checked against the registration before it
    can enter the Holm family: the registered cutoff (prior_exp.H4_CUTOFF), a clean tree (a dirty
    or --allow-dirty B2 summary only with this run's --allow-dirty), B2's registered selection
    rule (the manifest's rule_registered true), B2's registered seeds (B2_REGISTERED_SEEDS), the
    spec's seed_mode and ci, h4.confirmatory equal to deadline.confirmatory, REGISTERED_N_BOOT
    resamples (2,000), a final deadline_record (the b2_status.json the full analysis read), and
    the spec's ci kind in both h4.ci_by_kind and h4.p_by_kind.

    B1 runs four seeds and B2 its own three, so B2's seeds are checked against B2's registered
    ones: nothing here joins B1's seed numbers to B2's. H4 is computed on B2's own joint bootstrap
    and its own seed-replicate t (scripts/b2_summary.py), never on B1's resamples, and Holm reads
    each hypothesis' marginal p-value, in either seed mode. The record carries the file's SHA-256
    and kind "b2_summary"."""
    if path is None:
        sys.exit("the spec's h4.source 'b2_summary' needs --b2-summary (scripts/b2_summary.py's "
                 "b2_summary.json) or, when B2 never finished, --b2-status (its status record)")  # fmt: skip
    b2 = json.loads(Path(path).read_text())
    _b2_common(path, b2, allow_dirty)
    if (b2.get("h4") or {}).get("computed") is False:  # B2 runs failed their checks: no H4
        sys.exit(f"{path} has no H4 (b2_summary.py: {(b2['h4'].get('role') or 'not computable')}); "
                 "B1's analysis reads B2's deadline record (b2_status.json) with --b2-status")  # fmt: skip
    if b2.get("seed_mode") != spec["seed_mode"]:
        sys.exit(f"{path}: seed_mode {b2.get('seed_mode')!r} differs from the spec's "
                 f"{spec['seed_mode']!r}")  # fmt: skip
    h4, dl = b2.get("h4") or {}, b2["deadline"]
    if h4.get("confirmatory") != dl.get("confirmatory"):
        sys.exit(f"{path}: h4.confirmatory {h4.get('confirmatory')!r} differs from "
                 f"deadline.confirmatory {dl.get('confirmatory')!r} (the deadline rule)")  # fmt: skip
    if b2.get("n_boot") != REGISTERED_N_BOOT:
        sys.exit(f"{path}: n_boot {b2.get('n_boot')!r} is not the registered {REGISTERED_N_BOOT} "
                 "resamples")  # fmt: skip
    rec = b2.get("deadline_record")
    if not isinstance(rec, dict) or not rec.get("written_at") or not rec.get("sha256"):
        sys.exit(f"{path} has no deadline_record (the b2_status.json written at the cutoff, with "
                 "its written_at and SHA-256; scripts/b2_summary.py --status)")  # fmt: skip
    if not deadline_final(dl, rec["written_at"]):
        sys.exit(f"{path}: its deadline_record (written {rec['written_at']}) is not final: written "
                 "before the cutoff with a run not yet finished")  # fmt: skip
    for key in ("ci_by_kind", "p_by_kind"):
        if spec["ci"] not in (h4.get(key) or {}):
            sys.exit(f"{path} has no H4 {key} entry for the spec's ci {spec['ci']!r}")
    if spec.get("inference") == SEED_T and "p" not in (h4.get("seed_t") or {}):
        sys.exit(f"{path} has no h4.seed_t (the seed-replicate t, "
                 "which the spec's inference 'seed_t' tests H4 with); rerun scripts/b2_summary.py")  # fmt: skip
    return {"path": str(path), **b2, "sha256": run_meta.sha256_file(path), "kind": B2_SUMMARY}


# B2 never finished: B1's analysis does not wait for B2; H4 is not computable, exploratory and
# outside Holm; H2 and H3 stay confirmatory
B2_SUMMARY, B2_STATUS = "b2_summary", "b2_status"
H4_NOT_COMPUTABLE = ("not computable: B2 incomplete at the cutoff (deadline missed); exploratory, "
                     "outside Holm")  # fmt: skip
H4_STATUS_RULE = (
    "if a B2 run never finishes, so that "
    "scripts/b2_summary.py's full analysis cannot run, B1's analysis does not wait; H4 is "
    "exploratory and not computable, outside Holm; H2 and H3 stay confirmatory; read from B2's "
    "final status record (b2_summary.py --status-only) that shows a missing or incomplete run"
)
# B2's runs failed their run checks, none missing or incomplete: the failed runs are treated like
# unfinished runs
H4_NOT_COMPUTABLE_FAILED = (
    "not computable: B2 runs failed their run checks, treated like unfinished runs; exploratory, "
    "outside Holm"
)
H4_FAILED_RULE = (
    "a final B2 deadline record whose "
    "runs failed their run checks, with none missing or incomplete, is read with --b2-status; the "
    "failed runs are treated like unfinished runs, so H4 is not computable, exploratory and "
    "outside Holm, and they are listed (failed_runs)"
)


# B2's full analysis stopped on a check only it makes: B1's analysis proceeds on the deadline
# record
H4_NOT_COMPUTABLE_FULL = ("not computable: B2's full analysis stopped ({message}); exploratory, "
                          "outside Holm")  # fmt: skip
H4_FULL_RULE = (
    "if scripts/b2_summary.py's full analysis stops on a check that only the full analysis makes "
    "(the eval sets' SHA-256 against the pool manifest, the tail's curve points, prediction files; "
    "anything the deadline record b2_status.json does not list), B1's analysis proceeds without a "
    "B2 summary, on the deadline record (--b2-status with the failure record --b2-failure), and H4 "
    "is not computable, exploratory and outside Holm"
)
FULL_FAILURE_KIND = "b2_full_failure"


def load_b2_failure(path, status_sha, allow_dirty=False):
    """b2_summary.py's b2_full_failure.json, checked: kind
    "b2_full_failure", a stop message, the run, the check and the time, a status_record whose
    SHA-256 is status_sha (the --b2-status file's), and a clean tree (a dirty or --allow-dirty
    failure record only with this run's --allow-dirty). The record carries the file's path and
    SHA-256."""
    try:
        rec = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        sys.exit(f"--b2-failure {path} cannot be read ({e})")
    if not isinstance(rec, dict) or rec.get("kind") != FULL_FAILURE_KIND:
        sys.exit(f"--b2-failure {path} is not b2_summary.py's failure record (kind "
                 f"{FULL_FAILURE_KIND!r})")  # fmt: skip
    for key in ("message", "run", "check", "written_at"):
        if not rec.get(key):
            sys.exit(f"--b2-failure {path} has no {key}")
    got = (rec.get("status_record") or {}).get("sha256")
    if got != status_sha:
        sys.exit(f"--b2-failure {path} was written with the deadline record of SHA-256 {got}, not "
                 f"the --b2-status file's {status_sha}: give the failure record of that record")  # fmt: skip
    git = rec.get("git") or {}
    if (git.get("dirty") or git.get("allow_dirty")) and not allow_dirty:
        sys.exit(f"--b2-failure {path} was written from a tree with uncommitted changes or with "
                 "--allow-dirty (git.dirty, git.allow_dirty); --allow-dirty here to read it anyway "
                 "(recorded)")  # fmt: skip
    return {"path": str(path), "sha256": run_meta.sha256_file(path),
            **{k: rec.get(k) for k in ("message", "run", "check", "detail", "written_at", "git",
                                       "status_record")}}  # fmt: skip


def load_b2_status(path, spec, allow_dirty=False, failure=None):
    """B2's status record (b2_summary.py --status-only's b2_status.json) in place of its summary,
    when B2 never finished, or when B2's runs failed their run checks: accepted only when it passes the checks the summary
    shares (_b2_common), is final (deadline_final, and "final" true), and shows B2 not complete (a
    missing or incomplete registered run) or a run that failed its run checks
    (deadline.failed_checks, each with its reason in the record's runs), deadline not met. A
    record of a complete B2 with every check passed (every run present and finished; a late run
    included) is refused: then b2_summary.py's full analysis runs and its summary is required.
    The failed runs are listed (failed_runs: run, reason) whatever else the record holds.

    failure: --b2-failure's path: b2_summary.py's full
    analysis stopped on a check only it makes; then a record of a complete B2 with every check
    passed is accepted when the failure record names this record's SHA-256 (load_b2_failure), H4
    is not computable (H4_NOT_COMPUTABLE_FULL) and the record carries "full_failure"; a record of
    missing, incomplete or failed runs is refused with it (the full analysis stops before any such
    check, or writes its summary without H4)."""
    raw = Path(path).read_bytes()
    try:
        rec = json.loads(raw)
    except ValueError as e:
        sys.exit(f"{path} cannot be read ({e})")
    _b2_common(path, rec, allow_dirty)
    dl = rec["deadline"]
    if rec.get("final") is not True or not deadline_final(dl, rec.get("written_at")):
        sys.exit(f"{path} is not final (written {rec.get('written_at')}, before the cutoff with a "
                 "run not yet finished): rerun b2_summary.py --status-only at or after the cutoff")  # fmt: skip
    unfinished = bool(dl.get("missing") or dl.get("incomplete"))
    sha = hashlib.sha256(raw).hexdigest()
    if failure is not None:  # B2's full analysis stopped on a check only it makes
        if unfinished or dl.get("failed_checks"):
            sys.exit(f"--b2-failure with {path}, which shows missing, incomplete or failed runs: "
                     "b2_summary.py's full analysis stops before a check only it makes (or writes "
                     "its summary without H4); read the record with --b2-status alone")  # fmt: skip
        full = load_b2_failure(failure, sha, allow_dirty)
        return {"path": str(path), "sha256": sha, "kind": B2_STATUS, "git": rec.get("git"),
                "written_at": rec["written_at"], "deadline": dl, "h4": None,
                "rule": H4_FULL_RULE, "role": H4_NOT_COMPUTABLE_FULL.format(message=full["message"]),
                "failed_runs": [], "full_failure": full}  # fmt: skip
    if not (unfinished or dl.get("failed_checks")):
        sys.exit(f"{path} shows B2 complete with every run check passed (no missing, incomplete or "
                 "failed run): scripts/b2_summary.py's full analysis can run, and its summary is "
                 "required (--b2-summary); if that analysis stopped on a check only it makes, add "
                 "its failure record (--b2-failure b2_full_failure.json)")  # fmt: skip
    if dl.get("confirmatory") is not False:
        sys.exit(f"{path}: deadline.confirmatory {dl.get('confirmatory')!r} with missing, "
                 "incomplete or failed runs")  # fmt: skip
    why = {r.get("run"): r.get("failed") for r in rec.get("runs") or [] if r.get("failed")}
    if lack := [r for r in dl.get("failed_checks") or [] if not why.get(r)]:
        sys.exit(f"{path}: deadline.failed_checks names {', '.join(lack)} without its reason in "
                 "the record's runs (b2_summary.py --status-only writes both)")  # fmt: skip
    failed = [{"run": r, "why": why[r]} for r in dl.get("failed_checks") or []]
    role, rule = ((H4_NOT_COMPUTABLE, H4_STATUS_RULE) if unfinished
                  else (H4_NOT_COMPUTABLE_FAILED, H4_FAILED_RULE))  # fmt: skip
    return {"path": str(path), "sha256": sha, "kind": B2_STATUS,
            "git": rec.get("git"), "written_at": rec["written_at"], "deadline": dl,
            "h4": None, "rule": rule, "role": role, "failed_runs": failed}  # fmt: skip


def b2_sensitivity_h4(b2, key=SENS_UNSTABLE):
    """(B2's H4 record for a sensitivity analysis, which record it is). b2_summary.py recomputes H4
    without its unstable rep and acc runs (key sensitivity_excluding_unstable, the instability
    rule), and, with --collapse-ref, without its collapsed ones (sensitivity_excluding_collapsed,
    (a)) and without both (sensitivity_excluding_unstable_or_collapsed, (b)): <key>.h4. With no
    such rep or acc run, its main H4 is that analysis; if every B2 pair lost an arm, H4 has no
    sensitivity value (None). With B2's status record in place of its summary (--b2-status), H4 is
    not computable in any analysis."""
    if b2.get("kind") == B2_STATUS:  # the record's role: unfinished or failed runs
        return None, b2.get("role") or H4_NOT_COMPUTABLE
    sens = b2.get(key, {})
    if sens.get("h4"):
        return {**b2["h4"], **sens["h4"]}, f"b2_summary {key}.h4"
    if not [r for r in sens.get("excluded_runs", []) if r.split("/")[-2] in ("rep", "acc")]:
        return b2["h4"], f"b2_summary h4 (no {SENS_WORDS[key]} rep or acc run in B2)"
    which = "" if key == SENS_UNSTABLE else f" ({key})"
    return None, ("not computed: every B2 pair lost its rep or acc arm in b2_summary's "
                  f"sensitivity analysis{which}")  # fmt: skip


def check_b2_collapse(b2, ref, path):
    """With --collapse-ref, H4's sensitivity analyses (a) and (b) come from B2's summary, so it must
    hold the collapse block (b2_summary.py --collapse-ref) under the registered band and first
    step, and every set it used must have the same SHA-256, task count and R0 in this reference
    (a set this reference lacks is not compared)."""
    col = b2.get("collapse")
    if col is None:
        sys.exit(f"{path} has no collapse block: rerun scripts/b2_summary.py with --collapse-ref; "
                 "prior_summary.py's --collapse-ref reads H4's "
                 "sensitivity analyses (a) and (b) from it")  # fmt: skip
    if (col.get("band"), col.get("first_step")) != (collapse_ref.COLLAPSE_BAND,
                                                    collapse_ref.COLLAPSE_FIRST_STEP):  # fmt: skip
        sys.exit(f"{path}: the collapse block's band {col.get('band')} and first step "
                 f"{col.get('first_step')} are not the registered ones")  # fmt: skip
    for name, s in (col.get("sets_used") or {}).items():
        mine = ref["sets"].get(name)
        if mine is None:
            continue
        # R0 to a relative 1e-12: a reference built on another machine from the same bytes may
        # sum tau^2 in another order
        if (any(mine[k] != s[k] for k in ("sha256", "n_tasks"))
                or abs(mine["R0"] - s["R0"]) > 1e-12 * abs(mine["R0"])):  # fmt: skip
            sys.exit(f"{path}: B2's collapse reference has another {name} (SHA-256, n_tasks or R0) "
                     "than --collapse-ref")  # fmt: skip


# H3's coverage rule re-applied in the sensitivity analyses; H2's power rule not re-evaluated
H3_SENS_COVERAGE = (
    "not computable (coverage): H3's coverage rule (at least 90% of the design pairs and at least "
    "50% of the pairs in every K, counted on the pairs in H3's fit), re-applied in this "
    "sensitivity analysis, falls short; H3 is not tested here and is not in this analysis' Holm"
)
SENS_COVERAGE_REAPPLIED = (
    "H3's coverage rule is re-applied in sensitivity analyses (a) and (b) and, for consistency, in rule "
    "1.4's, on the pairs in this analysis' H3 fit (the pairs it keeps whose singleton {j} keeps a "
    "run, the joint bootstrap's fit) over the design's pairs, overall and per K; short of it, H3 "
    "is not computable (coverage) in this analysis"
)
SENS_H2_POWER = (
    "not re-evaluated: H2's confirmatory status is fixed once, before the data, from ci.csv (the "
    "power rule), with the main analysis' realised-near-set recomputation; this analysis keeps the "
    "main analysis' H2 status"
)


def sensitivity_h3_coverage(results, keep, singles, lost, need_single, cov):
    """H3's coverage rule in one sensitivity analysis: the pairs this analysis keeps whose singleton {j} keeps a run (with the singleton
    family term; every kept pair otherwise), counted per K over the design's pairs (cov, the main
    analysis' coverage record, gives the totals per K)."""
    js = {x["j"] for x in singles}
    by_K = {k: {"in_h3": 0, "total": v["total"]} for k, v in cov["by_K"].items()}
    for i in keep:
        f = results[i]["features"]
        if not need_single or (f["j"] in js and f["j"] not in lost):
            by_K[str(len(f["S"]))]["in_h3"] += 1
    for v in by_K.values():
        v["share_in_h3"] = v["in_h3"] / v["total"]
    rule = coverage_rule({k: {"analysed": v["in_h3"], "total": v["total"]}
                          for k, v in by_K.items()})  # fmt: skip
    return {**rule, "n_design_pairs": cov["n_design_pairs"],
            "n_in_h3": sum(v["in_h3"] for v in by_K.values()), "by_K": by_K,
            "counted_on": "the pairs in this analysis' H3 fit (kept pairs whose singleton {j} "
            "keeps a run)", "reapplied": SENS_COVERAGE_REAPPLIED, "h2_power_rule": SENS_H2_POWER}  # fmt: skip


def sensitivity_block(key, removed, *, results, inputs, features, near, singles, seeds, spec,
                      args, J, st, b2, demote, need_single, cov=None):  # fmt: skip
    """One sensitivity analysis by the instability rule's mechanics: removed, [(prior name, seed)],
    leave the analysis (each prior keeps its other seeds, drawn as their own seed group:
    joint_bootstrap's drop_runs), and so does any pair left without a run in one of its two
    priors. key names the analysis: SENS_UNSTABLE (the unstable runs), SENS_COLLAPSED ((a): the
    collapsed runs) or SENS_UNION ((b): both), whose blocks also carry excluded_pairs_by_K. H4 is
    B2's analysis of the same key (b2_sensitivity_h4), and B2's removed runs are listed
    (b2_excluded_runs). With nothing removed and B2's H4 changed, B1's part is the main analysis.

    A singleton {j} that loses runs does not remove its pair: only H3's
    singleton-offset fit needs {j}, so the pair stays in H2 and O2 (in the joint bootstrap and in
    every seed's statistics) and leaves H3's fit only, for the seeds {j} lost (all of them when {j}
    has no run left: excluded_from_h3_only)."""
    gone = {}
    for prior, s in removed:
        gone.setdefault(prior, set()).add(s)
    keep = [i for i, r in enumerate(results)
            if all(len(gone.get(p, ())) < len(seeds) for p in r["runs"].values())]  # fmt: skip
    # singletons with no run left: their pairs leave H3's offset fit only
    lost = ({x["j"] for x in singles if len(gone.get(x["j"], ())) >= len(seeds)}
            if need_single else set())  # fmt: skip
    sens = {
        "rule": SENS_RULES[key],
        "excluded_runs": [f"{p}/seed{s}" for p, s in sorted(removed)],
        "excluded_pairs": [["+".join(results[i]["features"]["S"]),
                            results[i]["features"]["j"]]
                           for i in range(len(results)) if i not in keep],
        "excluded_from_h3_only": [["+".join(results[i]["features"]["S"]),
                                   results[i]["features"]["j"]]
                                  for i in keep if results[i]["features"]["j"] in lost],
    }  # fmt: skip
    if key != SENS_UNSTABLE:  # (a) and (b): the excluded pairs by K = |S|
        sens["excluded_pairs_by_K"] = collapse_ref.excluded_pairs_by_K(
            [(len(r["features"]["S"]), ["+".join(r["features"]["S"]), r["features"]["j"]],
              i not in keep) for i, r in enumerate(results)])  # fmt: skip
    # H3's coverage rule re-applied here; H2's status is the main analysis' (demote["h2"] passes
    # through unchanged)
    if spec and "h3" in spec and cov is not None:
        sens["h3_coverage"] = sensitivity_h3_coverage(results, keep, singles, lost, need_single,
                                                      cov)  # fmt: skip
        if not sens["h3_coverage"]["meets"]:
            demote = {**(demote or {}), "h3_not_computable": H3_SENS_COVERAGE}
    # B2's own sensitivity analysis of the same key feeds H4 here
    b2_sens = b2_sensitivity_h4(b2, key) if b2 is not None else None
    # (a status record's H4 is None both ways: nothing changes)
    b2_changes = b2_sens is not None and b2_sens[0] is not b2["h4"]
    if b2 is not None:  # B2's removed runs: b2_summary.py's analysis of the same key
        sens["b2_h4_record"] = b2_sens[1]
        sens["b2_excluded_runs"] = list((b2.get(key) or {}).get("excluded_runs") or [])
    J2, st2 = None, None
    if removed and keep:
        js = {inputs[i]["j"] for i in keep}
        kept_singles = [s for s in singles if s["j"] in js and s["j"] not in lost]
        J2 = prior_exp.joint_bootstrap([inputs[i] for i in keep], seeds,
                                       n_boot=args.n_boot, seed=args.seed,
                                       seed_mode=args.seed_mode, drop_runs=removed,
                                       singletons=kept_singles)  # fmt: skip
        sens["joint"] = _cis(J2)
        if st is not None:  # each seed without the pairs that lost that seed's run
            # every pair and singleton enter each seed's call (the task draws of the main
            # analysis); active names the pairs this analysis keeps
            st2 = seed_t_analysis(spec, inputs, singles, features, near, seeds, args.n_boot,
                                  args.seed, dropped=gone, active=keep)  # fmt: skip
    elif b2_changes and not removed:
        J2, st2 = J, st  # nothing removed in B1: B1's part of the sensitivity is the main one
    if spec and J2 is not None:
        sens["confirmatory"] = confirmatory(spec, J2, [features[i] for i in keep],
                                            None if near is None else
                                            [near[i] for i in keep], args, b2, b2_sens,
                                            main=False, demote=demote, seed_t=st2)  # fmt: skip
    return sens


def collapse_block(used, ref, ref_path, stability):
    """The collapse diagnostic of every used run: its collapsed points on its own family sets
    (fam_<k> for each family k of its prior; a point at step >= 27,500 with |R_net - R0| <= 0.01
    R0), and for a collapsed run its tail-3 ratio on each own set (at the prior's tail steps, else
    its last three curve steps up to steps_done) and the instability flag. Returns (the collapse block, [(prior name, seed)] of the
    collapsed runs)."""
    flag = {s["run"]: s["unstable"] for s in stability}
    records, names, collapsed = [], set(), []
    for pr in used:
        own = [f"fam_{k}" for k in pr.prior]
        names.update(own)
        for rd, _, summ, _ in pr.runs:
            name = f"{'+'.join(pr.prior)}/{rd.name}"
            try:
                pts = collapse_ref.collapsed_points(rd, own, ref)
            except ValueError as e:
                sys.exit(f"collapse diagnostic: {e}")
            tail = (collapse_ref.tail_ratio(rd, own, steps=pr.tail, steps_done=summ["steps_done"])
                    if pts else None)  # fmt: skip
            records.append(collapse_ref.run_record(name, list(pr.prior), len(pr.prior),
                                                   int(rd.name[4:]), pts, tail, flag[name]))  # fmt: skip
            if pts:
                collapsed.append(("+".join(pr.prior), int(rd.name[4:])))
    block = collapse_ref.summarize(records, collapse_ref.reference_record(ref_path), ref, names)
    return block, collapsed


def _fit(J, features, f, kind, n_boot, seed):
    """A registered fit with its family term, the other family terms as sensitivity analyses, and
    the cluster bootstrap by j on the primary outcome."""
    term = f["family_term"]
    fit = prior_exp.family_term_fit(J, features, f["outcome"], f["covariates"], term, kind=kind)
    sens = {}
    for other in prior_exp.FAMILY_TERMS:
        if other == term or (other == "singleton" and not f["outcome"].startswith("Qj.G_Pp")):
            continue
        if other == "singleton" and not J.get("singletons"):
            continue
        sens[other] = prior_exp.family_term_fit(J, features, f["outcome"], f["covariates"], other,
                                                kind=kind)  # fmt: skip
    if term == "singleton":
        pts, _ = prior_exp.singleton_offset_draws(J, f["outcome"], kind)
    else:
        pts, _ = prior_exp.outcome_draws(J, f["outcome"], kind)
    rows = [{**x, f["outcome"]: v} for x, v in zip(features, pts, strict=True)]
    cov = list(f["covariates"])
    if term == "fixed_effect":
        rows, names, _ = prior_exp.family_dummies(rows)
        cov += names
    cl = prior_exp.cluster_regression(rows, f["outcome"], cov, cluster="j", n_boot=n_boot,
                                      seed=seed)  # fmt: skip
    return fit, sens, cl


H3_NOT_COMPUTABLE = ("exploratory: H3's singleton-offset fit is not computable (no analysed pair "
                     "has its singleton prior's runs); not in the Holm family")  # fmt: skip
# H4's point (the mean of the per-seed r_s) and the pooled r (descriptive)
H4_POINT_ROLE = ("H4's registered estimate: the mean of the per-seed r_s, the point of its "
                 "seed-replicate t")  # fmt: skip
H4_R_ROLE = ("the pooled r (ratio of the seed-averaged sums over B2's pairs), a descriptive "
             "estimate; not H4's registered point")  # fmt: skip

H2_DEMOTED = (
    "exploratory: item 11's power rule recorded H2 "
    "as exploratory before any B1 data; reported in full, not in the Holm family"
)


def confirmatory(spec, J, features, near, args, b2=None, h4_record=None, main=True,
                 demote=None, seed_t=None):  # fmt: skip
    """The registered tests from the analysis spec (check_spec lists its keys). h4_record: (B2's
    H4 record, its name) in place of b2["h4"] (a sensitivity analysis). An H2 with
    h2.confirmatory false (H2's power rule) is computed in full and left out of Holm. A
    rank-deficient H3 fit is not identified: the main analysis stops (main=True); a sensitivity
    analysis (main=False) reports H3 as not identified and leaves it out of Holm.
    demote: {"h2": role, "h3": role} from the coverage rule for an incomplete B1: a hypothesis
    named there is computed in full with that role and left out of Holm; an H3 demoted so whose
    fit is not identified is reported as not identified, not a stop.
    seed_t: seed_t_analysis' output, given when the spec's inference is "seed_t": each
    hypothesis' p (the one Holm reads) is then its seed-replicate t's, under "seed_t", and the
    joint bootstrap's p stays beside it as p_bootstrap (descriptive); without it the joint
    bootstrap's tests decide (inference PRE_SEED_T)."""
    kind = spec["ci"]
    inference = SEED_T if spec.get("inference") == SEED_T else PRE_SEED_T
    if inference == SEED_T and seed_t is None:
        raise ValueError("the spec's inference 'seed_t' needs seed_t_analysis' output")
    out, pvals = {"ci": kind, "inference": inference}, {}
    if inference == SEED_T:
        out["seed_t"] = {k: v for k, v in seed_t.items() if k not in ("h2", "h3")}
    demote = demote or {}
    if "h2" in spec:
        h2 = spec["h2"]
        role = {"confirmatory": h2["confirmatory"] and not demote.get("h2")}
        if not h2["confirmatory"]:
            role["role"] = H2_DEMOTED
        elif demote.get("h2"):
            role["role"] = demote["h2"]
    if "h2" in spec and not any(near):
        out["h2"] = {"near_pairs": [], "margin": h2["margin"], "combine": h2["combine"],
                     "by_measure": {}, "p": 1.0, **role, "inference": inference,
                     "note": "no near pair in the analysis set: H2 is not tested (p = 1)"}  # fmt: skip
        if role["confirmatory"]:
            pvals["H2"] = 1.0
    elif "h2" in spec:
        by = {m: prior_exp.pooled_tost(J, f"{m}.gap", near, h2["margin"], kind=kind)
              for m in h2["measures"]}  # fmt: skip
        p_boot = max(r["p"] for r in by.values())  # the IUT (check_spec: combine "iut")
        p = seed_t["h2"]["p"] if inference == SEED_T else p_boot
        if role["confirmatory"]:
            pvals["H2"] = p
        out["h2"] = {"near_pairs": [["+".join(o["S"]), o["j"]] for o, n in zip(J["pairs"], near)
                                    if n],
                     "near_rule": f"dB_Pp_hi < {NEAR_MAX} R_Pp_fPp (B0 ci.csv)",
                     "margin": h2["margin"], "combine": h2["combine"], "by_measure": by,
                     "p": p, **role, "inference": inference,
                     "sign_reading": prior_exp.h2_sign_reading(J, features, near, h2["measures"],
                                                               kind=kind)}  # fmt: skip
        if inference == SEED_T:
            out["h2"].update(seed_t=seed_t["h2"], p_bootstrap=p_boot,
                             by_measure_role="the joint bootstrap's TOST per measure "
                             "(descriptive; the deciding TOST is seed_t.by_measure)")  # fmt: skip
    if "h3" in spec:
        h3 = spec["h3"]
        h3_conf = not demote.get("h3")  # the coverage rule for an incomplete B1
        # the singleton offset uses the pairs whose singleton {j} has runs; a pair without them
        # stays in H2 and O2
        Jh, fh = (_with_singletons(J, features)[:2] if h3.get("family_term") == "singleton"
                  else (J, features))  # fmt: skip
    if "h3" in spec and demote.get("h3_not_computable"):
        # a sensitivity analysis short of H3's coverage rule: H3 not computable there, no fit,
        # not in its Holm
        out["h3"] = {**{k: h3[k] for k in ("outcome", "covariates", "coefficient", "side",
                                           "family_term")},
                     "fit": None, "p": None, "computed": False, "confirmatory": False,
                     "singletons": [s["j"] for s in J.get("singletons", [])],
                     "n_pairs": len(Jh["pairs"]), "n_pairs_analysed": len(J["pairs"]),
                     "inference": inference, "role": demote["h3_not_computable"],
                     "note": "not computable (coverage) in this sensitivity analysis: H3's coverage "
                     "rule re-applied here falls short; left out of its Holm"}  # fmt: skip
    elif "h3" in spec and not Jh["pairs"]:
        out["h3"] = {**{k: h3[k] for k in ("outcome", "covariates", "coefficient", "side",
                                           "family_term")},
                     "fit": None, "p": None, "computed": False, "confirmatory": False,
                     "singletons": [], "inference": inference,
                     "role": demote.get("h3") or H3_NOT_COMPUTABLE,
                     "note": "no analysed pair has its singleton prior's runs: H3's "
                     "singleton-offset fit is not computable; left out of Holm"}  # fmt: skip
    elif "h3" in spec:
        fit, sens, cl = _fit(Jh, fh, h3, kind, args.n_boot, args.seed)
        if fit["rank_deficient"] and main and h3_conf:
            sys.exit(f"h3: the registered fit is not identified on this design (rank "
                     f"{fit['rank']} of {fit['n_params']} for the intercept and "
                     f"{h3['covariates']}, family term {h3['family_term']!r}); a change needs a "
                     "dated deviation")  # fmt: skip
        p_boot = fit[f"p_{h3['side']}"][h3["coefficient"]]
        st3 = seed_t["h3"] if inference == SEED_T else None
        ident = not fit["rank_deficient"] and (st3 is None or bool(st3["identified"]))
        p = st3["p"] if st3 is not None else p_boot
        if ident and h3_conf:
            pvals["H3"] = p
        out["h3"] = {**{k: h3[k] for k in ("outcome", "covariates", "coefficient", "side",
                                           "family_term")},
                     "fit": fit, "p": p, "cluster": cl, "sensitivity": sens,
                     "singletons": [s["j"] for s in J.get("singletons", [])],
                     "n_pairs": len(Jh["pairs"]), "n_pairs_analysed": len(J["pairs"]),
                     "confirmatory": h3_conf and ident, "inference": inference}  # fmt: skip
        if st3 is not None:
            out["h3"].update(seed_t=st3, p_bootstrap=p_boot)
        if not h3_conf:
            out["h3"]["role"] = demote["h3"]
        if fit["rank_deficient"]:
            where = "the analysed pairs" if main else "this sensitivity analysis"
            out["h3"]["note"] = (f"not identified in {where} (rank {fit['rank']} of "
                                 f"{fit['n_params']}): left out of its Holm")  # fmt: skip
        elif not ident:
            out["h3"]["note"] = ("the seed-replicate t is not identified in this sensitivity "
                                 "analysis (a seed's fit is rank deficient or fewer than two "
                                 "seeds have one): left out of its Holm")  # fmt: skip
    if spec.get("estimates"):
        out["estimates"] = {}
        for e in spec["estimates"]:
            Je, fe = (_with_singletons(J, features)[:2] if e.get("family_term") == "singleton"
                      else (J, features))  # fmt: skip
            fit, sens, cl = _fit(Je, fe, e, kind, args.n_boot, args.seed)
            out["estimates"][e["name"]] = {
                **{k: e[k] for k in ("outcome", "covariates", "family_term")},
                "role": "registered estimate with CIs, not a test",
                "fit": fit, "cluster": cl, "sensitivity": sens}  # fmt: skip
    contrasts = []
    for c in spec.get("contrasts", []):
        try:
            r = prior_exp.pair_contrast(J, (c["a"]["S"], c["a"]["j"]), (c["b"]["S"], c["b"]["j"]),
                                        c["outcome"], kind=kind)  # fmt: skip
        except ValueError as e:
            sys.exit(f"analysis spec: contrast {c['name']!r}: {e}")
        contrasts.append({"name": c["name"], "role": "named contrast; not in the Holm family", **r})
    out["contrasts"] = contrasts
    h4 = spec.get("h4", {})
    if h4.get("source") == "b2_summary" and (b2 or {}).get("kind") == B2_STATUS:
        # B2 never finished: H4 is not computable, exploratory, outside Holm; Holm runs over H2
        # and H3
        out["h4"] = {"source": b2["path"], "record": "b2_status (scripts/b2_summary.py "
                     "--status-only)", "computed": False, "confirmatory": False,
                     "role": b2.get("role") or H4_NOT_COMPUTABLE,
                     "rule": b2.get("rule") or H4_STATUS_RULE,
                     # B2 runs that failed their run checks, with their reasons
                     "failed_runs": b2.get("failed_runs") or [],
                     "deadline": b2["deadline"]}  # fmt: skip
        if b2.get("full_failure"):  # B2's full analysis stopped on a check only it makes
            out["h4"]["full_failure"] = b2["full_failure"]
    elif h4.get("source") == "b2_summary":
        rec, which = h4_record or (b2["h4"], "b2_summary h4")
        if rec is None:
            out["h4"] = {"source": b2["path"], "record": which, "confirmatory": False,
                         "deadline": b2["deadline"]}  # fmt: skip
        else:
            p_boot = rec["p_by_kind"][kind]
            st4 = rec.get("seed_t") if inference == SEED_T else None
            if inference == SEED_T and st4 is None:
                sys.exit(f"{b2['path']}: {which} has no seed_t (the seed-replicate t)")
            p = st4["p"] if st4 is not None else p_boot
            out["h4"] = {"source": b2["path"], "record": which,
                         "confirmatory": bool(rec["confirmatory"]), "role": rec["role"],
                         "r": rec["r"], "ci": rec["ci_by_kind"][kind],
                         "p": p, "inference": inference,
                         "null": rec["null"], "n_pairs": rec["n_pairs"],
                         "deadline": b2["deadline"],
                         "resampling": "B2's own joint bootstrap (scripts/b2_summary.py), not B1's "
                         "resamples; Holm uses each hypothesis' marginal p-value"}  # fmt: skip
            if st4 is not None:
                out["h4"].update(seed_t=st4, p_bootstrap=p_boot,
                                 ci_role="the joint bootstrap's interval of the pooled r "
                                 "(descriptive)",
                                 point=st4.get("point"), point_role=H4_POINT_ROLE,
                                 r_role=H4_R_ROLE)  # fmt: skip
            if rec["confirmatory"] and p is not None:
                pvals["H4"] = p
    elif h4.get("confirmatory"):
        if "p" in h4:
            pvals["H4"] = float(h4["p"])
        else:
            out["holm"] = None
            out["holm_note"] = "H4 is confirmatory: Holm waits for its p-value from B2 (h4.p)"
            return out
    out["holm"] = stats.holm(pvals)
    return out


# A registered analysis only from a clean tree: the analysis (git.dirty and allow_dirty false) and the B2 summary or status record it read
CLEAN_PART = ("a clean tree: the analysis and the B2 summary (or status record) written without "
              "uncommitted changes and without --allow-dirty")  # fmt: skip
TESTING_DIRTY_OK_NOTE = (
    "--testing-dirty-ok was given: the clean-tree part is counted as present for a test on a dirty "
    "working tree (a test device; never in a registered command)"
)
NAMED_SKIPPED_NOTE = (
    "the named descriptive contrast (item 4) is not computed because its pair(s) {pairs} were "
    "skipped as incomplete; the coverage rule runs the registered analysis on the complete pairs "
    "at or after the stated time, and the contrast is descriptive, outside Holm, so its part "
    "counts as present"
)


def clean_tree(summary):
    """Whether the analysis and the B2 input it read come from clean trees (CLEAN_PART): git.dirty
    and git.allow_dirty both false in prior_summary.json and in the B2 summary or status record
    (b2_input.git; no B2 input: nothing to check), or --testing-dirty-ok (recorded)."""
    if summary.get("testing_dirty_ok") is True:
        return True
    g = summary.get("git") or {}
    if g.get("dirty") is not False or g.get("allow_dirty") is not False:
        return False
    b2 = summary.get("b2_input")
    if b2 is not None:
        bg = b2.get("git") or {}
        if bg.get("dirty") is not False or bg.get("allow_dirty") is not False:
            return False
        if "full_failure" in b2:  # the failure record's tree
            fg = (b2["full_failure"] or {}).get("git") or {}
            if fg.get("dirty") is not False or fg.get("allow_dirty") is not False:
                return False
    return True


def named_part(summary):
    """(present, note) of the named descriptive contrast's part: computed, or not computed only
    because its pairs were skipped as incomplete under the coverage rule, with B1 incomplete and
    the analysis at or after the stated time."""
    nc = (summary.get("descriptive") or {}).get("named_contrast") or {}
    if nc.get("status") == "computed":
        return True, None
    cov = summary.get("coverage") or {}
    skipped = nc.get("skipped_incomplete")
    if (skipped and cov.get("complete") is False
            and cov.get("at_or_after_stated_time") is True):  # fmt: skip
        pairs = "; ".join(f"{S} + {j}" for S, j in skipped)
        return True, NAMED_SKIPPED_NOTE.format(pairs=pairs)
    return False, None


def registered_complete(spec, summary):
    """Which registered parts the output holds, and which are missing. notes explains a part
    counted as present by a special rule (the named contrast skipped under the coverage rule;
    --testing-dirty-ok)."""
    c = summary.get("confirmatory") or {}
    no = summary.get("network_outcome") or {}
    named_ok, named_note = named_part(summary)
    parts = {
        "H2 TOST per measure (Pp, Qj, S), IUT": "h2" in c and c["h2"].get("combine") == "iut"
        and (not c["h2"]["near_pairs"] or set(H2_MEASURES) <= set(c["h2"]["by_measure"])),
        "H2's status under item 11's power rule (in Holm only if confirmatory)": isinstance(
            c.get("h2", {}).get("confirmatory"), bool) and (c["h2"]["confirmatory"]
            == ("H2" in (c.get("holm") or {}))),
        "H2 sign reading on single-twin near pairs (item 21)": "sign_reading" in c.get("h2", {})
        or ("h2" in c and not c["h2"]["near_pairs"]),
        "H3 regression with the singleton offset, joint bootstrap": "h3" in c
        and c["h3"]["family_term"] == "singleton",
        "H3 family fixed effect (sensitivity)": "fixed_effect" in c.get("h3", {}).get(
            "sensitivity", {}),
        "H4 from B2's runs (b2_summary.py)": "h4" in c and "source" in c["h4"],
        "Holm over {H2, H3} plus H4 when confirmatory": c.get("holm") is not None,
        "H3 is the registered statement (Qj.G_Pp_over_unit on the registered covariates, b_K > 0)":
        "h3" in c and all(c["h3"].get(k) == v for k, v in REGISTERED_H3.items()),
        "O2 regression (gap(S)/unit) on the registered covariates, registered estimate": any(
            all(e.get(k) == v for k, v in REGISTERED_O2.items())
            for e in c.get("estimates", {}).values()),
        "named descriptive contrast (item 4)": named_ok,
        "sensitivity analysis without unstable runs": "sensitivity_excluding_unstable" in summary,
        "H2 power rule record (item 11, --h2-power)": "h2_power" in summary,
        "seed rule from the seed-correlation check (item 13, --f12)": "seed_rule" in summary,
        # the registered network outcome, resamples, seeds and spec file
        "network outcome tail3 at steps 105,000, 107,500, 109,375 with final_on_curve":
        no.get("kind") == "tail3"
        and (no.get("spec") or {}).get("kind") == "tail3"
        and (no.get("spec") or {}).get("final_on_curve") is True
        and list(no.get("steps") or []) == list(REGISTERED_TAIL_STEPS),
        "2,000 bootstrap resamples": summary.get("n_boot") == REGISTERED_N_BOOT,
        SEEDS_PART: list(summary.get("seeds") or []) == list(REGISTERED_SEEDS),
        # matching any --committed-spec is not enough (--analysis X --committed-spec X would
        # match); the file must be configs/b1/analysis_spec.json, tracked and unmodified, and
        # equal to --analysis
        "the analysis spec is configs/b1/analysis_spec.json, tracked and unmodified (SHA-256)":
        (summary.get("analysis_spec") or {}).get("matches_committed") is True
        and (summary.get("analysis_spec") or {}).get("registered") is True,
        # the coverage rule: a partial design is not the whole registered analysis
        COVERAGE_PART: (summary.get("coverage") or {}).get("complete") is True,
        # the seed-replicate t decides
        SEED_T_PART: seed_t_registered(c),
        # --collapse-ref: the collapse diagnostic and sensitivity analyses (a), (b)
        COLLAPSE_PART: bool(((summary.get("collapse") or {}).get("reference") or {}).get("sha256"))
        and SENS_COLLAPSED in summary and SENS_UNION in summary,
        # a clean tree
        CLEAN_PART: clean_tree(summary),
    }  # fmt: skip
    missing = [k for k, v in parts.items() if not v]
    ok, reading = registered_reading(missing, summary.get("coverage"))
    notes = [n for n in (named_note,) if n]
    if summary.get("testing_dirty_ok") is True:
        notes.append(TESTING_DIRTY_OK_NOTE)
    return {"parts": parts, "missing": missing, "registered_analysis": ok, "reading": reading,
            "notes": notes}  # fmt: skip


def seed_t_registered(c):
    """Whether the confirmatory block tests H2, H3 and H4 by the seed-replicate t: inference
    "seed_t", each tested hypothesis with a seed_t block whose p is the hypothesis' p and the one
    Holm read, on its registered df: H2 and H3 on B1's seeds, len(REGISTERED_SEEDS) - 1 = 3 df, H4
    on B2's, len(B2_REGISTERED_SEEDS) - 1 = 2 df. An H2 without a near pair is not tested (p = 1)
    and an H4 without a B2 record is not either, so neither needs one. A block decided by the
    joint bootstrap (inference PRE_SEED_T) fails."""
    if c.get("inference") != SEED_T:
        return False
    df_b1, df_b2 = len(REGISTERED_SEEDS) - 1, len(B2_REGISTERED_SEEDS) - 1
    holm = c.get("holm") or {}
    for key, name in (("h2", "H2"), ("h3", "H3"), ("h4", "H4")):
        blk = c.get(key)
        if blk is None or (key == "h2" and not blk.get("near_pairs")) or (
                key == "h4" and "r" not in blk):  # fmt: skip
            continue
        df = df_b2 if key == "h4" else df_b1
        st = blk.get("seed_t") or {}
        if st.get("df") != df or st.get("p") is None or blk.get("p") != st["p"]:
            return False
        if name in holm and holm[name]["p"] != st["p"]:
            return False
    return True


def registered_reading(missing, coverage, study=None):
    """(registered, reading) under the coverage rule: the registered analysis is the run
    with no registered part missing (every design pair analysed), or, with B1 incomplete, the run
    made at or after the stated time on the complete pairs, whose one missing part is
    COVERAGE_PART. An incomplete B1 analysed before the stated time is not it. study STUDY_S2:
    Study 2's coverage part (S2_COVERAGE_PART) and stated time."""
    if study == STUDY_S2:
        return _registered_reading_s2(missing, coverage)
    cov = coverage or {}
    if not missing:
        return True, "the registered analysis on every design pair (no registered part missing)"
    partial = cov.get("complete") is False
    if missing == [COVERAGE_PART] and partial and cov.get("at_or_after_stated_time") is True:
        return True, ("the registered analysis on the complete pairs: B1 incomplete at the stated "
                      "time; every other registered part is present")  # fmt: skip
    if partial and cov.get("at_or_after_stated_time") is False:
        return False, ("not the registered analysis: B1 incomplete before the stated time "
                       f"({STATED_TIME})")  # fmt: skip
    return False, f"not the registered analysis: missing {'; '.join(missing)}"


def _registered_reading_s2(missing, coverage):
    cov = coverage or {}
    if not missing:
        return True, "the registered analysis on every design pair (no registered part missing)"
    partial = cov.get("complete") is False
    if missing == [S2_COVERAGE_PART] and partial and cov.get("at_or_after_stated_time") is True:
        return True, ("the registered analysis on the complete pairs: Study 2 incomplete at the "
                      "stated time; every other registered part is present")  # fmt: skip
    if partial and cov.get("at_or_after_stated_time") is False:
        return False, ("not the registered analysis: Study 2 incomplete before the stated time "
                       f"({S2_STATED_TIME})")  # fmt: skip
    return False, f"not the registered analysis: missing {'; '.join(missing)}"


def seed_t_registered_s2(c):
    """Whether the confirmatory block tests H2 and H3 by the seed-replicate t on Study 2's 7 df
    (seeds 10 to 17), each hypothesis' p its seed-t's and the one Holm
    read, with no H4. An H2 without a near pair is not tested (p = 1) and needs none."""
    if c.get("inference") != SEED_T or "h4" in c:
        return False
    df = len(S2_REGISTERED_SEEDS) - 1
    holm = c.get("holm") or {}
    for key, name in (("h2", "H2"), ("h3", "H3")):
        blk = c.get(key)
        if blk is None or (key == "h2" and not blk.get("near_pairs")):
            continue
        st = blk.get("seed_t") or {}
        if st.get("df") != df or st.get("p") is None or blk.get("p") != st["p"]:
            return False
        if name in holm and holm[name]["p"] != st["p"]:
            return False
    return True


def registered_complete_s2(spec, summary):
    """Study 2's registered parts: H2's TOST (IUT over P', Q_j, S) confirmatory and in Holm, H3's
    registered statement with the singleton offset, Holm over {H2, H3} with no H4 and no B2 input,
    the collapse reading of each conclusion (line41_block), the instability rule's and the
    collapse sensitivity analyses, the tail-3 outcome at the registered steps, 2,000 resamples, seeds 10 to
    17, seed mode independent with ci corrected, the committed configs/s2/analysis_spec.json, the
    registered subset of B1's design, every design pair analysed (S2_COVERAGE_PART; the coverage
    rule with Study 2's stated time), the seed-replicate t on 7 df, and a clean tree. The
    registered analysis is the run with none missing, or an incomplete Study 2 at or after the
    stated time whose one missing part is S2_COVERAGE_PART (registered_reading)."""
    c = summary.get("confirmatory") or {}
    no = summary.get("network_outcome") or {}
    holm = c.get("holm")
    st = summary.get("study") or {}
    parts = {
        "H2 TOST per measure (Pp, Qj, S), IUT": "h2" in c and c["h2"].get("combine") == "iut"
        and (not c["h2"]["near_pairs"] or set(H2_MEASURES) <= set(c["h2"]["by_measure"])),
        S2_H2_PART: (c.get("h2") or {}).get("confirmatory") is True and "H2" in (holm or {}),
        "H3 regression with the singleton offset, joint bootstrap": "h3" in c
        and c["h3"]["family_term"] == "singleton",
        "H3 is the registered statement (Qj.G_Pp_over_unit on the registered covariates, b_K > 0)":
        "h3" in c and all(c["h3"].get(k) == v for k, v in REGISTERED_H3.items()),
        S2_HOLM_PART: holm is not None and set(holm) <= {"H2", "H3"} and "h4" not in c
        and "b2_input" not in summary,
        S2_LINE41_PART: bool((c.get("line41") or {}).get("by_hypothesis")),
        "sensitivity analysis without unstable runs": SENS_UNSTABLE in summary,
        COLLAPSE_PART: bool(((summary.get("collapse") or {}).get("reference") or {}).get("sha256"))
        and SENS_COLLAPSED in summary and SENS_UNION in summary,
        "network outcome tail3 at steps 105,000, 107,500, 109,375 with final_on_curve":
        no.get("kind") == "tail3"
        and (no.get("spec") or {}).get("kind") == "tail3"
        and (no.get("spec") or {}).get("final_on_curve") is True
        and list(no.get("steps") or []) == list(REGISTERED_TAIL_STEPS),
        "2,000 bootstrap resamples": summary.get("n_boot") == REGISTERED_N_BOOT,
        S2_SEEDS_PART: list(summary.get("seeds") or []) == list(S2_REGISTERED_SEEDS),
        S2_SEED_MODE_PART: (summary.get("joint") or {}).get("seed_mode") == S2_SEED_MODE
        and c.get("ci") == S2_CI,
        S2_SPEC_PART: (summary.get("analysis_spec") or {}).get("matches_committed") is True
        and (summary.get("analysis_spec") or {}).get("registered") is True,
        S2_SUBSET_PART: (st.get("design") or {}).get("registered") is True,
        S2_COVERAGE_PART: (summary.get("coverage") or {}).get("complete") is True,
        S2_SEED_T_PART: seed_t_registered_s2(c),
        S2_CLEAN_PART: clean_tree(summary),
    }  # fmt: skip
    missing = [k for k, v in parts.items() if not v]
    ok, reading = registered_reading(missing, summary.get("coverage"), study=STUDY_S2)
    notes = [TESTING_DIRTY_OK_NOTE] if summary.get("testing_dirty_ok") is True else []
    return {"parts": parts, "missing": missing, "registered_analysis": ok, "reading": reading,
            "notes": notes}  # fmt: skip


def s2_subset_sha256(design):
    """The SHA-256 of a Study 2 design's subset as registered: {"pairs":
    [[S, j, K], ...], "priors": [prior name, ...]} as compact JSON (prior names "+"-joined)."""
    obj = {"pairs": [[p["S"], p["j"], p["K"]] for p in design["analysis_pairs"]],
           "priors": ["+".join(p) if isinstance(p, list) else p for p in design["priors"]]}  # fmt: skip
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def s2_subset_record(design):
    """Whether a Study 2 design.json (make_s2_configs.py main) holds the registered subset: its
    pairs and priors equal make_s2_configs.subset_rule on S2_B1_DESIGN (configs/b1/design.json) at
    the registered cap, and its SHA-256 (s2_subset_sha256) is S2_SUBSET_SHA256."""
    b1 = json.loads(Path(S2_B1_DESIGN).read_text())
    pairs, priors = s2c.subset_rule(b1, cap=s2c.SUBSET_CAP)
    want = {"pairs": [[p["S"], p["j"], p["K"]] for p in pairs], "priors": priors}
    got = {"pairs": [[p["S"], p["j"], p["K"]] for p in design["analysis_pairs"]],
           "priors": ["+".join(p) if isinstance(p, list) else p for p in design["priors"]]}  # fmt: skip
    sha = s2_subset_sha256(design)
    per_K = {}
    for p in design["analysis_pairs"]:
        per_K[str(p["K"])] = per_K.get(str(p["K"]), 0) + 1
    return {"sha256": sha, "registered_sha256": S2_SUBSET_SHA256, "matches_rule": got == want,
            "registered": got == want and sha == S2_SUBSET_SHA256,
            "source": str(S2_B1_DESIGN), "source_sha256": run_meta.sha256_file(S2_B1_DESIGN),
            "design_source_sha256": (design.get("subset") or {}).get("source_sha256"),
            "cap": s2c.SUBSET_CAP, "n_pairs": len(design["analysis_pairs"]),
            "n_priors": len(design["priors"]),
            "pairs_per_K": dict(sorted(per_K.items(), key=lambda kv: int(kv[0])))}  # fmt: skip


def s2_design_pairs(design):
    """The analysis pairs of a Study 2 design.json as prior_summary reads B1's design pairs: S and
    P' = S + j in bank order (the runs' folder names, make_s2_configs.bank_name), and K."""
    order = {k: i for i, k in enumerate(design["bank"])}
    return [{"S": sorted(p["S"], key=order.__getitem__), "j": p["j"],
             "Pp": sorted([*p["S"], p["j"]], key=order.__getitem__), "K": p["K"]}
            for p in design["analysis_pairs"]]  # fmt: skip


def tracked_unmodified(path):
    """Whether git tracks path (ls-files --error-unmatch) and it has no change against HEAD,
    staged or not (diff --quiet HEAD), in the repository that holds it."""
    path = Path(path).resolve()
    git = ["git", "-C", str(path.parent)]
    ls = subprocess.run([*git, "ls-files", "--error-unmatch", "--", path.name],
                        capture_output=True, check=False)  # fmt: skip
    if ls.returncode != 0:
        return False
    diff = subprocess.run([*git, "diff", "--quiet", "HEAD", "--", path.name],
                          capture_output=True, check=False)  # fmt: skip
    return diff.returncode == 0


def analysis_spec_record(args, study=None):
    """The spec file's SHA-256 against the committed one:
    --committed-spec, or configs/b1/analysis_spec.json in this checkout when it exists. The spec
    counts as registered (`registered`) only when the committed file is COMMITTED_SPEC
    (configs/b1/analysis_spec.json of this checkout), git tracks it, it is unmodified against
    HEAD, and --analysis equals it (SHA-256); any other --committed-spec is recorded, not
    registered (--analysis X --committed-spec X would match itself). study STUDY_S2:
    the committed spec is configs/s2/analysis_spec.json (S2_COMMITTED_SPEC)."""
    if study == STUDY_S2:
        return _analysis_spec_record_s2(args)
    committed = Path(args.committed_spec) if args.committed_spec else COMMITTED_SPEC
    if args.committed_spec and not committed.is_file():
        sys.exit(f"--committed-spec {committed}: no such file")
    sha = run_meta.sha256_file(args.analysis)
    rec = {"path": str(args.analysis), "sha256": sha, "committed": None,
           "committed_sha256": None, "matches_committed": False,
           "committed_is_configs_b1": False, "tracked_unmodified": False,
           "registered": False}  # fmt: skip
    if committed.is_file():
        csha = run_meta.sha256_file(committed)
        is_b1 = committed.resolve() == Path(COMMITTED_SPEC).resolve()
        clean = tracked_unmodified(committed)
        rec.update(committed=str(committed), committed_sha256=csha, matches_committed=sha == csha,
                   committed_is_configs_b1=is_b1, tracked_unmodified=clean,
                   registered=sha == csha and is_b1 and clean)  # fmt: skip
    return rec


def _analysis_spec_record_s2(args):
    committed = Path(args.committed_spec) if args.committed_spec else Path(S2_COMMITTED_SPEC)
    if args.committed_spec and not committed.is_file():
        sys.exit(f"--committed-spec {committed}: no such file")
    sha = run_meta.sha256_file(args.analysis)
    rec = {"path": str(args.analysis), "sha256": sha, "committed": None,
           "committed_sha256": None, "matches_committed": False,
           "committed_is_configs_s2": False, "tracked_unmodified": False,
           "registered": False}  # fmt: skip
    if committed.is_file():
        csha = run_meta.sha256_file(committed)
        is_s2 = committed.resolve() == Path(S2_COMMITTED_SPEC).resolve()
        clean = tracked_unmodified(committed)
        rec.update(committed=str(committed), committed_sha256=csha, matches_committed=sha == csha,
                   committed_is_configs_s2=is_s2, tracked_unmodified=clean,
                   registered=sha == csha and is_s2 and clean)  # fmt: skip
    return rec


def _parse(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None)
    ap.add_argument("--design", default=None)
    ap.add_argument("--evalsets", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-missing", action="store_true")
    ap.add_argument(
        "--study",
        choices=[STUDY_B1, STUDY_S2],
        default=STUDY_B1,
        help="b1 (default): Study 1's B1 analysis; s2: Study 2's registered analysis: runs of exp "
        "s2 named s2_main/<prior>, seeds 10 to 17, the spec configs/s2/analysis_spec.json (H2 and "
        "H3), no B2 input, its stated time",
    )
    ap.add_argument(
        "--seeds",
        default=None,
        help="the seeds of every prior (default the study's registered seeds: B1's 0,1,2,3; "
        "Study 2's 10 to 17); --power takes n_seeds from it",
    )
    ap.add_argument("--outcome", choices=["tail3", "final"], default="tail3")
    ap.add_argument(
        "--seed-mode",
        choices=list(prior_exp.SEED_MODES),
        default=None,
        help="default shared (B1) or independent (Study 2's registered mode)",
    )
    ap.add_argument("--analysis", default=None)
    ap.add_argument("--b0-ci", default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--b2-summary", default=None)
    ap.add_argument(
        "--b2-status",
        default=None,
        help="b2_summary.py --status-only's b2_status.json, in place of --b2-summary when B2 never "
        "finished: final, with a missing or incomplete registered run, or with runs that failed "
        "their run checks and none missing or incomplete (the failed runs are listed); H4 is "
        "then not computable, exploratory, outside Holm",
    )
    ap.add_argument(
        "--b2-failure",
        default=None,
        help="b2_summary.py's b2_full_failure.json, with --b2-status: B2's full analysis stopped on "
        "a check only it makes; the record of a complete B2 is then accepted when the failure names its "
        "SHA-256, and H4 is not computable, exploratory, outside Holm",
    )
    # a test device: counts the clean-tree part as present on a
    # dirty working tree; recorded in the output, never in a registered command
    ap.add_argument("--testing-dirty-ok", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--f12", default=None)
    ap.add_argument("--h2-power", default=None)
    ap.add_argument("--power", action="store_true")
    ap.add_argument(
        "--sd",
        action="append",
        default=[],
        help="per-run SD model of an H2 measure, MEASURE=A:P (SD = A (K + 1)^P)",
    )
    ap.add_argument("--taus", default="0,0.1,0.2")
    ap.add_argument(
        "--rho",
        type=float,
        default=1.0,
        help="--power: the correlation across pairs of a seed number's effect (default 1, the "
        "registered seed term)",
    )
    ap.add_argument(
        "--var-task",
        type=float,
        default=0.0,
        help="--power: the task-only variance of the seed mean in R^2 (default 0, the registered "
        "seed term)",
    )
    ap.add_argument("--seed-rule", default=None)
    ap.add_argument(
        "--committed-spec",
        default=None,
        help="the spec committed with configs/b1 (default configs/b1/analysis_spec.json in this "
        "checkout, when it exists); registered_complete needs --analysis equal to it (SHA-256) "
        "and it to be that file, tracked and unmodified; any other path is recorded only",
    )
    ap.add_argument(
        "--collapse-ref",
        default=None,
        help="scripts/collapse_ref.py build's reference (R0 = mean(tau^2) per eval set): the "
        "collapse diagnostic of every run and the sensitivity analyses (a) without the collapsed "
        "runs and (b) without the unstable or collapsed runs; with --b2-summary, that summary must hold b2_summary.py --collapse-ref's collapse block",
    )
    args = ap.parse_args(argv)
    s2 = args.study == STUDY_S2
    if args.seeds is None:
        args.seeds = ",".join(map(str, S2_REGISTERED_SEEDS if s2 else REGISTERED_SEEDS))
    if args.seed_mode is None:
        args.seed_mode = S2_SEED_MODE if s2 else "shared"
    return args


def _sd_models(items):
    models = {}
    for it in items:
        m, _, ap = it.partition("=")
        a, _, p = ap.partition(":")
        try:
            models[m] = {"a": float(a), "p": float(p)}
        except ValueError:
            sys.exit(f"--sd {it!r}: expected MEASURE=A:P, e.g. Qj=0.01:1")
    if sorted(models) != sorted(H2_MEASURES):
        sys.exit(f"--sd must give each H2 measure {list(H2_MEASURES)} once, got {sorted(models)}")
    return models


BESIDE_ROLE = (
    "reported beside the deciding half-width, not deciding: the original z rule's seed and tau "
    "terms sqrt(seed^2 + tau^2/n) (rho = 1, no task term) with the quantile z_0.975, and t on "
    "n_seeds - 1 df at 0.95 (the seed-replicate t's TOST interval at alpha 0.05) and at 0.975 "
    "(beside z_0.975). The deciding half-width is the seed-t's (h2_power_seed_t, deciding "
    "'seed_t'); the original z rule's z_0.95 value is under z_nov24"
)


def power_beside(Ks, models, taus, n_seeds):
    """The half-widths reported beside H2's power rule's deciding half-width (not deciding):
    prior_exp.h2_half_width's value with its z_0.95 replaced by z_0.975,
    t_{df, 0.95} and t_{df, 0.975}, df = n_seeds - 1 (the quantile multiplies the same
    sqrt(seed^2 + tau^2/n)). nov24_quantile is the z_0.95 of the original z rule that these
    values rescale."""
    df = n_seeds - 1
    z90 = NormalDist().inv_cdf(0.95)
    q = {"z_0.975": NormalDist().inv_cdf(0.975), f"t{df}_0.95": float(student_t.ppf(0.95, df)),
         f"t{df}_0.975": float(student_t.ppf(0.975, df))}  # fmt: skip
    by = {}
    for m, sd in models.items():
        hw = {f"{t:g}": prior_exp.h2_half_width(Ks, sd["a"], sd["p"], t, n_seeds) for t in taus}
        by[m] = {name: {t: v * qv / z90 for t, v in hw.items()} for name, qv in q.items()}
    return {"role": BESIDE_ROLE, "df": df, "quantiles": q, "nov24_quantile": z90,
            "by_measure": by}  # fmt: skip


# H2's power rule on the seed-replicate t: the half-width that decides follows the t the analysis
# uses
POWER_SEED_T = "seed_t"
POWER_SEED_T_RULE = (
    "the registered reading at tau = 0 on the seed-replicate t: per measure, "
    "a_i = a (K_i + 1)^p over the n near pairs, SE^2 = [rho abar^2 + (1 - rho) mean(a_i^2)/n]/"
    "n_seeds + var_task + tau^2/n, half-width t_{n_seeds - 1, 0.95} SE; H2 is exploratory if the "
    "half-width exceeds the 0.1 R margin on at least one measure"
)


def h2_power_seed_t(Ks, models, taus, n_seeds, rho=1.0, var_task=0.0, margin=prior_exp.H2_MARGIN):
    """H2's power rule on the seed-replicate t: H2's
    expected 90% half-width per measure at the near pairs' K mix Ks, with per-run SDs a (K + 1)^p
    per measure (models: {measure: {"a", "p"}}) and between-pair SDs taus (in units of R).

    Per measure, a_i = a (K_i + 1)^p over the n near pairs, abar their mean. One seed number's
    pooled statistic T_s has var(T_s) = rho abar^2 + (1 - rho) mean(a_i^2)/n (rho: the correlation
    across pairs of a seed number's effect; rho = 1 is the original model, every pair moving
    together); SE^2 = var(T_s)/n_seeds + var_task + tau^2/n (var_task: the task-only variance of
    the seed mean, R^2 units, the seed-t's second term), half-width = t_{n_seeds - 1, 0.95} SE
    (the 90% t interval of the seed-t TOST at alpha 0.05). The decision is at tau = 0: exploratory
    if any measure's half-width exceeds the margin. At rho = 1 and var_task = 0 (the defaults) the
    seed term sqrt(var(T_s)/n_seeds) is prior_exp.h2_seed_term, the registered seed term. The
    original z rule (prior_exp.h2_power) is kept under z_nov24, not deciding."""
    if int(n_seeds) < 2:
        raise ValueError(f"the seed-replicate t needs at least two seeds, got n_seeds {n_seeds}")
    if not 0.0 <= float(rho) <= 1.0:
        raise ValueError(f"rho must be in [0, 1] (a correlation across pairs), got {rho}")
    if not (math.isfinite(float(var_task)) and float(var_task) >= 0.0):
        raise ValueError(f"var_task must be a finite variance >= 0, got {var_task}")
    n_seeds, rho, var_task = int(n_seeds), float(rho), float(var_task)
    z = prior_exp.h2_power(Ks, models, taus, margin=margin, n_seeds=n_seeds)  # checks tau = 0
    Ks = [int(k) for k in Ks]
    n, df = len(Ks), n_seeds - 1
    q = float(student_t.ppf(0.95, df))
    tk = {t: f"{t:g}" for t in taus}
    by = {}
    for m, sd in models.items():
        if n:
            ai = sd["a"] * (np.asarray(Ks, dtype=float) + 1) ** sd["p"]
            var_s = rho * float(np.mean(ai)) ** 2 + (1 - rho) * float(np.mean(ai**2)) / n
            seed = math.sqrt(var_s / n_seeds)
            se = {tk[t]: math.sqrt(var_s / n_seeds + var_task + t**2 / n) for t in taus}
        else:
            seed, se = math.inf, {tk[t]: math.inf for t in taus}
        hw = {t: q * v for t, v in se.items()}
        by[m] = {"a": sd["a"], "p": sd["p"], "seed_term": seed, "se": se, "half_width": hw,
                 "exceeds_margin": {t: bool(v > margin) for t, v in hw.items()}}  # fmt: skip
    explo = {tk[t]: (not Ks) or any(b["exceeds_margin"][tk[t]] for b in by.values()) for t in taus}
    dk = z["decision"]["tau"]
    return {
        "deciding": POWER_SEED_T,
        "decision": {"tau": dk, "h2_exploratory": explo[dk], "rule": POWER_SEED_T_RULE},
        "n_near": n,
        "K_mix": {str(k): Ks.count(k) for k in sorted(set(Ks))},
        "n_seeds": n_seeds,
        "df": df,
        "quantile": q,
        "quantile_name": f"t{df}_0.95",
        "level": 0.9,
        "margin": margin,
        "rho": rho,
        "var_task": var_task,
        "taus": [tk[t] for t in taus],
        "by_measure": by,
        "h2_exploratory": explo,
        "rule": "H2 is recorded as exploratory before any B1 data if the expected 90% half-width "
        "of its pooled statistic exceeds the 0.1 R margin",
        "z_nov24": z,
    }


def power_main(args):
    """H2's power rule, computed from the design alone: H2's expected half-width per measure at
    the design's K mix of near pairs, decided on the seed-replicate t (h2_power_seed_t)."""
    if not (args.design and args.b0_ci and args.out):
        sys.exit("--power needs --design, --b0-ci and --out")
    design = json.loads(Path(args.design).read_text())
    near = near_from_b0(args.b0_ci, design["pairs"])
    Ks = [len(p["S"]) for p, n in zip(design["pairs"], near) if n]
    taus = [float(t) for t in args.taus.split(",")]
    models, n_seeds = _sd_models(args.sd), len(args.seeds.split(","))
    try:
        res = h2_power_seed_t(Ks, models, taus, n_seeds, rho=args.rho, var_task=args.var_task)
    except ValueError as e:
        sys.exit(f"--power: {e}")
    res["beside"] = power_beside(Ks, models, taus, n_seeds)  # reported, not deciding
    res.update(
        near_pairs=[["+".join(p["S"]), p["j"]] for p, n in zip(design["pairs"], near) if n],
        inputs={"design": str(args.design), "design_sha256": run_meta.sha256_file(args.design),
                "b0_ci": str(args.b0_ci), "b0_ci_sha256": run_meta.sha256_file(args.b0_ci),
                "sd": args.sd, "rho": res["rho"], "var_task": res["var_task"]},
        note="computed before any B1 data from design.json and B0's ci.csv only; the per-run SDs "
        "are the trial job's and the gate cell's per-seed curves' numbers")  # fmt: skip
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"H2 exploratory (registered reading on the seed-t, tau = 0): "
          f"{res['decision']['h2_exploratory']}; by tau: {res['h2_exploratory']}; "
          f"t{res['df']}_0.95 = {res['quantile']:.4f}; wrote {args.out}")  # fmt: skip


BAYES_MAP_RULE = (
    "on B1's design pairs, Spearman(Delta_N, Delta_B) and the share of pairs with |gap| < 0.1 R, on P' and "
    "S (not Q_j), reported descriptively: whether training-free Bayes quantities predict the "
    "network's gain"
)
BAYES_MAP_DEFINITIONS = (
    "per analysed design pair and measure m in (Pp, S): Delta_N = R(net_P) - R(net_P') and "
    "Delta_B = R(f_P) - R(f_P') (the pair's point values, risks being the network outcome's tail "
    "means, averaged over seeds), gap = Delta_N - Delta_B, R = R(f_Q), the measure's unit (on P' "
    "R(f_P'), on S the stratified R(f_k) of S's families); spearman is the rank correlation of "
    "Delta_N and Delta_B over the pairs (spearman_over_unit of Delta_N/R and Delta_B/R, beside); "
    "share_abs_gap_below is the share of pairs with |gap|/R < 0.1, the strict inequality of the "
    "registered wording; points only, no interval or test (an operationalization)"
)


def _spearman(x, y):
    if len(x) < 3:
        return None
    r = float(spearmanr(x, y).statistic)
    return None if math.isnan(r) else r


def bayes_map_readings(results, threshold=prior_exp.H2_MARGIN):
    """The descriptive Bayes-map readings on the analysed design pairs (BAYES_MAP_RULE,
    definitions in BAYES_MAP_DEFINITIONS)."""
    by = {}
    for m in ("Pp", "S"):
        dN = [r[m]["delta_N"] for r in results]
        dB = [r[m]["delta_B"] for r in results]
        u = [r[m]["unit"] for r in results]
        g = [r[m]["gap_over_unit"] for r in results]
        n = len(results)
        below = sum(abs(x) < threshold for x in g)
        by[m] = {"n_pairs": n, "spearman": _spearman(dN, dB),
                 "spearman_over_unit": _spearman([a / b for a, b in zip(dN, u)],
                                                 [a / b for a, b in zip(dB, u)]),
                 "n_abs_gap_below": int(below),
                 "share_abs_gap_below": below / n if n else None}  # fmt: skip
    return {"rule": BAYES_MAP_RULE, "definitions": BAYES_MAP_DEFINITIONS, "threshold": threshold,
            "role": "descriptive; not a test, not in Holm",
            "by_measure": by}  # fmt: skip


# Reading the confirmatory conclusions when a run collapsed (the collapse reading, "line41" in the
# output). Tests, Holm and the outcome are unchanged.
LINE41_RULE = (
    "a confirmatory conclusion is read beside the collapse diagnostic. Counted are the collapsed runs that enter the "
    "hypothesis (H2: both arms of each near pair; H3: both arms and the singleton {j} of each pair "
    "in H3's fit; H4: B2's rep and acc runs). With none, the registered reading stands "
    "(no_collapsed_run). With at least one, the conclusion is robust only if sensitivity analysis "
    "(a) (sensitivity_excluding_collapsed), with Holm recomputed inside (a) over the same family, "
    "reaches it too; otherwise, or when (a) cannot compute the hypothesis, it is withheld (both "
    "reported, neither confirmed nor refuted). A hypothesis already exploratory (H4 after a missed "
    "deadline or with --b2-status; H2 or H3 demoted by the power or coverage rule) is exploratory"
)
LINE41_HOLM_A = (
    "Holm over the main analysis' family with each hypothesis' p from (a)'s own Holm record; a "
    "member (a) cannot compute enters with p = 1 (conservative) and its own case is withheld "
    "(an operationalization of 'Holm recomputed inside (a) over the same family')"
)
_LINE41_KEYS = {"H2": "h2", "H3": "h3", "H4": "h4"}


def _conclusion(h, reject):
    if reject is None:
        return None
    if h == "H2":
        return "equivalent" if reject else "not equivalent"
    return "rejected" if reject else "not rejected"


def line41_block(summary, b2=None):
    """The collapse reading per confirmatory hypothesis (LINE41_RULE): case
    no_collapsed_run | robust | withheld | exploratory (not_assessed without the collapse block of
    --collapse-ref), the counted collapsed runs, the main conclusion (Holm's at 0.05), the
    conclusion in sensitivity analysis (a) and Holm recomputed inside (a) (LINE41_HOLM_A)."""
    conf = summary.get("confirmatory") or {}
    col = summary.get("collapse")
    holm = conf.get("holm")
    family = sorted(holm) if holm else []
    out = {"rule": LINE41_RULE, "holm_in_a_rule": LINE41_HOLM_A, "by_hypothesis": {}}
    collapsed = {r["run"].rsplit("/", 1)[0]: [] for r in col["runs"]} if col else {}
    for r in (col or {}).get("runs", []):
        collapsed[r["run"].rsplit("/", 1)[0]].append(r["run"])
    pairs = summary.get("pairs") or []
    near = {tuple(x) for x in (conf.get("h2") or {}).get("near_pairs") or []}
    h3 = conf.get("h3") or {}
    h3_js = set(h3.get("singletons") or [])
    priors = {"H2": set(), "H3": set()}
    for p in pairs:
        key = ("+".join(p["features"]["S"]), p["features"]["j"])
        arms = set(p["runs"].values())
        if key in near:
            priors["H2"] |= arms
        if h3.get("family_term") != "singleton" or p["features"]["j"] in h3_js:
            priors["H3"] |= arms | ({p["features"]["j"]} if h3.get("family_term") == "singleton"
                                    else set())  # fmt: skip
    counted = {h: sorted(r for pr in ps_ for r in collapsed.get(pr, []))
               for h, ps_ in priors.items()}  # fmt: skip
    b2col = ((b2 or {}).get("collapse") or {}).get("runs") if (b2 or {}).get("kind") == B2_SUMMARY \
        else None  # fmt: skip
    counted["H4"] = sorted(r["run"] for r in (b2col or []) if r["run"].split("/")[-2]
                           in ("rep", "acc"))  # fmt: skip
    sa = (summary.get(SENS_COLLAPSED) or {}).get("confirmatory")
    p_a = {}
    for h in family:
        blk = (sa or {}).get(_LINE41_KEYS.get(h, ""), {}) or {}
        st = blk.get("seed_t") or {}
        if sa and h in (sa.get("holm") or {}) and st.get("computed", True) is not False:
            p_a[h] = sa["holm"][h]["p"]
    holm_a = stats.holm({h: p_a.get(h, 1.0) for h in family}) if family else {}
    for h, key in _LINE41_KEYS.items():
        blk = conf.get(key)
        if blk is None:
            continue
        rec = {"counted_collapsed_runs": counted.get(h, []),
               "main_conclusion": _conclusion(h, holm[h]["reject"]) if h in family else None,
               "sensitivity_a_conclusion": (_conclusion(h, holm_a[h]["reject"]) if h in p_a
                                            else None),
               "holm_in_a": holm_a.get(h)}  # fmt: skip
        if h not in family or blk.get("confirmatory") is False:
            rec["case"] = "exploratory"
            rec["note"] = (
                "the hypothesis is exploratory (outside Holm): the collapse reading does not apply"
            )
        elif col is None or (h == "H4" and b2col is None):
            rec["case"] = "not_assessed"
            rec["note"] = ("no collapse block (--collapse-ref; for H4 B2's summary with its "
                           "collapse block): the collapse reading cannot be made")  # fmt: skip
        elif not rec["counted_collapsed_runs"]:
            rec["case"] = "no_collapsed_run"
        elif rec["sensitivity_a_conclusion"] is not None and (
                rec["sensitivity_a_conclusion"] == rec["main_conclusion"]):  # fmt: skip
            rec["case"] = "robust"
        else:
            rec["case"] = "withheld"
            if rec["sensitivity_a_conclusion"] is None:
                rec["note"] = "sensitivity analysis (a) cannot compute this hypothesis"
                blk_a = (sa or {}).get(key) or {}
                if blk_a.get("computed") is False and str(blk_a.get("role", "")).startswith(
                        "not computable (coverage)"):  # fmt: skip
                    rec["note"] += (": H3's coverage rule, re-applied in (a), falls short "
                                    "(not computable (coverage))")  # fmt: skip
        out["by_hypothesis"][h] = rec
    return out


def named_contrast(design, J, kind):
    """The named descriptive contrast, its pairs read from design.json's
    named_descriptive_pairs (written by make_b1_configs.py from
    b1_design.NAMED_DESCRIPTIVE_PAIRS, their one definition)."""
    named = design.get("named_descriptive_pairs")
    if not named:
        return {"status": "not computed: design.json has no named_descriptive_pairs (written by "
                "make_b1_configs.py from b1_design.NAMED_DESCRIPTIVE_PAIRS)",
                "source": "design.json named_descriptive_pairs"}  # fmt: skip
    if len(named) != 2:
        sys.exit(f"design.json: named_descriptive_pairs has {len(named)} pairs, not 2")
    pairs = [(tuple(x["S"]), x["j"]) for x in named]
    out = prior_exp.named_descriptive_contrasts(J, pairs, kind)
    return {**out, "source": "design.json named_descriptive_pairs"}


def _joint_inputs(results):
    """joint_bootstrap's pairs; each arm's seed group and drop_runs name is its run folder (B1's
    priors in the design's order, the names of the instability rule's unstable runs)."""
    return [{"S": tuple(r["features"]["S"]), "j": r["features"]["j"], "per_set": r["_per_set"],
             "measures": r["_measures"], "seeds": r["seeds"],
             "groups": {"P": r["runs"]["P"], "Pp": r["runs"]["Pp"]}} for r in results]  # fmt: skip


def s2_refusals(args):
    """What Study 2's analysis does not take (S2_NOT_IN_STUDY): B2's inputs, the power rule's
    record or CLI, the seed-correlation check (--f12); and its design must be a Study 2
    design.json."""
    given = [f for f, v in (("--b2-summary", args.b2_summary), ("--b2-status", args.b2_status),
                            ("--b2-failure", args.b2_failure), ("--h2-power", args.h2_power),
                            ("--f12", args.f12), ("--power", args.power),
                            ("--seed-rule", args.seed_rule)) if v]  # fmt: skip
    if given:
        sys.exit(f"--study s2 does not take {', '.join(given)}: {S2_NOT_IN_STUDY}")


def s2_block(args, design, run_info, ctx):
    """The Study 2 record of prior_summary.json: what this mode checked and read, the registered
    subset (s2_subset_record), the choice, the runs per seed part (seeds 10 to 13 and 14 to 17,
    trained separately and read from one root), the instability rule's five points before the
    final one on Study 2's sparse curve, and the operationalized rules of this mode."""
    by_acc = {acc: sum(int(r["run"].rsplit("/seed", 1)[1]) in seeds for r in run_info)
              for acc, seeds in S2_SEED_SPLIT.items()}  # fmt: skip
    every = ctx["gate"]["training"]["eval_every_steps"]
    steps = list(range(every, ctx["S"] + 1, every))
    previous = [s for s in steps if s < ctx["S"]][-UNSTABLE_WINDOW:]
    return {
        "study": STUDY_S2, "prereg": "tag s2-v1", "exp": STUDY_S2,
        "run_names": f"{S2_RUN_PREFIX}/<prior>", "runs_root": str(args.runs),
        "registered_seeds": list(S2_REGISTERED_SEEDS),
        "seed_split": {k: list(v) for k, v in S2_SEED_SPLIT.items()}, "runs_by_part": by_acc,
        "stated_time": S2_STATED_TIME, "design": s2_subset_record(design),
        "design_sha256": run_meta.sha256_file(args.design), "choice": design.get("choice"),
        "curve": dict(s2c.CURVE), "allowed_cell_differences": list(s2c.S2_CHANGES),
        "b0_ci": ({"path": str(args.b0_ci), "sha256": run_meta.sha256_file(args.b0_ci)}
                  if args.b0_ci else None),
        "rule_1_4": {"previous_steps": previous, "rule": "rule 1.4 on Study 2's curve: "
                     "the final ratio against the median of the "
                     "five curve points before it, three probes on 2,000 tasks and two full "
                     "points; reported, never used to drop a run"},
        "collapse_rows": "a probe row (n_tasks below the reference's) against its own R_zero, a full "
        "row against the reference's R0",
        "not_in_study_2": S2_NOT_IN_STUDY,
        "operationalizations": S2_OPERATIONALIZATIONS,
    }  # fmt: skip


S2_OPERATIONALIZATIONS = (
    "Operationalizations in the Study 2 mode: "
    "(1) a run's cell may differ from the gate cell's model and training only in what a resume may "
    "change and in make_s2_configs.S2_CHANGES' training keys, whose values must equal design.json's "
    "choice.training (a key the choice lacks must be absent), and its eval.curve_tasks, "
    "curve_full_steps and curve_predictions must be make_s2_configs.CURVE's and its "
    "eval_every_steps the gate cell's 2,500; (2) each tail row must have scored every task of its "
    "set; (3) Study 2 has no power rule, so the coverage rule never demotes H2 (only H3, at 90% and "
    "50% per K); (4) the registered subset is checked against configs/b1/design.json and the "
    "registered SHA-256 as a registered_complete part, not a refusal; (5) --b2-*, --h2-power, --f12, "
    "--power and --seed-rule are refused; the seed mode (independent, ci corrected) is checked as a "
    "registered part; (6) the singleton priors {j} must have seeds 10 to 17 as the pairs' priors do "
    "(else their pairs leave H3's fit only, as in Study 1)"
)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--s2-interim" in argv:  # Study 2's interim analysis (scripts/s2_interim.py)
        import s2_interim

        return s2_interim.main(argv)
    args = _parse(argv)
    s2 = args.study == STUDY_S2
    if s2:  # Study 2: no H4, no B2 input, no power rule, no seed-correlation input
        s2_refusals(args)
    if args.seed_rule:
        if not args.out:
            sys.exit("--seed-rule needs --out")
        rule = prior_exp.seed_rule_from_f12(args.seed_rule)
        Path(args.out).write_text(json.dumps({"f12": str(args.seed_rule), **rule}, indent=1))
        print(f"seed rule: {rule['seed_mode']}, ci {rule['ci']}; wrote {args.out}")
        return
    if args.power:
        return power_main(args)
    if not (args.runs and args.design):
        sys.exit("--runs and --design are required (or --power, --seed-rule)")
    commit, status = run_meta.git_state()
    if status and not args.allow_dirty:
        sys.exit("prior_summary.py refuses a tree with uncommitted changes (--allow-dirty to "
                 "override; the flag is recorded)")  # fmt: skip
    global ALLOW_DIRTY_RUNS
    ALLOW_DIRTY_RUNS = bool(args.allow_dirty)
    design = json.loads(Path(args.design).read_text())
    if s2:  # a Study 2 design.json (make_s2_configs.py main): its analysis pairs and the choice
        if design.get("study") != STUDY_S2 or not isinstance(design.get("choice"), dict):
            sys.exit(f"--study s2 needs Study 2's design.json (make_s2_configs.py main: study s2, "
                     f"the choice file's record); {args.design} is not one")  # fmt: skip
        design = {**design, "pairs": s2_design_pairs(design)}
    for p in design["pairs"]:
        if p["j"] in p["S"] or sorted(p["Pp"]) != sorted([*p["S"], p["j"]]):
            sys.exit(f"design pair {p} is not (S, S + j)")
    spec = json.loads(Path(args.analysis).read_text()) if args.analysis else None
    if spec is not None:
        check_spec(spec, args, study=args.study)
    spec_record = analysis_spec_record(args, study=args.study) if spec is not None else None
    seed_rule = prior_exp.seed_rule_from_f12(args.f12) if args.f12 else None
    if (
        seed_rule
        and spec
        and (spec["seed_mode"], spec["ci"]) != (seed_rule["seed_mode"], seed_rule["ci"])
    ):
        sys.exit(
            f"the spec's seed_mode {spec['seed_mode']!r} and ci {spec['ci']!r} differ from "
            f"the seed rule's ({seed_rule['seed_mode']!r}, {seed_rule['ci']!r}) on {args.f12}"
        )
    seeds = [int(s) for s in args.seeds.split(",")]
    if dup := sorted({s for s in seeds if seeds.count(s) > 1}):
        sys.exit(f"--seeds lists seed {dup[0]} twice")
    h2_power = (load_h2_power(args.h2_power, spec, args.design, args.b0_ci, len(seeds))
                if spec else None)  # fmt: skip
    if args.b2_status and args.b2_summary:
        sys.exit("--b2-status and --b2-summary together: give B2's summary when b2_summary.py's "
                 "full analysis ran, its status record (--b2-status) only when B2 never finished")  # fmt: skip
    if args.b2_failure and args.b2_summary:  # the failure record goes with --b2-status
        sys.exit("--b2-failure with --b2-summary: the failure record goes with B2's deadline "
                 "record (--b2-status), when b2_summary.py's full analysis wrote no summary")  # fmt: skip
    if args.b2_failure and not args.b2_status:
        sys.exit("--b2-failure needs --b2-status (the deadline record b2_summary.py's full "
                 "analysis ran with)")  # fmt: skip
    b2 = None
    if spec and spec.get("h4", {}).get("source"):
        b2 = (load_b2_status(args.b2_status, spec, allow_dirty=args.allow_dirty,
                             failure=args.b2_failure) if args.b2_status
              else load_b2(args.b2_summary, spec, allow_dirty=args.allow_dirty))  # fmt: skip
    # the collapse reference: read before any run
    ref = collapse_ref.load(args.collapse_ref) if args.collapse_ref else None
    if ref is not None and b2 is not None and b2["kind"] == B2_SUMMARY:
        check_b2_collapse(b2, ref, args.b2_summary)
    need_single = bool(spec) and singleton_needed(spec)
    if spec and "h2" in spec and not args.b0_ci:
        sys.exit("the registered H2 needs --b0-ci, B0's ci.csv for the design (its near set)")
    evalsets = Path(args.evalsets) if args.evalsets else paths.evalsets_dir()
    out = Path(args.out) if args.out else Path(args.runs)
    out.mkdir(parents=True, exist_ok=True)
    fams = sorted({k for p in design["pairs"] for k in p["Pp"]})
    try:
        sets, pool, man = bayes_map.load_sets(evalsets, families=fams)
    except ValueError as e:
        sys.exit(str(e))
    sha = {e["family"]: e["sha256"] for e in man["sets"]}
    ctx = {
        "bank": design["bank"],
        "gate": json.loads((run_meta.REPO / K1_GATE["cell"]).read_text()),
        "S": b1_design.step_budget(),
        "designs": set_designs(evalsets, man, fams),
        "seeds": sorted(seeds),
        "sha": sha,
        "outcome": args.outcome,
        "final_on_curve": bool(spec and spec["network_outcome"].get("final_on_curve")),
        "skip_missing": args.skip_missing,  # unfinished runs count as missing
        "unfinished": set(),
        "study": args.study,
    }
    if s2:  # the chosen setting the runs must carry, and every set's task count (the tail rows)
        ctx["s2"] = {"training": design["choice"].get("training") or {},
                     "chosen": design["choice"].get("chosen")}  # fmt: skip
        ctx["n_tasks"] = {k: len(sets[k]["tau"]) for k in fams}
    cache, results, skipped, rows, analysed = {}, [], [], [], set()
    for p in design["pairs"]:
        S, j, Pp = tuple(p["S"]), p["j"], tuple(p["Pp"])
        try:
            arms = {}
            for arm, prior in (("P", S), ("Pp", Pp)):
                if prior not in cache:
                    cache[prior] = PriorRuns(args.runs, prior, ctx)
                arms[arm] = cache[prior]
            # a pair whose singleton {j} lacks a seed is still complete (both priors with every
            # registered seed finished): it stays in H2 and O2 and leaves only H3's
            # singleton-offset fit (below)
            preds = {a: {k: arms[a].preds(k) for k in Pp} for a in arms}
        except FileNotFoundError as e:
            if not args.skip_missing:
                sys.exit(str(e))
            skipped.append({"S": list(S), "j": j, "K": len(S), "why": str(e)})
            continue
        except SkipPair as e:
            skipped.append({"S": list(S), "j": j, "K": len(S), "why": str(e)})
            continue
        except ValueError as e:
            sys.exit(f"SHA-256 or run check failed: {e}")
        analysed.add((S, j))
        per_set, measures = prior_exp.pair_inputs(sets, pool, S, j, preds)
        res = prior_exp.pair_summary(per_set, measures, n_boot=args.n_boot, seed=args.seed)
        res["features"] = prior_exp.pair_features(sets, pool, S, j)
        res["outcomes"] = prior_exp.outcome_block(res)
        res["seeds"] = {a: arms[a].seeds for a in arms}
        res["runs"] = {a: "+".join(arms[a].prior) for a in arms}
        res["_per_set"], res["_measures"] = per_set, measures
        results.append(res)
        for m in ("Pp", "Qj", "S"):
            rows.append({**{k: v for k, v in res["features"].items() if k != "S"},
                         "S": "+".join(S), "measure": m,
                         **{k: res[m][k] for k in CSV_KEYS}})  # fmt: skip

    singles, lacking = [], {}
    if need_single:
        for j in sorted({r["features"]["j"] for r in results}):
            try:
                if (j,) not in cache:
                    cache[(j,)] = PriorRuns(args.runs, (j,), ctx)
                pr = cache[(j,)]
                singles.append(prior_exp.singleton_input(sets, pool, j, pr.preds(j), pr.seeds))
            except (FileNotFoundError, SkipPair) as e:
                lacking[j] = str(e)
            except ValueError as e:
                sys.exit(f"SHA-256 or run check failed: {e}")
        if lacking and not args.skip_missing:
            sys.exit("the singleton family term (item 12) needs the singleton prior {j} of every "
                     "added family: missing "
                     + "; ".join(f"{j} ({e})" for j, e in lacking.items()))  # fmt: skip
    # under --skip-missing, a pair whose singleton {j} lacks a registered seed is complete and
    # analysed (H2, O2, the realised power rule); only H3's singleton-offset fit leaves it out,
    # and H3's coverage is counted on the pairs in that fit
    outside_h3 = [{"S": list(r["features"]["S"]), "j": r["features"]["j"],
                   "K": len(r["features"]["S"]),
                   "why": "the singleton prior {" + r["features"]["j"] + "} that H3's singleton "
                   "offset needs: " + lacking[r["features"]["j"]]}
                  for r in results if r["features"]["j"] in lacking]  # fmt: skip
    in_h3 = analysed - {(tuple(x["S"]), x["j"]) for x in outside_h3}

    used = [pr for pr in cache.values() if hasattr(pr, "runs")]
    run_info, commits = [], []
    for pr in used:
        for rd, _, _, segments in pr.runs:
            hashes = [seg["git_hash"] for seg in segments]
            commits += hashes
            run_info.append({"run": f"{'+'.join(pr.prior)}/{rd.name}", "commits": hashes})
    unique = sorted({h for h in commits if h})
    for h in [] if ALLOW_DIRTY_RUNS else unique[1:]:
        same = training_code_same(unique[0], h)
        if same is None:
            sys.exit(f"cannot verify the training code of commit {h} against {unique[0]} "
                     "(unknown to this repository); refusing mixed commits")  # fmt: skip
        if not same:
            sys.exit(f"the runs mix training code: commits {unique[0]} and {h} differ in "
                     f"{' or '.join(TRAINING_CODE)}")  # fmt: skip
    tails = {tuple(pr.tail) for pr in used if pr.tail is not None}
    if len(tails) > 1:
        sys.exit(f"the priors' curves end at different steps: {sorted(tails)}")

    stability, unstable_runs = [], []
    for pr in used:
        for rd, *_ in pr.runs:
            try:  # a corrupt run file is a run-check failure
                st = prior_exp.run_stability(rd, pr.prior)
            except (OSError, ValueError, KeyError, TypeError) as e:
                sys.exit(f"SHA-256 or run check failed: {rd}: rule 1.4's check cannot read "
                         f"eval_summary.json or eval_curve.jsonl ({e!r})")  # fmt: skip
            name = f"{'+'.join(pr.prior)}/{rd.name}"
            stability.append({"run": name, **st})
            if st["unstable"]:
                unstable_runs.append(("+".join(pr.prior), int(rd.name[4:])))
    # the collapse diagnostic of every used run: reported, never used to drop a run from the main
    # analysis
    collapse, collapsed_runs = (collapse_block(used, ref, args.collapse_ref, stability)
                                if ref is not None else (None, []))  # fmt: skip

    summary = {
        "git": {"commit": commit, "dirty": bool(status), "allow_dirty": args.allow_dirty},
        # a test device, recorded (never in a registered command)
        "testing_dirty_ok": bool(args.testing_dirty_ok),
        "versions": run_meta.package_versions(),
        "inputs": {"n_runs": len(run_info), "training_commits": unique, "runs": run_info},
        "evalsets": str(evalsets),
        "sets": [{"family": k, "sha256": sha[k]} for k in fams],
        "design": str(args.design),
        "design_rng": design.get("rng"),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "seeds": ctx["seeds"],
        "network_outcome": {
            "kind": args.outcome,
            "steps": list(next(iter(tails))) if tails else None,
            "spec": spec["network_outcome"] if spec else None,
        },
        "stability": {
            "rule": "each own set and the stratified risk; reported, never dropped",
            "runs": stability,
            "unstable": [
                {"run": s["run"], "flags": s["flags"]} for s in stability if s["unstable"]
            ],
        },
        "pairs": [{k: v for k, v in r.items() if not k.startswith("_")} for r in results],
        "skipped": skipped,
        "outside_h3": outside_h3,  # analysed, but not in H3's singleton-offset fit
        # the coverage record (an incomplete B1 at the analysis)
        "coverage": coverage_record(
            design,
            analysed,
            ctx["unfinished"],
            args.skip_missing,
            _now(),
            in_h3=in_h3,
            study=args.study,
        ),
    }
    if s2:  # Study 2's record
        summary["study"] = s2_block(args, design, run_info, ctx)
    if collapse is not None:
        summary["collapse"] = collapse
    if b2 is not None:  # the B2 summary or status record read, with its tree
        summary["b2_input"] = {"path": b2["path"], "sha256": b2["sha256"], "kind": b2["kind"],
                               "git": b2.get("git")}  # fmt: skip
        if b2["kind"] == B2_STATUS:  # B2 runs that failed their run checks, if any
            summary["b2_input"]["failed_runs"] = b2.get("failed_runs") or []
        if b2.get("full_failure"):  # B2's full analysis stopped on a check only it makes
            summary["b2_input"]["full_failure"] = b2["full_failure"]
    cov = summary["coverage"]
    demote = {}
    if spec and "h2" in spec:
        # every design pair analysed: the realised near set is the design's (u2: a pair outside
        # H3's fit alone is analysed and in H2's near set)
        cov["h2_power_realised"] = h2_realised(spec, h2_power, design["pairs"], analysed,
                                               args.b0_ci, cov["pairs_complete"],
                                               study=args.study)  # fmt: skip
        if cov["h2_power_realised"]["demotes"]:
            demote["h2"] = H2_REALISED_DEMOTED
    if spec and "h3" in spec and not cov["h3"]["meets"]:
        demote["h3"] = S2_H3_COVERAGE_DEMOTED if s2 else H3_COVERAGE_DEMOTED
    if spec_record is not None:
        summary["analysis_spec"] = spec_record
    if seed_rule:
        summary["seed_rule"] = {"f12": str(args.f12), **seed_rule}
    if h2_power:
        summary["h2_power"] = h2_power
    if len(results) and len(ctx["seeds"]) >= 2:
        inputs = _joint_inputs(results)
        J = prior_exp.joint_bootstrap(inputs, ctx["seeds"], n_boot=args.n_boot, seed=args.seed,
                                      seed_mode=args.seed_mode, singletons=singles)  # fmt: skip
        summary["joint"] = _cis(J)
        features = [r["features"] for r in results]
        near = near_from_b0(args.b0_ci, inputs) if spec and "h2" in spec else None
        kind = spec["ci"] if spec else "joint"
        nc = (named_contrast(design, J, kind) if not s2 else
              {"status": "not computed: Study 2 registers no named contrast"})  # fmt: skip
        if nc.get("status") != "computed" and design.get("named_descriptive_pairs"):
            # the named pairs not analysed, each skipped as incomplete under the coverage rule
            sk = {(tuple(x["S"]), x["j"]) for x in skipped}
            lack = [(tuple(x["S"]), x["j"]) for x in design["named_descriptive_pairs"]
                    if (tuple(x["S"]), x["j"]) not in analysed]  # fmt: skip
            if lack and all(k in sk for k in lack):
                nc["skipped_incomplete"] = [["+".join(S), j] for S, j in lack]
        summary["descriptive"] = {"named_contrast": nc,
                                  # the descriptive Bayes-map readings
                                  "bayes_map": bayes_map_readings(results)}  # fmt: skip
        # the seed-replicate t: each registered statistic per seed
        st = (seed_t_analysis(spec, inputs, singles, features, near, ctx["seeds"], args.n_boot,
                              args.seed) if spec and spec.get("inference") == SEED_T else None)  # fmt: skip
        if spec:
            summary["confirmatory"] = confirmatory(spec, J, features, near, args, b2,
                                                   demote=demote, seed_t=st)  # fmt: skip

        # the instability rule's sensitivity analysis: remove every unstable run, and any pair
        # left without a stable run in one of its priors; with --collapse-ref, the same mechanics
        # without the collapsed runs (a) and without both (b)
        blocks = {SENS_UNSTABLE: unstable_runs}
        if collapse is not None:
            blocks[SENS_COLLAPSED] = collapsed_runs
            blocks[SENS_UNION] = unstable_runs + [r for r in collapsed_runs
                                                  if r not in unstable_runs]  # fmt: skip
        for key, removed in blocks.items():
            summary[key] = sensitivity_block(
                key, removed, results=results, inputs=inputs, features=features, near=near,
                singles=singles, seeds=ctx["seeds"], spec=spec, args=args, J=J, st=st, b2=b2,
                demote=demote, need_single=need_single, cov=cov)  # fmt: skip
        if spec and summary.get("confirmatory"):
            # the collapse reading of each confirmatory conclusion
            summary["confirmatory"]["line41"] = line41_block(summary, b2)
        if spec:
            summary["registered_complete"] = (registered_complete_s2(spec, summary) if s2
                                              else registered_complete(spec, summary))  # fmt: skip
    (out / "prior_summary.json").write_text(json.dumps(summary, indent=1, default=_json))
    if rows:
        with open(out / "pairs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(results)} pairs analysed, {len(skipped)} skipped; wrote "
          f"{out / 'prior_summary.json'}")  # fmt: skip


def _json(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON serializable: {type(x)}")


if __name__ == "__main__":
    main()
