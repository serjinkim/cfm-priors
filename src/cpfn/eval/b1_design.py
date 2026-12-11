"""B1's space-filling design.

The bank is fixed after B0. The design draws pairs (S, S + j) from it: S a subset with
1 <= |S| <= kmax, j a bank family outside S. Both priors of every pair are trained (uniform
weights), so Delta_N is measured on the pair.

The registered rule:
- Features of a candidate pair, each as ranks scaled to [0, 1] within its K = |S| stratum:
  log novelty of j to S (Bhattacharyya), the one distance axis; the signed relative difficulty
  d_rel = log R_Qj(f_j) - log R_P(f_P), the added family's own Bayes risk against the
  stratified Bayes risk of the prior S (uniform weights over its families' sets); and spread of
  S for K >= 2 (0 at K = 1, where it is 0 for every pair). Separability is not a feature.
  d_rel comes from Bayes risks only: bayes_risks computes them with bayes_map.risk on the bank's
  eval sets. Nothing here reads B0 stage b output. Without risks the difficulty axis falls back
  to log s_j (which ties 12 of the 20 bank families at s = 1); such a design is marked
  provisional and is not the registered rule.
- Strata: the draws go round K = 1, 2, ..., kmax. With k_weights, the next draw goes to the K
  whose (draws + 1) / weight is smallest (ties to the smaller K), so equal weights are the round,
  and a weight of 0.5 gives a stratum half the draws.
  Within each K the first pair is the first eligible one in the random order and every next one
  is the eligible candidate farthest (Euclidean in rank space) from the pairs already in that
  stratum (greedy maximin); the random order breaks ties.
- Forced pairs: the B2 anchor pairs ({W}, S) and ({M}, S), and any further pairs passed
  (B2's pairs, K = |S| = 1, from B2's manifest via make_b1_configs.py --force-b2), are put in
  first, with both their priors; they count for the strata, the cap, and the maximin.
- A cap on repeats of j: a candidate is eligible only if its j was the added family in
  fewer than j_cap(n) = max(2, ceil(1.5 (n + 1) / |bank|)) of the n pairs so far (all K). If no
  candidate of the chosen stratum is eligible, the cap is waived for that draw and the waiver is
  recorded.
- Singletons: every bank family whose singleton prior {k} the draw did not give is added,
  so every family has its alpha = 1 anchor in B1. Draws stop once the drawn priors together with
  all singletons reach n_priors, so n_priors counts the forced pairs and the singletons; a pair
  adds two priors at most, so n_priors_realised is n_priors or n_priors + 1 (or more when the
  singletons and forced pairs alone exceed it).
- Recorded: requested and realised numbers of priors; the analysis pair set, which is
  the design pairs; the other nested pairs among the priors, apart, as exploratory, each with its
  cluster (the parent prior S) for the prior-cluster bootstrap; forced pairs, the B2 anchors they
  lack (anchors_missing), singletons added, cap waivers, and the risks' SHA-256.
The randomness is the stream [DESIGN_TAG, seed]; the registered seed is 0.

Near pairs for H2: a candidate is marked near at design time by the registered marker
lemma_ub < 0.1 R_Pp_fPp (NEAR_MARKER), the C1 cap at the level of the H2 near definition, on B0
point columns that near_columns computes with bayes_map on the bank's eval sets (the same
numbers as stage b's table, which this module never reads). With a quota {K: q}, while a
stratum has fewer than q near-marked pairs (forced pairs count) and near-marked candidates of
it remain, its draw is restricted to them (the cap on j still applies, waived as above when it
leaves none); a stratum that runs out is recorded as a shortfall. Without a quota the marker
only labels the pairs and the draw is unchanged.

The registered values (make_b1_configs.rule_departures compares every design with them):
- REGISTERED_NEAR_QUOTA: at least 4 near-marked design pairs in each stratum K = 1 to 6 and at
  least 1 in each K = 7, 8 stratum that is drawn (CLI --near-quota
  1:4,2:4,3:4,4:4,5:4,6:4,7:1,8:1); entries above the largest K drawn are ignored;
- REGISTERED_K_EXTRA = registered_k_extra: K = 7 and 8 at weight 0.5 each when the budget rule
  gives n_priors = 300 (its cap), otherwise not drawn;
- NAMED_DESCRIPTIVE_PAIRS: ({S}, V4e1.6) and ({V4e1.6}, S) are both
  forced into the design (make_b1_configs.forced_pairs, after the B2 anchors and B2's manifest
  pairs), and their contrast is a named descriptive result, not confirmatory and not in the Holm
  family. space_filling_design's own default (forced=None: the B2 anchors) is unchanged.
"""

import hashlib
import json
import math
import multiprocessing
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from cpfn.eval import bayes_map
from cpfn.priors.families import mix_experts, novelty, spread
from cpfn.utils import rng as rng_streams
from cpfn.utils.run_meta import REPO

# The bank, fixed after B0 stage a: 9 scales, 5 direction families near S, 6 nested
# concentration families. Its one definition in code.
BANK = (
    "W", "I0.237", "I0.316", "M", "I0.75", "S", "I1.33", "I1.78", "I2.37",
    "V1e0.4", "V1e0.8", "V1e1.6", "V4e0.8", "V4e1.6",
    "D1_0.2", "D2_0.2", "D3_0.2", "D1_0.05", "D2_0.05", "D3_0.05",
)  # fmt: skip

# The B2 anchor pairs forced into B1: S added to W and S added to M, the earlier conf_* pairs.
# Further B2 pairs come from the B2 selection rule and are passed as `forced`.
B2_ANCHORS = ((("W",), "S"), (("M",), "S"))

# The two fixed sets every cell scores on its eval curve, next to its own and its pairs' sets
# (the curve contract with the trainer).
FIXED_CURVE_SETS = ("W", "S")

RULE = "the registered design rule"

# The registered design-time near marker
NEAR_LEVEL = 0.1
NEAR_MARKER = "lemma_ub < 0.1 R_Pp_fPp"

# The registered near-pair quota and K range; make_b1_configs.rule_departures compares every
# design with them.
# {K: the least number of near-marked design pairs in stratum K}; K = 7, 8 apply only when drawn
REGISTERED_NEAR_QUOTA = {1: 4, 2: 4, 3: 4, 4: 4, 5: 4, 6: 4, 7: 1, 8: 1}
REGISTERED_KMAX = 6  # K = 1 to 6 at equal weight; K = 7, 8 only by registered_k_extra
K_EXTRA_CAP = 300  # the budget rule's cap on the number of priors


def registered_k_extra(n_priors):
    """The registered --k-extra for a design of n_priors priors (the budget rule's n_priors):
    K = 7 and 8 at weight 0.5 each when the budget gives the cap of 300 priors, else none. It
    reads only the measured budget, never B0 output."""
    return "7:0.5,8:0.5" if n_priors >= K_EXTRA_CAP else ""


REGISTERED_K_EXTRA = registered_k_extra  # a function n_priors -> the --k-extra string

# (S, V4e1.6) in both directions: both pairs forced into the design; their contrast (B0's
# Delta_B/R 0.036 against 0.165 at stage a) is a named descriptive result, outside the Holm family.
NAMED_DESCRIPTIVE_PAIRS = ((("S",), "V4e1.6"), (("V4e1.6",), "S"))

# S, the K = 1 gate cell's step budget, read from its record
S_RECORD = REPO / "results" / "run0" / "run0_k1_strong_L8" / "pick_s_conf_s00.5_strong.json"


def step_budget():
    return int(json.loads(S_RECORD.read_text())["S"])


def keep_every_steps(S):
    """Snapshots every ceil(S/4) steps: about S/4, S/2, 3S/4; the final model is state.pt."""
    return math.ceil(S / 4)


def key(S):
    """The name of a prior: its families in bank order, joined by '+'."""
    return "+".join(S)


# Bayes risks for the difficulty axis -------------------------------------------------------

_R = {}  # a worker's sets and pool (set by _init)


def _init(sets, pool, n_tasks):
    cut = slice(None) if n_tasks is None else slice(0, n_tasks)
    _R.update(sets={k: {x: E[x][cut] for x in ("tau", "f", "logm")} for k, E in sets.items()},
              pool=pool)  # fmt: skip


def _risk_of(S):
    """R_P(f_P) for the prior S: the uniform-weight Bayes estimator's stratified risk over the
    sets of S's families (as bayes_map.pair_row's R_Pp_fPp)."""
    sets, pool = _R["sets"], _R["pool"]
    cols = bayes_map._cols(pool, S)
    w = 1.0 / len(S)
    return w * sum(bayes_map.risk(sets[k], cols, np.full(len(S), w)) for k in S)


def bayes_risks(sets, pool, bank, kmax=6, n_tasks=None, workers=1):
    """{bank, kmax, n_tasks, R_P}: R_P[key(S)] = R_P(f_P) for every S within the bank with
    1 <= |S| <= kmax. A singleton's is R_Qk(f_k), the family's own Bayes risk.

    sets: bayes_map.load_sets's sets (the bank's eval sets). n_tasks: use each set's first
    n_tasks tasks (all if None). workers > 1 splits the priors over processes; same numbers."""
    bank = list(bank)
    missing = [k for k in bank if k not in sets]
    if missing:
        raise ValueError(f"no set for {missing}")
    subsets = [S for m in range(1, kmax + 1) for S in combinations(bank, m)]
    if workers <= 1:
        _init(sets, pool, n_tasks)
        values = [_risk_of(S) for S in subsets]
    else:
        methods = multiprocessing.get_all_start_methods()
        ctx = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
        with ctx.Pool(workers, initializer=_init, initargs=(sets, pool, n_tasks)) as procs:
            values = procs.map(_risk_of, subsets, chunksize=64)
    return {
        "bank": bank,
        "kmax": kmax,
        "n_tasks": n_tasks,
        "R_P": {key(S): float(v) for S, v in zip(subsets, values)},
    }


def pair_key(S, j):
    """The name of a candidate pair (S, j) in the near columns: "<key(S)>|<j>"."""
    return f"{key(S)}|{j}"


def _u_of(S):
    """{j: U_j} for every bank family j outside S: E_j[(f_S - f_j)^2] on j's set, f_S the
    uniform-weight Bayes estimator of S (as bayes_map.pair_row's U_j)."""
    sets, pool = _R["sets"], _R["pool"]
    cols = bayes_map._cols(pool, S)
    w = np.full(len(S), 1.0 / len(S))
    out = {}
    for j in _R["bank"]:
        if j in S:
            continue
        E = sets[j]
        fS = mix_experts(E["f"][:, cols], E["logm"][:, cols], w)["f"]
        out[j] = float(np.mean((fS - E["f"][:, bayes_map._cols(pool, (j,))[0]]) ** 2))
    return out


def near_columns(sets, pool, bank, kmax=6, n_tasks=None, workers=1):
    """{bank, kmax, n_tasks, lemma_ub, R_Pp_fPp}: B0's point columns lemma_ub = U_j / (K + 1)
    and R_Pp_fPp (bayes_map.pair_row, uniform weights) for every candidate (S, j) within the bank
    with 1 <= |S| <= kmax, keyed by pair_key, from the bank's eval sets (never stage b's table).
    The design marks a candidate near when lemma_ub < NEAR_LEVEL R_Pp_fPp. n_tasks and workers as
    in bayes_risks (same numbers with any number of workers)."""
    bank = list(bank)
    missing = [k for k in bank if k not in sets]
    if missing:
        raise ValueError(f"no set for {missing}")
    R = bayes_risks(sets, pool, bank, kmax=kmax + 1, n_tasks=n_tasks, workers=workers)["R_P"]
    subsets = [S for m in range(1, kmax + 1) for S in combinations(bank, m)]
    if workers <= 1:
        _init(sets, pool, n_tasks)
        _R["bank"] = bank
        U = [_u_of(S) for S in subsets]
    else:
        methods = multiprocessing.get_all_start_methods()
        ctx = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
        init = (sets, pool, n_tasks, bank)
        with ctx.Pool(workers, initializer=_init_near, initargs=init) as procs:
            U = procs.map(_u_of, subsets, chunksize=64)
    ub, rp = {}, {}
    for S, u in zip(subsets, U):
        for j, v in u.items():
            Pp = [k for k in bank if k in S or k == j]
            ub[pair_key(S, j)] = v / (len(S) + 1)
            rp[pair_key(S, j)] = R[key(Pp)]
    return {"bank": bank, "kmax": kmax, "n_tasks": n_tasks, "lemma_ub": ub, "R_Pp_fPp": rp}


def _init_near(sets, pool, n_tasks, bank):
    _init(sets, pool, n_tasks)
    _R["bank"] = bank


def _check_near(near, bank, kmax):
    if list(near["bank"]) != list(bank):
        raise ValueError(f"the near columns were computed for the bank {near['bank']}, not {bank}")
    for col in ("lemma_ub", "R_Pp_fPp"):
        vals = near[col]
        for m in range(1, kmax + 1):
            for S in combinations(bank, m):
                for j in bank:
                    if j not in S and pair_key(S, j) not in vals:
                        raise ValueError(f"the near columns lack {col} for {pair_key(S, j)} "
                                         f"(computed to kmax {near.get('kmax')}, needed {kmax})")  # fmt: skip
    bad = [k for k, v in near["R_Pp_fPp"].items() if not (math.isfinite(v) and v > 0)]
    bad += [k for k, v in near["lemma_ub"].items() if not (math.isfinite(v) and v >= 0)]
    if bad:
        raise ValueError(f"the near columns are not positive and finite for {bad[:5]}")


def risks_sha256(risks):
    """SHA-256 of the risks' canonical JSON (independent of the file's compression); also of
    the near columns."""
    text = json.dumps(risks, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _check_risks(risks, bank, kmax):
    if list(risks["bank"]) != list(bank):
        raise ValueError(f"the risks were computed for the bank {risks['bank']}, not {bank}")
    R = risks["R_P"]
    for m in range(1, kmax + 1):
        for S in combinations(bank, m):
            if key(S) not in R:
                raise ValueError(f"the risks lack R_P for {key(S)} (computed to kmax "
                                 f"{risks.get('kmax')}, needed {kmax})")  # fmt: skip
    bad = [k for k, v in R.items() if not (math.isfinite(v) and v > 0)]
    if bad:
        raise ValueError(f"the risks are not positive and finite for {bad[:5]}")


# Candidates and features -------------------------------------------------------------------


def candidate_pairs(bank, pool, kmax=6, risks=None, near=None):
    """Every (S, j) within the bank with 1 <= |S| <= kmax and j not in S, with its features.
    d_rel needs risks (bayes_risks); without them it is None. near (near_columns) adds
    near_ratio = lemma_ub / R_Pp_fPp and the marker near = near_ratio < NEAR_LEVEL; without it
    both are None."""
    unknown = [k for k in bank if k not in pool]
    if unknown:
        raise ValueError(f"not in the pool: {unknown}")
    R = None
    if risks is not None:
        _check_risks(risks, bank, kmax)
        R = risks["R_P"]
    if near is not None:
        _check_near(near, bank, kmax)
    out = []
    for m in range(1, kmax + 1):
        for S in combinations(bank, m):
            fams = [pool[k] for k in S]
            sp = spread(fams)
            for j in bank:
                if j in S:
                    continue
                nov = novelty(pool[j], fams)
                ratio = None
                if near is not None:
                    pk = pair_key(S, j)
                    ratio = near["lemma_ub"][pk] / near["R_Pp_fPp"][pk]
                out.append({
                    "S": list(S),
                    "j": j,
                    "Pp": [k for k in bank if k in S or k == j],
                    "K": m,
                    "spread": sp,
                    "novelty": nov,
                    "log_novelty": math.log(nov),
                    "log_s_j": math.log(pool[j].s),
                    "d_rel": None if R is None else math.log(R[j]) - math.log(R[key(S)]),
                    "near_ratio": ratio,
                    "near": None if ratio is None else bool(ratio < NEAR_LEVEL),
                })  # fmt: skip
    return out


def difficulty_axis(cands):
    """d_rel when every candidate has it, else log_s_j (a provisional design)."""
    return "d_rel" if cands and all(c["d_rel"] is not None for c in cands) else "log_s_j"


def rank_features(cands):
    """(n, 3) ranks of (log novelty, difficulty, spread) within each K stratum, scaled to
    [0, 1]; the spread column is 0 at K = 1."""
    axis = difficulty_axis(cands)
    X = np.array([[c["log_novelty"], c[axis], c["spread"]] for c in cands], dtype=float)
    K = np.array([c["K"] for c in cands])
    out = np.zeros_like(X)
    for k in np.unique(K):
        rows = np.flatnonzero(K == k)
        scale = max(len(rows) - 1, 1)
        for col in range(X.shape[1]):
            if col == 2 and k == 1:
                continue
            out[rows, col] = (rankdata(X[rows, col]) - 1) / scale
    return out


def min_spacing(X, chosen, cands):
    """The smallest rank-space distance between two chosen pairs of the same K."""
    best = np.inf
    for K in {cands[i]["K"] for i in chosen}:
        idx = [i for i in chosen if cands[i]["K"] == K]
        for a, b in combinations(idx, 2):
            best = min(best, float(np.linalg.norm(X[a] - X[b])))
    return best


def j_cap(n, bank_size):
    """The most pairs an added family j may already have when the (n + 1)-th pair is drawn."""
    return max(2, math.ceil(1.5 * (n + 1) / bank_size))


_j_cap = j_cap  # space_filling_design's j_cap argument shadows the name


def anchor_pairs(bank, kmax=6):
    """The B2 anchors (B2_ANCHORS) whose families are all in the bank, as ((S,), j)."""
    bank_set = set(bank)
    return [p for p in B2_ANCHORS if set(p[0]) | {p[1]} <= bank_set and len(p[0]) <= kmax]


def named_pairs(bank, kmax=REGISTERED_KMAX):
    """The named descriptive pairs (NAMED_DESCRIPTIVE_PAIRS) whose families are all in the bank,
    as ((S,), j)."""
    bank_set = set(bank)
    return [p for p in NAMED_DESCRIPTIVE_PAIRS
            if set(p[0]) | {p[1]} <= bank_set and len(p[0]) <= kmax]  # fmt: skip


def _forced_pairs(forced, bank, kmax):
    bank_set = set(bank)
    if forced is None:
        forced = anchor_pairs(bank, kmax)
    out = []
    for S, j in forced:
        S = tuple(S)
        outside = [k for k in (*S, j) if k not in bank_set]
        if outside:
            raise ValueError(f"forced pair ({key(S)}, {j}): {outside} not in the bank")
        if j in S or not 1 <= len(S) <= kmax or len(set(S)) != len(S):
            raise ValueError(f"forced pair ({key(S)}, {j}) needs 1 <= |S| <= {kmax}, j not in S")
        S = tuple(k for k in bank if k in S)
        if (S, j) not in out:
            out.append((S, j))
    return out


def _nested_pairs(priors, analysis, bank):
    """(P, j) with P and P + j both among the priors, not in the analysis pairs. Each carries
    its cluster for the prior-cluster bootstrap of the exploratory analyses: the parent prior P,
    whose runs every pair (P, P + j) shares."""
    have = {tuple(p) for p in priors}
    out = []
    for P in priors:
        for j in bank:
            if j in P:
                continue
            Pp = tuple(k for k in bank if k in P or k == j)
            if Pp in have and (key(P), j) not in analysis:
                out.append({"S": list(P), "j": j, "K": len(P), "Pp": list(Pp), "cluster": key(P)})
    return out


def space_filling_design(bank, pool, n_priors, kmax=6, seed=0, k_weights=None, risks=None,
                         forced=None, singletons=True, j_cap=True, near=None,
                         near_quota=None):  # fmt: skip
    """The registered design rule (module docstring); priors in (size, bank) order.

    near: near_columns's output (the design-time near marker); None leaves the pairs unmarked.
    near_quota: {K: q >= 0}, the least number of near-marked pairs per stratum (needs near);
    None draws without a quota. Strata above the largest K drawn are ignored.

    k_weights: {K: weight > 0} for K = 1 to its largest key, which is then kmax; default equal
    weights for K = 1 to kmax. risks: bayes_risks's output (the difficulty axis d_rel); None
    gives a provisional design on log s_j. forced: ((S, j), ...) put in first; None = the B2
    anchors within the bank. singletons: add every missing singleton prior. j_cap: cap repeats
    of j (False only to compare)."""
    cap_on = j_cap
    bank = list(bank)
    if k_weights is None:
        k_weights = {K: 1.0 for K in range(1, kmax + 1)}
    k_weights = {int(K): float(w) for K, w in k_weights.items()}
    if sorted(k_weights) != list(range(1, max(k_weights) + 1)) or min(k_weights.values()) <= 0:
        raise ValueError(f"k_weights must give a positive weight to K = 1 to its largest key: "
                         f"{k_weights}")  # fmt: skip
    kmax = max(k_weights)
    if near_quota is not None:
        if near is None:
            raise ValueError("a near-pair quota needs the near columns (near_columns)")
        near_quota = {int(K): int(q) for K, q in near_quota.items()}
        if min(near_quota.values(), default=0) < 0:
            raise ValueError(f"near-pair quota must be >= 0 per K: {near_quota}")
    cands = candidate_pairs(bank, pool, kmax, risks, near)
    singles = {(k,) for k in bank} if singletons else set()
    possible = {tuple(c["S"]) for c in cands} | {tuple(c["Pp"]) for c in cands} | singles
    if not 1 <= n_priors <= len(possible):
        raise ValueError(f"n_priors must be in 1..{len(possible)}, got {n_priors}")
    forced = _forced_pairs(forced, bank, kmax)
    X = rank_features(cands)
    index = {(tuple(c["S"]), c["j"]): i for i, c in enumerate(cands)}
    forced_idx = [index[p] for p in forced]
    jpos = {k: n for n, k in enumerate(bank)}
    J = np.array([jpos[c["j"]] for c in cands])
    Kc = np.array([c["K"] for c in cands])
    rng = rng_streams.stream(rng_streams.DESIGN_TAG, seed)
    order = rng.permutation(len(cands))
    is_forced = np.zeros(len(cands), dtype=bool)
    is_forced[forced_idx] = True
    strata = {}
    for K in range(1, kmax + 1):
        idx = order[(Kc[order] == K) & ~is_forced[order]]
        strata[K] = {"idx": idx, "alive": np.ones(len(idx), dtype=bool), "dmin": None}
    picks = {K: 0 for K in strata}
    is_near = np.array([bool(c["near"]) for c in cands])
    near_picks = {K: 0 for K in strata}
    quota = {K: (near_quota or {}).get(K, 0) for K in strata}
    restricted = 0
    jcount = np.zeros(len(bank), dtype=int)
    chosen, priors, waivers = [], set(), []

    def take(i):
        st = strata[cands[i]["K"]]
        d = np.linalg.norm(X[st["idx"]] - X[i], axis=1)
        st["dmin"] = d if st["dmin"] is None else np.minimum(st["dmin"], d)
        picks[cands[i]["K"]] += 1
        near_picks[cands[i]["K"]] += bool(is_near[i])
        jcount[J[i]] += 1
        chosen.append(i)
        priors.update({tuple(cands[i]["S"]), tuple(cands[i]["Pp"])})

    for i in forced_idx:
        take(i)
    while len(priors | singles) < n_priors:
        avail = [K for K in strata if strata[K]["alive"].any()]
        if not avail:
            break
        K = min(avail, key=lambda k: ((picks[k] + 1) / k_weights[k], k))
        st = strata[K]
        base = st["alive"]
        if near_picks[K] < quota[K]:
            near_left = base & is_near[st["idx"]]
            if near_left.any():  # below the quota: only near-marked candidates
                base = near_left
                restricted += 1
        ok = base
        if cap_on:
            cap = _j_cap(len(chosen), len(bank))
            ok = ok & (jcount[J[st["idx"]]] < cap)
            if not ok.any():
                waivers.append({"draw": len(chosen), "K": K, "cap": cap})
                ok = base
        if st["dmin"] is None:
            pos = int(np.flatnonzero(ok)[0])  # the first eligible one in the random order
        else:
            pos = int(np.argmax(np.where(ok, st["dmin"], -np.inf)))  # first maximum
        st["alive"][pos] = False
        take(int(st["idx"][pos]))
    added = [k for k in bank if (k,) in singles and (k,) not in priors]
    priors |= singles
    pairs = [{**cands[i], "forced": bool(is_forced[i])} for i in chosen]
    ordered = [list(p) for p in sorted(priors, key=lambda p: (len(p), [jpos[k] for k in p]))]
    axis = difficulty_axis(cands)
    near_info = None
    if near is not None:
        Kc_near = [c["K"] for c in cands if c["near"]]
        pairs_near = {K: sum(1 for p in pairs if p["K"] == K and p["near"]) for K in strata}
        near_info = {
            "marker": NEAR_MARKER,
            "level": NEAR_LEVEL,
            "columns": ["lemma_ub", "R_Pp_fPp"],
            "sha256": risks_sha256(near),
            "quota": None if near_quota is None else {str(K): q for K, q in near_quota.items()},
            "candidates_per_K": {str(K): Kc_near.count(K) for K in strata},
            "pairs_per_K": {str(K): v for K, v in pairs_near.items()},
            "restricted_draws": restricted,
            "shortfall": [
                {"K": K, "quota": quota[K], "near": pairs_near[K]}
                for K in strata
                if pairs_near[K] < quota[K]
            ],
        }
    return {
        "rule": RULE,
        "bank": bank,
        "n_priors": len(ordered),
        "n_priors_requested": n_priors,
        "n_priors_realised": len(ordered),
        "kmax": kmax,
        "k_weights": {str(K): w for K, w in k_weights.items()},
        "rng": {"tag": rng_streams.DESIGN_TAG, "seed": seed},
        "features": ["log_novelty", axis, "spread (K >= 2)"],
        "difficulty_axis": axis,
        "provisional": axis != "d_rel",
        "risks_sha256": None if risks is None else risks_sha256(risks),
        "j_cap": "max(2, ceil(1.5 (n + 1) / |bank|))" if cap_on else None,
        "cap_waivers": waivers,
        "forced_pairs": [{"S": list(S), "j": j} for S, j in forced],
        "anchors_missing": [{"S": list(S), "j": j} for S, j in B2_ANCHORS if (S, j) not in forced],
        "singletons_added": added,
        "near": near_info,
        "fixed_curve_sets": [k for k in FIXED_CURVE_SETS if k in bank],
        "pairs": pairs,
        "analysis_pairs": [{"S": p["S"], "j": p["j"], "K": p["K"]} for p in pairs],
        "exploratory_nested_pairs": _nested_pairs(
            ordered, {(key(p["S"]), p["j"]) for p in pairs}, bank
        ),
        "exploratory_cluster": "S",
        "priors": ordered,
    }


def curve_sets(design, prior):
    """The families a prior's cell scores at every eval-curve point (the curve contract): its
    own families, every j of a design pair whose smaller side S is this prior (bank order), and
    the fixed sets; no repeats. With these, every measure of the primary outcomes and of H2
    (net_P on Q_j included) has its tail mean on the curve."""
    prior = list(prior)
    js = {p["j"] for p in design["pairs"] if list(p["S"]) == prior}
    out = []
    for k in prior + [k for k in design["bank"] if k in js] + list(design["fixed_curve_sets"]):
        if k not in out:
            out.append(k)
    return out
