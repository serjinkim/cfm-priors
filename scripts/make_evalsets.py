"""Build frozen evaluation sets with exact references (NumPy only).
Usage: python scripts/make_evalsets.py OUT_DIR [N=20000] [--params]
       python scripts/make_evalsets.py OUT_DIR [N=20000] --pool [--families A,B,...]
                                       [--earlier-dir DIR] [--allow-dirty]
The builders live in cpfn.priors.evalsets; the six confounding sets' definition is
cpfn.priors.earlier_sets.

--pool writes one set per candidate-pool family, fam_<name>.npz
(cpfn.priors.family_sets), and pool_manifest.json: N, the git commit, package versions, the
design, the pool, and per set its file, SHA-256, and seed. W, M, S reuse the seeds of
conf_s00.1_weak, conf_s00.5_weak, conf_s00.1_strong; for them --earlier-dir must hold those
sets (same N), and the manifest records the earlier set's name, SHA-256, and whether raw, n,
tau are equal byte for byte. If any differs, the command fails and writes no manifest.
--families builds only the named families (default: the whole pool). If OUT_DIR already has a
pool_manifest.json, the build merges into it: the other sets' entries are
kept, a rebuilt family's entry is replaced in place, new ones are appended, and "builds" lists
each build's families, time, and commit (the top-level created_utc and git are the latest
build's). The merge is refused, before any set is written, if N, the design, or the pool
differ from the manifest's, or if a kept set's file is missing or no longer has its recorded
SHA-256.
--pool refuses a tree with uncommitted changes unless --allow-dirty, which the manifest records
(git.allow_dirty). Readers of the manifest (scripts/b0_map.py)
refuse a manifest built from a dirty tree unless they too are given --allow-dirty.

--params writes only <set>.params.npz next to each confounding set: the per-task beta and
gamma, with n, K, and tau to check them against the set, drawn again with the set's own seed
and return_params=True (which leaves the draws unchanged). The sets themselves are not
rewritten, since every run records their SHA-256; if a set in OUT_DIR does not match the
draws (another N), nothing is written for it and the command fails."""

import argparse
import json
import os
import sys
import time

import numpy as np

from cpfn.priors import family_sets
from cpfn.priors.earlier_sets import confounding_sets
from cpfn.priors.evalsets import build_confounding, build_effect
from cpfn.priors.families import DEFAULT_DESIGN, candidate_pool
from cpfn.priors.linear import ConfoundingSpec, sample_confounding
from cpfn.utils import run_meta


def write_params(out, N):
    bad = []
    for name, s0, qa, seed in confounding_sets():
        D = sample_confounding(
            ConfoundingSpec(s0=s0), qa, N, np.random.default_rng(seed), return_params=True
        )
        path = os.path.join(out, f"{name}.npz")
        if os.path.exists(path):
            E = np.load(path)
            if not all(np.array_equal(E[k], D[k]) for k in ("n", "K", "tau")):
                bad.append(name)
                continue
        keep = {k: D[k] for k in ("beta", "gamma", "n", "K", "tau")}
        np.savez_compressed(os.path.join(out, f"{name}.params.npz"), seed=seed, **keep)
    if bad:
        sys.exit(
            f"{', '.join(bad)} in {out} do not match the draws with N = {N}; no params written for them"
        )


def _existing_manifest(out, N, pool, families):
    """The manifest a build merges into, checked before any set is written; None if OUT_DIR
    has none. Exits if N, the design, or the pool differ, or a kept set changed."""
    path = os.path.join(out, "pool_manifest.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        old = json.load(f)
    here = {"N": N, "design": DEFAULT_DESIGN.__dict__, "pool": _pool_rows(pool)}
    for key, value in here.items():
        if json.loads(json.dumps(value)) != old.get(key):
            sys.exit(f"{path} has another {key}; build into another folder (nothing written)")
    for e in old["sets"]:
        if e["family"] in families:
            continue
        kept = os.path.join(out, e["file"])
        if not os.path.exists(kept) or run_meta.sha256_file(kept) != e["sha256"]:
            sys.exit(f"{e['file']} in {out} is missing or differs from {path} (nothing written)")
    return old


def _pool_rows(pool):
    return [
        {"name": k, "index": i, "s": f.s, "w": list(f.w)} for i, (k, f) in enumerate(pool.items())
    ]


def write_pool(out, N, families=None, earlier_dir=None, git=None):
    pool = candidate_pool()
    names = list(pool) if families is None else families.split(",")
    unknown = [k for k in names if k not in pool]
    if unknown:
        sys.exit(f"unknown families: {', '.join(unknown)}")
    earlier = [k for k in names if k in family_sets.SAME_TASKS_AS]
    if earlier and earlier_dir is None:
        sys.exit(
            f"{', '.join(earlier)} reuse the earlier sets' tasks: give --earlier-dir, the "
            f"directory of the conf_* sets built with N = {N}"
        )
    prev = _existing_manifest(out, N, pool, names)
    entries = []
    for name in names:
        E = family_sets.build_family_set(name, pool, N)
        file = f"{family_sets.set_name(name)}.npz"
        np.savez_compressed(os.path.join(out, file), **E)
        seed = family_sets.family_seed(name, pool)
        entry = {
            "family": name,
            "index": int(E["family_index"]),
            "file": file,
            "sha256": run_meta.sha256_file(os.path.join(out, file)),
            "seed": seed,
        }
        if name in family_sets.SAME_TASKS_AS:
            old_name = family_sets.SAME_TASKS_AS[name]
            old_path = os.path.join(earlier_dir, f"{old_name}.npz")
            if not os.path.exists(old_path):
                sys.exit(f"{old_name}.npz is not in {earlier_dir}; no manifest written")
            with np.load(old_path) as old:
                equal = family_sets.same_tasks(E, old)
            if not all(equal.values()):
                sys.exit(
                    f"fam_{name}: raw, n, tau differ from {old_name} in {earlier_dir} ({equal}); "
                    "the earlier sets must be built with the same N. No manifest written"
                )
            entry["same_tasks_as"] = {
                "name": old_name,
                "sha256": run_meta.sha256_file(old_path),
                "seed": seed["seed"],
                "equal": equal,
            }
        entries.append(entry)
        print(f"wrote {file}", flush=True)
    if git is None:
        commit, status = run_meta.git_state()
        git = {"commit": commit, "dirty": bool(status)}
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    builds = []
    if prev is not None:  # a rebuilt family keeps its place; new families come last
        new = {e["family"]: e for e in entries}
        kept = [new.pop(e["family"], e) for e in prev["sets"]]
        entries = kept + list(new.values())
        builds = prev.get("builds") or [{"created_utc": prev["created_utc"], "git": prev["git"],
                                         "families": [e["family"] for e in prev["sets"]]}]  # fmt: skip
    builds.append({"created_utc": created, "git": git, "families": names})
    manifest = {
        "builder": "scripts/make_evalsets.py --pool",
        "created_utc": created,
        "N": N,
        "git": git,
        "versions": run_meta.package_versions(),
        "design": DEFAULT_DESIGN.__dict__,
        "pool": _pool_rows(pool),
        "sets": entries,
        "builds": builds,
    }
    with open(os.path.join(out, "pool_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"wrote {len(names)} pool sets; pool_manifest.json in {out} lists {len(entries)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("N", nargs="?", type=int, default=20000)
    ap.add_argument("--params", action="store_true")
    ap.add_argument("--pool", action="store_true")
    ap.add_argument("--families", default=None)
    ap.add_argument("--earlier-dir", default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    out, N = args.out, args.N
    if args.pool:  # refuse before anything is written
        git = run_meta.script_git_state("make_evalsets.py --pool", args.allow_dirty)
        os.makedirs(out, exist_ok=True)
        write_pool(out, N, args.families, args.earlier_dir, git)
        return
    os.makedirs(out, exist_ok=True)
    if args.params:
        write_params(out, N)
        print("wrote eval-set params to", out)
        return
    with open(os.path.join(os.path.dirname(__file__), "effect_calibration.json")) as f:
        pre = json.load(f)
    for name, s0, qa, seed in confounding_sets():
        np.savez_compressed(f"{out}/{name}.npz", **build_confounding(s0, qa, N, seed))
    seed = confounding_sets()[-1][3]
    mu = pre["calibration"]["0.015"]
    s = pre["s"]
    for q, qa in (("base", 0.0), ("mix", 0.05)):
        seed += 1
        np.savez_compressed(f"{out}/eff_sep_{q}.npz", **build_effect(s, mu, qa, N, seed))
    print("wrote evaluation sets to", out)


if __name__ == "__main__":
    main()
