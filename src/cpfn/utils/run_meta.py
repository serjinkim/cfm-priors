"""Run metadata: config copy, resolved task, git state, package versions.

Every training segment records the commit, whether the tree was dirty, and its training code
(training_code_id: the git object ids of src/ and scripts/train.py at HEAD). A resume may not
change the run's definition (check_resume); a change of training code between segments is
recorded, not refused.

script_git_state and input_git serve the scripts that write or read eval sets and B0 tables: they
refuse a dirty tree, or an input built from one, unless --allow-dirty, and return the record to
store. pool_manifest_inputs records which pool_manifest.json the trainer's family sets come from
and whether every set matches its listed SHA-256; training never refuses on it.
"""

import functools
import hashlib
import json
import platform
import socket
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

PACKAGES = ("numpy", "scipy", "torch", "transformers", "cpfn")
REPO = Path(__file__).resolve().parents[3]


def _git(*args):
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def git_state():
    """(commit hash or None, list of `git status --porcelain` lines)."""
    status = _git("status", "--porcelain")
    return _git("rev-parse", "HEAD"), ([] if not status else status.splitlines())


TRAINING_CODE = ("src", "scripts/train.py")  # what defines a training run's code


def training_code_id(commit="HEAD"):
    """{path: git object id} of TRAINING_CODE at `commit`, or None if any is unknown (no git
    checkout, or the commit is not in this clone). Equal ids mean byte-identical code; only
    tracked files count, so a dirty tree is reported by git_state, not here."""
    if not commit:
        return None
    ids = {p: _git("rev-parse", "--verify", "--quiet", f"{commit}:{p}") for p in TRAINING_CODE}
    return None if any(not v for v in ids.values()) else ids


def script_git_state(tool, allow_dirty):
    """The git record of a script that writes eval sets or B0 tables: {commit, dirty,
    allow_dirty}. Exits with a message for a tree with uncommitted changes unless allow_dirty."""
    commit, status = git_state()
    if status and not allow_dirty:
        raise SystemExit(
            f"{tool} refuses a tree with uncommitted changes ({'; '.join(status[:5])}); "
            "commit first, or pass --allow-dirty (recorded)"
        )
    return {"commit": commit, "dirty": bool(status), "allow_dirty": bool(allow_dirty)}


def _clean_git(git):
    return bool((git or {}).get("commit")) and (git or {}).get("dirty") is False


def manifest_builds(record, families=None):
    """The builds behind a manifest merged from several builds (make_evalsets.py --pool with
    "builds"): [{git, families}], one entry per build that last wrote one of
    `families` (default: every set the manifest lists), in build order, plus {git: {},
    families} for families no build lists. None for a record without "builds", which is judged
    by its top-level git alone. The top-level git of a merged manifest is the latest build's
    only, so an earlier dirty build whose sets are still in use would pass a top-level check."""
    builds = record.get("builds")
    if not builds:
        return None
    if families is None:
        families = [e.get("family") for e in record.get("sets", [])]
    last = {}
    for i, b in enumerate(builds):
        for f in b.get("families") or []:
            last[f] = i
    groups, unknown = {}, []
    for f in families:
        if f in last:
            groups.setdefault(last[f], []).append(f)
        else:
            unknown.append(f)
    out = [{"git": builds[i].get("git") or {}, "families": fs} for i, fs in sorted(groups.items())]
    return out + ([{"git": {}, "families": unknown}] if unknown else [])


def input_git(record, what, allow_dirty):
    """The git record {commit, dirty} of an input (a manifest or summary with a "git" entry),
    checked: an input built from a dirty tree, or with no known commit, is refused unless
    allow_dirty; then the returned record says it was accepted that way. A manifest merged from
    several builds is checked build by build (manifest_builds), and the record adds "builds"."""
    git = record.get("git") or {}
    builds = manifest_builds(record)
    if builds is None:
        ok, bad = _clean_git(git), git or "no git record"
    else:
        dirty = [b for b in builds if not _clean_git(b["git"])]
        ok, bad = (
            not dirty,
            "; ".join(f"{b['families']} from {b['git'] or 'no build'}" for b in dirty),
        )
    if ok:
        return git if builds is None else {**git, "builds": builds}
    if not allow_dirty:
        raise SystemExit(
            f"{what} was built from a dirty tree or an unknown commit ({bad}); "
            "rebuild it from a clean tree, or pass --allow-dirty (recorded)"
        )
    out = {
        "commit": git.get("commit"),
        "dirty": git.get("dirty"),
        "accepted_with_allow_dirty": True,
    }
    return out if builds is None else {**out, "builds": builds}


def pool_manifest_inputs(evalsets_dir, set_names, exp=None):
    """The record of the pool_manifest.json behind the family sets set_names in evalsets_dir:
    {path, sha256, git, builds, clean, sets, problems}. A problem is a set the manifest does not
    list, or one whose SHA-256 differs from it; clean means built from a clean tree at a known
    commit (for a merged manifest, every build that last wrote one of these sets)."""
    path = Path(evalsets_dir) / "pool_manifest.json"
    if not path.exists():
        return {"path": str(path), "sha256": None, "git": None, "builds": None, "clean": False,
                "sets": list(set_names), "problems": [f"{path} is missing"]}  # fmt: skip
    man = json.loads(path.read_text())
    git = man.get("git") or {}
    entries = {e["file"].removesuffix(".npz"): e for e in man.get("sets", [])}
    listed = {k: e["sha256"] for k, e in entries.items()}
    families = [entries[n].get("family") for n in set_names if n in entries]
    builds = manifest_builds(man, families)
    clean = _clean_git(git) if builds is None else all(_clean_git(b["git"]) for b in builds)
    problems = []
    for name in set_names:
        if name not in listed:
            problems.append(f"{name} is not in {path}")
        elif sha256_file(Path(evalsets_dir) / f"{name}.npz") != listed[name]:
            problems.append(f"{name}.npz differs from the SHA-256 in {path}")
    return {"path": str(path), "sha256": sha256_file(path), "git": man.get("git") or {},
            "builds": builds, "clean": clean, "sets": list(set_names),
            "problems": problems}  # fmt: skip


def sha256_file(path):
    """SHA-256 of a file (an eval set), cached while its size and mtime stay the same."""
    p = Path(path).resolve()
    st = p.stat()
    return _sha256_cached(str(p), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize=32)
def _sha256_cached(path, size, mtime_ns):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def package_versions():
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


# On a resume, only these may change: more steps, how often to save, log, and score, which
# eval sets to score, and comments. Everything else defines the training run.
# RESUME_FIXED overrides it: the curve settings fix what the outcome (the mean risk over the
# last three curve points) is computed on, so they may not change within a run.
RESUME_FIXED = (
    "eval.curve_sets",
    "eval.curve_tasks",
    "eval.curve_predictions",
    "eval.curve_full_steps",
)
RESUME_MAY_CHANGE = (
    "_comment",
    "eval",
    "training.train_steps",
    "training.save_every_steps",
    "training.keep_every_steps",
    "training.log_every_steps",
    "training.eval_every_steps",
)


def changed_paths(old, new, prefix=""):
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new)):
            path = f"{prefix}{k}"
            if k not in old or k not in new:
                out.append(path)
            else:
                out += changed_paths(old[k], new[k], path + ".")
        return out
    return [] if old == new else [prefix.rstrip(".")]


def _under(path, prefixes):
    return any(path == a or path.startswith(a + ".") for a in prefixes)


def check_resume(run_dir, cfg, seed, training_defaults):
    """Refuse a resume that would change the run: a different seed, or any config change
    outside RESUME_MAY_CHANGE (model, batch size, learning rate, curriculum, task, ...) or in
    RESUME_FIXED. train_steps may only grow. Training fields are compared with their defaults
    filled in.

    The training code (training_code_id) is compared with the run's last segment and the
    result is recorded.

    Returns None for a fresh run directory, else the record for the resumed segment:
    training_code_changed (True, False, or None if unverifiable) and training_code_before."""
    run_dir = Path(run_dir)
    if not (run_dir / "meta.json").exists():
        return None
    meta = json.loads((run_dir / "meta.json").read_text())
    if meta.get("seed") != seed:
        raise RuntimeError(f"{run_dir} belongs to seed {meta.get('seed')}, not {seed}")

    def merged(c):
        return {**c, "training": {**training_defaults, **c.get("training", {})}}

    old, new = merged(json.loads((run_dir / "config.json").read_text())), merged(cfg)
    bad = [
        p
        for p in changed_paths(old, new)
        if not _under(p, RESUME_MAY_CHANGE) or _under(p, RESUME_FIXED)
    ]
    if bad:
        raise RuntimeError(f"a resume of {run_dir} cannot change {', '.join(bad)}")
    if new["training"]["train_steps"] < old["training"]["train_steps"]:
        raise RuntimeError(
            f"train_steps may only increase on a resume ({old['training']['train_steps']} -> "
            f"{new['training']['train_steps']}); use a new run_name for a shorter run"
        )
    return _check_training_code(meta)


def _check_training_code(meta):
    last = (meta.get("resumes") or [meta])[-1]
    before = last.get("training_code") or training_code_id(last.get("git_hash"))
    now = training_code_id()
    changed = None if before is None or now is None else before != now
    return {"training_code_changed": changed, "training_code_before": before}


def _device_name(device):
    """The GPU's name (e.g. 'NVIDIA L40S') for a CUDA device, else 'cpu'."""
    if str(device).startswith("cuda"):
        import torch

        return torch.cuda.get_device_name(device)
    return "cpu"


def save_run_meta(run_dir, cfg, seed, device, resolved_task, extra=None):
    """Write config.json, resolved_task.json, and meta.json on the first start.

    resolved_task holds every value that defines the task, defaults included (for
    CausalLinear, the whole ConfoundingSpec), since the config lists only overrides. On a
    resume, a different resolved task is an error (the prior would change mid-run); a
    changed config (say, more train_steps) is saved as config.resume<k>.json and noted in
    meta.json. Every segment records its training code (training_code_id); extra (the record
    check_resume returns) is added to a resumed segment.
    """
    run_dir = Path(run_dir)
    commit, status = git_state()
    entry = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_hash": commit,
        "git_dirty": bool(status) if commit else None,  # None: not a git checkout
        "git_status": status,
        "training_code": training_code_id(commit),
        "versions": package_versions(),
        "argv": sys.argv,
        "host": socket.gethostname(),
        "device": str(device),
        "device_name": _device_name(device),
    }
    meta_path = run_dir / "meta.json"
    resolved_path = run_dir / "resolved_task.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if json.loads(resolved_path.read_text()) != json.loads(json.dumps(resolved_task)):
            raise RuntimeError(
                f"the resolved task differs from the one {run_dir} started with "
                "(did a prior default change?); start a new run"
            )
        resumes = meta.setdefault("resumes", [])
        if json.loads((run_dir / "config.json").read_text()) != json.loads(json.dumps(cfg)):
            name = f"config.resume{len(resumes) + 1}.json"
            (run_dir / name).write_text(json.dumps(cfg, indent=1, sort_keys=True))
            entry["config_changed"] = name
        resumes.append({**entry, **(extra or {})})
    else:
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=1, sort_keys=True))
        resolved_path.write_text(json.dumps(resolved_task, indent=1, sort_keys=True))
        meta = {"exp": cfg.get("exp"), "run_name": cfg.get("run_name"), "seed": seed, **entry}
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta
