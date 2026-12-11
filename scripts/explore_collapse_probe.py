"""CL6 (exploratory): do predictions or weights change before a collapse? A CPU job.

[descriptive, exploratory] Do predictions or weights change before a collapse?

  tasks      per (run, set, curve step) from curve/pred_<set>_step<k>.npy and the set's tau:
             mean and SD of tau_hat, slope of tau_hat on tau, corr(tau_hat, tau), the share
             with |tau_hat| < 0.1 SD(tau), and R_net recomputed (it must equal the curve's to
             1e-12; the largest difference is in the manifest) -> task_stats.csv.gz
  snapshots  per snapshot file (model_<step>.pt, and state.pt's model as the final step): the
             total parameter norm, and per layer the LayerNorm gains (mean |g|, max |g|) and the
             query and key norms of c_attn with their product -> snapshot_stats.csv.gz

Reads run folders <runs>/<prior>/seed<k> (and --gate <root>/seed<k>); writes only under --out.
Collapsed runs are then compared with their siblings by CL5's machinery
(analysis/explore/collapse.py --cl6 <task_stats.csv.gz>).
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SMALL = 0.1  # |tau_hat| < SMALL x SD(tau) counts as "near zero"
PRED_RE = re.compile(r"^pred_(?P<set>.+)_step(?P<step>\d+)\.npy$")


def _git(allow_dirty):
    def g(*a):
        try:
            return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True,
                                  check=True).stdout.strip()  # fmt: skip
        except (OSError, subprocess.CalledProcessError):
            return None

    commit, status = g("rev-parse", "HEAD"), g("status", "--porcelain")
    if status and not allow_dirty:
        raise SystemExit("uncommitted changes: commit them or pass --allow-dirty")
    return {"commit": commit, "dirty": bool(status), "allow_dirty": bool(allow_dirty)}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _write_gz(path, rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]) if rows else ["empty"])
    w.writeheader()
    w.writerows(rows)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(buf.getvalue().encode())


def _run_dirs(root):
    return sorted(p for p in Path(root).glob("*/seed*") if p.is_dir())


def _collapsed_priors(path):
    d = json.loads(Path(path).read_text())
    return {r["run"].rsplit("/seed", 1)[0] for r in d["runs"]}


def _curve_rows(rd):
    out = {}
    for line in (rd / "eval_curve.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["step"], r["evalset"])] = r  # the last row of a repeated step
    return out


def task_stats(pred, tau):
    pred = np.asarray(pred, float)
    tau = np.asarray(tau, float)[: len(pred)]
    vt = tau.var()
    sd = pred.std()
    cov = float(np.mean((pred - pred.mean()) * (tau - tau.mean())))
    return {"n": len(pred), "mean_pred": float(pred.mean()), "sd_pred": float(sd),
            "slope": cov / vt, "corr": cov / (sd * np.sqrt(vt)) if sd > 0 else 0.0,
            "share_small": float(np.mean(np.abs(pred) < SMALL * np.sqrt(vt))),
            "R_net_recomputed": float(np.mean((pred - tau) ** 2))}  # fmt: skip


def cmd_tasks(a):
    keep = _collapsed_priors(a.collapse) if a.collapse else None
    taus, rows = {}, []
    roots = [("b1", a.runs)] + ([("gate", a.gate)] if a.gate else [])
    for block, root in roots:
        for rd in _run_dirs(root):
            prior = rd.parent.name if block == "b1" else "gate"
            if keep is not None and block == "b1" and prior not in keep:
                continue
            if not (rd / "eval_curve.jsonl").exists():
                continue
            curve = _curve_rows(rd)
            for f in sorted((rd / "curve").glob("pred_*_step*.npy")):
                m = PRED_RE.match(f.name)
                name, step = m["set"], int(m["step"])
                if name not in taus:
                    taus[name] = np.load(Path(a.evalsets) / f"{name}.npz")["tau"]
                st = task_stats(np.load(f), taus[name])
                row = curve.get((step, name), {})
                rows.append({"block": block, "prior": prior, "seed": int(rd.name[4:]),
                             "set": name, "step": step, **st,
                             "R_net_curve": row.get("R_net"), "R_bayes": row.get("R_bayes")})  # fmt: skip
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (r["block"], r["prior"], r["seed"], r["set"], r["step"]))
    _write_gz(out / "task_stats.csv.gz", rows)
    diffs = [abs(r["R_net_recomputed"] - r["R_net_curve"]) for r in rows
             if r["R_net_curve"] is not None]  # fmt: skip
    _manifest(out, a, {"n_rows": len(rows), "max_abs_R_net_diff": max(diffs) if diffs else None,
                       "small": SMALL})  # fmt: skip
    if diffs and max(diffs) > 1e-12:
        raise SystemExit(f"recomputed R_net differs from the curve by {max(diffs):.3g} > 1e-12")


def snapshot_stats(sd):
    rows = []
    tot = float(np.sqrt(sum(float((v.double() ** 2).sum()) for v in sd.values()
                            if hasattr(v, "dtype") and v.is_floating_point())))  # fmt: skip
    rows.append({"layer": "", "total_norm": tot})
    layers = sorted({int(m.group(1)) for k in sd for m in [re.search(r"\.h\.(\d+)\.", k)] if m})
    for i in layers:
        p = f"_backbone.h.{i}."
        w = sd[p + "attn.c_attn.weight"].double()
        e = w.shape[1] // 3
        q, k = w[:, :e], w[:, e : 2 * e]
        r = {"layer": i, "q_norm": float(q.norm()), "k_norm": float(k.norm()),
             "qk_norm_product": float(q.norm() * k.norm()),
             "qk_spectral": float(np.linalg.norm((q.T @ k).numpy(), 2))}  # fmt: skip
        for ln in ("ln_1", "ln_2"):
            g = sd[p + f"{ln}.weight"].double().abs()
            r[f"{ln}_gain_mean"] = float(g.mean())
            r[f"{ln}_gain_max"] = float(g.max())
        rows.append(r)
    if "_backbone.ln_f.weight" in sd:
        g = sd["_backbone.ln_f.weight"].double().abs()
        rows[0].update(ln_f_gain_mean=float(g.mean()), ln_f_gain_max=float(g.max()))
    return rows


def cmd_snapshots(a):
    import torch

    rows = []
    roots = [("b1", a.runs)] + ([("gate", a.gate)] if a.gate else [])
    for block, root in roots:
        for rd in _run_dirs(root):
            files = sorted(rd.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
            items = [(int(f.stem.split("_")[1]), f, False) for f in files]
            if (rd / "state.pt").exists():
                items.append((None, rd / "state.pt", True))
            for step, f, is_state in items:
                obj = torch.load(f, map_location="cpu", weights_only=False)
                sd = obj["model_state_dict"] if is_state else obj
                if is_state:
                    step = int(obj["train_step"]) + 1
                for r in snapshot_stats(sd):
                    rows.append({"block": block, "prior": rd.parent.name if block == "b1"
                                 else "gate", "seed": int(rd.name[4:]), "step": step,
                                 "file": f.name, **r})  # fmt: skip
    keys = list(dict.fromkeys(k for r in rows for k in r))
    rows = [{k: r.get(k, "") for k in keys} for r in rows]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_gz(out / "snapshot_stats.csv.gz", rows)
    _manifest(out, a, {"n_rows": len(rows)}, name="manifest_snapshots.json")


def _manifest(out, a, extra, name="manifest.json"):
    files = [p for p in sorted(out.iterdir()) if p.is_file() and not p.name.startswith("manifest")]
    man = {"script": "scripts/explore_collapse_probe.py", "ids": ["CL6", "CL8"],
           "command": a.cmd, "args": {k: v for k, v in vars(a).items() if k != "func"},
           "git": _git(a.allow_dirty), "caption_prefix": "[descriptive, exploratory]",
           "outputs": [{"path": p.name, "size": p.stat().st_size, "sha256": _sha(p)}
                       for p in files], **extra}  # fmt: skip
    (out / name).write_text(json.dumps(man, indent=1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks")
    t.add_argument("--runs", required=True)
    t.add_argument("--evalsets", required=True)
    t.add_argument("--gate", default=None)
    t.add_argument("--collapse", default=None, help="results/collapse/b1.json: only priors with "
                   "a collapsed run (all their seeds)")  # fmt: skip
    t.add_argument("--out", required=True)
    t.add_argument("--allow-dirty", action="store_true")
    t.set_defaults(func=cmd_tasks)
    s = sub.add_parser("snapshots")
    s.add_argument("--runs", required=True)
    s.add_argument("--gate", default=None)
    s.add_argument("--out", required=True)
    s.add_argument("--allow-dirty", action="store_true")
    s.set_defaults(func=cmd_snapshots)
    a = ap.parse_args(argv)
    _git(a.allow_dirty)
    a.func(a)
    return a


if __name__ == "__main__":
    main()
