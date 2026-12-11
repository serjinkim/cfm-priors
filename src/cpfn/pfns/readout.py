"""Two-query tau readout for the in-context model.

Two sequences share a task's n context pairs and end in one query x-token at the context
mean x_bar, with t at t_bar - s_T and t_bar + s_T (context mean and sd of T, ddof = 0).
tau_hat = (f_plus - f_minus) / (2 s_T). The queries are separate sequences, so neither
sees the other. Binary T uses t = 0 and t = 1.

Because the Bayes predictive mean is linear in t, the slope equals E[tau | D] exactly for
the Bayes predictor; curvature in a network's predictions shows up as amortization error.
"""

import numpy as np
import torch


def query_points(xs, n, binary=False):
    """Query x (B, d) and the two t values (B,) each, from the first n[b] context points."""
    L = xs.shape[1]
    valid = (torch.arange(L, device=xs.device)[None, :] < n[:, None]).to(xs.dtype)
    cnt = valid.sum(1)
    x_bar = (xs[..., :-1] * valid[..., None]).sum(1) / cnt[:, None]
    if binary:
        return x_bar, torch.zeros_like(cnt), torch.ones_like(cnt)
    t = xs[..., -1]
    t_bar = (t * valid).sum(1) / cnt
    s_T = torch.sqrt((((t - t_bar[:, None]) ** 2) * valid).sum(1) / cnt)
    return x_bar, t_bar - s_T, t_bar + s_T


def _with_query(xs, ys, n, x_q, t_q):
    """Sequences of length max(n) + 1: context, then the query x-token at position n[b].

    Tokens after the query (padding) cannot affect its prediction under the causal mask;
    the query's own y slot is zero.
    """
    B = xs.shape[0]
    L = int(n.max()) + 1
    xq = torch.zeros(B, L, xs.shape[-1], dtype=xs.dtype, device=xs.device)
    yq = torch.zeros(B, L, dtype=ys.dtype, device=ys.device)
    m = min(L, xs.shape[1])
    keep = (torch.arange(m, device=xs.device)[None, :] < n[:, None]).to(xs.dtype)
    xq[:, :m] = xs[:, :m] * keep[..., None]
    yq[:, :m] = ys[:, :m] * keep
    rows = torch.arange(B, device=xs.device)
    xq[rows, n] = torch.cat([x_q, t_q[:, None]], dim=1)
    return xq, yq


def tau_hat(model, xs, ys, n, binary=False):
    """tau_hat (B,) from context tokens xs (B, L, d+1) = [x, t], ys (B, L), lengths n (B,)."""
    n = torch.as_tensor(n, device=xs.device, dtype=torch.long)
    x_q, t_minus, t_plus = query_points(xs, n, binary)
    rows = torch.arange(xs.shape[0], device=xs.device)
    f = []
    for t_q in (t_minus, t_plus):
        xq, yq = _with_query(xs, ys, n, x_q, t_q)
        f.append(model(xq, yq)[rows, n])
    return (f[1] - f[0]) / (t_plus - t_minus)


def tokens(raw, d, label=None):
    """x-tokens and y-tokens from raw rows [X, T, Y]: xs = [x, t], or [x, label, t] with a
    label (the oracle arm: the same one-hot in every token of the task)."""
    xs, ys = raw[..., : d + 1], raw[..., d + 1]
    if label is not None:
        lab = torch.as_tensor(np.asarray(label), dtype=raw.dtype, device=raw.device)
        lab = lab.expand(*raw.shape[:-1], lab.shape[-1])
        xs = torch.cat([raw[..., :d], lab, raw[..., d : d + 1]], dim=-1)
    return xs, ys


@torch.no_grad()
def predict_evalset(model, path, device, chunk=512, binary=False, label=None, n_tasks=None):
    """tau_hat (float64) for every task of a frozen eval set made by scripts/make_evalsets.py.
    label: the one-hot added to every token of a labelled (oracle-arm) model. n_tasks: only the
    set's first n_tasks tasks (the eval curve's eval.curve_tasks)."""
    E = np.load(path)
    raw, ns = E["raw"][:n_tasks], E["n"][:n_tasks]
    d = int(E["d"]) if "d" in E.files else raw.shape[-1] - 2  # family sets: raw is [X, T, Y]
    was_training = model.training
    model.eval()
    out = []
    for i in range(0, len(ns), chunk):
        r = torch.from_numpy(raw[i : i + chunk]).to(device)
        n = torch.from_numpy(ns[i : i + chunk]).to(device)
        xs, ys = tokens(r, d, label)
        out.append(tau_hat(model, xs, ys, n, binary).cpu().numpy())
    model.train(was_training)
    return np.concatenate(out).astype(np.float64)


@torch.no_grad()
def shuffle_sensitivity(model, xs, ys, n, generator):
    """Mean |tau_hat(shuffled context) - tau_hat| over tasks, in units of sd(tau_hat).

    A causal model is not order-invariant by construction, so this is measured and
    logged, not asserted (hub RUN-0).
    """
    n = torch.as_tensor(n, device=xs.device, dtype=torch.long)
    base = tau_hat(model, xs, ys, n)
    xs_s, ys_s = xs.clone(), ys.clone()
    for b in range(xs.shape[0]):
        perm = torch.randperm(int(n[b]), generator=generator).to(xs.device)
        xs_s[b, : n[b]] = xs[b, perm]
        ys_s[b, : n[b]] = ys[b, perm]
    shuffled = tau_hat(model, xs_s, ys_s, n)
    return float((shuffled - base).abs().mean() / base.std())


@torch.no_grad()
def order_variance(model, xs, ys, n, generator, n_perm=4):
    """Per-task variance (ddof = 1) of tau_hat over n_perm random orders of each context.

    A causal model is not order-invariant by construction; this measures how much its
    readout moves when only the order of the n context pairs changes.
    """
    n = torch.as_tensor(n, device=xs.device, dtype=torch.long)
    out = []
    for _ in range(n_perm):
        xs_s, ys_s = xs.clone(), ys.clone()
        for b in range(xs.shape[0]):
            perm = torch.randperm(int(n[b]), generator=generator).to(xs.device)
            xs_s[b, : n[b]] = xs[b, perm]
            ys_s[b, : n[b]] = ys[b, perm]
        out.append(tau_hat(model, xs_s, ys_s, n))
    return torch.stack(out).var(dim=0, unbiased=True)
