# Ported from icl-bayesian-prism/src/tasks.py@3134708 (MIT). Changes: squared_error and mean_squared_error unchanged; LinearRegression reduced to the default case (w ~ N(0, I), y = scale x'w) and draws x itself from numpy's (seed, step) RNG; CausalLinear, FamilyMixture, and build_task are new.
#
# MIT License
#
# Copyright (c) 2024 Madhur Panwar, Kabir Ahuja, Navin Goyal
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# icl-bayesian-prism derives from in-context-learning (Garg et al., MIT); its notice:
#
# MIT License
#
# Copyright (c) 2022 Dimitris Tsipras, Shivam Garg
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Tasks for the GPT-2 trainer, in the Garg et al. task interface.

The interface follows Garg et al. and Panwar et al. (get_metric, get_training_metric, a
batch of prompts per step), but each task here draws its inputs too: for CausalLinear, T
depends on X through gamma. So `sample` returns the whole batch. CausalLinear draws it
with priors/linear.py and FamilyMixture with priors/families.py, the same samplers the
exact references and the eval sets use; no prior hyperparameter lives
here. LinearRegression is Garg's task, for the RUN-0 replication.
"""

from dataclasses import asdict, replace

import numpy as np
import torch

from cpfn.priors.families import (
    DesignSpec,
    FamilyPrior,
    _draw_family,
    candidate_pool,
    sample_families,
)
from cpfn.priors.linear import ConfoundingSpec, sample_confounding
from cpfn.utils import rng as rng_streams


def squared_error(ys_pred, ys):
    return (ys - ys_pred).square()


def mean_squared_error(ys_pred, ys):
    return (ys - ys_pred).square().mean()


class CausalLinear:
    """Confounded linear tasks Y = tau T + beta'X + noise, families mixed with weight alpha.

    x-tokens are [x, t] (n_dims = d + 1) and y-tokens carry the observed, noisy y. The
    training target at each x-token is the noise-free mean tau t + beta'x by default
    (target="mean"), or the observed y (target="noisy").

    mix_level="task" draws the family per task (default); "batch" draws one family per
    batch, as Panwar et al. do for their mixtures.
    """

    def __init__(self, spec, alpha, mix_level="task", target="mean"):
        if spec.s_gamma0 != spec.s_gamma1:
            # ancillarity: the design (X, T) must not depend on the family. With family-specific
            # gamma scales, T | X (and the query's own t) would carry family information, so the
            # two-query slope would not equal E[tau | D]
            raise ValueError(
                f"CausalLinear needs s_gamma0 == s_gamma1; got {spec.s_gamma0} and {spec.s_gamma1}"
            )
        if mix_level not in ("task", "batch"):
            raise ValueError(f"mix_level must be 'task' or 'batch', not {mix_level!r}")
        if target not in ("mean", "noisy"):
            raise ValueError(f"target must be 'mean' or 'noisy', not {target!r}")
        self.spec = spec
        self.alpha = alpha
        self.mix_level = mix_level
        self.target = target
        self.n_dims = spec.d + 1
        self.n_positions = spec.n_max + 1  # context up to n_max, plus the readout's query
        self.rng_tag = rng_streams.TRAIN_TAG

    def sample(self, n_points, batch_size, rng):
        """One batch as float32 arrays: xs (B, n, d+1), ys and target (B, n), tau and K (B,).

        n_points may be n_max + 1: the readout queries an eval task with n_max context pairs
        at position n_max, so training must reach that position. The sampler is then called
        with a spec padded to n_points; n is given explicitly, so the draws are the same.
        """
        if n_points > self.n_positions:
            raise ValueError(f"n_points = {n_points} exceeds n_max + 1 = {self.n_positions}")
        spec = self.spec if n_points <= self.spec.n_max else replace(self.spec, n_max=n_points)
        family = None if self.mix_level == "task" else int(rng.random() < self.alpha)
        out = sample_confounding(
            spec,
            self.alpha,
            batch_size,
            rng,
            family=family,
            n=n_points,
            keep_raw=True,
            return_params=True,
        )
        d = self.spec.d
        raw = out["raw"][:, :n_points]
        xs, ys = raw[..., : d + 1], raw[..., d + 1]
        if self.target == "mean":
            X, T = raw[..., :d].astype(float), raw[..., d].astype(float)
            target = out["tau"][:, None] * T + np.einsum("bnd,bd->bn", X, out["beta"])
        else:
            target = ys
        return {
            "xs": np.ascontiguousarray(xs),
            "ys": np.ascontiguousarray(ys),
            "target": np.asarray(target, dtype=np.float32),
            "tau": out["tau"].astype(np.float32),
            "K": out["K"],
        }

    def resolved(self):
        """Every value that defines the task, with ConfoundingSpec's defaults filled in."""
        return {
            "setting": "confounding",
            "spec": asdict(self.spec),
            "alpha": self.alpha,
            "mix_level": self.mix_level,
            "target": self.target,
            "rng_tag": self.rng_tag,
        }

    @staticmethod
    def get_metric():
        return squared_error

    @staticmethod
    def get_training_metric():
        return mean_squared_error


class FamilyMixture:
    """A prior over candidate-pool families, drawn with
    families.sample_families, the sampler of the family eval sets.

    families: pool names (families.candidate_pool); weights: "uniform" or one non-negative
    weight per family, summing to 1; bank: optional pool names (the B1 bank), recorded with
    their definitions in resolved_task.json. Tokens, targets, mix levels, and padding to the
    readout's query position are CausalLinear's: with W and S and weights (1 - alpha, alpha)
    the batches are the same byte for byte (tested).

    label_token (the oracle arm): every x-token carries the family's one-hot over the
    prior's families between x and t, [x, label, t], so n_dims = d + 1 + K. The readout's query
    x is the context mean of every column but t, so the query carries the same label; the
    arm's Bayes reference is the family expert f_k.
    """

    def __init__(self, families, weights="uniform", mix_level="task", target="mean",
                 design=None, bank=None, label_token=False):  # fmt: skip
        design = design if design is not None else DesignSpec()
        pool = candidate_pool(design)
        families = list(families)
        unknown = [k for k in list(families) + list(bank or []) if k not in pool]
        if unknown:
            raise ValueError(f"unknown family {unknown}: not in families.candidate_pool")
        if isinstance(weights, str):
            if weights != "uniform":
                raise ValueError(f"weights must be 'uniform' or a list, not {weights!r}")
            weights = [1.0 / len(families)] * len(families) if families else []
        if bank is not None and not set(families) <= set(bank):
            raise ValueError(f"the bank {list(bank)} must hold the prior's families {families}")
        if mix_level not in ("task", "batch"):
            raise ValueError(f"mix_level must be 'task' or 'batch', not {mix_level!r}")
        if target not in ("mean", "noisy"):
            raise ValueError(f"target must be 'mean' or 'noisy', not {target!r}")
        self.prior = FamilyPrior(tuple(pool[k] for k in families), tuple(weights), design)
        self.pool_names = list(pool)
        self.pool = pool
        self.bank = None if bank is None else list(bank)
        self.mix_level = mix_level
        self.target = target
        self.label_token = bool(label_token)
        self.n_dims = design.d + 1 + (len(families) if self.label_token else 0)
        self.n_positions = design.n_max + 1  # context up to n_max, plus the readout's query
        self.rng_tag = rng_streams.TRAIN_TAG

    def label_of(self, family):
        """The one-hot label (K,) of a family of the prior (label_token runs)."""
        if family not in self.families:
            raise ValueError(f"fam_{family}: {family} is not a family of the prior {self.families}")
        return np.eye(len(self.families), dtype=np.float32)[self.families.index(family)]

    @property
    def families(self):
        return [f.name for f in self.prior.families]

    @property
    def weights(self):
        return list(self.prior.weights)

    def sample(self, n_points, batch_size, rng):
        """One batch as float32 arrays: xs (B, n, d+1), ys and target (B, n), tau and K (B,)."""
        if n_points > self.n_positions:
            raise ValueError(f"n_points = {n_points} exceeds n_max + 1 = {self.n_positions}")
        prior = self.prior
        design = prior.design
        if n_points > design.n_max:
            prior = replace(prior, design=replace(design, n_max=n_points))
        family = None
        if self.mix_level == "batch":  # one uniform, as CausalLinear's rng.random() < alpha
            family = int(_draw_family(np.array([rng.random()]), prior.weights)[0])
        out = sample_families(prior, batch_size, rng, family=family, n=n_points, keep_raw=True,
                              return_params=True)  # fmt: skip
        d = design.d
        raw = out["raw"][:, :n_points]
        xs, ys = raw[..., : d + 1], raw[..., d + 1]
        if self.label_token:  # [x, label, t]: the label is constant over the task's tokens
            onehot = np.eye(len(self.families), dtype=raw.dtype)[out["K"]]
            label = np.broadcast_to(onehot[:, None], (raw.shape[0], n_points, onehot.shape[1]))
            xs = np.concatenate([raw[..., :d], label, raw[..., d : d + 1]], axis=-1)
        if self.target == "mean":
            X, T = raw[..., :d].astype(float), raw[..., d].astype(float)
            target = out["tau"][:, None] * T + np.einsum("bnd,bd->bn", X, out["beta"])
        else:
            target = ys
        return {
            "xs": np.ascontiguousarray(xs),
            "ys": np.ascontiguousarray(ys),
            "target": np.asarray(target, dtype=np.float32),
            "tau": out["tau"].astype(np.float32),
            "K": out["K"],
        }

    def _defs(self, names):
        return [
            {"name": k, "s": self.pool[k].s, "w": list(self.pool[k].w),
             "pool_index": self.pool_names.index(k)}
            for k in names
        ]  # fmt: skip

    def resolved(self):
        """Every value that defines the task: each family's definition, the weights, the
        design with its defaults, and the bank's definitions."""
        out = {
            "setting": "family_mixture",
            "families": self._defs(self.families),
            "weights": self.weights,
            "bank": None if self.bank is None else self._defs(self.bank),
            "design": asdict(self.prior.design),
            "mix_level": self.mix_level,
            "target": self.target,
            "rng_tag": self.rng_tag,
            "pool": "cpfn.priors.families.candidate_pool",
        }
        if self.label_token:  # only then, so unlabelled runs keep the unlabelled resolved task
            out["label_token"] = True
            out["label_order"] = self.families
        return out

    @staticmethod
    def get_metric():
        return squared_error

    @staticmethod
    def get_training_metric():
        return mean_squared_error


class LinearRegression:
    """Garg et al.'s noise-free linear regression: x ~ N(0, I_d), w ~ N(0, I_d), y = scale x'w.

    The default case of Panwar et al.'s LinearRegression (no task pool, seeds, or
    transformation), with x drawn here, as their GaussianSampler does, from `rng`.
    """

    def __init__(self, n_dims, n_positions, scale=1):
        self.n_dims = n_dims
        self.n_positions = n_positions
        self.scale = scale
        self.rng_tag = rng_streams.REPLICATION_TAG

    def sample(self, n_points, batch_size, rng):
        xs = rng.standard_normal((batch_size, n_points, self.n_dims))
        w_b = rng.standard_normal((batch_size, self.n_dims))
        ys = (self.scale * np.einsum("bnd,bd->bn", xs, w_b)).astype(np.float32)
        return {"xs": xs.astype(np.float32), "ys": ys, "target": ys, "w": w_b}

    def resolved(self):
        return {
            "setting": "linear_regression",
            "n_dims": self.n_dims,
            "n_positions": self.n_positions,
            "scale": self.scale,
            "rng_tag": self.rng_tag,
        }

    @staticmethod
    def get_metric():
        return squared_error

    @staticmethod
    def get_training_metric():
        return mean_squared_error


def build_task(task_cfg):
    """A task from the config's "task" cell; setting is "confounding", "family_mixture", or
    "linear_regression"."""
    setting = task_cfg.get("setting", "confounding")
    if task_cfg.get("label_token") and setting != "family_mixture":
        raise ValueError(f"label_token needs a family_mixture task, not {setting!r}")
    if setting == "family_mixture":
        return FamilyMixture(
            task_cfg["families"],
            task_cfg.get("weights", "uniform"),
            mix_level=task_cfg.get("mix_level", "task"),
            target=task_cfg.get("target", "mean"),
            design=DesignSpec(**task_cfg.get("design", {})),
            bank=task_cfg.get("bank"),
            label_token=task_cfg.get("label_token", False),
        )
    if setting == "linear_regression":
        return LinearRegression(
            task_cfg["n_dims"], task_cfg["n_positions"], scale=task_cfg.get("scale", 1)
        )
    if setting != "confounding":
        raise ValueError(f"unknown task setting {setting!r}")
    return CausalLinear(
        ConfoundingSpec(**task_cfg.get("spec", {})),
        task_cfg["alpha"],
        mix_level=task_cfg.get("mix_level", "task"),
        target=task_cfg.get("target", "mean"),
    )


def to_tensors(batch, device):
    return {k: torch.from_numpy(batch[k]).to(device) for k in ("xs", "ys", "target")}
