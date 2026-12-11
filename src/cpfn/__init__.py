"""Exact Bayes references and evaluation tools for the causal-PFN composition project.

Everything here is NumPy/SciPy only. Posterior quantities are computed from the
sufficient statistics (Z'Z, Z'Y, Y'Y, n) with Z = [T, X], using (d+1)-dimensional
conjugate algebra, so cost per dataset is O(d^3) after the statistics are formed.
"""
from .priors.linear import ConfoundingSpec, EffectSpec, sample_confounding, sample_effect
from .priors import bayes
from .eval import decompose
