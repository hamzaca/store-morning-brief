"""Small statistics toolkit (numpy only).

Configs are compared on the SAME store-days, so comparisons are paired:
paired bootstrap CI of the mean difference, and a sign-flip permutation test.
(Welch's t-test assumes independent samples; here it would throw away the
pairing and lose power.)
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def mean(x: Sequence[float]) -> float:
    return float(np.mean(x)) if len(x) else float("nan")


def percentile(x: Sequence[float], p: float) -> float:
    return float(np.percentile(x, p)) if len(x) else float("nan")


def bootstrap_ci(x: Sequence[float], n: int = 4000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_test(a: Sequence[float], b: Sequence[float], n: int = 10000, seed: int = 0) -> dict[str, float]:
    """Difference a - b on paired samples: mean, 95% bootstrap CI, two-sided permutation p-value."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if len(d) < 2:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}
    lo, hi = bootstrap_ci(d, seed=seed)
    rng = np.random.default_rng(seed + 1)
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    p = float((np.sum(null >= abs(d.mean()) - 1e-12) + 1) / (n + 1))
    return {"diff": float(d.mean()), "ci_low": lo, "ci_high": hi, "p_value": p}


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):          # average ranks for ties
        idx = np.where(x == v)[0]
        ranks[idx] = ranks[idx].mean()
    return ranks


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def weighted_kappa(a: Sequence[int], b: Sequence[int], k: int = 5) -> float:
    """Quadratic-weighted Cohen's kappa for two raters on a 1..k scale."""
    a, b = np.asarray(a, dtype=int) - 1, np.asarray(b, dtype=int) - 1
    if len(a) < 2:
        return float("nan")
    o = np.zeros((k, k))
    for i, j in zip(a, b):
        o[i, j] += 1
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    den = (w * e).sum()
    return float(1 - (w * o).sum() / den) if den else float("nan")


def pareto_front(points: list[tuple[str, float, float]]) -> list[str]:
    """points = (name, cost, quality). A config is on the front when no other config
    is both cheaper-or-equal and better-or-equal (and strictly better on one)."""
    front = []
    for n, c, q in points:
        dominated = any((c2 <= c and q2 >= q) and (c2 < c or q2 > q) for n2, c2, q2 in points if n2 != n)
        if not dominated:
            front.append(n)
    return front
