"""Small statistics helpers: bootstrap interval of a mean, Spearman correlation (plain, partial, with an interval and a
permutation p-value) and a paired bootstrap over queries that reuses the same resamples for every comparison."""
from __future__ import annotations

import hashlib
import random
from typing import Optional

import numpy as np


def mean_ci(values, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and a 95% bootstrap interval over queries."""
    vals = list(values)
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = sum(vals) / n
    if n == 1:
        return m, m, m
    rng = random.Random(seed)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return m, means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]


def _ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    ranks, i = [0.0] * len(v), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> Optional[float]:
    """Rank correlation; None when there are fewer than 3 points or one side is constant."""
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = _ranks(list(x)), _ranks(list(y))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sxx * syy) ** 0.5


def permutation_p(x: list[float], y: list[float], n_perm: int = 5000, seed: int = 0) -> Optional[float]:
    """Two-sided p-value for |rho|: how often shuffling y gives a correlation at least this strong."""
    rho = spearman(x, y)
    if rho is None:
        return None
    rng = random.Random(seed)
    y2, hits = list(y), 0
    for _ in range(n_perm):
        rng.shuffle(y2)
        r = spearman(x, y2)
        hits += r is not None and abs(r) >= abs(rho) - 1e-12
    return (hits + 1) / (n_perm + 1)


def partial_spearman(x: list[float], y: list[float], z: list[float]) -> Optional[float]:
    """Spearman correlation of x and y after removing what both share with z (here: the training step).
    Descriptive only: with a dozen snapshots it has no usable p-value."""
    rxy, rxz, ryz = spearman(x, y), spearman(x, z), spearman(y, z)
    if rxy is None or rxz is None or ryz is None:
        return None
    den = ((1 - rxz ** 2) * (1 - ryz ** 2)) ** 0.5
    return None if den < 1e-9 else (rxy - rxz * ryz) / den


def spearman_ci(x: list[float], y: list[float], n_boot: int = 1000, seed: int = 0) -> Optional[tuple[float, float]]:
    """95% bootstrap interval of rho over snapshots (resampling the (x, y) pairs)."""
    n = len(x)
    if n < 4:
        return None
    rng, vals = random.Random(seed), []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        r = spearman([x[i] for i in idx], [y[i] for i in idx])
        if r is not None:
            vals.append(r)
    if len(vals) < max(20, n_boot // 10):
        return None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]


class Resampler:
    """Query resamples for paired bootstraps. The same indices are reused for every comparison on a dataset, so
    comparisons are consistent with each other, and the numbers are the same on every run (md5, not hash())."""

    def __init__(self, n_boot: int = 1000, seed: int = 0) -> None:
        self.n_boot, self.seed, self._cache = n_boot, seed, {}

    def idx(self, key: str, n: int) -> np.ndarray:
        if (key, n) not in self._cache:
            h = int.from_bytes(hashlib.md5(key.encode()).digest()[:4], "big")
            self._cache[(key, n)] = np.random.default_rng([self.seed, h]).integers(0, n, size=(self.n_boot, n))
        return self._cache[(key, n)]

    def boot_means(self, key: str, diffs: np.ndarray) -> np.ndarray:
        return diffs[self.idx(key, diffs.size)].mean(axis=1)


def summarize_boot(observed: float, boot: np.ndarray) -> dict:
    return {"diff": float(observed), "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)), "prob_a_better": float((boot > 0).mean())}


def verdict(ci_low: float, ci_high: float) -> str:
    return "better" if ci_low > 0 else "worse" if ci_high < 0 else "no clear difference"
