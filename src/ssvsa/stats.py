"""Concordancia entre órdenes: tau de Kendall con p exacto por permutación, Holm, Spearman."""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import kendalltau, spearmanr


def _tau_b_batch(a, B):
    """tau-b entre el vector a y cada fila de B (vectorizado)."""
    iu = np.triu_indices(len(a), 1)
    sa = np.sign(a[:, None] - a[None, :])[iu]
    SB = np.sign(B[:, :, None] - B[:, None, :])[:, iu[0], iu[1]]
    num = (SB * sa).sum(axis=1)
    den = np.sqrt((sa != 0).sum() * (SB != 0).sum(axis=1))
    return num / den


def kendall_exact(a, b, max_exact=8, n_perm=100_000, seed=0):
    """tau-b y p bilateral por permutación: exacta (todas las m! permutaciones)
    si m <= max_exact; si no, Montecarlo con n_perm permutaciones y semilla fija."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    tau = float(_tau_b_batch(a, b[None, :])[0])
    m = len(a)
    exact = m <= max_exact
    if exact:
        B = b[np.array(list(itertools.permutations(range(m))))]
    else:
        rng = np.random.default_rng(seed)
        B = np.array([rng.permutation(b) for _ in range(n_perm)])
    taus = np.concatenate([_tau_b_batch(a, B[i:i + 20000]) for i in range(0, len(B), 20000)])
    p = float(np.mean(np.abs(taus) >= abs(tau) - 1e-12))
    if not exact:
        p = (p * len(B) + 1) / (len(B) + 1)  # estimador insesgado (Phipson y Smyth, 2010)
    return {"tau": tau, "p": p, "n_perm": len(B), "exact": exact,
            "min_p": 2 / math.factorial(m) if exact else None}


def holm(pvals):
    """Corrección de Holm-Bonferroni; devuelve p ajustados en el orden original."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    k = len(p)
    adj = np.empty(k)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (k - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def spearman(a, b):
    r = spearmanr(a, b)
    return {"rho": float(r.statistic), "p": float(r.pvalue)}


def boot_diff_spearman(r_a, r_b, target, n_boot=10_000, seed=0):
    """IC 95 % percentil de rho(a, target) - rho(b, target) por bootstrap pareado de establecimientos."""
    from scipy.stats import spearmanr as _sp
    r_a, r_b, target = map(lambda x: np.asarray(x, float), (r_a, r_b, target))
    obs = _sp(r_a, target).statistic - _sp(r_b, target).statistic
    rng = np.random.default_rng(seed)
    m = len(target)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, m, m)
        if len(np.unique(target[idx])) < 3:
            continue
        with np.errstate(all="ignore"):
            d = _sp(r_a[idx], target[idx]).statistic - _sp(r_b[idx], target[idx]).statistic
        if np.isfinite(d):
            diffs.append(d)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"dif": float(obs), "ic95_inf": float(lo), "ic95_sup": float(hi), "n_boot_validos": len(diffs)}
