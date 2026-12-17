"""Sensibilidad de un peso a la vez y análisis SMAA-2 sobre el espacio de pesos."""
from __future__ import annotations

import numpy as np
from scipy.stats import beta

from .mcda import rank_desc


def reweight(w, j, value):
    """Fija w_j = value y reajusta los demás en proporción a sus valores originales."""
    w = np.asarray(w, dtype=float)
    rest = np.delete(np.arange(len(w)), j)
    s = w[rest].sum()
    out = np.empty_like(w)
    out[j] = value
    out[rest] = (1 - value) * (w[rest] / s if s > 0 else np.full(len(rest), 1 / len(rest)))
    return out


def one_at_a_time(X, w, method, step=0.01, **kw):
    """Para cada criterio j recorre w_j en [0, 1] y registra la alternativa en primer lugar.

    Devuelve dict j -> (grid, top_idx) y, para cada j, el intervalo de w_j que
    contiene al peso base y dentro del cual se mantiene el primer lugar base.
    """
    base_top = int(np.argmax(method(X, w, **kw)))
    grid = np.round(np.arange(0, 1 + step / 2, step), 10)
    out = {}
    for j in range(len(w)):
        tops = np.array([int(np.argmax(method(X, reweight(w, j, g), **kw))) for g in grid])
        keep = tops == base_top
        # intervalo conexo que contiene el peso base
        i0 = int(np.argmin(np.abs(grid - w[j])))
        lo = i0
        while lo > 0 and keep[lo - 1]:
            lo -= 1
        hi = i0
        while hi < len(grid) - 1 and keep[hi + 1]:
            hi += 1
        out[j] = {"grid": grid, "top": tops, "stable_range": (grid[lo], grid[hi]) if keep[i0] else None}
    return base_top, out


def clopper_pearson(k, n, alpha=0.05):
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def smaa(X, method, n_samples=10_000, seed=20261212, **kw):
    """SMAA-2 con pesos uniformes en el simplex (Dirichlet(1,...,1)).

    Devuelve la matriz b[i, r] = proporción de vectores en que la alternativa i
    ocupa la posición r+1, sus intervalos de Clopper-Pearson al 95 % y el vector
    de pesos central de cada alternativa (media de los pesos con los que es 1.ª).
    """
    rng = np.random.default_rng(seed)
    m, n = np.asarray(X).shape
    W = rng.dirichlet(np.ones(n), size=n_samples)
    counts = np.zeros((m, m), dtype=int)
    central = np.zeros((m, n))
    for w in W:
        r = rank_desc(method(X, w, **kw))
        pos = np.clip(np.floor(r).astype(int) - 1, 0, m - 1)  # empates: posición inferior
        counts[np.arange(m), pos] += 1
        central[int(np.argmin(r))] += w
    b = counts / n_samples
    ci = np.array([[clopper_pearson(k, n_samples) for k in row] for row in counts])
    with np.errstate(invalid="ignore", divide="ignore"):
        central = central / counts[:, [0]]
    return {"acceptability": b, "ci": ci, "central_weights": central, "counts": counts, "seed": seed, "n": n_samples}
