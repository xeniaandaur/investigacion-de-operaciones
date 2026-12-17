"""Normalizaciones, pesos CRITIC, TOPSIS y suma ponderada (SAW).

Convención: X es una matriz m x n (alternativas x criterios). Todos los
criterios del estudio son de beneficio; se admite un vector `types` con +1
(beneficio) y -1 (costo) para generalidad y para la verificación con casos
publicados.
"""
from __future__ import annotations

import numpy as np


def _types(n, types):
    t = np.ones(n) if types is None else np.asarray(types, dtype=float)
    if t.shape != (n,) or not np.all(np.isin(t, (-1, 1))):
        raise ValueError("types debe ser un vector de +1/-1 de largo n")
    return t


def normalize_vector(X, types=None):
    """r_ij = x_ij / sqrt(sum_i x_ij^2). Para costos se usa 1 - r_ij solo en SAW;
    TOPSIS maneja la dirección en los puntos ideales, por eso aquí no se invierte."""
    X = np.asarray(X, dtype=float)
    norm = np.sqrt((X ** 2).sum(axis=0))
    if np.any(norm == 0):
        raise ValueError("criterio con todos los valores en cero")
    return X / norm


def normalize_minmax(X, types=None):
    """z_ij = (x_ij - min) / (max - min) para beneficio; (max - x_ij)/(max - min) para costo."""
    X = np.asarray(X, dtype=float)
    t = _types(X.shape[1], types)
    lo, hi = X.min(axis=0), X.max(axis=0)
    rng = hi - lo
    if np.any(rng == 0):
        raise ValueError("criterio constante: min-max no está definida")
    Z = (X - lo) / rng
    return np.where(t > 0, Z, 1 - Z)


def critic_weights(X, types=None, return_parts=False, normalization="minmax"):
    """Pesos CRITIC (Diakoulaki et al., 1995).

    C_j = sigma_j * sum_k (1 - rho_jk);  w_j = C_j / sum_k C_k,
    con sigma_j la desviación estándar muestral (ddof=1) de la columna normalizada
    y rho la correlación de Pearson entre columnas normalizadas.
    normalization="minmax" es la definición original; "vector" es la variante
    calculada sobre la misma matriz que usa TOPSIS (rho no cambia: Pearson es
    invariante a transformaciones afines crecientes; solo cambia sigma).
    """
    Z = normalize_minmax(X, types) if normalization == "minmax" else normalize_vector(X)
    sigma = Z.std(axis=0, ddof=1)
    rho = np.corrcoef(Z, rowvar=False)
    C = sigma * (1 - rho).sum(axis=1)
    # Caso degenerado: todas las columnas perfectamente correlacionadas (una alternativa
    # domina en todos los criterios, p. ej. m = 2 con dominancia): C = 0 y w = 0/0.
    # Se declara pesos iguales en ese caso.
    w = C / C.sum() if C.sum() > 1e-12 else np.full(len(C), 1 / len(C))
    if return_parts:
        return w, {"sigma": sigma, "rho": rho, "C": C}
    return w


def topsis(X, w, types=None, normalization="vector"):
    """Cercanía relativa CC_i = D-_i / (D+_i + D-_i) en [0, 1]."""
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    t = _types(X.shape[1], types)
    if normalization == "vector":
        R = normalize_vector(X)
        V = R * w
        best = np.where(t > 0, V.max(axis=0), V.min(axis=0))
        worst = np.where(t > 0, V.min(axis=0), V.max(axis=0))
    elif normalization == "minmax":
        R = normalize_minmax(X, t)  # ya orientada a beneficio
        V = R * w
        best, worst = V.max(axis=0), V.min(axis=0)
    else:
        raise ValueError(normalization)
    d_pos = np.sqrt(((V - best) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - worst) ** 2).sum(axis=1))
    return d_neg / (d_pos + d_neg)


def saw(X, w, types=None, normalization="minmax"):
    """Suma ponderada S_i = sum_j w_j z_ij."""
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    t = _types(X.shape[1], types)
    if normalization == "minmax":
        Z = normalize_minmax(X, t)
    elif normalization == "vector":
        R = normalize_vector(X)
        Z = np.where(t > 0, R, 1 - R)
    else:
        raise ValueError(normalization)
    return Z @ w


def rank_desc(scores):
    """Posición 1 = mayor puntaje. Empates: rango promedio."""
    from scipy.stats import rankdata
    return rankdata(-np.asarray(scores, dtype=float), method="average")
