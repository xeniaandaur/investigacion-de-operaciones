"""Verificación: el modelo implementado es el formulado.

(a) matriz 3x3 calculada a mano (valores escritos en el artículo y en la planilla
    verificacion_3x3.xlsx), (b) contraste con pymcdm, (c) propiedades:
    pesos suman 1, puntajes en [0,1], dominancia respetada.
"""
from __future__ import annotations

import numpy as np

from .mcda import critic_weights, saw, topsis

# Matriz pequeña de verificación (3 alternativas x 3 criterios de beneficio)
X3 = np.array([[10.0, 20.0, 5.0],
               [20.0, 10.0, 15.0],
               [30.0, 30.0, 10.0]])

# Valores esperados obtenidos a mano (ver docs/verificacion_3x3.md); se rellenan
# en tests/test_hand.py a partir del desarrollo paso a paso.


def check_against_pymcdm(X, tol=1e-10):
    from pymcdm import methods, weights
    from pymcdm.normalizations import minmax_normalization, vector_normalization
    X = np.asarray(X, float)
    types = np.ones(X.shape[1])
    w_ours = critic_weights(X)
    w_ref = weights.critic_weights(X)
    cc_ours = topsis(X, w_ours)
    cc_ref = methods.TOPSIS(vector_normalization)(X, w_ref, types)
    s_ours = saw(X, w_ours)
    s_ref = methods.WSM(minmax_normalization)(X, w_ref, types)
    cc_mm = topsis(X, w_ours, normalization="minmax")
    cc_mm_ref = methods.TOPSIS(minmax_normalization)(X, w_ref, types)
    res = {
        "max_abs_diff_weights": float(np.max(np.abs(w_ours - w_ref))),
        "max_abs_diff_topsis_vector": float(np.max(np.abs(cc_ours - cc_ref))),
        "max_abs_diff_topsis_minmax": float(np.max(np.abs(cc_mm - cc_mm_ref))),
        "max_abs_diff_saw": float(np.max(np.abs(s_ours - s_ref))),
    }
    res["ok"] = all(v < tol for v in res.values())
    return res


def check_properties(X, w, scores):
    X = np.asarray(X, float)
    out = {"weights_sum_1": bool(abs(np.sum(w) - 1) < 1e-12),
           "scores_in_unit": bool(np.all((scores >= -1e-12) & (scores <= 1 + 1e-12)))}
    viol = []
    m = len(X)
    for a in range(m):
        for b in range(m):
            if a != b and np.all(X[a] >= X[b]) and np.any(X[a] > X[b]) and scores[a] < scores[b] - 1e-12:
                viol.append((a, b))
    out["dominance_violations"] = viol
    out["ok"] = out["weights_sum_1"] and out["scores_in_unit"] and not viol
    return out


def rank_reversal_drop_one(X, method, w_fn=critic_weights, **kw):
    """Quita una alternativa a la vez, recalcula pesos y puntajes, y reporta
    pares cuyo orden relativo se invierte respecto del conjunto completo."""
    X = np.asarray(X, float)
    m = len(X)
    full = method(X, w_fn(X), **kw)
    events = []
    for k in range(m):
        keep = [i for i in range(m) if i != k]
        Xs = X[keep]
        s = method(Xs, w_fn(Xs), **kw)
        for ia in range(len(keep)):
            for ib in range(ia + 1, len(keep)):
                a, b = keep[ia], keep[ib]
                if np.sign(full[a] - full[b]) * np.sign(s[ia] - s[ib]) < 0:
                    events.append({"removed": k, "pair": (a, b)})
    return events
