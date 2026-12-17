"""Generador de instancias sintéticas para el SSVSA (incertidumbre de los datos).

Cada réplica sintética es una matriz de decisión construida remuestreando, con
reemplazo, las unidades de tiempo observadas dentro de la ventana de la instancia:
  - registro de urgencia: semanas estadísticas, por bloques móviles de L semanas
    (Künsch, 1989), con los mismos índices para todos los hospitales, de modo que
    se conserva la correlación entre hospitales y la autocorrelación de corto plazo;
  - REM20: meses (los mismos para todos los hospitales); en la instancia peak cada
    mes se sortea con probabilidad proporcional a su fracción de días en la ventana.
Hospitalizaciones desde urgencia: solo se remuestrean días de meses informados
(dato faltante de Casablanca ene-jun 2024). Los criterios K1-K5 se recalculan con las mismas fórmulas que los datos reales
(sumando numeradores y denominadores). Parámetros: n réplicas, L y semilla.
"""
from __future__ import annotations

import calendar

import numpy as np
import pandas as pd

URG = ["Total", "resp", "menores15", "dias", "hosp", "dias_hosp"]
REM = ["DIAS_CAMAS_OCUPADAS", "DIAS_CAMAS_DISPONIBLES", "DIAS_ESTADA", "NUMERO_EGRESOS", "dias_mes"]


def weekly_urgency(u, codes, mask):
    """Tabla semana x hospital con atenciones totales, respiratorias, <15 y días observados."""
    x = u[mask & u.cod.isin(codes)]
    tot = x[x.IdCausa == 1].copy()
    tot["menores15"] = tot.Menores_1 + tot.De_1_a_4 + tot.De_5_a_14
    a = tot.groupby(["semana", "cod"]).agg(Total=("Total", "sum"), menores15=("menores15", "sum"),
                                           dias=("fecha", "nunique"))
    r = x[x.IdCausa == 2].groupby(["semana", "cod"]).Total.sum().rename("resp")
    xi = x[x.inf25]
    h = xi[xi.IdCausa == 25].groupby(["semana", "cod"]).Total.sum().rename("hosp")
    dh = xi[xi.IdCausa == 1].groupby(["semana", "cod"]).fecha.nunique().rename("dias_hosp")
    a = a.join(r).join(h).join(dh).fillna(0)
    weeks = sorted(a.index.get_level_values(0).unique())
    arr = np.stack([a.xs(w, level=0).reindex(codes)[URG].fillna(0).to_numpy(float) for w in weeks])
    return weeks, arr  # (semanas, m, 6)


def monthly_rem20(rem, codes, year, months):
    s = rem[(rem.PERIODO == year) & rem.MES.isin(months) & rem.CODIGO_ESTABLECIMIENTO.isin(codes)]
    g = s.groupby(["MES", "CODIGO_ESTABLECIMIENTO"])[REM[:-1]].sum()
    arr = []
    for mth in months:
        t = g.xs(mth, level=0).reindex(codes).fillna(0)
        t["dias_mes"] = calendar.monthrange(year, mth)[1]
        arr.append(t[REM].to_numpy(float))
    return np.stack(arr)  # (meses, m, 5)


def criteria(U, R, k1="corregido"):
    """U: (m, 6) sumas de urgencia; R: (m, 5) sumas REM20 -> matriz (m, 5) de K1..K5.
    K1: hospitalizaciones desde urgencia por día-cama disponible (días de meses informados)."""
    camas = R[:, 1] / R[:, 4]
    with np.errstate(divide="ignore", invalid="ignore"):
        K1 = np.where(U[:, 5] > 0, U[:, 4] / camas / U[:, 5], np.nan)
    if k1 == "original":  # criterio de la propuesta (defectuoso): atenciones por cama y día
        K1 = U[:, 0] / camas / U[:, 3]
    K2 = 100 * U[:, 1] / U[:, 0]
    K3 = 100 * U[:, 2] / U[:, 0]
    K4 = 100 * R[:, 0] / R[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        K5 = np.where(R[:, 3] > 0, R[:, 2] / R[:, 3], np.nan)
    return np.column_stack([K1, K2, K3, K4, K5])


def block_indices(n, L, rng):
    starts = rng.integers(0, max(n - L + 1, 1), size=int(np.ceil(n / L)))
    idx = np.concatenate([np.arange(s, s + L) for s in starts])[:n]
    return np.clip(idx, 0, n - 1)


def generate(Uw, Rm, n_rep, block, seed, month_probs=None, n_months=None, k1="corregido"):
    """Devuelve (n_rep, m, 5) matrices sintéticas."""
    rng = np.random.default_rng(seed)
    nW, nM = len(Uw), len(Rm)
    k = n_months or nM
    out = np.empty((n_rep, Uw.shape[1], 5))
    for b in range(n_rep):
        U = Uw[block_indices(nW, block, rng)].sum(axis=0)
        mi = rng.choice(nM, size=k, replace=True, p=month_probs)
        R = Rm[mi].sum(axis=0)
        out[b] = criteria(U, R, k1)
    return out
