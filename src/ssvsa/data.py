"""Preparación de datos DEIS (REM20 e atenciones de urgencia).

REM20: indicadores_rem20_20261125.csv (datos.gob.cl, CC0), separador ';',
mensual por establecimiento y área funcional, 2014-2026.
Los indicadores de una ventana se recalculan sumando numeradores y
denominadores; nunca se promedian índices mensuales.
"""
from __future__ import annotations

import calendar

import pandas as pd

SSVSA_PREFIX = "1061"  # códigos DEIS 106100-106105 (Servicio de Salud Valparaíso San Antonio)
WINDOWS = {"base": [1, 2, 3, 4, 10, 11, 12], "invernal": [5, 6, 7, 8, 9]}
NUM = ["DIAS_CAMAS_OCUPADAS", "DIAS_CAMAS_DISPONIBLES", "DIAS_ESTADA", "NUMERO_EGRESOS"]


def load_rem20(path):
    d = pd.read_csv(path, sep=";", dtype={"COD_SSS": str, "CODIGO_ESTABLECIMIENTO": str})
    d["CODIGO_ESTABLECIMIENTO"] = d["CODIGO_ESTABLECIMIENTO"].str.strip()
    return d[d["CODIGO_ESTABLECIMIENTO"].str.startswith(SSVSA_PREFIX)].copy()


def rem20_window(rem, year, months, month_weights=None):
    """K4 (índice ocupacional, %), K5 (promedio días de estada) y camas disponibles promedio.

    month_weights: dict mes -> fracción del mes incluida (para la ventana peak,
    que se define en semanas epidemiológicas y REM20 es mensual).
    """
    s = rem[(rem["PERIODO"] == year) & rem["MES"].isin(months)].copy()
    if month_weights:
        f = s["MES"].map(month_weights).fillna(0)
        s[NUM] = s[NUM].mul(f, axis=0)
    g = s.groupby("CODIGO_ESTABLECIMIENTO")[NUM].sum()
    days = sum(calendar.monthrange(year, m)[1] * (month_weights or {}).get(m, 1) for m in months)
    out = pd.DataFrame({
        "K4_ocupacion": 100 * g["DIAS_CAMAS_OCUPADAS"] / g["DIAS_CAMAS_DISPONIBLES"],
        "K5_dias_estada": g["DIAS_ESTADA"] / g["NUMERO_EGRESOS"],
        "camas_disponibles_prom": g["DIAS_CAMAS_DISPONIBLES"] / days,
    })
    return out
