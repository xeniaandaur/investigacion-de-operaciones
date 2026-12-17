"""Construye las matrices de decisión desde los archivos DEIS originales.

Entradas: extractos SSVSA en data/extracto/ (incluidos en el ZIP; se regeneran desde los
archivos DEIS originales de data/raw/ con extract_sources.py).
Salidas: data/processed/<conjunto>/matriz_<instancia>.csv y validacion.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from ssvsa.data import WINDOWS, rem20_window  # noqa: E402

RAW = ROOT / "data/raw"
EXT = ROOT / "data/extracto"  # extractos SSVSA incluidos en el ZIP
YEAR = 2024


def load_urgencias(year=YEAR):
    """Atenciones de urgencia del SSVSA desde el extracto (data/extracto/, generado por
    extract_sources.py a partir del archivo DEIS original)."""
    d = pd.read_csv(EXT / f"urgencias{year}_ssvsa.csv.gz", dtype=str)
    d = d.copy()
    d["cod"] = "1" + d.IdEstablecimiento.str.strip().str.replace("-", "")
    for c in ["Total", "Menores_1", "De_1_a_4", "De_5_a_14"]:
        d[c] = d[c].astype(int)
    d["fecha"] = pd.to_datetime(d.fecha, format="%d/%m/%Y")
    d["semana"] = d.semana.astype(int)
    d["IdCausa"] = d.IdCausa.str.strip().astype(int)
    return d


def load_rem20():
    r = pd.read_csv(EXT / "rem20_ssvsa.csv.gz", dtype={"CODIGO_ESTABLECIMIENTO": str})
    r["CODIGO_ESTABLECIMIENTO"] = r.CODIGO_ESTABLECIMIENTO.str.strip()
    return r


def mark_hosp_reporting(u):
    """Marca (columna inf25) los meses en que cada hospital informa hospitalizaciones
    desde urgencia (IdCausa 25). Un mes con atenciones (IdCausa 1) pero con cero
    hospitalizaciones se trata como no informado (dato faltante), no como cero real:
    Casablanca no informa IdCausa 25 entre enero y junio de 2024."""
    mon = u.fecha.dt.month
    h = u[u.IdCausa == 25].groupby(["cod", mon[u.IdCausa == 25]]).Total.sum()
    ok = set(h[h > 0].index)
    u = u.copy()
    u["inf25"] = [(c, m) in ok for c, m in zip(u.cod, mon)]
    return u


def hosp_rate(u, camas):
    """K1 corregido: hospitalizaciones desde urgencia por día-cama disponible,
    calculado sobre los días de meses informados (estimador de razón)."""
    x = u[u.inf25]
    hosp = x[x.IdCausa == 25].groupby("cod").Total.sum()
    dias = x[x.IdCausa == 1].groupby("cod").fecha.nunique()
    return hosp.reindex(camas.index).fillna(0) / (camas * dias.reindex(camas.index)), dias.reindex(camas.index)


def urg_criteria(u):
    tot = u[u.IdCausa == 1].groupby("cod")[["Total", "Menores_1", "De_1_a_4", "De_5_a_14"]].sum()
    resp = u[u.IdCausa == 2].groupby("cod").Total.sum()
    return pd.DataFrame({"atenciones": tot.Total,
                         "K2_carga_respiratoria": 100 * resp.reindex(tot.index).fillna(0) / tot.Total,
                         "K3_carga_pediatrica": 100 * (tot.Menores_1 + tot.De_1_a_4 + tot.De_5_a_14) / tot.Total})


def peak_window(u, year=YEAR):
    """4 semanas estadísticas consecutivas con más atenciones totales en el conjunto."""
    w = u[u.IdCausa == 1].groupby("semana").Total.sum().sort_index()
    roll = w.rolling(4).sum()
    end = int(roll.idxmax())
    weeks = list(range(end - 3, end + 1))
    dates = u[u.semana.isin(weeks)].fecha
    d0, d1 = dates.min(), dates.max()
    days = pd.date_range(d0, d1)
    frac = days.month.value_counts() / pd.Series({m: pd.Period(f"{year}-{m:02d}").days_in_month for m in days.month.unique()})
    return weeks, (d0.date(), d1.date()), frac.to_dict()


def build(codes, name, u_all, rem, names, u_next, year=YEAR):
    out = ROOT / "data/processed" / name
    out.mkdir(parents=True, exist_ok=True)
    u = u_all[u_all.cod.isin(codes)]
    weeks, span, frac = peak_window(u, year)
    meta = {"peak_semanas": weeks, "peak_fechas": [str(span[0]), str(span[1])], "peak_fraccion_mes": frac}
    sel = {"base": u.fecha.dt.month.isin(WINDOWS["base"]),
           "invernal": u.fecha.dt.month.isin(WINDOWS["invernal"]),
           "peak": u.semana.isin(weeks)}
    for inst, mask in sel.items():
        uc = urg_criteria(u[mask])
        if inst == "peak":
            rc = rem20_window(rem, year, sorted(frac), month_weights=frac)
        else:
            rc = rem20_window(rem, year, WINDOWS[inst])
        m = uc.join(rc, how="inner").reindex(codes)
        if m.isna().any().any():
            raise ValueError(f"faltan datos en {name}/{inst}:\n{m[m.isna().any(axis=1)]}")
        n_days = (u[mask].fecha.max() - u[mask].fecha.min()).days + 1 if inst == "peak" else u[mask].fecha.dt.normalize().nunique()
        # K1 corregido: hospitalizaciones desde urgencia por día-cama disponible.
        m["K1_ingresos_hosp"], m["dias_informados_hosp"] = hosp_rate(u[mask], m.camas_disponibles_prom)
        # Salvaguarda: si un hospital no informa ningún mes de la ventana, se imputa su tasa
        # anual con las camas de la ventana (no ocurre en el SSVSA 2024-2025).
        miss = m.K1_ingresos_hosp.isna()
        if miss.any():
            k1y, _ = hosp_rate(u, m.camas_disponibles_prom)
            m.loc[miss, "K1_ingresos_hosp"] = k1y[miss]
            m.loc[miss, "dias_informados_hosp"] = 0
            meta.setdefault("k1_imputado_tasa_anual", {})[inst] = list(m.index[miss])
        # K1 original (defectuoso, se conserva para declararlo): atenciones por cama y día.
        m["K1_original"] = m.atenciones / m.camas_disponibles_prom / n_days
        m["dias_ventana"] = n_days
        m.insert(0, "establecimiento", [names[c] for c in m.index])
        m.index.name = "codigo"
        m[["establecimiento", "K1_ingresos_hosp", "K2_carga_respiratoria", "K3_carga_pediatrica",
           "K4_ocupacion", "K5_dias_estada", "K1_original", "atenciones", "camas_disponibles_prom",
           "dias_informados_hosp", "dias_ventana"]].to_csv(out / f"matriz_{inst}.csv")
    # Validación temporal: invierno del año siguiente (mayo-septiembre 2025).
    # (a) declarada: índice ocupacional REM20; (b) hospitalizaciones desde urgencia
    # (IdCausa 25) por día-cama disponible, variable que ningún criterio usa.
    # Los campos de pacientes en espera (IdCausa 27-28) vienen en cero en toda la región.
    pd.Series(meta).to_json(out / "meta.json", indent=2)
    if u_next is None:
        return meta
    v = rem20_window(rem, YEAR + 1, WINDOWS["invernal"]).reindex(codes)
    un = u_next[u_next.fecha.dt.month.isin(WINDOWS["invernal"]) & (u_next.IdCausa == 25)].groupby("cod").Total.sum().reindex(codes)
    dcd = v.camas_disponibles_prom * sum(pd.Period(f"{YEAR + 1}-{m:02d}").days_in_month for m in WINDOWS["invernal"])
    pd.DataFrame({"establecimiento": [names[c] for c in codes],
                  "ocupacion_invierno_siguiente": v.K4_ocupacion.to_numpy(),
                  "hosp_urgencia_por_dia_cama_siguiente": (un / dcd).to_numpy()}, index=pd.Index(codes, name="codigo")).to_csv(out / "validacion.csv")
    pd.Series(meta).to_json(out / "meta.json", indent=2)
    return meta


if __name__ == "__main__":
    u = mark_hosp_reporting(load_urgencias())
    u_next = mark_hosp_reporting(load_urgencias(YEAR + 1))
    rem = load_rem20()
    rem_codes = set(rem[rem.PERIODO.isin([YEAR, YEAR + 1])].CODIGO_ESTABLECIMIENTO)
    names = u.groupby("cod").NEstablecimiento.first().str.strip().to_dict()
    # Admisibles: hospitales del SSVSA con registro de urgencia y REM20 (106100, 106103, 106105)
    ssvsa = sorted(c for c in u.cod.unique() if c in rem_codes and c.startswith("1061"))
    print("SSVSA:", ssvsa)
    print("ssvsa", build(ssvsa, "ssvsa", u, rem, names, u_next))
    print("ssvsa_2025", build(ssvsa, "ssvsa_2025", u_next, rem, names, None, year=YEAR + 1))
