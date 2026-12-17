"""Exporta las tablas del manuscrito (valores formateados) a results/tablas_manuscrito.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
f = lambda x, d=2: f"{x:.{d}f}".replace(".", ",").replace("-", "−")
pv = lambda p: "<0,001" if p < 0.001 else f(p, 3)
HN = {"106100": "Van Buren", "106103": "C. Vicuña", "106105": "Casablanca"}
CODES = list(HN)
INST = ["base", "invernal", "peak"]
IL = {"base": "Base", "invernal": "Invernal", "peak": "Peak"}
T = {}

# Matriz de decisión 2024 y 2025
rows = []
for year, sub in ((2024, "ssvsa"), (2025, "ssvsa_2025")):
    for inst in INST:
        m = pd.read_csv(ROOT / f"data/processed/{sub}/matriz_{inst}.csv", dtype={"codigo": str}).set_index("codigo")
        for k, cod in enumerate(CODES):
            r = m.loc[cod]
            rows.append([str(year) if (inst == "base" and k == 0) else "", IL[inst] if k == 0 else "", HN[cod],
                         f(r.K1_ingresos_hosp, 3), f(r.K2_carga_respiratoria, 1), f(r.K3_carga_pediatrica, 1),
                         f(r.K4_ocupacion, 1), f(r.K5_dias_estada, 1), f(r.K1_original),
                         f(r.camas_disponibles_prom, 0)])
T["matriz"] = rows

# Pesos CRITIC: min-máx (definición original) y vectorial (variante), K1 corregido
ce = pd.read_csv(R / "ssvsa_variantes/critic_escala.csv")
ce = ce[ce.K1 == "corregido"]
rows = []
for year in (2024, 2025):
    for inst in INST:
        for k, nc in enumerate(("minmax", "vector")):
            x = ce[(ce.anio == year) & (ce.instancia == inst) & (ce.normalizacion_critic == nc)].sort_values("criterio")
            rows.append([str(year) if (inst == "base" and k == 0) else "", IL[inst] if k == 0 else "",
                         "Mín-máx" if nc == "minmax" else "Vectorial"] + [f(v, 3) for v in x.peso])
T["pesos"] = rows
ceo = pd.read_csv(R / "ssvsa_variantes/critic_escala.csv")
ceo = ceo[(ceo.K1 == "original") & (ceo.criterio == "K1")]
T["k1orig_peso"] = {nc: [f(v, 3) for v in ceo[ceo.normalizacion_critic == nc].peso] for nc in ("minmax", "vector")}
dd = pd.read_csv(R / "ssvsa_variantes/critic_dispersion.csv")
cm = ce[ce.normalizacion_critic == "minmax"]
dd = dd[dd.K1 == "corregido"]
T["dispersion"] = {"sigma_min": f(cm.sigma.min(), 3), "sigma_max": f(cm.sigma.max(), 3),
                   "frac_sigma_max": f(100 * (dd.var_log_sigma / dd.var_log_C).max(), 0),
                   "frac_conf_min": f(100 * (dd.var_log_conflicto / dd.var_log_C).min(), 0),
                   "ratio_w_min": f(dd[dd.K1 == "corregido"].peso_max_sobre_min.min(), 2),
                   "ratio_w_max": f(dd[dd.K1 == "corregido"].peso_max_sobre_min.max(), 2)}

# Diseño completo: primer lugar por configuración (K1 corregido y original)
cf = pd.read_csv(R / "ssvsa_variantes/configuraciones.csv")
COLS = [("TOPSIS", "vector", "CRITIC"), ("TOPSIS", "vector", "CRITIC_vectorial"), ("TOPSIS", "vector", "iguales"),
        ("SAW", "minmax", "CRITIC"), ("SAW", "minmax", "CRITIC_vectorial"), ("SAW", "minmax", "iguales"),
        ("TOPSIS", "minmax", "CRITIC"), ("TOPSIS", "minmax", "CRITIC_vectorial"), ("TOPSIS", "minmax", "iguales"),
        ("SAW", "vector", "CRITIC"), ("SAW", "vector", "CRITIC_vectorial"), ("SAW", "vector", "iguales")]
for k1v in ("corregido", "original"):
    rows = []
    for year in (2024, 2025):
        for inst in INST:
            row = [("Corr." if k1v == "corregido" else "Orig.") if (year == 2024 and inst == "base") else "",
                   str(year) if inst == "base" else "", IL[inst]]
            for me, no, pe in COLS:
                row.append(cf[(cf.K1 == k1v) & (cf.anio == year) & (cf.instancia == inst) & (cf.metodo == me) & (cf.normalizacion == no) & (cf.pesos == pe)].primero.iloc[0])
            rows.append(row)
    T[f"esquemas_{k1v}"] = rows

# Puntajes y posiciones reales, 2024, con las dos normalizaciones
p = pd.read_csv(R / "ssvsa/puntajes.csv")
rows = []
for inst in INST:
    m = pd.read_csv(ROOT / f"data/processed/ssvsa/matriz_{inst}.csv", dtype={"codigo": str}).set_index("establecimiento")
    ref = m.K4_ocupacion.rank(ascending=False)
    for k, (name, cod) in enumerate(zip(m.index, m.codigo)):
        g = lambda me, no: p[(p.instancia == inst) & (p.metodo == me) & (p.pesos == "CRITIC") & (p.normalizacion == no) & (p.establecimiento == name)].iloc[0]
        cells = []
        for me, no in (("TOPSIS", "vector"), ("SAW", "vector"), ("TOPSIS", "minmax"), ("SAW", "minmax")):
            x = g(me, no)
            cells.append(f"{f(x.puntaje, 3)} ({int(x.posicion)})")
        rows.append([IL[inst] if k == 0 else "", HN[cod]] + cells + [str(int(ref[name]))])
T["puntajes"] = rows

# Sensibilidad un peso a la vez (invernal)
rows = []
s24 = pd.read_csv(R / "ssvsa/sensibilidad_un_peso.csv"); s25 = pd.read_csv(R / "ssvsa_2025/sensibilidad_un_peso.csv")
for c in ["K1", "K2", "K3", "K4", "K5"]:
    row = [c]
    for sd in (s24, s25):
        for me in ("TOPSIS", "SAW"):
            r = sd[(sd.metodo == me) & (sd.criterio.str[:2] == c)].iloc[0]
            row.append(f"{f(r.peso_base)} [{f(r.peso_min)}; {f(r.peso_max)}]")
    rows.append(row)
T["sensibilidad"] = rows

# SMAA (invernal 2024 y 2025)
rows = []
for year, sub in ((2024, "ssvsa"), (2025, "ssvsa_2025")):
    a = pd.read_csv(R / sub / "smaa_aceptabilidad.csv")
    for k, cod in enumerate(CODES):
        name = [n for n in a.establecimiento.unique() if HN[cod].split(" ")[-1] in n][0]
        row = [str(year) if k == 0 else "", HN[cod]]
        for me in ("TOPSIS", "SAW"):
            for pos in (1, 2, 3):
                x = a[(a.metodo == me) & (a.establecimiento == name) & (a.posicion == pos)].iloc[0]
                row.append(f(100 * x.aceptabilidad, 1))
        rows.append(row)
T["smaa"] = rows

# Sintético: probabilidad de primer lugar
sp_all = pd.read_csv(R / "ssvsa_sintetico/prob_primer_lugar.csv")
sp = sp_all[sp_all.K1 == "corregido"]
rows = []
for year in (2024, 2025):
    for inst in INST:
        row = [str(year) if inst == "base" else "", IL[inst]]
        for pesos, me in (("CRITIC", "TOPSIS"), ("CRITIC", "SAW_vector"), ("CRITIC", "TOPSIS_minmax"), ("CRITIC", "SAW"),
                          ("Dirichlet", "TOPSIS"), ("Dirichlet", "SAW")):
            x = sp[(sp.anio == year) & (sp.pesos == pesos) & (sp.metodo == me) & (sp.instancia == inst) & (sp.hospital == "Casablanca")].iloc[0]
            row.append(f(x.p_primero))
        x = sp[(sp.anio == year) & (sp.pesos == "CRITIC") & (sp.metodo == "REF") & (sp.instancia == inst) & (sp.hospital == "Van Buren")].iloc[0]
        row.append(f(x.p_primero))
        rows.append(row)
T["sintetico"] = rows

# Contraste entre instancias
ct = pd.read_csv(R / "ssvsa_sintetico/contraste_instancias.csv")
ct = ct[ct.K1 == "corregido"]
ML = {"TOPSIS": "TOPSIS vect.", "SAW": "SAW mín-máx", "REF": "Referente (K4)"}
T["contraste"] = [[str(r.anio), ML[r.metodo], f(r.chi2, 1), str(int(r.gl)), pv(r.p), pv(r.p_holm), f(r.V_Cramer)] for _, r in ct.iterrows()]

# Acuerdo entre métodos (sintético, CRITIC)
ag = pd.read_csv(R / "ssvsa_sintetico/acuerdo_metodos.csv")
ag = ag[ag.K1 == "corregido"]
rows = []
for year in (2024, 2025):
    for inst in INST:
        row = [str(year) if inst == "base" else "", IL[inst]]
        for comp in ("TOPSIS vs SAW", "TOPSIS vs SAW_vector", "TOPSIS_minmax vs SAW"):
            x = ag[(ag.anio == year) & (ag.pesos == "CRITIC") & (ag.instancia == inst) & (ag.comparacion == comp)].iloc[0]
            row.append(f"{f(x.mismo_primero)} [{f(x.ic_inf)}; {f(x.ic_sup)}]")
        rows.append(row)
T["acuerdo"] = rows

# Validación con el invierno 2025 (m = 3, descriptivo)
v = pd.read_csv(ROOT / "data/processed/ssvsa/validacion.csv", dtype={"codigo": str}).set_index("codigo").loc[CODES]
pt = p[(p.instancia == "invernal") & (p.pesos == "CRITIC")]
m24 = pd.read_csv(ROOT / "data/processed/ssvsa/matriz_invernal.csv", dtype={"codigo": str}).set_index("codigo").loc[CODES]
rows = []
for cod in CODES:
    name = m24.loc[cod, "establecimiento"]
    rt = int(pt[(pt.metodo == "TOPSIS") & (pt.normalizacion == "vector") & (pt.establecimiento == name)].posicion.iloc[0])
    rs = int(pt[(pt.metodo == "SAW") & (pt.normalizacion == "minmax") & (pt.establecimiento == name)].posicion.iloc[0])
    rr = int(m24.K4_ocupacion.rank(ascending=False)[cod])
    rows.append([HN[cod], str(rt), str(rs), str(rr), f(v.loc[cod, "ocupacion_invierno_siguiente"], 1),
                 f(v.loc[cod, "hosp_urgencia_por_dia_cama_siguiente"], 3)])
T["validacion"] = rows
rep = pd.read_csv(R / "ssvsa_sintetico/replica_2025.csv")
rep = rep[rep.K1 == "corregido"]
T["replica"] = [[IL[r.instancia], r.metodo.replace("SAW", "SAW mín-máx").replace("TOPSIS", "TOPSIS vect."), r.primero_2024, r.primero_2025,
                 f(r.p_bootstrap2024_del_primero_2025)] for _, r in rep.iterrows()]

# Generador: sesgo relativo máximo
b = pd.read_csv(R / "ssvsa_sintetico/generador_vs_real.csv")
b = b[b.K1 == "corregido"]
b["rel"] = (b.media_sint - b.real).abs() / b.real.abs()
T["generador_sesgo_max"] = f(100 * b.rel.max(), 1)
# Ambas versiones de K1: primer lugar real y proporción sintética (pesos CRITIC) de ese primer lugar
HS = {"Van Buren": "VB", "C. Vicuña": "CV", "Casablanca": "CA"}
rows = []
for year in (2024, 2025):
    for inst in INST:
        row = [str(year) if inst == "base" else "", IL[inst]]
        for k1v in ("original", "corregido"):
            for me, no, sm in (("TOPSIS", "vector", "TOPSIS"), ("SAW", "minmax", "SAW")):
                fp = cf[(cf.K1 == k1v) & (cf.anio == year) & (cf.instancia == inst) & (cf.metodo == me) & (cf.normalizacion == no) & (cf.pesos == "CRITIC")].primero.iloc[0]
                hn = {v: k for k, v in HS.items()}[fp]
                x = sp_all[(sp_all.K1 == k1v) & (sp_all.anio == year) & (sp_all.pesos == "CRITIC") & (sp_all.metodo == sm) & (sp_all.instancia == inst) & (sp_all.hospital == hn)].p_primero.iloc[0]
                row.append(f"{fp} ({f(x)})")
        rows.append(row)
T["comparacion_k1"] = rows
sm_rows = {}
for k1v, suf in (("corregido", ""), ("original", "_k1original")):
    for year, sub in ((2024, "ssvsa"), (2025, "ssvsa_2025")):
        a = pd.read_csv(R / f"{sub}{suf}" / "smaa_aceptabilidad.csv")
        for me in ("TOPSIS", "SAW"):
            x = a[(a.metodo == me) & (a.posicion == 1) & a.establecimiento.str.contains("Van Buren")].aceptabilidad.iloc[0]
            sm_rows[f"{k1v}_{year}_{me}"] = f(100 * x, 1)
T["smaa_vb_primero"] = sm_rows
ct_all = pd.read_csv(R / "ssvsa_sintetico/contraste_instancias.csv")
T["contraste_original"] = [[str(r.anio), ML[r.metodo], f(r.chi2, 1), str(int(r.gl)), pv(r.p), pv(r.p_holm), f(r.V_Cramer)] for _, r in ct_all[ct_all.K1 == "original"].iterrows()]

# Sensibilidad de K5 (primer lugar: completo / sin K5 / K5 de Casablanca = mediana)
k5 = pd.read_csv(R / "ssvsa_variantes/sensibilidad_K5.csv")
rows = []
for year in (2024, 2025):
    for inst in INST:
        row = [str(year) if inst == "base" else "", IL[inst]]
        for k1v in ("original", "corregido"):
            for me in ("TOPSIS", "SAW"):
                g = k5[(k5.anio == year) & (k5.instancia == inst) & (k5.K1 == k1v) & (k5.metodo == me)].set_index("variante").primero
                row.append(" / ".join(g[v] for v in ("completo", "sin_K5", "K5_CA_mediana")))
        rows.append(row)
T["k5"] = rows
m2 = pd.read_csv(R / "ssvsa_variantes/quitar_uno_m2.csv")
nd = m2[~m2.dominancia]
T["m2"] = {"n_pares": str(len(m2)), "n_no_dominancia": str(len(nd)), "n_empates_saw": str(int(nd.SAW_empate.sum())),
           "inv_topsis_corr": str(int(m2[m2.K1 == "corregido"].inversion_TOPSIS.sum())),
           "inv_topsis_orig": str(int(m2[m2.K1 == "original"].inversion_TOPSIS.sum()))}

# Verificación (b): diferencia máxima con pymcdm en todas las matrices del estudio y en 50 aleatorias
import sys
sys.path.insert(0, str(ROOT / "src"))
from ssvsa.verify import check_against_pymcdm  # noqa: E402
diffs = []
for sub in ("ssvsa", "ssvsa_2025", "ssvsa_k1original", "ssvsa_2025_k1original"):
    for v in json.load(open(R / sub / "resumen.json"))["instances"].values():
        diffs += [x for k, x in v["pymcdm"].items() if k.startswith("max_abs")]
rng = np.random.default_rng(1)
for _ in range(50):
    X = rng.uniform(1, 100, size=(rng.integers(4, 12), 5))
    diffs += [x for k, x in check_against_pymcdm(X).items() if k.startswith("max_abs")]
mx = max(diffs)
e = int(np.floor(np.log10(mx)))
T["pymcdm_max"] = f"{f(mx / 10 ** e, 1)} × 10^−{-e}^"

json.dump(T, open(R / "tablas_manuscrito.json", "w"), ensure_ascii=False, indent=1)
print({k: (len(v) if isinstance(v, list) else v) for k, v in T.items()})
