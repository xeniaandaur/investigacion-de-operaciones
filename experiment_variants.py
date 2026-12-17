"""Variantes pedidas en la revisión (SSVSA, 2024 y 2025, tres instancias).

(1) Escala de CRITIC: pesos calculados sobre la matriz min-máx (definición original)
    y sobre la matriz vectorial que usa TOPSIS.
(2) Cota del factor de dispersión: con m = 3 y min-máx, cada columna es una
    permutación de (0, 1, t), su varianza muestral es (t^2 - t + 1)/3 y sigma_j
    queda en [1/2, 1/sqrt(3)]. Se descompone la variación de C_j entre dispersión
    y conflicto.
(4) Sensibilidad de K5: primer lugar con el K5 completo, sin K5, y con el K5 de
    Casablanca sustituido por la mediana de la columna (ambas versiones de K1).
(5) Caso m = 2 (inversión de rangos al quitar un hospital): pesos CRITIC y puntajes.
    Con m = 2 toda columna min-máx es (1, 0) o (0, 1), sigma_j = 1/sqrt(2) y
    rho = +-1; si a criterios favorecen a una alternativa y b a la otra, los pesos
    del primer grupo suman a*2b/(4ab) = 1/2, de modo que SAW min-máx da 0,5 a ambas
    (empate) cualquiera sea la matriz, y el orden lo decide la geometría de TOPSIS.
(3) Diseño completo: 2 años x 3 instancias x 2 métodos x 2 normalizaciones x
    3 esquemas de pesos (CRITIC min-máx, CRITIC vectorial, iguales), con el K1
    corregido y con el K1 original (defectuoso).
Salida: results/ssvsa_variantes/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from ssvsa.mcda import critic_weights, rank_desc, saw, topsis  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "config.yaml"))
OUT = ROOT / "results/ssvsa_variantes"
OUT.mkdir(parents=True, exist_ok=True)
CODES = ["106100", "106103", "106105"]
SHORT = {"106100": "VB", "106103": "CV", "106105": "CA"}
K1 = {"corregido": cfg["criteria"][0], "original": cfg["criterion_k1_original"]}

rows_cfg, rows_w, rows_d = [], [], []
for year, sub in ((2024, "ssvsa"), (2025, "ssvsa_2025")):
    for inst in cfg["instances"]:
        df = pd.read_csv(ROOT / f"data/processed/{sub}/matriz_{inst}.csv", dtype={"codigo": str}).set_index("codigo").loc[CODES]
        for k1v, k1col in K1.items():
            X = df[[k1col] + cfg["criteria"][1:]].to_numpy(float)
            schemes = {"CRITIC": critic_weights(X), "CRITIC_vectorial": critic_weights(X, normalization="vector"),
                       "iguales": np.full(5, 0.2)}
            for norm_c in ("minmax", "vector"):
                w, parts = critic_weights(X, return_parts=True, normalization=norm_c)
                conflict = (1 - parts["rho"]).sum(axis=1)
                for j in range(5):
                    rows_w.append({"anio": year, "instancia": inst, "K1": k1v, "normalizacion_critic": norm_c,
                                   "criterio": f"K{j + 1}", "sigma": parts["sigma"][j], "conflicto": conflict[j],
                                   "C": parts["C"][j], "peso": w[j]})
                if norm_c == "minmax":
                    ls, lc = np.log(parts["sigma"]), np.log(conflict)
                    lC = ls + lc
                    rows_d.append({"anio": year, "instancia": inst, "K1": k1v,
                                   "sigma_min": parts["sigma"].min(), "sigma_max": parts["sigma"].max(),
                                   "var_log_C": lC.var(), "var_log_sigma": ls.var(), "var_log_conflicto": lc.var(),
                                   "cov2": 2 * np.cov(ls, lc, ddof=0)[0, 1],
                                   "peso_max_sobre_min": w.max() / w.min(),
                                   "conflicto_max_sobre_min": conflict.max() / conflict.min()})
            for wname, w in schemes.items():
                for mname, f in (("TOPSIS", topsis), ("SAW", saw)):
                    for norm in ("vector", "minmax"):
                        r = rank_desc(f(X, w, normalization=norm))
                        rows_cfg.append({"anio": year, "instancia": inst, "K1": k1v, "pesos": wname, "metodo": mname,
                                         "normalizacion": norm, "primero": SHORT[CODES[int(np.argmin(r))]],
                                         "orden": ">".join(SHORT[CODES[i]] for i in np.argsort(r))})

# (4) sensibilidad de K5 y (5) caso m = 2
rows_k5, rows_m2 = [], []
for year, sub in ((2024, "ssvsa"), (2025, "ssvsa_2025")):
    for inst in cfg["instances"]:
        df = pd.read_csv(ROOT / f"data/processed/{sub}/matriz_{inst}.csv", dtype={"codigo": str}).set_index("codigo").loc[CODES]
        for k1v, k1col in K1.items():
            X = df[[k1col] + cfg["criteria"][1:]].to_numpy(float)
            Xs = X.copy(); Xs[2, 4] = np.median(X[:, 4])
            for var, XX in (("completo", X), ("sin_K5", X[:, :4]), ("K5_CA_mediana", Xs)):
                w = critic_weights(XX)
                for mname, f, norm in (("TOPSIS", topsis, "vector"), ("SAW", saw, "minmax")):
                    r = rank_desc(f(XX, w, normalization=norm))
                    rows_k5.append({"anio": year, "instancia": inst, "K1": k1v, "variante": var, "metodo": mname,
                                    "normalizacion": norm, "primero": SHORT[CODES[int(np.argmin(r))]],
                                    "K5_CA": XX[2, 4] if XX.shape[1] == 5 else np.nan})
            full_t = topsis(X, critic_weights(X))
            full_s = saw(X, critic_weights(X))
            for k in range(3):
                keep = [i for i in range(3) if i != k]
                X2 = X[keep]
                w2 = critic_weights(X2)
                st, ss = topsis(X2, w2), saw(X2, w2)
                a, b = keep
                rows_m2.append({"anio": year, "instancia": inst, "K1": k1v, "quitado": SHORT[CODES[k]],
                                "par": f"{SHORT[CODES[a]]}-{SHORT[CODES[b]]}", "pesos": " ".join(f"{v:.3f}" for v in w2),
                                "dominancia": bool(np.all(X2[0] >= X2[1]) or np.all(X2[1] >= X2[0])),
                                "SAW_a": ss[0], "SAW_b": ss[1], "SAW_empate": bool(np.isclose(ss[0], ss[1])),
                                "TOPSIS_a": st[0], "TOPSIS_b": st[1],
                                "inversion_TOPSIS": bool(np.sign(full_t[a] - full_t[b]) * np.sign(st[0] - st[1]) < 0),
                                "inversion_SAW": bool(np.sign(full_s[a] - full_s[b]) * np.sign(ss[0] - ss[1]) < 0)})
pd.DataFrame(rows_k5).to_csv(OUT / "sensibilidad_K5.csv", index=False)
pd.DataFrame(rows_m2).to_csv(OUT / "quitar_uno_m2.csv", index=False)

pd.DataFrame(rows_cfg).to_csv(OUT / "configuraciones.csv", index=False)
pd.DataFrame(rows_w).to_csv(OUT / "critic_escala.csv", index=False)
pd.DataFrame(rows_d).to_csv(OUT / "critic_dispersion.csv", index=False)
print("variantes listas")
