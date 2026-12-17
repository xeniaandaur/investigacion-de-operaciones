"""Diseño experimental completo sobre las matrices de decisión procesadas.

Entrada: data/processed/matriz_<instancia>.csv con columna `establecimiento`
y una columna por criterio (config.yaml). Opcional: data/processed/validacion.csv
con `establecimiento` y `ocupacion_invierno_siguiente`.
Salida: results/*.csv y results/resumen.json.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .mcda import critic_weights, rank_desc, saw, topsis
from .sensitivity import one_at_a_time, smaa
from .stats import boot_diff_spearman, holm, kendall_exact, spearman
from .verify import check_against_pymcdm, check_properties, rank_reversal_drop_one

METHODS = {"TOPSIS": topsis, "SAW": saw}


def load(root: Path, cfg, subset, k1_col=None):
    mats = {}
    crit = cfg["criteria"] if k1_col is None else [k1_col] + cfg["criteria"][1:]
    for inst in cfg["instances"]:
        df = pd.read_csv(root / "data/processed" / subset / f"matriz_{inst}.csv").set_index("establecimiento")
        mats[inst] = df[crit]
    return mats


def run(root: Path, subset: str = "ssvsa", k1: str = "corregido"):
    """k1="original" repite todo el análisis con el criterio K1 de la propuesta (defectuoso);
    los resultados van a results/<subset>_k1original/."""
    root = Path(root)
    cfg = yaml.safe_load(open(root / "config.yaml"))
    types = np.array(cfg["types"])
    mats = load(root, cfg, subset, cfg["criterion_k1_original"] if k1 == "original" else None)
    out = root / "results" / (subset if k1 == "corregido" else f"{subset}_k1original")
    out.mkdir(parents=True, exist_ok=True)
    summary = {"config": cfg, "instances": {}}

    rows_w, rows_s = [], []
    rankings = {}
    for inst, df in mats.items():
        X = df.to_numpy(float)
        names = list(df.index)
        schemes = {"CRITIC": critic_weights(X, types), "iguales": np.full(X.shape[1], 1 / X.shape[1])}
        _, parts = critic_weights(X, types, return_parts=True)
        rows_w.append({"instancia": inst, **dict(zip(cfg["criteria"], schemes["CRITIC"]))})
        pd.DataFrame(parts["rho"], index=cfg["criteria"], columns=cfg["criteria"]).to_csv(out / f"correlaciones_{inst}.csv")
        info = {"m": len(names), "pymcdm": check_against_pymcdm(X)}
        for wname, w in schemes.items():
            for mname, f in METHODS.items():
                for norm in ("vector", "minmax"):
                    s = f(X, w, types, normalization=norm)
                    r = rank_desc(s)
                    rankings[(inst, mname, wname, norm)] = r
                    info[f"props_{mname}_{wname}_{norm}"] = check_properties(X, w, s)["ok"]
                    for n_, s_, r_ in zip(names, s, r):
                        rows_s.append({"instancia": inst, "metodo": mname, "pesos": wname, "normalizacion": norm,
                                       "establecimiento": n_, "puntaje": s_, "posicion": r_})
        # referente: orden por un solo indicador
        rankings[(inst, "REF", "-", "-")] = rank_desc(df[cfg["referent_criterion"]].to_numpy(float))
        info["rank_reversal_TOPSIS"] = rank_reversal_drop_one(X, topsis, types=types)
        info["rank_reversal_SAW"] = rank_reversal_drop_one(X, saw, types=types)
        summary["instances"][inst] = info
    pd.DataFrame(rows_w).to_csv(out / "pesos_critic.csv", index=False)
    pd.DataFrame(rows_s).to_csv(out / "puntajes.csv", index=False)

    # concordancia: TOPSIS vs SAW por instancia; entre instancias por método (CRITIC, normalización principal)
    main = {"TOPSIS": "vector", "SAW": "minmax"}
    tests = []
    for inst in mats:
        tests.append(("metodos", inst, "TOPSIS vs SAW",
                      rankings[(inst, "TOPSIS", "CRITIC", "vector")], rankings[(inst, "SAW", "CRITIC", "minmax")]))
        tests.append(("referente", inst, "TOPSIS vs ocupación",
                      rankings[(inst, "TOPSIS", "CRITIC", "vector")], rankings[(inst, "REF", "-", "-")]))
    for mname in METHODS:
        for a, b in itertools.combinations(mats, 2):
            tests.append(("instancias", f"{a}-{b}", mname,
                          rankings[(a, mname, "CRITIC", main[mname])], rankings[(b, mname, "CRITIC", main[mname])]))
    rows_k = []
    for fam, ctx, comp, ra, rb in tests:
        k = kendall_exact(ra, rb, seed=cfg["seed"])
        top_same = int(np.argmin(ra)) == int(np.argmin(rb))
        rows_k.append({"familia": fam, "contexto": ctx, "comparacion": comp, "tau": k["tau"], "p": k["p"],
                       "p_min_alcanzable": k["min_p"], "mismo_primer_lugar": top_same})
    dk = pd.DataFrame(rows_k)
    dk["p_holm"] = np.nan
    for fam, g in dk.groupby("familia"):
        dk.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    dk.to_csv(out / "concordancia_kendall.csv", index=False)

    # robustez: normalización alternativa y pesos iguales frente a la configuración principal
    rows_r = []
    for inst in mats:
        for mname in METHODS:
            base = rankings[(inst, mname, "CRITIC", main[mname])]
            alt_norm = "minmax" if main[mname] == "vector" else "vector"
            for label, key in [("otra normalización", (inst, mname, "CRITIC", alt_norm)),
                               ("pesos iguales", (inst, mname, "iguales", main[mname]))]:
                k = kendall_exact(base, rankings[key], seed=cfg["seed"])
                rows_r.append({"instancia": inst, "metodo": mname, "variante": label, "tau": k["tau"], "p": k["p"],
                               "mismo_primer_lugar": int(np.argmin(base)) == int(np.argmin(rankings[key]))})
        rr = summary["instances"][inst]
        rows_r.append({"instancia": inst, "metodo": "TOPSIS", "variante": "inversiones al quitar 1 alternativa",
                       "tau": len(rr["rank_reversal_TOPSIS"]), "p": np.nan, "mismo_primer_lugar": np.nan})
        rows_r.append({"instancia": inst, "metodo": "SAW", "variante": "inversiones al quitar 1 alternativa",
                       "tau": len(rr["rank_reversal_SAW"]), "p": np.nan, "mismo_primer_lugar": np.nan})
    pd.DataFrame(rows_r).to_csv(out / "robustez.csv", index=False)

    # sensibilidad y SMAA en la instancia central
    ci = cfg["central_instance"]
    df = mats[ci]
    X = df.to_numpy(float)
    names = list(df.index)
    w = critic_weights(X, types)
    rows_o, rows_a = [], []
    for mname, f in METHODS.items():
        base_top, oat = one_at_a_time(X, w, f, step=cfg["oat_step"], types=types)
        for j, d in oat.items():
            lo, hi = d["stable_range"]
            rows_o.append({"metodo": mname, "criterio": cfg["criteria"][j], "peso_base": w[j],
                           "primer_lugar": names[base_top], "peso_min": lo, "peso_max": hi})
        sm = smaa(X, f, n_samples=cfg["smaa_samples"], seed=cfg["seed"], types=types)
        for i, n_ in enumerate(names):
            for r in range(len(names)):
                rows_a.append({"metodo": mname, "establecimiento": n_, "posicion": r + 1,
                               "aceptabilidad": sm["acceptability"][i, r],
                               "ic95_inf": sm["ci"][i, r, 0], "ic95_sup": sm["ci"][i, r, 1]})
    pd.DataFrame(rows_o).to_csv(out / "sensibilidad_un_peso.csv", index=False)
    pd.DataFrame(rows_a).to_csv(out / "smaa_aceptabilidad.csv", index=False)

    # validación temporal (si hay datos del invierno siguiente)
    vpath = root / "data/processed" / subset / "validacion.csv"
    if vpath.exists():
        v = pd.read_csv(vpath).set_index("establecimiento").reindex(names)
        cands = {"TOPSIS": rankings[(ci, "TOPSIS", "CRITIC", "vector")],
                 "SAW": rankings[(ci, "SAW", "CRITIC", "minmax")],
                 "referente_ocupacion": rankings[(ci, "REF", "-", "-")]}
        summary["validacion"] = {}
        rows_v = []
        for target in [c for c in v.columns if c != "establecimiento" and c != "codigo"]:
            r_next = rank_desc(v[target].to_numpy(float))
            res = {k: spearman(r, r_next) for k, r in cands.items()}
            # contraste contra el referente: bootstrap pareado sobre establecimientos
            for k in ("TOPSIS", "SAW"):
                res[f"dif_{k}_menos_referente"] = boot_diff_spearman(cands[k], cands["referente_ocupacion"], r_next,
                                                                    seed=cfg["seed"])
            summary["validacion"][target] = res
            for k in cands:
                rows_v.append({"variable_validacion": target, "orden": k, **res[k]})
        pd.DataFrame(rows_v).to_csv(out / "validacion_spearman.csv", index=False)
    json.dump(summary, open(out / "resumen.json", "w"), indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return summary
