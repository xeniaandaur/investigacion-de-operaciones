"""Análisis en profundidad del SSVSA con instancias sintéticas (bootstrap por bloques).

Para cada año (2024 y réplica 2025) e instancia (base, invernal, peak) se generan
n_rep matrices sintéticas y en cada una se recalculan pesos CRITIC, TOPSIS, SAW y
el referente (orden por K4). Además se combina con pesos Dirichlet (incertidumbre
conjunta datos + pesos). Salida: results/ssvsa_sintetico/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import prepare_data as pdp  # noqa: E402
from ssvsa.data import WINDOWS  # noqa: E402
from ssvsa.mcda import critic_weights, rank_desc, saw, topsis  # noqa: E402
from ssvsa.sensitivity import clopper_pearson  # noqa: E402
from ssvsa.stats import holm  # noqa: E402
from ssvsa.synthetic import generate, monthly_rem20, weekly_urgency, criteria  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "config.yaml"))
S = cfg["synthetic"]
OUT = ROOT / "results/ssvsa_sintetico"
OUT.mkdir(parents=True, exist_ok=True)
CODES = ["106100", "106103", "106105"]
NAMES = {"106100": "Van Buren", "106103": "C. Vicuña", "106105": "Casablanca"}
rem = pdp.load_rem20()


def first_places(Xs, rng=None):
    """Primer lugar por réplica para TOPSIS, SAW y referente (K4)."""
    n, m, _ = Xs.shape
    res = {k: np.empty(n, int) for k in ("TOPSIS", "SAW", "TOPSIS_minmax", "SAW_vector", "REF")}
    orders = {"TOPSIS": [], "SAW": []}
    for b in range(n):
        X = Xs[b]
        if rng is not None:
            w = rng.dirichlet(np.ones(5))
        else:
            w = critic_weights(X)
        t, s = topsis(X, w), saw(X, w)
        res["TOPSIS"][b], res["SAW"][b], res["REF"][b] = np.argmax(t), np.argmax(s), np.argmax(X[:, 3])
        res["TOPSIS_minmax"][b] = np.argmax(topsis(X, w, normalization="minmax"))
        res["SAW_vector"][b] = np.argmax(saw(X, w, normalization="vector"))
        orders["TOPSIS"].append(tuple(rank_desc(t).astype(int)))
        orders["SAW"].append(tuple(rank_desc(s).astype(int)))
    return res, orders


CRIT = {"corregido": cfg["criteria"], "original": [cfg["criterion_k1_original"]] + cfg["criteria"][1:]}


def analyze(k1v):
    """Todo el análisis sintético con una versión de K1 ("corregido" u "original")."""
    crit = CRIT[k1v]
    rows_p, rows_bias, rows_agree, tables, rows_order = [], [], [], {}, []
    for year in (2024, 2025):
        u = pdp.mark_hosp_reporting(pdp.load_urgencias(year))
        sub = "ssvsa" if year == 2024 else "ssvsa_2025"
        meta = json.load(open(ROOT / f"data/processed/{sub}/meta.json"))
        for inst in cfg["instances"]:
            if inst == "peak":
                mask = u.semana.isin(meta["peak_semanas"])
                frac = {int(k): v for k, v in meta["peak_fraccion_mes"].items()}
                months = sorted(frac)
                p = np.array([frac[mm] for mm in months]); p = p / p.sum()
                block, kmon = 1, len(months)
            else:
                mask = u.fecha.dt.month.isin(WINDOWS[inst])
                months, p, block, kmon = WINDOWS[inst], None, S["block_weeks"], None
            weeks, Uw = weekly_urgency(u, CODES, mask)
            Rm = monthly_rem20(rem, CODES, year, months)
            seed = S["seed"] + 100 * (year - 2024) + cfg["instances"].index(inst)
            Xs = generate(Uw, Rm, S["n_rep"], block, seed, month_probs=p, n_months=kmon, k1=k1v)
            ok = np.isfinite(Xs).all(axis=(1, 2))
            Xs = Xs[ok]
            real = pd.read_csv(ROOT / f"data/processed/{sub}/matriz_{inst}.csv", dtype={"codigo": str}).set_index("codigo").loc[CODES]
            Xr = real[crit].to_numpy(float)
            for j, c in enumerate(crit):
                for i, cod in enumerate(CODES):
                    v = Xs[:, i, j]
                    rows_bias.append({"anio": year, "instancia": inst, "hospital": NAMES[cod], "criterio": c[:2],
                                      "real": Xr[i, j], "media_sint": v.mean(), "p2_5": np.percentile(v, 2.5),
                                      "p97_5": np.percentile(v, 97.5)})
            for label, rng in (("CRITIC", None), ("Dirichlet", np.random.default_rng(seed + 7))):
                fp, orders = first_places(Xs, rng)
                n = len(Xs)
                for meth in ("TOPSIS", "SAW", "TOPSIS_minmax", "SAW_vector", "REF"):
                    if meth == "REF" and label == "Dirichlet":
                        continue
                    cnt = np.bincount(fp[meth], minlength=3)
                    tables[(year, label, meth, inst)] = cnt
                    for i, cod in enumerate(CODES):
                        lo, hi = clopper_pearson(int(cnt[i]), n)
                        rows_p.append({"anio": year, "pesos": label, "metodo": meth, "instancia": inst,
                                       "hospital": NAMES[cod], "p_primero": cnt[i] / n, "ic_inf": lo, "ic_sup": hi, "n": n})
                for a_, b_ in (("TOPSIS", "SAW"), ("TOPSIS", "SAW_vector"), ("TOPSIS_minmax", "SAW")):
                    k_ = int(np.sum(fp[a_] == fp[b_]))
                    lo, hi = clopper_pearson(k_, n)
                    rows_agree.append({"anio": year, "pesos": label, "instancia": inst, "comparacion": f"{a_} vs {b_}",
                                       "mismo_primero": k_ / n, "ic_inf": lo, "ic_sup": hi, "n_validas": n,
                                       "n_descartadas": int((~ok).sum())})
                if label == "CRITIC":
                    for meth in ("TOPSIS", "SAW"):
                        obs = tuple(rank_desc((topsis if meth == "TOPSIS" else saw)(Xr, critic_weights(Xr))).astype(int))
                        rows_order.append({"anio": year, "instancia": inst, "metodo": meth,
                                           "orden_observado": "-".join(NAMES[CODES[k]] for k in np.argsort(obs)),
                                           "p_orden_observado": np.mean([o == obs for o in orders[meth]])})


    dp = pd.DataFrame(rows_p)

    # Contraste: ¿cambia la distribución del primer lugar entre instancias? (chi-cuadrado 3x3, V de Cramér)
    rows_t = []
    for year in (2024, 2025):
        for meth in ("TOPSIS", "SAW", "REF"):
            T = np.array([tables[(year, "CRITIC", meth, i)] for i in cfg["instances"]])
            keep = T.sum(axis=0) > 0
            T2 = T[:, keep]
            if T2.shape[1] < 2:
                rows_t.append({"anio": year, "metodo": meth, "chi2": 0.0, "gl": 0, "p": 1.0, "V_Cramer": 0.0}); continue
            chi2, p, dof, _ = chi2_contingency(T2)
            V = np.sqrt(chi2 / (T2.sum() * (min(T2.shape) - 1)))
            rows_t.append({"anio": year, "metodo": meth, "chi2": chi2, "gl": dof, "p": p, "V_Cramer": V})
    dt = pd.DataFrame(rows_t)
    dt["p_holm"] = holm(dt.p.to_numpy())

    # Réplica 2025: probabilidad, bajo el bootstrap 2024, del primer lugar observado en 2025
    rows_rep = []
    for inst in cfg["instances"]:
        X25 = pd.read_csv(ROOT / f"data/processed/ssvsa_2025/matriz_{inst}.csv", dtype={"codigo": str}).set_index("codigo").loc[CODES][crit].to_numpy(float)
        X24 = pd.read_csv(ROOT / f"data/processed/ssvsa/matriz_{inst}.csv", dtype={"codigo": str}).set_index("codigo").loc[CODES][crit].to_numpy(float)
        for meth, f in (("TOPSIS", topsis), ("SAW", saw)):
            f25 = int(np.argmax(f(X25, critic_weights(X25))))
            f24 = int(np.argmax(f(X24, critic_weights(X24))))
            pb = dp[(dp.anio == 2024) & (dp.pesos == "CRITIC") & (dp.metodo == meth) & (dp.instancia == inst) & (dp.hospital == NAMES[CODES[f25]])].p_primero.iloc[0]
            rows_rep.append({"instancia": inst, "metodo": meth, "primero_2024": NAMES[CODES[f24]], "primero_2025": NAMES[CODES[f25]],
                             "p_bootstrap2024_del_primero_2025": pb})

    out = [pd.DataFrame(x).assign(K1=k1v) for x in (rows_p, rows_bias, rows_agree, rows_order, rows_rep)]
    return out + [dt.assign(K1=k1v)]


res = [analyze(k) for k in ("corregido", "original")]
names = ["prob_primer_lugar", "generador_vs_real", "acuerdo_metodos", "orden_observado", "replica_2025", "contraste_instancias"]
for i, nm in enumerate(names):
    pd.concat([r[i] for r in res]).to_csv(OUT / f"{nm}.csv", index=False)
json.dump({"synthetic": S}, open(OUT / "parametros.json", "w"), indent=2)
print("sintético listo")
