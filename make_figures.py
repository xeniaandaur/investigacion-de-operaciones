"""Figuras del artículo (escala de grises, 300 ppp, normas de Ingeniare).
Se generan desde los mismos archivos de results/ que producen las cifras."""
from pathlib import Path
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"axes.formatter.use_locale": False,"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555555", "axes.linewidth": 0.6, "xtick.color": "#333333",
                     "ytick.color": "#333333", "savefig.dpi": 300, "savefig.bbox": "tight"})
W1 = 3.4  # ancho de una columna (pulgadas)
SHORT = {"K1_ingresos_hosp": "K1", "K2_carga_respiratoria": "K2", "K3_carga_pediatrica": "K3",
         "K4_ocupacion": "K4", "K5_dias_estada": "K5"}


LABELS = {"Carlos Van Buren": "Van Buren (Valparaíso)", "Claudio Vicuña": "C. Vicuña (San Antonio)",
          "Casablanca": "San José (Casablanca)"}


def short_name(n):
    for k, v in LABELS.items():
        if k in n:
            return v
    return n[:24]


def fig_sensitivity(subset="ssvsa"):
    s = pd.read_csv(ROOT / f"results/{subset}/sensibilidad_un_peso.csv")
    crit = list(SHORT)
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for k, (m, mk, off) in enumerate([("TOPSIS", "o", -0.15), ("SAW", "s", 0.15)]):
        d = s[s.metodo == m].set_index("criterio").loc[crit]
        y = np.arange(len(crit)) + off
        ax.hlines(y, d.peso_min, d.peso_max, color="black" if m == "TOPSIS" else "#888888", lw=2.2)
        ax.plot(d.peso_base, y, mk, ms=4.5, mfc="white", mec="black", mew=0.8, label=f"{m} (1.º: {short_name(d.primer_lugar.iloc[0])})")
    ax.set_yticks(range(len(crit)), [SHORT[c] for c in crit])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    ax.set_xlabel("Peso del criterio (los demás se reajustan en proporción)")
    ax.grid(axis="x", color="#dddddd", lw=0.4)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1)
    fig.savefig(FIG / f"fig_sensibilidad_{subset}.png")
    plt.close(fig)


def fig_weekly_ssvsa(year=2024):
    import sys
    sys.path.insert(0, str(ROOT))
    import prepare_data as pdp
    u = pdp.load_urgencias(year)
    sub = "ssvsa" if year == 2024 else "ssvsa_2025"
    meta = json.load(open(ROOT / f"data/processed/{sub}/meta.json"))
    x = u[(u.IdCausa == 1) & u.cod.isin(["106100", "106103", "106105"])].groupby(["semana", "cod"]).Total.sum().unstack()
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    w0, w1 = min(meta["peak_semanas"]), max(meta["peak_semanas"])
    ax.axvspan(w0 - 0.5, w1 + 0.5, color="#e6e6e6", lw=0)
    for cod, ls, lab in [("106100", "-", "Van Buren"), ("106103", "--", "C. Vicuña"), ("106105", ":", "Casablanca")]:
        ax.plot(x.index, x[cod], color="black", lw=1.2, ls=ls)
        ax.text(x.index[-1] + 0.6, x[cod].iloc[-1], lab, fontsize=7.5, va="center")
    ax.axvspan(17.5, 39.5, ymin=0, ymax=0.025, color="#999999", lw=0)
    ax.text(28.5, ax.get_ylim()[1] * 0.04, "ventana invernal", ha="center", va="bottom", fontsize=7.5)
    ax.text((w0 + w1) / 2, ax.get_ylim()[1] * 0.99, "peak", ha="center", va="top", fontsize=8)
    ax.set_xlabel(f"Semana estadística {year}")
    ax.set_ylabel("Atenciones de urgencia por semana")
    ax.set_xlim(1, 64)
    ax.set_xticks([1, 10, 20, 30, 40, 52])
    ax.set_ylim(0, None)
    ax.grid(axis="y", color="#eeeeee", lw=0.4)
    fig.savefig(FIG / f"fig_semanal_ssvsa_{year}.png")
    plt.close(fig)


def fig_synth_combined(year=2024):
    p = pd.read_csv(ROOT / "results/ssvsa_sintetico/prob_primer_lugar.csv")
    p = p[p.K1 == "corregido"] if "K1" in p.columns else p
    meths = [("TOPSIS", "TOPSIS\n(V)"), ("SAW_vector", "SAW\n(V)"), ("TOPSIS_minmax", "TOPSIS\n(MM)"),
             ("SAW", "SAW\n(MM)"), ("REF", "Ref.\n(K4)")]
    hosp = [("Casablanca", "#d9d9d9", None), ("Van Buren", "#404040", None), ("C. Vicuña", "white", "////")]
    insts = ["base", "invernal", "peak"]
    fig, axs = plt.subplots(2, 3, figsize=(6.3, 4.6), sharey=True)
    for row, pesos in enumerate(["CRITIC", "Dirichlet"]):
        q = p[(p.anio == year) & (p.pesos == pesos)]
        ms = meths if pesos == "CRITIC" else meths[:4]
        for ax, inst in zip(axs[row], insts):
            bottom = np.zeros(len(ms))
            for h, col, hatch in hosp:
                v = np.array([q[(q.metodo == m) & (q.instancia == inst) & (q.hospital == h)].p_primero.iloc[0] for m, _ in ms])
                ax.bar(range(len(ms)), v, bottom=bottom, color=col, edgecolor="black", lw=0.5, hatch=hatch, width=0.7, label=h)
                bottom += v
            ax.set_xticks(range(len(ms)), [l for _, l in ms], fontsize=6.5)
            ax.set_xlim(-0.6, 4.6)
            ax.set_ylim(0, 1)
            ax.grid(axis="y", color="#eeeeee", lw=0.4)
            ax.set_axisbelow(True)
            ax.set_title(f"{inst.capitalize()} — pesos {'CRITIC' if pesos == 'CRITIC' else 'Dirichlet'}", fontsize=8.5)
        axs[row, 0].set_ylabel("Proporción de réplicas\nen primer lugar")
        axs[row, 0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(h_pad=1.5)
    fig.savefig(FIG / f"fig_sintetico_{year}.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_weekly_ssvsa(2024)
    fig_sensitivity("ssvsa")
    fig_synth_combined(2024)
    print("Figuras en", FIG)
