"""Ecuaciones del manuscrito como imágenes (mathtext STIX, 600 ppp)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})
OUT = Path(__file__).resolve().parent / "figures/eq"
OUT.mkdir(parents=True, exist_ok=True)
EQ = {
 "1a": r"$r_{ij}=\dfrac{x_{ij}}{\sqrt{\sum_{i=1}^{m}\,x_{ij}^{2}}},\qquad i=1,\ldots,m;\ j=1,\ldots,n$",
 "1b": r"$z_{ij}=\dfrac{x_{ij}-\min_{i}\,x_{ij}}{\max_{i}\,x_{ij}-\min_{i}\,x_{ij}}$",
 "2a": r"$\sigma_{j}=\sqrt{\dfrac{1}{m-1}\sum_{i=1}^{m}\left(z_{ij}-\bar{z}_{j}\right)^{2}}$",
 "2b": r"$C_{j}=\sigma_{j}\,\sum_{k=1}^{n}\,(1-\rho_{jk}),\qquad w_{j}=\dfrac{C_{j}}{\sum_{k=1}^{n}\,C_{k}}$",
 "2c": r"$\sigma_{j}^{2}=\dfrac{t_{j}^{2}-t_{j}+1}{3},\qquad \dfrac{1}{2}\leq\sigma_{j}\leq\dfrac{1}{\sqrt{3}}$",
 "3a": r"$v_{ij}=w_{j}\,r_{ij},\quad A_{j}^{+}=\max_{i}\,v_{ij},\quad A_{j}^{-}=\min_{i}\,v_{ij}$",
 "3b": r"$D_{i}^{\pm}=\sqrt{\sum_{j=1}^{n}\,\left(v_{ij}-A_{j}^{\pm}\right)^{2}}$",
 "3c": r"$CC_{i}=\dfrac{D_{i}^{-}}{D_{i}^{+}+D_{i}^{-}},\qquad 0\leq CC_{i}\leq 1$",
 "4":  r"$S_{i}=\sum_{j=1}^{n}\,w_{j}\,z_{ij},\qquad 0\leq S_{i}\leq 1$",
}

for k, tex in EQ.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=10.5)
    fig.savefig(OUT / f"eq_{k}.png", dpi=600, bbox_inches="tight", pad_inches=0.02, transparent=False, facecolor="white")
    plt.close(fig)
print("ok")
