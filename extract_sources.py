"""Ruta B (desde las fuentes originales): genera los extractos SSVSA en data/extracto/.

Entradas en data/raw/ (DEIS, datos.gob.cl, CC0; ver data/raw/FUENTES.md):
  - AtencionesUrgencia2024.csv, AtencionesUrgencia2025.csv (latin-1, ';')
  - indicadores_rem20_20261125.csv (';')
Salidas (las mismas que trae el ZIP):
  - data/extracto/urgencias2024_ssvsa.csv.gz, urgencias2025_ssvsa.csv.gz
    filas de los establecimientos 06-100 a 06-105 (SSVSA), columnas usadas, sin transformar
  - data/extracto/rem20_ssvsa.csv.gz: filas de los códigos 1061xx del REM20, todas las columnas
Uso: python extract_sources.py   (o python run_all.py --desde-fuentes)
"""
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW, EXT = ROOT / "data/raw", ROOT / "data/extracto"
URG_COLS = ["IdEstablecimiento", "NEstablecimiento", "IdCausa", "GlosaCausa", "Total", "Menores_1", "De_1_a_4",
            "De_5_a_14", "fecha", "semana"]


def main():
    EXT.mkdir(parents=True, exist_ok=True)
    for year in (2024, 2025):
        parts = [ch[ch.IdEstablecimiento.str.strip().str.match(r"^06-10[0-5]$")]
                 for ch in pd.read_csv(RAW / f"AtencionesUrgencia{year}.csv", sep=";", encoding="latin-1",
                                       usecols=URG_COLS, dtype=str, chunksize=2_000_000)]
        pd.concat(parts)[URG_COLS].to_csv(EXT / f"urgencias{year}_ssvsa.csv.gz", index=False,
                                          compression={"method": "gzip", "mtime": 0})
    r = pd.read_csv(RAW / "indicadores_rem20_20261125.csv", sep=";", dtype=str)
    r[r.CODIGO_ESTABLECIMIENTO.str.strip().str.startswith("1061")].to_csv(
        EXT / "rem20_ssvsa.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    for f in sorted(EXT.glob("*.csv.gz")):
        print(f.name, hashlib.sha256(f.read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    main()
