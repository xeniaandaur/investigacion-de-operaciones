"""Ejecuta todo: verificación, datos, experimentos, figuras y tablas.

Uso:
  python run_all.py                  # ruta A: desde los extractos SSVSA incluidos (data/extracto/)
  python run_all.py --desde-fuentes  # ruta B: regenera los extractos desde los archivos DEIS de data/raw/
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ssvsa.experiment import run  # noqa: E402

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], check=True)
    if "--desde-fuentes" in sys.argv:
        subprocess.run([sys.executable, str(ROOT / "extract_sources.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "prepare_data.py")], check=True)
    for subset in ("ssvsa", "ssvsa_2025"):
        run(ROOT, subset)
        print("Listo:", subset)
    for subset in ("ssvsa", "ssvsa_2025"):  # misma corrida con el K1 original (defectuoso), para declararlo
        run(ROOT, subset, k1="original")
        print("Listo:", subset, "K1 original")
    for script in ("experiment_synthetic.py", "experiment_variants.py", "make_figures.py", "make_equations.py", "export_tables.py"):
        subprocess.run([sys.executable, str(ROOT / script)], check=True)
