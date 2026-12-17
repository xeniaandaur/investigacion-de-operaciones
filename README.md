# Priorización multicriterio de los hospitales con urgencia del SSVSA (DEIS)

Autores:

Patricio Pizarro Manzano. *
Catherinne Pasmiño Andrade. *
Xenia Andaur Estica

Reproduce todas las cifras, tablas y figuras del manuscrito "Decisión multicriterio para priorizar la asignación de recursos entre los establecimientos del Servicio de Salud Valparaíso San Antonio".

## Ejecutar

Requisitos: Python 3.12 o 3.13. En un entorno nuevo:
```
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Ruta A: solo con el ZIP (reproduce todo)
```
python run_all.py
```
Usa los extractos del SSVSA incluidos en `data/extracto/` (los tres hospitales, sin transformar):
`urgencias2024_ssvsa.csv.gz`, `urgencias2025_ssvsa.csv.gz` y `rem20_ssvsa.csv.gz`. Ejecuta, en orden:
pruebas (12) -> `prepare_data.py` (matrices en `data/processed/`) -> experimentos con ambas versiones de K1 ->
`experiment_synthetic.py` -> `experiment_variants.py` -> figuras -> ecuaciones -> `results/tablas_manuscrito.json`.
Tarda alrededor de 1 a 2 minutos. No necesita los archivos originales.

### Ruta B: desde las fuentes originales del DEIS
Copiar en `data/raw/` los tres archivos de `data/raw/FUENTES.md` (nombres exactos, tamaño y SHA-256) y ejecutar:
```
python run_all.py --desde-fuentes
```
Primero `extract_sources.py` regenera `data/extracto/` desde los originales (los extractos son byte a byte
iguales a los del ZIP si los originales tienen el mismo SHA-256) y luego sigue igual que la ruta A.

SHA-256 de los extractos incluidos:
- `rem20_ssvsa.csv.gz`: `e2b1b5b0ad077a0b50cb1c4149cef34af78b7df07a0b2a92bae288163ec8c98b`
- `urgencias2024_ssvsa.csv.gz`: `f6ca3c2c679ee5431562100aaf76b184ffa43c7f04fb64878c45baa92aca6b27`
- `urgencias2025_ssvsa.csv.gz`: `49c8f3d5b617ea02de4f02b77011e0dbe1a0ca35f5aacec0aaee5df9a4cee44f`

Opcional: `node build_manuscrito.js . manuscrito.docx` arma el manuscrito (requiere Node y el paquete npm `docx`).

Parámetros en `config.yaml`: semilla principal 20261212 (SMAA, permutaciones), semilla del generador sintético 20261213, 10.000 muestras SMAA, paso de sensibilidad 0,01, 2.000 réplicas sintéticas, bloques de 2 semanas.

## Alcance
- Alternativas: Hospital Carlos Van Buren (106100), Hospital Claudio Vicuña (106103), Hospital San José de Casablanca (106105). E. Pereira no informa urgencia y Del Salvador solo áreas psiquiátricas (inadmisibles).
- Instancias: base (ene–abr, oct–dic), invernal (may–sep), peak (4 semanas con más atenciones de urgencia), 2024 con réplica 2025.

## Datos sintéticos (declarados)
`experiment_synthetic.py` + `src/ssvsa/synthetic.py`: para cada año e instancia genera 2.000 instancias remuestreando por bloques móviles (Künsch, 1989) las semanas de urgencia (L = 2; L = 1 en peak) y los meses del REM20, con los mismos índices para los tres hospitales. Recalcula K1–K5, pesos CRITIC y órdenes en cada réplica. Salidas en `results/ssvsa_sintetico/` (`parametros.json` guarda generador, parámetros y semilla; `generador_vs_real.csv` el sesgo del generador). Los datos sintéticos no son observaciones nuevas.

## Revisión (observaciones del profesor)
- K1 corregido: hospitalizaciones desde urgencia (IdCausa 25) por día-cama disponible, sobre días de meses informados (Casablanca no informa ene–jun 2024). El K1 original (atenciones/cama/día, defectuoso) se conserva como `K1_original` solo para declararlo.
- `experiment_variants.py` -> `results/ssvsa_variantes/`: CRITIC sobre min-máx vs vectorial (`critic_escala.csv`), cota de dispersión con m = 3 (`critic_dispersion.csv`) y primer lugar en las 72 configuraciones con K1 corregido y original (`configuraciones.csv`).

- Ambas versiones de K1: `run_all.py` repite el análisis completo con el K1 original en `results/ssvsa_k1original/` y `results/ssvsa_2025_k1original/`; las salidas sintéticas llevan la columna `K1` (corregido u original).
- `results/ssvsa_variantes/sensibilidad_K5.csv`: primer lugar sin K5 y con el K5 de Casablanca sustituido por la mediana.
- `results/ssvsa_variantes/quitar_uno_m2.csv`: caso m = 2 (SAW min-máx con CRITIC empata en 0,5 si no hay dominancia; con dominancia CRITIC es 0/0 y se usan pesos iguales).
- Hospitalizaciones desde urgencia: registro de Atenciones de urgencia, IdCausa 25 ("Sección 2. Total hospitalizaciones por grupo de causa"); el REM20 solo aporta días-cama.

## Estructura
- `src/ssvsa/mcda.py`: normalizaciones, CRITIC, TOPSIS, suma ponderada.
- `src/ssvsa/sensitivity.py`: sensibilidad de un peso a la vez, SMAA-2.
- `src/ssvsa/stats.py`: Kendall con p por permutación, Holm, Spearman, bootstrap.
- `src/ssvsa/synthetic.py`: generador de instancias sintéticas.
- `src/ssvsa/verify.py` y `tests/`: verificación (3x3 a mano, pymcdm, dominancia, inversión de rangos).
- `extract_sources.py`: extractos SSVSA desde los archivos DEIS originales (ruta B).
- `prepare_data.py`: matrices de decisión (`ssvsa`, `ssvsa_2025`) por instancia; solo hospitales del SSVSA.
- `results/<conjunto>/`: pesos, puntajes, concordancia, sensibilidad, SMAA, robustez, validación; `results/tablas_manuscrito.json`.
