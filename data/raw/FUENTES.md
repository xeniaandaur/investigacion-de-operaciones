# Fuentes originales (DEIS, publicadas en datos.gob.cl, licencia CC0)

Solo se necesitan para la ruta B (`python run_all.py --desde-fuentes`). Copiar aquí, con estos nombres exactos:

| Archivo | Conjunto de datos (buscar por nombre en datos.gob.cl, publicador DEIS / MINSAL) | Tamaño (bytes) | SHA-256 |
|---|---|---|---|
| `AtencionesUrgencia2024.csv` | Atenciones de urgencia 2024 (registro diario por establecimiento, causa y edad; latin-1, `;`) | 1.608.911.448 | `d6c93e7de79a5daf98ca82ca786f4aa711c927bffedc1e6b18dc004583321fd3` |
| `AtencionesUrgencia2025.csv` | Atenciones de urgencia 2025 (mismo formato) | 1.939.175.001 | `e37f91f02d55d18e5e141a354313bac42ef12361579c11eb31e1fe71f96134bb` |
| `indicadores_rem20_20261125.csv` | Indicadores REM20 (proceso de hospitalización, mensual por área funcional, 2014–2026; `;`), versión del 25-11-2026 | 27.625.935 | `355540c029d1ba139f5e5abbca702ef68840635f2f08b83a7257a20272d81085` |

Los dos primeros se descargan comprimidos (`AtencionesUrgencia2024.zip`, `AtencionesUrgencia2025.zip`); descomprimir y dejar el `.csv` aquí.
Con otra versión de los archivos (el DEIS actualiza los registros) los resultados pueden diferir; el SHA-256 permite comprobar que se usa la misma.

`extract_sources.py` filtra de estos archivos solo los establecimientos del SSVSA y escribe `data/extracto/`, que es lo que trae el ZIP.
