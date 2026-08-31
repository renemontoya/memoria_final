# TreeRisk3D - Arbocensus Multivista

Esta copia del proyecto ya no usa el flujo anterior.

Ahora queda enfocada solo en:

- dataset **Arbocensus**
- reconstruccion 3D con `2` o `3` imagenes por arbol
- ground truth construido desde video o captura densa
- comparacion entre cuatro tecnologias:
  - `COLMAP`
  - `Few-Shot NeRF`
  - `Instant-NGP`
  - `3D Gaussian Splatting`
- evaluacion geometrica y de impresion 3D

## Estructura actual

```text
TreeRisk3D/
  configs/
  data/
  docs/
  metrics/
  outputs/
  scripts/
```

## Documentos base

- plan de investigacion:
  [docs/ARB0CENSUS_RESEARCH_PLAN.md](C:\Users\Arboc\Documents\TreeRisk3D\docs\ARB0CENSUS_RESEARCH_PLAN.md)
- protocolo de evaluacion:
  [configs/evaluation_protocol.json](C:\Users\Arboc\Documents\TreeRisk3D\configs\evaluation_protocol.json)

## Metricas principales

- Chamfer Distance
- Hausdorff Distance
- Earth Mover's Distance
- F-Score
- Consistencia de normales
- Imprimibilidad directa
- Watertight / manifold
- Porcentaje de decimacion requerido

## Repos de referencia

- COLMAP: https://github.com/colmap/colmap
- Instant-NGP: https://github.com/NVlabs/instant-ngp
- 3D Gaussian Splatting: https://github.com/graphdeco-inria/gaussian-splatting
- SparseNeRF: https://github.com/Wanggcong/SparseNeRF
