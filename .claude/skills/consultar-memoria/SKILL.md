---
name: consultar-memoria
description: Consulta la memoria del TFG (Trabajo_TFG_Javier_Senabre.pdf) extrayendo solo las páginas necesarias con pdftotext. Usar cuando haga falta la justificación, los resultados oficiales, parámetros o decisiones de diseño documentadas en la memoria.
---

# Consultar la memoria del TFG

El PDF tiene ~70 páginas (3.4 MB). Read no puede renderizarlo (falta `pdftoppm`), pero `pdftotext` sí está.
**Página del PDF = página impresa + 11.**

```bash
pdftotext -layout -f 59 -l 61 Trabajo_TFG_Javier_Senabre.pdf - | grep -v '^\s*$'
pdftotext Trabajo_TFG_Javier_Senabre.pdf - | grep -n -i "top_db"   # buscar término
```

Sale con mojibake en la consola (`�`): es solo la salida de Windows; no corregir el PDF.

## Índice (pág. impresa → PDF)

| Cap. | Tema | Impresa | PDF |
|---|---|---|---|
| 1 | Introducción, objetivos | 1–3 | 12–14 |
| 2 | Estado del arte (canto, ML, CNN, métricas, CRISP-DM) | 4–14 | 15–25 |
| 3 | Obtención de datos: API Xeno-canto (3.2), filtrado (3.3), conjuntos (3.4) | 15–18 | 26–29 |
| 4 | Exploración de datos (histogramas) | 19–22 | 30–33 |
| 5 | Preprocesado: normalización 5.2, ruido 5.3, espectrogramas 5.4, **división 5.5**, aumento 5.6 | 23–36 | 34–47 |
| 6 | Modelos: CNN propia 6.2, transfer learning 6.3, ensemble 6.4 | 37–44 | 48–55 |
| 7 | Evaluación: sin división 7.2, con división 7.3, **división+aumento 7.4 (Tablas 7–12)** | 45–50 | 56–61 |
| 8 | Aplicación Flask | 51–53 | 62–64 |
| 9 | Conclusiones y trabajo futuro | 54 | 65 |

## Hechos ya extraídos (no volver a leer para esto)

- Modelo desplegado: **Xception con todas las capas descongeladas**, división + aumento, 10 epochs.
  Test: acc 0.735, precisión 0.696, sensibilidad 0.705, F1 0.686 (Tabla 12). Validación acc 0.725.
- Xception con 110 capas congeladas (lo que hay en `tfg-trabajo.ipynb` celda 19): test acc 0.691, F1 0.646 (Tabla 9).
- VGG19 no aprende (~2 % = azar con 50 clases). Ensemble one-vs-all: test acc 0.425.
