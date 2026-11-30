---
name: leer-notebook
description: Lee notebooks Jupyter (.ipynb) de este proyecto sin cargar outputs, imágenes base64 ni metadatos. Usar SIEMPRE antes de mirar Pre-procesamiento.ipynb o tfg-trabajo.ipynb, o cualquier .ipynb, en lugar de Read.
---

# Leer notebooks ahorrando tokens

`tfg-trabajo.ipynb` pesa 560 KB y >95 % son outputs (gráficas en base64, logs de `fit`).
El código fuente real cabe en ~25 KB. Nunca usar Read sobre un `.ipynb`.

## Uso

```bash
S=.claude/skills/leer-notebook/scripts/nb_peek.py
python $S tfg-trabajo.ipynb --list             # índice: nº de celda, tipo, 1ª línea
python $S tfg-trabajo.ipynb --cells 19-22      # código de esas celdas
python $S tfg-trabajo.ipynb --grep Xception    # celdas que contienen un patrón (regex)
python $S tfg-trabajo.ipynb --cells 22 --outputs   # + outputs de texto (truncados)
```

Flags: `--outputs` añade outputs de texto (stream/text-plain) truncados a `--max-out` líneas (def. 15). Las imágenes se omiten siempre.

## Mapa rápido (a fecha de creación; verificar con `--list`)

**Pre-procesamiento.ipynb** (5 celdas): [1] todas las funciones (descarga Xeno-canto, resample, ruido, mel, aumento, split), [3] lista de 50 especies + `crear_conjuntos_datos(nombres, 125, 0.1, 0.1)`.

**tfg-trabajo.ipynb** (37 celdas): [1-3] carga datasets Kaggle, [5-9] histogramas, [12] callbacks (no se usan), [14-17] VGG19, [19-22] **Xception (modelo final)**, [24-28] CNN propia, [30-36] ensemble one-vs-all.

## Editar notebooks

Usar NotebookEdit por celda. No reescribir el JSON entero. Si hay que limpiar outputs para reducir tamaño: `jupyter nbconvert --clear-output --inplace <nb>` (pedir confirmación antes: borra resultados históricos).
