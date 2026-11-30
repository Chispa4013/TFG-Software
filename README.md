# AlbaBird — Clasificador de aves por su canto

Trabajo Fin de Grado (Escuela Superior de Ingeniería Informática de Albacete). Clasifica 50 especies de aves
comunes de la península ibérica a partir de una grabación de su canto: el audio se limpia, se trocea, se convierte
en mel-espectrogramas y se clasifica con una red Xception (transfer learning). Incluye una aplicación web en Flask.

## Contenido

| Ruta | Descripción |
|---|---|
| `Pre-procesamiento.ipynb` | Descarga de audios de Xeno-canto, preprocesado y aumento de datos |
| `tfg-trabajo.ipynb` | Entrenamiento y evaluación de los modelos (VGG19, Xception, CNN propia, ensemble) |
| `aplicación_TFG_AlbaBird/` | Aplicación web Flask con el modelo final (pesos en Git LFS) |
| `Trabajo_TFG_Javier_Senabre.pdf` | Memoria del TFG |
| `docs/DESIGN.md` | Arquitectura y pipeline |
| `docs/KNOWN_ISSUES.md` | Problemas conocidos del código original |

## Demo

Publicada en Hugging Face Spaces (Gradio con ZeroGPU, la única opción gratuita): https://huggingface.co/spaces/chispa4013/albabird. Los pesos del modelo están en https://huggingface.co/chispa4013/albabird-xception. Detalles en [docs/DESPLIEGUE.md](docs/DESPLIEGUE.md).

## Ejecutar la aplicación

```bash
git lfs pull
python3.10 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt   # versiones del Anexo I.2 de la memoria (notebooks: requirements-notebooks.txt)
SECRET_KEY=cambia-esto python aplicación_TFG_AlbaBird/app.py   # http://127.0.0.1:5001 (FLASK_DEBUG=1 para depurar)
```

Requiere ffmpeg en el PATH para leer MP3.

## Ramas

- `original`: el código tal como se entregó en el TFG.
- `dev`: revisión y reformulación en curso.

## Asistencia con IA

La revisión y reformulación del proyecto en la rama `dev` (documentación de diseño, catálogo de problemas,
configuración del repositorio y cambios posteriores) se ha realizado con la asistencia de IA (Claude Code, de Anthropic).
El código original del TFG (rama `original`) se desarrolló sin esta asistencia.

## Créditos

Audios de [Xeno-canto](https://xeno-canto.org) y fotografías de Wikimedia Commons bajo licencias Creative Commons;
la atribución completa está en `aplicación_TFG_AlbaBird/static/datos/` y `static/imagenes_especies/`.
