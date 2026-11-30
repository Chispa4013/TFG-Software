---
name: ejecutar-app
description: Arranca y prueba la aplicación web Flask AlbaBird (aplicación_TFG_AlbaBird/app.py) en local, incluida una prueba de humo con un audio. Usar cuando haya que ejecutar la app, comprobar que un cambio funciona o depurar errores de arranque/inferencia.
---

# Ejecutar la app AlbaBird

## Requisitos

- Pesos LFS descargados: `git lfs pull` (el `.h5` debe pesar ~452 MB, no ~130 bytes de puntero).
  Comprobar: `git lfs ls-files` y tamaño con `ls -la aplicación_TFG_AlbaBird/static/models`.
- Entorno `.venv` con Python 3.10 y `pip install -r requirements.txt` (TF 2.16.1 / Keras 3, versiones de la memoria). ffmpeg en PATH para mp3.
  Usar `.venv/Scripts/python.exe app.py` en lugar de `python app.py`.

## Arranque

```bash
.venv/Scripts/python.exe aplicación_TFG_AlbaBird/app.py   # http://127.0.0.1:5001 (Linux/macOS: .venv/bin/python)
```

Ya no hace falta lanzarlo desde su carpeta: las rutas son absolutas (`BASE_DIR`). El modelo se carga al arrancar.
Variables de entorno: `SECRET_KEY` (obligatoria en producción; sin ella se genera una aleatoria por proceso),
`FLASK_DEBUG=1` (recarga automática; el modelo se carga en la primera petición), `HOST` (def. 127.0.0.1), `PORT` (def. 5001),
`MODEL_PATH` (ruta alternativa a los pesos).

También funciona como aplicación WSGI (`flask --app app run`, gunicorn `app:app`): el modelo se carga a demanda con `obtener_modelo()`.
La carga tarda unos segundos (Xception + 452 MB): lanzar en segundo plano (`run_in_background`).

## Prueba de humo

El análisis se hace en segundo plano: `/upload` redirige a `/loading`, la página consulta `/estado` (JSON con `estado`, `etapa`, `progreso`) y salta a `/result` al terminar.

```bash
curl -s -c /tmp/c.txt -F "file=@ruta/a/audio.mp3" http://127.0.0.1:5001/upload -o /dev/null -w "%{http_code}\n"   # 302 -> /loading
curl -s -b /tmp/c.txt http://127.0.0.1:5001/estado          # {"estado":"en_curso","etapa":"Generando espectrogramas (3 de 9)",...}
curl -s -b /tmp/c.txt http://127.0.0.1:5001/result | grep -o 'data-especie' | wc -l   # 3 cuando ha terminado (302 a /loading si no)
```

Con el cliente de pruebas de Flask no hace falta servidor: ver `tests/test_app.py` y `tests/apoyo.py` (`esperar_resultado`).
Audio real para probar: cualquier grabación de una de las 50 especies; no hay fixtures en el repo (no commitear audios).
La interfaz se puede revisar con capturas: Edge sin ventana (`msedge --headless=new --screenshot=...`) no baja de ~500 px de ancho, así que para móvil hay que meter la página en un `iframe` de 390 px.

## Subidas y límites

Las subidas se guardan en `aplicación_TFG_AlbaBird/uploads/` con nombre `<uuid>.<ext>` y se borran al procesarlas (o tras 1 h si nadie abre el resultado). Formatos: wav, mp3, flac, ogg, m4a. Límites por entorno: `MAX_UPLOAD_MB` (30) y `MAX_DURACION_S` (180).
Recargar `/result` no recalcula: el resultado queda en la sesión.
