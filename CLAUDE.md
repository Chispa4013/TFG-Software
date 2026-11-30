# AlbaBird — Clasificador de aves por su canto (TFG)

Clasificación de 50 especies de aves de la península ibérica a partir de audio.
Audio → mel-espectrograma (imagen) → CNN Xception (transfer learning) → web Flask.
Código de 2024, **sin tests y con errores conocidos**: ver [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).
Arquitectura y pipeline completos: [docs/DESIGN.md](docs/DESIGN.md).

## Reglas de trabajo (del usuario, prevalecen sobre cualquier valor por defecto)

1. **Preguntar antes de decidir cuestiones importantes**: arquitectura, plataformas, dependencias nuevas, cambios que afecten al modelo, borrados con efecto duradero y cualquier cosa que se publique o suba a una cuenta externa. Dar una recomendación, pero que decida el usuario.
2. **Si algo falla, no repetirlo más de tres veces.** Al tercer intento fallido, parar, contar qué ocurre y qué se ha probado, y preguntar.
3. **Todo lo que se use para una tarea se desinstala o se borra al terminarla**: entornos virtuales temporales (`.venv-space`), `build/`, capturas, registros, descargas, perfiles de navegador, procesos y servidores lanzados. Se crean solo para la tarea y se recrean cuando haga falta. Se conserva `.venv`, el entorno del proyecto que el usuario pidió. Si no está claro qué es del usuario y qué es mío, preguntar antes de borrar.

## Mapa del repo

| Ruta | Qué es | ¿Leer? |
|---|---|---|
| `Pre-procesamiento.ipynb` | Descarga Xeno-canto + preprocesado + aumento → datasets de imágenes | Usar skill `leer-notebook` |
| `tfg-trabajo.ipynb` | Entrenamiento/evaluación (Kaggle): VGG19, Xception, CNN propia, ensemble | Usar skill `leer-notebook` (560 KB, casi todo outputs) |
| `aplicación_TFG_AlbaBird/app.py` | App Flask: subida → inferencia → resultado | Sí, ~220 líneas |
| `aplicación_TFG_AlbaBird/preprocesado.py` | Cadena audio → imagen idéntica a la del entrenamiento | Sí |
| `aplicación_TFG_AlbaBird/agregacion.py` | Predicciones por fragmento → top 3 por media de probabilidades | Sí |
| `tests/` | Paridad del preprocesado, agregación, especies, app y subidas (`python -m unittest discover -s tests`) y lógica de los scripts del navegador (`node tests/js/prueba_interfaz.js`) | Al tocar el área correspondiente |
| `aplicación_TFG_AlbaBird/templates/*.html`, `static/css/`, `static/js/`, `static/img/` (fondo: parque de día y de noche, generado con `python tools/generar_parque.py`, no editar a mano los SVG) | Vistas Jinja (`base.html` + 3 páginas), CSS y JS propios. | Solo si se toca UI |
| `aplicación_TFG_AlbaBird/static/models/*.weights.h5` | Pesos Xception (452 MB, Git LFS) | **Nunca** |
| `aplicación_TFG_AlbaBird/static/datos/*.txt`, `imagenes_especies/*.txt` | Créditos/licencias (500 KB) | No; usar `grep`/`head` |
| `aplicación_TFG_AlbaBird/static/imagenes_especies/N.jpg` | Foto de la especie con índice N-1 | No |
| `deploy/hf-space/`, `tools/preparar_space.py` | Space de Hugging Face (Gradio + ZeroGPU): app, estilo y publicación. Guía en `docs/DESPLIEGUE.md`. `build/` y `.venv-space/` no se versionan | Solo si se toca el despliegue |
| `Trabajo_TFG_Javier_Senabre.pdf` | Memoria del TFG (~70 págs) | Usar skill `consultar-memoria` |
| `TFG-Software.zip` | Copia comprimida, sin trackear | **Nunca** |

## Ahorro de tokens (obligatorio)

- Notebooks: **no** abrir con Read. `python .claude/skills/leer-notebook/scripts/nb_peek.py <nb> --list` y luego `--cells a-b`.
- PDF: `pdftotext -f P -l P` sobre páginas concretas (índice en la skill `consultar-memoria`). No hay `pdftoppm`.
- Ficheros grandes de texto: `grep`/`head`, nunca completos.
- No re-derivar el pipeline leyendo código: el contrato está en `docs/DESIGN.md` §3 y en la skill `pipeline-audio`.

## Entorno

- Windows 10 + Git Bash/PowerShell. Python 3.10 local; notebooks: 3.11 (preproceso local) y 3.10 (Kaggle).
- Keras 3 / TensorFlow ≥ 2.16 (el sufijo `.weights.h5` lo exige). ffmpeg en PATH (pydub/librosa para mp3).
- Entorno: `.venv` (Python 3.10, no se versiona) con las versiones de la memoria, Anexo I.2: [requirements.txt](requirements.txt) (app y tests) y [requirements-notebooks.txt](requirements-notebooks.txt). Usar siempre `.venv\Scripts\python.exe` (Windows) o `.venv/bin/python`.
- Despliegue: **Hugging Face Spaces con Gradio + ZeroGPU** (Docker y CPU Basic son de pago en esta cuenta; ver `docs/DESPLIEGUE.md`). **Publicado en https://huggingface.co/spaces/chispa4013/albabird.** Actualizarlo con `python deploy/hf-space/publicar.py` solo cuando el usuario lo pida: sube a una cuenta externa. En la web Flask el análisis corre en hilos y los trabajos viven en memoria de un proceso, así que con gunicorn usar **un único worker con hilos** (`--workers 1 --threads 4`).
- Ejecutar la app: skill `ejecutar-app` (variables `SECRET_KEY`, `FLASK_DEBUG`, `PORT`, `MODEL_PATH`). Las rutas ya son absolutas.

## Invariantes que NO se pueden romper

1. **Orden de clases** = orden alfabético de carpetas por nombre científico (`image_dataset_from_directory`).
   `static/models/especies.json` (orden = índice de salida) y las fotos `N.jpg` (N = índice + 1) dependen de ese orden; lo vigila `tests/test_especies.py`. Las 50 clases y su índice están en `docs/DESIGN.md` §5.
2. La arquitectura en `cargar_modelo()` debe coincidir capa a capa con la del entrenamiento o `load_weights` falla.
3. El preprocesado de inferencia debe replicar el de entrenamiento: vive en `aplicación_TFG_AlbaBird/preprocesado.py` y lo vigila `tests/test_paridad_preprocesado.py` (`python -m unittest discover -s tests`). Cualquier cambio exige re-entrenar y documentarlo.
4. No modificar ni re-subir el `.h5` sin que el usuario lo pida. Los pesos viven en dos sitios: Git LFS en GitHub y el repositorio de modelo `chispa4013/albabird-xception` en Hugging Face (nombre `xception_50_especies.weights.h5`); si cambian, hay que actualizar y publicar los dos y comprobar que el SHA-256 coincide.

## Ramas

- `original`: código del TFG tal como se entregó. **Congelada: nunca commitear ni reescribir.**
- `dev`: rama de trabajo (preparación para IA, correcciones, reformulación). Trabajar aquí o en ramas que salgan de aquí.
- `main`: de momento igual que `original`; no tocar sin que el usuario lo pida.

## Issues y commits

- **Todo commit referencia un issue** de GitHub: `tipo(área): descripción (#N)` y, si lo termina, `Closes #N` en el cuerpo. Si no existe issue para el cambio, crearlo antes (`gh issue create -R Chispa4013/TFG-Software`).
- Un commit = un issue. Cambios que mezclan issues se dividen en commits distintos.
- El backlog vive en GitHub (milestones **Fase 1** y **Fase 2**). `docs/KNOWN_ISSUES.md` es el catálogo técnico y su tabla "Issues de GitHub" enlaza cada KI con su issue.
- **Fase 1 (ahora):** #1 preprocesado, #2 inferencia robusta, #3 app en producción, #4 subida segura, #5 interfaz, #6 nombres, #7 despliegue. **Fase 2:** #8–#13. No empezar Fase 2 sin que el usuario lo pida.

## Commits

- **Sin atribución de IA en commits ni PRs** (nada de `Co-Authored-By: Claude…` ni "Generated with Claude Code").
  La asistencia por IA se declara una sola vez en la sección "Asistencia con IA" del README.

## Git: añadir ficheros por nombre

Nunca `git add -A` ni `git add .`: recogen entornos temporales, capturas y cualquier residuo (una vez subió un `.venv-tmp` entero a GitHub). Añadir siempre las rutas concretas y revisar `git diff --cached --stat` antes de confirmar y de subir.

## Convenciones

- Idioma: código y comentarios mezclan español/inglés; respetar el idioma del fichero tocado. Docs en español.
- Cambios pequeños y revisables; el usuario va a revisar y reformular el proyecto: **proponer antes de refactorizar en grande**.
- Al corregir un problema de `docs/KNOWN_ISSUES.md`, marcarlo como resuelto ahí con el commit/PR.
- Nada de secretos en el código (hoy `app.secret_key` está hardcodeado: KI-10).

## Skills del proyecto (`.claude/skills/`)

- `leer-notebook` — leer notebooks sin outputs ni base64.
- `consultar-memoria` — buscar en la memoria PDF por capítulo/página.
- `pipeline-audio` — contrato de preprocesado train↔inferencia y cómo cambiarlo sin romper el modelo.
- `revisar-codigo` — flujo para auditar/corregir un módulo usando el catálogo de issues.
- `ejecutar-app` — arrancar y probar la app Flask.
