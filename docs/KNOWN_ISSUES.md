# Catálogo de problemas conocidos

Auditoría estática inicial (2026-11-30) del código de 2024. **Nada se ha ejecutado**: cada entrada es una hipótesis
fundada a partir de leer el código; las marcadas *(verificar)* son las menos seguras.

Severidad: **Alta** = resultado incorrecto, fallo de ejecución o riesgo de seguridad · **Media** = degrada calidad/rendimiento/reproducibilidad · **Baja** = higiene.

Formato para nuevas entradas: `KI-NN · Severidad · ubicación` + Efecto + Propuesta + Estado.

## Issues de GitHub

Fase 1 (despliegue, estética y modelo en la app) · Fase 2 (resto).

| Issue | Cubre | Fase |
|---|---|---|
| #1 Igualar el preprocesado de inferencia | KI-01, 02, 03 | 1 (hecho) |
| #2 Inferencia robusta | KI-05, 09 | 1 (hecho; umbral por calibrar en #8) |
| #3 App ejecutable en producción | KI-06, 08, 10, 14, 18 | 1 (hecho) |
| #4 Subida segura y limpieza | KI-07, 12 | 1 (en curso) |
| #5 Renovar la interfaz | KI-11, 13, 16 | 1 (hecho) |
| #6 Corregir nombres comunes | KI-15 | 1 |
| #7 Desplegar en un servidor público | KI-41 | 1 (hecho) |
| #16 Pesos en un repositorio de modelo de Hugging Face | — | 1 (hecho) |
| #8 Medir la precisión real | KI-04 | 2 |
| #9 Reproducibilidad del entrenamiento | KI-30, 31, 32, 35, 36 | 2 |
| #10 Revisar el análisis de modelos | KI-17, 33, 34, 37 | 2 |
| #11 Regenerar el dataset | KI-20, 21, 22, 23, 24 | 2 |
| #12 Limpiar el preprocesado de notebooks | KI-25, 26 | 2 |
| #13 Estructura, tests y CI | KI-40 | 2 |

---

## A. Paridad entrenamiento ↔ inferencia

### KI-01 · Alta · `app.py` `process_audio`
**Sample rate distinto.** En entrenamiento, `reduce_noise` y `get_mel_spectogram` cargan con `librosa.load()` sin `sr`, que re-muestrea a **22 050 Hz**: el mel se calculó a 22.05 kHz (banda 0–11 kHz). La app calcula ruido, troceado y mel a **16 000 Hz** (banda 0–8 kHz, y `frame_length=8192` dura 0.51 s en vez de 0.37 s).
Efecto: las imágenes de inferencia tienen otra escala de frecuencias/tiempo → precisión real en la app probablemente inferior al 73 % reportado.
Propuesta: módulo de preprocesado único compartido; replicar exactamente la cadena 16k→22.05k o re-entrenar con una cadena limpia.
Estado: corregido en `preprocesado.py` (#1) y validado con 8 grabaciones reales de mosquitero común (8/8 como primera opción, 37–99 % de probabilidad). La cadena antigua también acertaba 8/8 en esa muestra, pero con márgenes menores (p. ej. 38 % frente a 31 % del segundo, contra 62 % frente a 11 %).

### KI-02 · Media · `app.py` `reduce_sampling_rate`
Falta el centrado `y - mean(y)` que sí se hace en entrenamiento, y se carga a 22.05 kHz en lugar de `sr=None` antes de normalizar.
Estado: corregido en `preprocesado.py` (#1) y validado con 8 grabaciones reales de mosquitero común (8/8 como primera opción, 37–99 % de probabilidad). La cadena antigua también acertaba 8/8 en esa muestra, pero con márgenes menores (p. ej. 38 % frente a 31 % del segundo, contra 62 % frente a 11 %).

### KI-03 · Media · `app.py` `get_mel_spectogram` / `inferencia`
Redimensionado distinto: `load_img(target_size=…)` usa interpolación **nearest**; `image_dataset_from_directory` usa **bilinear**. Además la imagen se comprime en JPG dos veces (buffer → PIL → disco).
Propuesta: `load_img(..., interpolation="bilinear")` o generar el tensor directamente.
Estado: corregido en `preprocesado.py` (#1) y validado con 8 grabaciones reales de mosquitero común (8/8 como primera opción, 37–99 % de probabilidad). La cadena antigua también acertaba 8/8 en esa muestra, pero con márgenes menores (p. ej. 38 % frente a 31 % del segundo, contra 62 % frente a 11 %).

### KI-04 · Alta (metodológica) · `tfg-trabajo.ipynb` celdas 2–3
Train usa espectrogramas **troceados** (`..._split`, 50 941 imgs) pero validación y test usan el espectrograma del **audio completo** (508 imgs cada uno). La app trocea y vota. Las métricas publicadas no miden lo que hace la app.
Propuesta: evaluar a nivel de grabación con el mismo troceo + agregación que la app.
Estado: abierto.

### KI-05 · Media · `app.py` `inferencia`
- Agregación por voto mayoritario de `argmax`; se pierde la confianza. Mejor: media de probabilidades (o log-probs) por grabación.
- Sin umbral ni clase "desconocido": cualquier audio (voz, ruido) devuelve una especie.
- Si `librosa.effects.split` no devuelve fragmentos → `len(pred)==0` → `ZeroDivisionError`.
Estado: corregido en `agregacion.py` y `app.py` (#2): media de probabilidades, top 3, aviso por umbral y mensaje claro sin fragmentos. El umbral 0,30 es provisional, sin calibrar (#8).

## B. Aplicación Flask

### KI-06 · Alta · `app.py` final
`model` solo se crea en `if __name__ == "__main__"`. Con `flask run`, gunicorn o un import → `NameError: model`. Con `debug=True` el reloader carga el modelo dos veces.
Propuesta: cargar en `create_app()` / a nivel de módulo de forma perezosa.
Estado: corregido (#3): `obtener_modelo()` carga el modelo a demanda y una sola vez, también fuera de `__main__`.

### KI-07 · Alta (seguridad) · `app.py` `upload_file`
`file.filename` se usa sin sanear (`../` → escritura fuera de `uploads/`). Sin lista de extensiones, sin `MAX_CONTENT_LENGTH`. Dos usuarios con el mismo nombre de fichero se pisan.
Propuesta: `werkzeug.utils.secure_filename` + nombre UUID + validar tipo + límite de tamaño.
Estado: corregido (#4): el nombre del cliente solo aporta la extensión (lista de formatos); se guarda como `<uuid>.<ext>`; límite de 30 MB (`MAX_UPLOAD_MB`) y 180 s (`MAX_DURACION_S`); errores claros en la portada.

### KI-08 · Media · `app.py` `cargar_modelo`, config
Ruta del modelo con `\\` (solo Windows) y todas las rutas relativas al directorio de trabajo.
Propuesta: `pathlib.Path(__file__).parent / "static" / "models" / ...`.
Estado: corregido (#3): rutas con `pathlib` relativas a `BASE_DIR`; `MODEL_PATH` permite sobrescribir. Probado en Windows, no en Linux.

### KI-09 · Media (rendimiento) · `app.py` `/result`
- La inferencia se ejecuta síncrona dentro del `GET /result`; la página `loading.html` solo redirige a los 200 ms (no refleja progreso real). Recargar `/result` re-ejecuta todo.
- `model.predict` uno a uno por fragmento (lento); usar un batch.
- Cada fragmento se renderiza con matplotlib en una figura de 32×32" (≈3200 px) para luego reducirlo a 255 px.
Estado: corregido en lo que cabe (#2, #5): predicción en batch (~3x más rápida) y análisis en segundo plano con progreso real; recargar `/result` no recalcula. Sigue abierto el render con figura de 32x32 pulgadas, que no se toca sin re-entrenar.

### KI-10 · Alta (si se despliega) · `app.py`
`app.secret_key = 'supersecretkey'` hardcodeado y `debug=True` (consola de Werkzeug = ejecución remota de código si se expone).
Propuesta: variables de entorno; `debug` solo en local.
Estado: corregido (#3): `SECRET_KEY` y `FLASK_DEBUG` por entorno; `debug` desactivado por defecto.

### KI-11 · Media · `templates/result.html`
- Valores Jinja insertados dentro de strings JS (`push('{{ item }}')`): frágil ante comillas. Usar `{{ conclusion|tojson }}`.
- Botón "Volver" con URL fija `http://127.0.0.1:5001/` → usar `url_for('index')`.
Estado: corregido (#5): el resultado se pinta en el servidor (sin `push` en JS) y los enlaces usan `url_for`.

### KI-12 · Baja · `app.py`
`static/uploads/` y `static/results/` crecen sin límite. La sesión (cookie firmada, ~4 KB) guarda listas que pueden crecer.
Estado: corregido (#4): las subidas van a `uploads/` (fuera de `static/`, que es público), se borran tras procesarse o al cabo de 1 h, y la sesión solo guarda el nombre generado y el resultado (3 entradas como máximo). `static/results/` ya no se usa.

### KI-13 · Media *(verificar)* · `templates/result.html`
Swiper se carga sin versión desde unpkg (`unpkg.com/swiper/...` = última). Desde Swiper 7 la clase `.swiper-container` pasó a `.swiper`; el CSS actual probablemente no aplica. Fijar versión (p. ej. `swiper@11.x.y`) y adaptar la clase. Tailwind 2 por CDN solo se usa para dos clases.
Estado: corregido (#5): Tailwind y Swiper ya no se cargan; la interfaz usa CSS y JS propios sin dependencias externas.

### KI-14 · Baja · `app.py` imports
Imports sin uso y pesados: `cv2`, `seaborn`, `IPython`, `pydub`, `requests`, `math`, `pathlib`, `soundfile`. Alargan el arranque y el `requirements`.
Estado: corregido (#3): `app.py` solo importa lo que usa; `opencv-python`, `seaborn` e `ipython` salen de requirements.txt y `pydub` pasa a requirements-notebooks.txt.

### KI-15 · Media · `app.py` `lista_pajaros`
Nombres comunes incorrectos (el notebook los tiene bien):
- `Lanius_meridionalis` → "Alcaudón común" ✗ → **Alcaudón real / meridional** ("Alcaudón común" es *Lanius senator*).
- `Lullula_arborea` → "Terrera común" ✗ → **Totovía** ("Terrera común" es *Calandrella brachydactyla*).
Revisar el resto contra la lista SEO/BirdLife. Comprobar también que las fotos `N.jpg` correspondan.
Estado: corregido (#6): «Alcaudón real», «Totovía», y también «Ruiseñor bastardo» y «Chocha perdiz» (fichas del MITECO). Sin cambios, por ser variantes de uso: Ánade real, Bisbita común, Tarabilla común, Mito común (ver #6). Las 50 fotos revisadas a mano: todas corresponden a su especie.

### KI-16 · Baja · `app.py`, `templates/upload.html`
Lista de clases hardcodeada en vez de guardarse junto al modelo (`class_names.json`). Rutas `static/...` en plantillas sin `url_for`. Plantillas `*.bak` duplicadas.
Estado: corregido (#5, #6): lista de especies en `static/models/especies.json`, plantillas con `url_for` y plantillas `*.bak` eliminadas (siguen en la rama `original`).

### KI-17 · Baja (diseño) · `app.py` `cargar_modelo`
Para inferencia sobran `trainable`/congelado y `compile`. La cabeza `Flatten` sobre 8×8×2048 crea una `Dense(128)` de ~16.8 M parámetros: `GlobalAveragePooling2D` sería más pequeño y suele generalizar mejor (requiere re-entrenar).
Estado: abierto.

### KI-18 · Media · `app.py` `cargar_modelo`
`Xception(include_top=False, ...)` usa `weights="imagenet"` por defecto: en el primer arranque descarga ~83 MB de internet y esos pesos se sobrescriben enseguida con `load_weights`. En un servidor sin red o con disco efímero retrasa o rompe el arranque.
Propuesta: `weights=None` (los pesos reales vienen del `.h5`).
Estado: corregido (#3): `weights=None`; predicciones idénticas a la versión anterior (dif. máx. 0,0).

## C. Obtención de datos y preprocesado (`Pre-procesamiento.ipynb`)

### KI-20 · Alta (reproducibilidad) · celda 1
`np.random.seed = seed` **sobrescribe la función** en vez de llamarla → no hay semilla; la selección de grabaciones y los splits no son reproducibles.
Propuesta: `rng = np.random.default_rng(1069)` y pasarlo explícitamente.
Estado: abierto.

### KI-21 · Alta (bloqueante para regenerar) · `buscar_registros_xeno_canto`
Usa la API **v2** (`/api/2/recordings`). Xeno-canto publicó la v3 (`/api/3/recordings`), que exige `key` de usuario (según clientes de terceros, obligatoria desde oct-2025) y sintaxis de query con etiquetas (`sp:"..."`, `q:A`).
Propuesta: migrar a v3, clave en variable de entorno `XC_API_KEY`, nunca en el código.
Estado: abierto.

### KI-22 · Media · `buscar_registros_xeno_canto`, `descargar_audio_pajaro_por_nombre_cientifico`
- Si la petición falla devuelve `[]` y el llamador hace `data[0]` → `IndexError`.
- Solo lee la primera página de resultados (sin paginación) → sesgo hacia los registros que la API ordena primero.
- El filtro (calidad A, sin `also`, sin licencias ND) se repite 3 veces; las tres listas pueden desalinearse si se cambia una.
- Sin `timeout`, sin reintentos, sin pausa entre descargas.
Estado: abierto.

### KI-23 · Media · `descargar_audio_xeno_canto`, `convert_to_mp3_to_wav`
El MP3 se guarda con extensión `.wav` y se convierte sobre el mismo fichero; si falla, la excepción se traga con `print("")` y se sigue con un fichero inválido.
Estado: abierto.

### KI-24 · Baja · `guardar_strings_en_archivo`
`if (strings is not None or strings != "")` siempre es `True`. `Reconocimiento.txt` se escribe en el directorio actual.
Estado: abierto.

### KI-25 · Media · `create_spect_reduce_noise`, aumento
- `plt.subplots(1, figsize=(20,20))` y `tf.io.read_file` se crean y nunca se usan/cierran (fuga de memoria con miles de ficheros).
- `maniputalete_pitch` ignora `pitch_factor` (siempre `n_steps=4`); el shift solo va a la derecha.
- El aumento se escribe pisando rutas derivadas con `str.replace("reduce_noise_set_birds", …)`: frágil.
Estado: abierto.

### KI-26 · Baja · `get_mel_spectogram` (notebook)
El espectrograma del audio completo usa `n_fft = librosa.stft(audio).shape[0]` (=1025, distinto del troceado). Rutas construidas con `"\\"` (solo Windows).
Estado: abierto.

## D. Entrenamiento y evaluación (`tfg-trabajo.ipynb`)

### KI-30 · Alta (reproducibilidad) · notebook
El modelo desplegado (Xception **todas las capas descongeladas**, 10 epochs, test acc 0.735 según la memoria, Tabla 12) **no está en el notebook**: la celda 19 congela 110 capas y nunca hay `save_weights` del Xception. Los pesos actuales no se pueden regenerar desde el repo.
Estado: abierto.

### KI-31 · Media · celda 12
`EarlyStopping` y `ReduceLROnPlateau` se definen pero no se pasan a `fit(callbacks=…)`.
Estado: abierto.

### KI-32 · Media *(verificar)* · celdas 21, 27
Los ficheros se llaman `..._class_weights...` pero ningún `fit` usa `class_weight`. ¿Se usó en otra versión?
Estado: abierto.

### KI-33 · Baja · celdas 1–9, 30–31
Rutas Kaggle hardcodeadas; `file.split(os.sep)[6]` depende de la profundidad exacta de la ruta. Código de histogramas triplicado.
Estado: abierto.

### KI-34 · Media (análisis) · VGG19
VGG19 queda en ~2 % (azar con 50 clases) en todos los experimentos: indica que no aprende nada (probable LR 1e-3 demasiado alto para fine-tuning + cabeza Flatten enorme), no que sea peor arquitectura. La conclusión de la memoria debería matizarse.
Estado: abierto.

### KI-35 · Media · celda 24 (CNN propia)
Salida `sigmoid` con `sparse_categorical_crossentropy` (debería ser `softmax`).
Estado: abierto.

### KI-36 · Media · celdas 30–36 (ensemble)
La condición `!= 1` descarta la probabilidad exactamente 1.0; si ningún modelo supera 0, `class_predict = None` → las métricas fallan o se distorsionan. Los one-class se entrenan con datos de otro dataset Kaggle (sin aumento ni división) y 3 epochs.
Estado: abierto.

### KI-37 · Baja · evaluación
Solo métricas macro globales; se importa `confusion_matrix` pero no se usa. Sin métricas por clase ni top-k.
Estado: abierto.

## E. Repositorio

### KI-40 · Baja
Sin README, sin `.gitignore` (creado en esta preparación), `requirements.txt` inferido sin verificar, `TFG-Software.zip` sin trackear en la raíz. `image_size = (255, 255)` probablemente pretendía 256 (inofensivo).
Estado: parcialmente resuelto (`.gitignore`, `requirements.txt` inferido).

### KI-41 · Media · `requirements.txt`
En una instalación limpia, `librosa 0.10.1` (la de la memoria) falla al importar con `No module named 'pkg_resources'` si `setuptools` es 81 o posterior. Detectado al simular un Space de Hugging Face.
Propuesta: `setuptools<81` en los requisitos.
Estado: corregido (#3, #7).
