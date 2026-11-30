---
name: pipeline-audio
description: Contrato del preprocesado de audio (resample, reducción de ruido, troceado, mel-espectrograma, imagen 255x255) entre entrenamiento (Pre-procesamiento.ipynb) e inferencia (app.py). Usar antes de tocar cualquier función de audio/espectrograma, el modelo, la lista de clases o el formato de entrada.
---

# Contrato del pipeline de audio

El modelo es una CNN de imágenes: solo funciona si la imagen de inferencia se genera **igual** que las de entrenamiento.
Detalle y diagramas: `docs/DESIGN.md` §3. Discrepancias abiertas: `docs/KNOWN_ISSUES.md` (KI-01…KI-05).

## Cómo se generaron las imágenes de entrenamiento (fuente de verdad)

Pre-procesamiento.ipynb, celda 1, `create_spect_reduce_noise` → `get_mel_spectogram`:

1. `librosa.load(sr=None)` → `y - mean(y)` → `librosa.util.normalize` → `resample(→16000)` → escribe WAV 16 kHz.
2. `reduce_noise`: `librosa.load()` **por defecto a 22050 Hz** (re-muestrea 16k→22.05k) → `noisereduce.reduce_noise` → WAV 22.05 kHz.
3. `get_mel_spectogram`: `librosa.load()` (22050) → `librosa.effects.split(top_db=10, frame_length=8192, hop_length=4096)`.
4. Por fragmento: `melspectrogram(sr=22050)` defaults (n_fft=2048, hop=512, n_mels=128) → `power_to_db(ref=np.max)` → `specshow` en figura 32×32" → JPG sin márgenes.
5. Solo train: aumento (shift ≤3 s a la derecha; pitch +4 semitonos) → mismas imágenes.
6. Keras: `image_dataset_from_directory(image_size=(255,255))` → **interpolación bilinear**, RGB float 0–255 → `xception.preprocess_input` dentro del modelo.

Ojo: val/test se evaluaron con el espectrograma del **audio completo** (carpeta sin `_split`), no con fragmentos.

## Implementación actual (issue #1)

`aplicación_TFG_AlbaBird/preprocesado.py` reproduce la cadena anterior (incluido el ida y vuelta por WAV de 16 bits y el resize bilinear sin antialias de TF). `app.py` lo usa vía `audio_a_imagenes(ruta)`. Antes de #1 la app hacía otra cosa (todo a 16 kHz, sin centrar, resize nearest, doble JPG: KI-01..03).

Verificación: `python -m unittest discover -s tests -v` ejecuta las funciones **originales del notebook** como referencia y exige imágenes idénticas (±1/255). Verificado además: el resize propio coincide con `tf.image.resize` (dif. máx. 1,5e-5) y el modelo real carga y predice sobre la salida (probabilidades suman 1). Limitación conocida: los tests usan audio sintético, no grabaciones reales.

## Reglas al modificar

1. Un **único módulo** de preprocesado compartido (hoy `preprocesado.py`; en la refactorización #15 pasará al paquete). Nunca duplicar.
2. Si se cambia el preprocesado: ejecutar los tests y, además, validar con un audio real del conjunto de test (misma predicción que con el dataset).
3. Si se cambia el preprocesado "de verdad" (mejorarlo): **hay que re-entrenar**. Documentar la versión del preprocesado junto a los pesos.
4. El orden de clases es alfabético por nombre científico. No reordenar `static/models/especies.json` ni las fotos `N.jpg` (N = índice + 1).
5. Generar la imagen sin pasar por matplotlib (array → resize) es más rápido, pero cambia la entrada → solo junto con re-entrenamiento.

## Referencias externas útiles

- BirdNET: ventanas de 3 s a 48 kHz, dos mel-espectrogramas (bandas baja/alta), backbone tipo EfficientNet.
- BirdCLEF: log-mel típico sr=32 kHz, n_fft=2048, hop=512, n_mels=128, fmin≈40, fmax≈15 kHz; separar folds **por grabación**; agregar por grabación promediando probabilidades.
