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

## Cómo lo hace hoy app.py (difiere)

`librosa.load()` 22050 → normalize (sin centrar) → resample 16000 → noisereduce **a 16 kHz** → split y mel **a 16 kHz** → JPG en memoria → re-guardado JPG → `load_img(target_size=(255,255))` (**nearest**) → argmax por fragmento → voto mayoritario.

## Reglas al modificar

1. Extraer el preprocesado a **un único módulo** compartido (p. ej. `albabird/audio.py`) usado por notebook y app. Nunca duplicar.
2. Si se cambia el preprocesado de inferencia para igualarlo al de entrenamiento: validar con un audio del conjunto de test y comparar la imagen generada con la del dataset (diferencia de píxeles / misma predicción).
3. Si se cambia el preprocesado "de verdad" (mejorarlo): **hay que re-entrenar**. Documentar la versión del preprocesado junto a los pesos.
4. El orden de clases es alfabético por nombre científico. No reordenar `lista_pajaros` ni las fotos `N.jpg` (N = índice + 1).
5. Generar la imagen sin pasar por matplotlib (array → resize) es más rápido, pero cambia la entrada → solo junto con re-entrenamiento.

## Referencias externas útiles

- BirdNET: ventanas de 3 s a 48 kHz, dos mel-espectrogramas (bandas baja/alta), backbone tipo EfficientNet.
- BirdCLEF: log-mel típico sr=32 kHz, n_fft=2048, hop=512, n_mels=128, fmin≈40, fmax≈15 kHz; separar folds **por grabación**; agregar por grabación promediando probabilidades.
