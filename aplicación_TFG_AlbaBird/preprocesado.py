"""Preprocesado de audio -> imágenes de entrada del modelo.

Replica paso a paso la cadena con la que se generó el dataset de entrenamiento
(Pre-procesamiento.ipynb: reduce_sampling_rate -> reduce_noise -> get_mel_spectogram),
incluidos sus detalles incómodos, porque el modelo solo reconoce imágenes hechas igual:

  1. carga a la frecuencia nativa, centrado, normalización y resample a 16 kHz
  2. el notebook guardaba un WAV de 16 bits entre pasos, y cada paso volvía a cargarlo con
     librosa.load() (22 050 Hz por defecto): la reducción de ruido y el mel se calcularon a 22 050 Hz
  3. troceo por energía, mel de cada fragmento y figura de matplotlib 32x32" guardada como JPG
  4. image_dataset_from_directory redimensiona a 255x255 con tf.image.resize bilinear (sin antialias)

Cualquier cambio aquí exige re-entrenar el modelo (ver docs/DESIGN.md, sección 3.1).
"""
import io

import librosa
import librosa.display
import noisereduce as nr
import numpy as np
import soundfile as sf
from matplotlib.figure import Figure
from PIL import Image

SR_INTERMEDIO = 16000   # reduce_sampling_rate
SR_MEL = 22050          # librosa.load() sin sr: es la frecuencia a la que se hizo todo lo demás
TAM_IMAGEN = (255, 255)  # image_size de tfg-trabajo.ipynb
TOP_DB = 10
FRAME_LENGTH = 8192
HOP_LENGTH = 4096


def _via_wav16(audio, sr):
    """Ida y vuelta por un WAV PCM de 16 bits en memoria, como hacía el notebook al guardar a disco."""
    buffer = io.BytesIO()
    sf.write(buffer, audio, sr, format="WAV", subtype="PCM_16")
    buffer.seek(0)
    leido, _ = sf.read(buffer, dtype="float32")
    return leido


def cargar_y_normalizar(ruta):
    """Equivale a reduce_sampling_rate(): sr nativo, centrado, normalización y resample a 16 kHz."""
    audio, sr = librosa.load(ruta, sr=None)
    audio = audio - np.mean(audio)
    audio = librosa.util.normalize(audio)
    return librosa.resample(audio, orig_sr=sr, target_sr=SR_INTERMEDIO)


def reducir_ruido(audio_16k):
    """Equivale a reduce_noise(): el WAV de 16 kHz se recarga a 22 050 Hz antes de limpiar."""
    audio = _via_wav16(audio_16k, SR_INTERMEDIO)
    audio = librosa.resample(audio, orig_sr=SR_INTERMEDIO, target_sr=SR_MEL)
    limpio = nr.reduce_noise(y=audio, sr=SR_MEL)
    return _via_wav16(limpio, SR_MEL)


def trocear(audio):
    """Intervalos [inicio, fin) de muestras con actividad sonora."""
    return librosa.effects.split(audio, top_db=TOP_DB, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)


def fragmento_a_jpg(fragmento):
    """Mel en dB del fragmento dibujado como en el entrenamiento; devuelve la imagen RGB uint8 de ~3200 px."""
    espectrograma = librosa.feature.melspectrogram(y=fragmento, sr=SR_MEL)
    espectrograma_db = librosa.power_to_db(espectrograma, ref=np.max)
    figura = Figure(figsize=(32, 32))
    librosa.display.specshow(espectrograma_db, sr=SR_MEL, ax=figura.add_subplot(111))
    buffer = io.BytesIO()
    figura.savefig(buffer, bbox_inches="tight", pad_inches=0, format="jpg")
    buffer.seek(0)
    with Image.open(buffer) as imagen:
        return np.asarray(imagen.convert("RGB"))


def _pesos_bilineales(n_entrada, n_salida):
    """Índices y pesos de tf.image.resize bilinear (centros de píxel a mitad, sin antialias)."""
    posicion = (np.arange(n_salida, dtype=np.float32) + 0.5) * np.float32(n_entrada / n_salida) - 0.5
    inferior = np.maximum(np.floor(posicion).astype(np.int64), 0)
    superior = np.minimum(np.ceil(posicion).astype(np.int64), n_entrada - 1)
    return inferior, superior, (posicion - np.floor(posicion)).astype(np.float32)


def redimensionar(imagen, tamano=TAM_IMAGEN):
    """Reproduce tf.image.resize(imagen, tamano, method='bilinear'): float32 en 0-255, forma (alto, ancho, 3)."""
    imagen = imagen.astype(np.float32)
    inf_y, sup_y, t_y = _pesos_bilineales(imagen.shape[0], tamano[0])
    inf_x, sup_x, t_x = _pesos_bilineales(imagen.shape[1], tamano[1])
    arriba, abajo = imagen[inf_y], imagen[sup_y]
    filas = arriba + (abajo - arriba) * t_y[:, None, None]
    izquierda, derecha = filas[:, inf_x], filas[:, sup_x]
    return (izquierda + (derecha - izquierda) * t_x[None, :, None]).astype(np.float32)


def audio_a_imagenes(ruta, progreso=None):
    """Audio -> array (n_fragmentos, 255, 255, 3) float32 en 0-255, listo para model.predict.

    Un audio sin fragmentos con energía (silencio) devuelve un array con n_fragmentos = 0.
    progreso: función opcional progreso(etapa, fraccion) con fraccion entre 0 y 0,9; no afecta al resultado.
    """
    def avisar(etapa, fraccion):
        if progreso:
            progreso(etapa, fraccion)

    vacio = np.empty((0, *TAM_IMAGEN, 3), dtype=np.float32)
    avisar("Leyendo el audio", 0.02)
    audio = cargar_y_normalizar(ruta)
    if not np.any(audio):  # noisereduce devuelve NaN con silencio digital puro
        return vacio
    avisar("Reduciendo el ruido", 0.15)
    audio = reducir_ruido(audio)
    avisar("Buscando cantos", 0.30)
    tramos = trocear(audio)
    if len(tramos) == 0:
        return vacio

    imagenes = []
    for k, (inicio, fin) in enumerate(tramos):
        avisar(f"Generando espectrogramas ({k + 1} de {len(tramos)})", 0.35 + 0.55 * k / len(tramos))
        imagenes.append(redimensionar(fragmento_a_jpg(audio[inicio:fin])))
    return np.stack(imagenes)
