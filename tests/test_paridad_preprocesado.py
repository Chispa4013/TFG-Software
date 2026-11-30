"""Paridad entre el preprocesado de la app y el del notebook de entrenamiento (issue #1).

La referencia NO es una copia: se extraen del notebook las funciones originales
(reduce_sampling_rate, reduce_noise, get_mel_spectogram) y se ejecutan sobre ficheros reales.

Ejecutar desde la raíz del repo:  python -m unittest discover -s tests -v
Requiere librosa, noisereduce, soundfile, matplotlib y pillow (no TensorFlow).
"""
import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import librosa  # noqa: E402
import librosa.display  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
import noisereduce as nr  # noqa: E402
from PIL import Image  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "aplicación_TFG_AlbaBird"))
import preprocesado  # noqa: E402

FUNCIONES_REFERENCIA = ("reduce_sampling_rate", "reduce_noise", "get_mel_spectogram")


def cargar_referencia():
    """Compila solo las funciones de preprocesado de la celda 1 del notebook, sin sus imports pesados."""
    cuaderno = json.loads((RAIZ / "Pre-procesamiento.ipynb").read_text(encoding="utf-8"))
    arbol = ast.parse("".join(cuaderno["cells"][1]["source"]))
    nodos = [n for n in arbol.body if isinstance(n, ast.FunctionDef) and n.name in FUNCIONES_REFERENCIA]
    assert {n.name for n in nodos} == set(FUNCIONES_REFERENCIA)
    espacio = {"np": np, "librosa": librosa, "sf": sf, "nr": nr, "plt": plt}
    exec(compile(ast.Module(body=nodos, type_ignores=[]), "Pre-procesamiento.ipynb", "exec"), espacio)
    return espacio


def audio_sintetico(ruta, sr=44100, segundos=6.0, semilla=1069):
    """Ruido de fondo + un barrido de 2 a 6 kHz y una ráfaga de 3 kHz separados por silencio."""
    rng = np.random.default_rng(semilla)
    t = np.arange(int(sr * segundos)) / sr
    senal = 0.01 * rng.standard_normal(t.size)
    barrido = (t > 0.5) & (t < 1.7)
    senal[barrido] += 0.5 * np.sin(2 * np.pi * (2000 + 1700 * (t[barrido] - 0.5)) * (t[barrido] - 0.5))
    rafaga = (t > 3.2) & (t < 4.4)
    senal[rafaga] += 0.4 * np.sin(2 * np.pi * 3000 * t[rafaga]) * np.hanning(rafaga.sum())
    sf.write(ruta, senal.astype(np.float32), sr, subtype="PCM_16")


class ParidadPreprocesado(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.audio = base / "sintetico.wav"
        audio_sintetico(cls.audio)

        ref = cargar_referencia()
        wav16, wav_limpio = base / "r16.wav", base / "rlimpio.wav"
        ref["reduce_sampling_rate"](str(cls.audio), str(wav16), 16000)
        ref["reduce_noise"](str(wav16), str(wav_limpio))
        ref["get_mel_spectogram"](str(wav_limpio), str(base / "completo.jpg"), str(base / "trozo.jpg"))
        cls.referencia = [
            preprocesado.redimensionar(np.asarray(Image.open(f).convert("RGB")))
            for f in sorted(base.glob("trozo_*.jpg"), key=lambda p: int(p.stem.split("_")[1]))
        ]
        cls.obtenido = preprocesado.audio_a_imagenes(cls.audio)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_mismo_numero_de_fragmentos(self):
        self.assertGreaterEqual(len(self.referencia), 2, "el audio sintético debe dar varios fragmentos")
        self.assertEqual(len(self.obtenido), len(self.referencia))

    def test_forma_y_rango(self):
        self.assertEqual(self.obtenido.shape[1:], (255, 255, 3))
        self.assertEqual(self.obtenido.dtype, np.float32)
        self.assertGreaterEqual(self.obtenido.min(), 0.0)
        self.assertLessEqual(self.obtenido.max(), 255.0)

    def test_imagenes_identicas_al_entrenamiento(self):
        for i, (ref, obt) in enumerate(zip(self.referencia, self.obtenido)):
            diferencia = np.abs(ref - obt)
            self.assertLessEqual(diferencia.max(), 1.0, f"fragmento {i}: dif. máxima {diferencia.max():.2f} (0-255)")

    def test_silencio_no_produce_fragmentos(self):
        ruta = Path(self.tmp.name) / "silencio.wav"
        sf.write(ruta, np.zeros(44100 * 2, dtype=np.float32), 44100)
        self.assertEqual(preprocesado.audio_a_imagenes(ruta).shape, (0, 255, 255, 3))


class Redimensionado(unittest.TestCase):
    def test_imagen_constante_se_mantiene(self):
        salida = preprocesado.redimensionar(np.full((3200, 3190, 3), 77, dtype=np.uint8))
        self.assertEqual(salida.shape, (255, 255, 3))
        np.testing.assert_allclose(salida, 77.0, atol=1e-3)

    def test_ejemplo_calculado_a_mano(self):
        # 4x4 -> 2x2 con centros de píxel a mitad: cada salida promedia un bloque 2x2
        entrada = np.arange(16, dtype=np.float32).reshape(4, 4, 1).repeat(3, axis=2)
        salida = preprocesado.redimensionar(entrada, (2, 2))
        np.testing.assert_allclose(salida[..., 0], [[2.5, 4.5], [10.5, 12.5]])


if __name__ == "__main__":
    unittest.main()
