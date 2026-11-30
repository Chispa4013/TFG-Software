"""App Flask: arranque, carga perezosa del modelo y flujo de subida (issue #3)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "aplicación_TFG_AlbaBird"))
sys.path.insert(0, str(RAIZ / "tests"))
import app as aplicacion  # noqa: E402
from test_paridad_preprocesado import audio_sintetico  # noqa: E402

PESOS_REALES = aplicacion.RUTA_MODELO.exists() and aplicacion.RUTA_MODELO.stat().st_size > 100_000_000


class Aplicacion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        aplicacion.app.config["UPLOAD_FOLDER"] = cls.base / "uploads"
        aplicacion.app.config["UPLOAD_FOLDER"].mkdir()
        cls.cliente = aplicacion.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def subir(self, ruta):
        with open(ruta, "rb") as f:
            return self.cliente.post("/upload", data={"file": (f, Path(ruta).name)}, content_type="multipart/form-data")

    def test_importar_no_carga_el_modelo_y_las_rutas_son_absolutas(self):
        self.assertTrue(aplicacion.RUTA_MODELO.is_absolute())
        self.assertTrue(aplicacion.BASE_DIR.is_absolute())

    def test_portada(self):
        self.assertEqual(self.cliente.get("/").status_code, 200)

    def test_silencio_muestra_aviso_sin_cargar_el_modelo(self):
        antes = aplicacion._modelo
        ruta = self.base / "silencio.wav"
        sf.write(ruta, np.zeros(44100 * 2, dtype=np.float32), 44100)
        self.assertEqual(self.subir(ruta).status_code, 302)
        respuesta = self.cliente.get("/result")
        self.assertEqual(respuesta.status_code, 200)
        self.assertIn("No se ha detectado ningún canto", respuesta.get_data(as_text=True))
        self.assertIs(aplicacion._modelo, antes)

    @unittest.skipUnless(PESOS_REALES, "faltan los pesos (git lfs pull)")
    def test_audio_con_modelo_real_se_carga_una_vez(self):
        ruta = self.base / "canto.wav"
        audio_sintetico(ruta)
        self.subir(ruta)
        respuesta = self.cliente.get("/result")
        self.assertEqual(respuesta.status_code, 200)
        html = respuesta.get_data(as_text=True)
        self.assertEqual(html.count("list_conclusion.push("), 3)
        modelo = aplicacion._modelo
        self.assertIsNotNone(modelo)
        self.assertIs(aplicacion.obtener_modelo(), modelo)


if __name__ == "__main__":
    unittest.main()
