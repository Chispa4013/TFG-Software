"""App Flask: arranque, carga perezosa del modelo, trabajos en segundo plano y vistas (issues #3 y #5)."""
import os
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "aplicación_TFG_AlbaBird"))
sys.path.insert(0, str(RAIZ / "tests"))
import app as aplicacion  # noqa: E402
from apoyo import esperar_resultado  # noqa: E402
from test_paridad_preprocesado import audio_sintetico  # noqa: E402

PESOS_REALES = aplicacion.RUTA_MODELO.exists() and aplicacion.RUTA_MODELO.stat().st_size > 100_000_000


class Aplicacion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        aplicacion.app.config["UPLOAD_FOLDER"] = cls.base / "uploads"
        aplicacion.app.config["UPLOAD_FOLDER"].mkdir()
        cls.silencio = cls.base / "silencio.wav"
        sf.write(cls.silencio, np.zeros(44100 * 2, dtype=np.float32), 44100)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.cliente = aplicacion.app.test_client()

    def subir(self, ruta):
        with open(ruta, "rb") as f:
            return self.cliente.post("/upload", data={"file": (f, Path(ruta).name)}, content_type="multipart/form-data")

    def test_rutas_absolutas(self):
        self.assertTrue(aplicacion.RUTA_MODELO.is_absolute())
        self.assertTrue(aplicacion.BASE_DIR.is_absolute())

    def test_portada_con_formulario_especies_y_limites(self):
        r = self.cliente.get("/")
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        self.assertIn('id="formulario"', html)
        self.assertIn(f'data-max-mb="{aplicacion.MAX_UPLOAD_MB}"', html)
        self.assertEqual(len(re.findall(r"<li>[^<]+ <i>", html)), 50)
        self.assertNotIn("cdn.jsdelivr", html)  # sin Tailwind ni Swiper por CDN
        self.assertNotIn("unpkg.com", html)

    def test_recursos_estaticos_de_la_interfaz(self):
        for ruta in ("css/albabird.css", "js/subida.js", "js/progreso.js", "js/tema.js", "img/parque-dia.svg", "img/parque-noche.svg"):
            r = self.cliente.get(f"/static/{ruta}")
            self.assertEqual(r.status_code, 200, ruta)
            r.close()

    def test_estado_sin_trabajo_es_404_y_loading_redirige(self):
        r = self.cliente.get("/estado")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.get_json()["estado"], "desconocido")
        self.assertEqual(self.cliente.get("/loading").status_code, 302)

    def test_silencio_muestra_aviso_sin_cargar_el_modelo(self):
        antes = aplicacion._modelo
        r = self.subir(self.silencio)
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r.headers["Location"].endswith("/loading"))
        self.assertEqual(self.cliente.get("/loading").status_code, 200)
        respuesta = esperar_resultado(self.cliente)
        self.assertEqual(respuesta.status_code, 200)
        html = respuesta.get_data(as_text=True)
        self.assertIn("No se ha detectado ningún canto", html)
        self.assertNotIn("data-especie", html)
        self.assertIs(aplicacion._modelo, antes)

    def test_el_progreso_es_real_y_pasa_a_listo(self):
        liberar, en_marcha = threading.Event(), threading.Event()

        def falso(ruta, progreso=None):
            progreso("Reduciendo el ruido", 0.15)
            en_marcha.set()
            self.assertTrue(liberar.wait(30))
            return np.empty((0, 255, 255, 3), dtype=np.float32)

        with mock.patch.object(aplicacion, "audio_a_imagenes", falso):
            self.subir(self.silencio)
            self.assertTrue(en_marcha.wait(30))
            estado = self.cliente.get("/estado").get_json()
            self.assertEqual((estado["estado"], estado["etapa"], estado["progreso"]), ("en_curso", "Reduciendo el ruido", 0.15))
            self.assertEqual(self.cliente.get("/result").status_code, 302)  # aún no hay resultado
            liberar.set()
            self.assertEqual(esperar_resultado(self.cliente).status_code, 200)

    @unittest.skipUnless(PESOS_REALES, "faltan los pesos (git lfs pull)")
    def test_audio_con_modelo_real_muestra_top3_con_fotos_y_creditos(self):
        ruta = self.base / "canto.wav"
        audio_sintetico(ruta)
        self.subir(ruta)
        respuesta = esperar_resultado(self.cliente)
        self.assertEqual(respuesta.status_code, 200)
        html = respuesta.get_data(as_text=True)
        self.assertEqual(html.count("data-especie"), 3)
        self.assertEqual(len(re.findall(r'src="/static/imagenes_especies/\d+\.jpg"', html)), 3)
        self.assertIn("Foto:", html)
        self.assertRegex(html, r"\d+ %")
        modelo = aplicacion._modelo
        self.assertIsNotNone(modelo)
        self.assertIs(aplicacion.obtener_modelo(), modelo)


class CreditosFotos(unittest.TestCase):
    def test_hay_credito_para_cada_foto(self):
        self.assertEqual(sorted(aplicacion.CREDITOS_FOTOS), list(range(1, 51)))
        for numero, (texto, enlace) in aplicacion.CREDITOS_FOTOS.items():
            self.assertTrue(enlace.startswith("https://"), numero)
            self.assertNotIn("http", texto)
            self.assertTrue(texto, numero)


if __name__ == "__main__":
    unittest.main()
