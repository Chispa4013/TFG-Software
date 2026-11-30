"""Subida de audio: saneado de nombres, límites, errores claros y limpieza de temporales (issue #4).

Usa audio en silencio para no cargar el modelo: el flujo de subida es el mismo.
"""
import io
import os
import re
import sys
import tempfile
import time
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


def wav_silencio(segundos=2.0, sr=8000):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(sr * segundos), dtype=np.float32), sr, format="WAV")
    return buffer.getvalue()


class Subida(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.raiz = Path(self.tmp.name)
        self.carpeta = self.raiz / "uploads"
        self.carpeta.mkdir()
        self._anterior = aplicacion.app.config["UPLOAD_FOLDER"]
        aplicacion.app.config["UPLOAD_FOLDER"] = self.carpeta
        self.cliente = aplicacion.app.test_client()

    def tearDown(self):
        aplicacion.app.config["UPLOAD_FOLDER"] = self._anterior
        self.tmp.cleanup()

    def subir(self, contenido, nombre="canto.wav"):
        return self.cliente.post("/upload", data={"file": (io.BytesIO(contenido), nombre)},
                                 content_type="multipart/form-data")

    def sin_procesar(self):
        """Evita que el trabajo en segundo plano borre el fichero antes de inspeccionarlo."""
        return mock.patch.object(aplicacion, "iniciar_trabajo", return_value="0" * 32)

    def ficheros_en_el_arbol(self):
        return [p for p in self.raiz.rglob("*") if p.is_file()]

    def test_nombre_con_ruta_no_escapa_de_la_carpeta(self):
        with self.sin_procesar():
            for nombre in ("../../evil.wav", "..\\..\\evil.wav", "/etc/passwd.wav", "a/b/c.wav"):
                self.assertEqual(self.subir(wav_silencio(), nombre).status_code, 302, nombre)
        guardados = self.ficheros_en_el_arbol()
        self.assertEqual(len(guardados), 4)
        for f in guardados:
            self.assertEqual(f.parent, self.carpeta)
            self.assertRegex(f.name, r"^[0-9a-f]{32}\.wav$")

    def test_la_cookie_no_revela_rutas(self):
        self.subir(wav_silencio())
        with self.cliente.session_transaction() as sesion:
            contenido = dict(sesion)
        self.assertRegex(contenido["trabajo"], r"^[0-9a-f]{32}$")
        self.assertNotIn(str(self.raiz), str(contenido))
        esperar_resultado(self.cliente)

    def test_extension_no_permitida(self):
        r = self.subir(b"no es audio", "notas.txt")
        self.assertEqual(r.status_code, 400)
        self.assertIn("Formato no admitido", r.get_data(as_text=True))
        self.assertEqual(self.ficheros_en_el_arbol(), [])

    def test_sin_fichero(self):
        r = self.cliente.post("/upload", data={}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 400)
        self.assertIn("Selecciona un archivo", r.get_data(as_text=True))

    def test_contenido_que_no_es_audio(self):
        r = self.subir(b"esto no es un wav" * 100, "falso.wav")
        self.assertEqual(r.status_code, 400)
        self.assertIn("No se ha podido leer", r.get_data(as_text=True))
        self.assertEqual(self.ficheros_en_el_arbol(), [])

    def test_archivo_demasiado_grande(self):
        with mock.patch.dict(aplicacion.app.config, {"MAX_CONTENT_LENGTH": 1000}):
            r = self.subir(wav_silencio(5.0))
        self.assertEqual(r.status_code, 413)
        self.assertIn("supera el máximo", r.get_data(as_text=True))
        self.assertEqual(self.ficheros_en_el_arbol(), [])

    def test_audio_demasiado_largo(self):
        with mock.patch.object(aplicacion, "MAX_DURACION_S", 1):
            r = self.subir(wav_silencio(3.0))
        self.assertEqual(r.status_code, 400)
        self.assertRegex(r.get_data(as_text=True), r"máximo es 1 s")
        self.assertEqual(self.ficheros_en_el_arbol(), [])

    def test_el_audio_se_borra_y_recargar_no_recalcula(self):
        self.subir(wav_silencio())
        primera = esperar_resultado(self.cliente)
        self.assertEqual(primera.status_code, 200)
        self.assertEqual(self.ficheros_en_el_arbol(), [])
        with mock.patch.object(aplicacion, "audio_a_imagenes", side_effect=AssertionError("recalculó")):
            segunda = self.cliente.get("/result")
        self.assertEqual(segunda.status_code, 200)
        self.assertEqual(re.findall(r"No se ha detectado[^<']*", primera.get_data(as_text=True)),
                         re.findall(r"No se ha detectado[^<']*", segunda.get_data(as_text=True)))

    def test_si_falla_el_procesado_se_borra_igualmente_y_no_hay_error_500(self):
        with mock.patch.object(aplicacion, "audio_a_imagenes", side_effect=RuntimeError("boom")):
            self.subir(wav_silencio())
            r = esperar_resultado(self.cliente)
        self.assertEqual(r.status_code, 200)
        self.assertIn("No se ha podido procesar", r.get_data(as_text=True))
        self.assertEqual(self.ficheros_en_el_arbol(), [])

    def test_result_sin_subida_vuelve_a_la_portada(self):
        r = self.cliente.get("/result")
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r.headers["Location"].endswith("/"))

    def test_se_limpian_las_subidas_abandonadas(self):
        viejo = self.carpeta / ("a" * 32 + ".wav")
        viejo.write_bytes(b"x")
        hace_dos_horas = time.time() - 7200
        os.utime(viejo, (hace_dos_horas, hace_dos_horas))
        reciente = self.carpeta / ("b" * 32 + ".wav")
        reciente.write_bytes(b"x")
        with self.sin_procesar():
            self.subir(wav_silencio())
        self.assertFalse(viejo.exists())
        self.assertTrue(reciente.exists())

    def test_se_olvidan_los_trabajos_antiguos(self):
        aplicacion.TRABAJOS["viejo"] = {"estado": "listo", "etapa": "", "progreso": 1, "creado": time.time() - 7200}
        self.subir(wav_silencio())
        esperar_resultado(self.cliente)
        self.assertNotIn("viejo", aplicacion.TRABAJOS)


if __name__ == "__main__":
    unittest.main()
