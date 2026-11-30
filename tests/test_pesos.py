"""Selección de los pesos del modelo: locales si son los reales; si no, descarga del repositorio de modelo (#16)."""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "aplicación_TFG_AlbaBird"))
import app as aplicacion  # noqa: E402


class SeleccionDePesos(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def fichero(self, nombre, tamano):
        ruta = self.base / nombre
        with open(ruta, "wb") as f:
            f.truncate(tamano)  # fichero disperso: no ocupa disco
        return ruta

    def descargador_falso(self, destino):
        llamadas = []
        modulo = types.ModuleType("huggingface_hub")
        modulo.hf_hub_download = lambda repo, fichero, revision=None: llamadas.append((repo, fichero, revision)) or str(destino)
        return modulo, llamadas

    def test_usa_los_pesos_locales_si_son_los_reales(self):
        real = self.fichero("pesos.h5", aplicacion.TAMANO_MINIMO_PESOS + 1)
        modulo, llamadas = self.descargador_falso(self.base / "descargado.h5")
        with mock.patch.object(aplicacion, "RUTA_MODELO", real), mock.patch.object(aplicacion, "REPO_MODELO", "usuario/modelo"), \
                mock.patch.dict(sys.modules, {"huggingface_hub": modulo}):
            self.assertEqual(aplicacion.ruta_pesos(), real)
        self.assertEqual(llamadas, [], "no debe descargar si los pesos locales valen")

    def test_un_puntero_de_lfs_se_trata_como_ausente_y_se_descarga(self):
        puntero = self.fichero("pesos.h5", 133)
        destino = self.base / "descargado.h5"
        modulo, llamadas = self.descargador_falso(destino)
        with mock.patch.object(aplicacion, "RUTA_MODELO", puntero), mock.patch.object(aplicacion, "REPO_MODELO", "usuario/modelo"), \
                mock.patch.object(aplicacion, "REVISION_MODELO", "abc123"), mock.patch.dict(sys.modules, {"huggingface_hub": modulo}):
            self.assertEqual(aplicacion.ruta_pesos(), destino)
        self.assertEqual(llamadas, [("usuario/modelo", aplicacion.FICHERO_MODELO_HUB, "abc123")])

    def test_sin_pesos_ni_repositorio_explica_que_hacer(self):
        with mock.patch.object(aplicacion, "RUTA_MODELO", self.base / "no_existe.h5"), mock.patch.object(aplicacion, "REPO_MODELO", None):
            with self.assertRaises(FileNotFoundError) as e:
                aplicacion.ruta_pesos()
        self.assertIn("git lfs pull", str(e.exception))
        self.assertIn("MODEL_REPO", str(e.exception))

    def test_el_nombre_del_fichero_del_hub_no_lleva_caracteres_problematicos(self):
        self.assertRegex(aplicacion.FICHERO_MODELO_HUB, r"^[A-Za-z0-9_.\-]+$")  # el original lleva un «%»

    def test_el_script_de_publicacion_usa_el_mismo_nombre(self):
        texto = (RAIZ / "deploy" / "hf-space" / "publicar.py").read_text(encoding="utf-8")
        self.assertIn(f'FICHERO_PESOS = "{aplicacion.FICHERO_MODELO_HUB}"', texto)


if __name__ == "__main__":
    unittest.main()
