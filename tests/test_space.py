"""HTML y estilo del Space de Hugging Face (issue #7). Necesita gradio: se salta en el entorno principal.

Ejecutar en el entorno que simula el Space:  .venv-space/Scripts/python.exe -m unittest tests.test_space
"""
import importlib.util
import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
HAY_GRADIO = importlib.util.find_spec("gradio") is not None


@unittest.skipUnless(HAY_GRADIO, "gradio no está instalado (usa .venv-space)")
class EstiloDelSpace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(RAIZ / "deploy" / "hf-space"))
        import estilo
        estilo.ESTATICOS = RAIZ / "aplicación_TFG_AlbaBird" / "static"  # sin ensamblar el Space entero
        cls.estilo = estilo

    def resultado(self, **cambios):
        base = {"comun": "Mosquitero común", "cientifico": "Phylloscopus collybita", "porcentaje": 63.9,
                "foto": "imagenes_especies/37.jpg", "credito": "By Jacob Spinks, CC BY 2.0", "enlace": "https://commons.wikimedia.org/x"}
        return {**base, **cambios}

    def test_muestra_las_tres_especies_con_foto_y_porcentaje(self):
        html = self.estilo.resultado_html([self.resultado(), self.resultado(comun="Carbonero común", porcentaje=19.3),
                                           self.resultado(comun="Ruiseñor común", porcentaje=2.8)])
        self.assertEqual(html.count("data:image/jpeg;base64,"), 3)
        self.assertIn("64 %", html)
        self.assertIn("Foto: By Jacob Spinks", html)
        self.assertEqual(html.count('class="barra"'), 3)

    def test_escapa_el_html_de_los_datos(self):
        html = self.estilo.resultado_html([self.resultado(comun="<script>alert(1)</script>", credito='x"><img src=y onerror=z>')],
                                          aviso="<b>aviso</b>")
        self.assertNotIn("<script>alert", html)
        self.assertNotIn("<img src=y", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("&lt;b&gt;aviso", html)

    def test_sin_resultados_solo_muestra_el_aviso(self):
        html = self.estilo.resultado_html([], "No se ha detectado ningún canto")
        self.assertIn("No se ha detectado ningún canto", html)
        self.assertNotIn("data:image", html)

    def test_informacion_con_las_50_especies_y_los_logotipos(self):
        especies = [(f"Ave {i}", f"Especie {i}") for i in range(50)]
        html = self.estilo.info_html(especies, 30, 180)
        self.assertEqual(html.count("<li><i>") + html.count("</i></li>"), 50)
        self.assertEqual(html.count("data:image/"), 3)
        self.assertIn("30 MB y 180 segundos", html)

    def test_css_incluye_los_dos_fondos_y_no_contacta_con_terceros(self):
        css = self.estilo.css()
        self.assertEqual(css.count("data:image/svg+xml;base64,"), 2)
        self.assertNotIn("__DIA__", css)
        self.assertNotIn("http://", css + self.estilo.HEAD)
        self.assertNotIn("https://", css + self.estilo.HEAD)


if __name__ == "__main__":
    unittest.main()
