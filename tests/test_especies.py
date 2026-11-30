"""Lista de especies del modelo (issue #6): orden, nombres y fotos."""
import ast
import json
import re
import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
APP = RAIZ / "aplicación_TFG_AlbaBird"
ESPECIES = json.loads((APP / "static" / "models" / "especies.json").read_text(encoding="utf-8"))


def nombres_del_entrenamiento():
    """Lista nombres_cientificos del notebook de preprocesado, de donde salieron las carpetas de clases."""
    cuaderno = json.loads((RAIZ / "Pre-procesamiento.ipynb").read_text(encoding="utf-8"))
    arbol = ast.parse("".join(cuaderno["cells"][3]["source"]))
    for nodo in arbol.body:
        if isinstance(nodo, ast.Assign) and nodo.targets[0].id == "nombres_cientificos":
            return ast.literal_eval(nodo.value)
    raise AssertionError("no se encontró nombres_cientificos")


class Especies(unittest.TestCase):
    def test_hay_50_especies_sin_duplicados(self):
        self.assertEqual(len(ESPECIES), 50)
        self.assertEqual(len({e["cientifico"] for e in ESPECIES}), 50)
        self.assertEqual(len({e["comun"] for e in ESPECIES}), 50)
        self.assertTrue(all(set(e) == {"cientifico", "comun"} and e["comun"].strip() for e in ESPECIES))

    def test_el_orden_es_el_de_las_carpetas_de_entrenamiento(self):
        # image_dataset_from_directory ordena las clases alfabéticamente por nombre de carpeta (Genero_especie)
        carpetas = [e["cientifico"].replace(" ", "_") for e in ESPECIES]
        self.assertEqual(carpetas, sorted(carpetas))
        self.assertEqual(carpetas, sorted(n.replace(" ", "_") for n in nombres_del_entrenamiento()))

    def test_cada_especie_tiene_foto_y_credito(self):
        for i in range(len(ESPECIES)):
            self.assertTrue((APP / "static" / "imagenes_especies" / f"{i + 1}.jpg").is_file(), f"{i + 1}.jpg")
        creditos = (APP / "static" / "imagenes_especies" / "Reconocimiento_fotos.txt").read_text(encoding="utf-8")
        self.assertEqual(sorted(int(n) for n in re.findall(r"^(\d+) - ", creditos, re.M)), list(range(1, 51)))

    def test_nombres_corregidos(self):
        por_especie = {e["cientifico"]: e["comun"] for e in ESPECIES}
        self.assertEqual(por_especie["Lanius meridionalis"], "Alcaudón real")  # «común» es Lanius senator
        self.assertEqual(por_especie["Lullula arborea"], "Totovía")  # «terrera común» es Calandrella brachydactyla
        self.assertEqual(por_especie["Cettia cetti"], "Ruiseñor bastardo")
        self.assertEqual(por_especie["Scolopax rusticola"], "Chocha perdiz")
        self.assertEqual(por_especie["Phylloscopus collybita"], "Mosquitero común")
        self.assertNotIn("Alcaudón común", por_especie.values())
        self.assertNotIn("Terrera común", por_especie.values())

    def test_la_app_usa_el_fichero_con_nombres_cientificos_con_espacio(self):
        sys.path.insert(0, str(APP))
        import app as aplicacion
        self.assertEqual(len(aplicacion.diccionario_especies), 50)
        self.assertEqual(aplicacion.diccionario_especies[36], ("Mosquitero común", "Phylloscopus collybita"))
        self.assertEqual(aplicacion.diccionario_imagenes[36], "static/imagenes_especies/37.jpg")


if __name__ == "__main__":
    unittest.main()
