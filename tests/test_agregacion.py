"""Agregación de predicciones por fragmento (issue #2). Solo necesita numpy."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "aplicación_TFG_AlbaBird"))
from agregacion import agregar, es_fiable  # noqa: E402


class Agregacion(unittest.TestCase):
    def test_sin_fragmentos_no_falla(self):
        self.assertEqual(agregar(np.empty((0, 50))), [])
        self.assertFalse(es_fiable([]))

    def test_la_media_corrige_al_voto_mayoritario(self):
        # 2 fragmentos votan A con poca seguridad y 1 vota B con mucha: el voto elegiría A, la media B
        p = np.array([[0.40, 0.35, 0.25], [0.40, 0.35, 0.25], [0.02, 0.96, 0.02]])
        self.assertEqual(np.bincount(p.argmax(1)).argmax(), 0)
        self.assertEqual(agregar(p)[0][0], 1)

    def test_top_k_ordenado_y_suma_razonable(self):
        p = np.tile(np.linspace(0.01, 0.2, 5), (4, 1))
        p = p / p.sum(1, keepdims=True)
        r = agregar(p, top_k=3)
        self.assertEqual([i for i, _ in r], [4, 3, 2])
        self.assertTrue(all(a[1] >= b[1] for a, b in zip(r, r[1:])))
        self.assertLessEqual(sum(pr for _, pr in r), 1.0 + 1e-9)

    def test_descarta_clases_irrelevantes_pero_conserva_la_primera(self):
        r = agregar([[0.995, 0.004, 0.001]])
        self.assertEqual([i for i, _ in r], [0])

    def test_umbral(self):
        self.assertTrue(es_fiable([(3, 0.80)]))
        self.assertFalse(es_fiable([(3, 0.10)]))


if __name__ == "__main__":
    unittest.main()
