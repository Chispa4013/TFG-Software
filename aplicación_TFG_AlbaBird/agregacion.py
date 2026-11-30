"""Agregación de las predicciones de los fragmentos de un audio en un resultado por especie."""
import numpy as np

TOP_K = 3
MIN_PROBABILIDAD = 0.01
# Provisional: no está calibrado con datos reales. Se ajustará al medir la app con la cadena completa (issue #8).
UMBRAL_CONFIANZA = 0.30


def agregar(probabilidades, top_k=TOP_K, minimo=MIN_PROBABILIDAD):
    """Media de probabilidades por clase sobre todos los fragmentos.

    probabilidades: (n_fragmentos, n_clases). Devuelve [(indice_clase, probabilidad)] de mayor a menor,
    con como mucho top_k clases de probabilidad >= minimo (la primera siempre se conserva).
    Sin fragmentos devuelve [].
    """
    p = np.asarray(probabilidades, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] == 0:
        return []
    media = p.mean(axis=0)
    orden = np.argsort(media)[::-1][:top_k]
    return [(int(i), float(media[i])) for n, i in enumerate(orden) if n == 0 or media[i] >= minimo]


def es_fiable(resultado, umbral=UMBRAL_CONFIANZA):
    """True si la clase más probable alcanza el umbral de confianza."""
    return bool(resultado) and resultado[0][1] >= umbral
