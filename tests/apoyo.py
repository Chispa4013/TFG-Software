"""Utilidades comunes de los tests de la app."""
import time


def esperar_resultado(cliente, espera=120):
    """Pide /result hasta que el trabajo en segundo plano termina; devuelve esa respuesta."""
    limite = time.time() + espera
    while time.time() < limite:
        respuesta = cliente.get("/result")
        if not (respuesta.status_code == 302 and respuesta.headers["Location"].endswith("/loading")):
            return respuesta
        time.sleep(0.05)
    raise AssertionError("el trabajo no terminó a tiempo")
