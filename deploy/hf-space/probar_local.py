"""Prueba un Space de AlbaBird que ya está en marcha (local o en Hugging Face) con una grabación real.

Local:  cd build/space && ../../.venv-space/Scripts/python.exe app.py      (en otra terminal)
Luego:  .venv-space/Scripts/python.exe deploy/hf-space/probar_local.py ruta/al/audio.mp3 [url]

Imprime la especie más probable, los porcentajes y el aviso. La URL por defecto es http://127.0.0.1:7860;
para el Space publicado usa https://<usuario>-albabird.hf.space
"""
import re
import sys
import time

from gradio_client import Client, handle_file


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    audio, url = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:7860")
    cliente = Client(url, verbose=False)
    t0 = time.time()
    html = cliente.predict(handle_file(audio), api_name="/identificar")
    print(f"Respuesta en {time.time() - t0:.1f} s")
    print("Especies:", re.findall(r"<h2>([^<]+)</h2>|<p class=\"nombre\">([^<]+) <i>", html))
    print("Porcentajes:", re.findall(r"<strong>(\d+) %</strong>", html))
    print("Aviso:", re.findall(r'role="status">([^<]+)<', html) or "ninguno")


if __name__ == "__main__":
    main()
