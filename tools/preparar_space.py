"""Ensambla en build/space/ la carpeta lista para subir a un Space de Hugging Face (SDK Gradio, ZeroGPU).

Uso (desde la raíz del repo):  python tools/preparar_space.py [--sdk-version 6.32.0]
Copia la aplicación como albabird/, añade app.py y estilo.py, README.md con la cabecera del Space,
requirements.txt y .gitattributes (Git LFS para los pesos). Los pesos se enlazan (hard link) cuando es posible para no duplicar
452 MB. No sube nada: ver docs/DESPLIEGUE.md.
"""
import argparse
import os
import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
APP = RAIZ / "aplicación_TFG_AlbaBird"
PLANTILLA = RAIZ / "deploy" / "hf-space"
DESTINO = RAIZ / "build" / "space"


def copiar_pesos(origen, destino):
    try:
        os.link(origen, destino)
    except OSError:
        shutil.copy2(origen, destino)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdk-version", default="6.32.0", help="versión de Gradio del Space (la probada en local)")
    args = ap.parse_args()

    if DESTINO.exists():
        shutil.rmtree(DESTINO)
    DESTINO.mkdir(parents=True)

    pesos = [p for p in (APP / "static" / "models").glob("*.h5")]
    if not pesos or pesos[0].stat().st_size < 100_000_000:
        raise SystemExit("Faltan los pesos del modelo: ejecuta `git lfs pull` antes de ensamblar el Space.")

    shutil.copytree(APP, DESTINO / "albabird", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "uploads", "results", "*.h5"))
    (DESTINO / "albabird" / "static" / "models").mkdir(parents=True, exist_ok=True)
    for p in pesos:
        copiar_pesos(p, DESTINO / "albabird" / "static" / "models" / p.name)

    for fichero in ("app.py", "estilo.py"):
        shutil.copy2(PLANTILLA / fichero, DESTINO / fichero)
    readme = (PLANTILLA / "README.md").read_text(encoding="utf-8").replace("__SDK_VERSION__", args.sdk_version)
    (DESTINO / "README.md").write_text(readme, encoding="utf-8", newline="\n")

    requisitos = (RAIZ / "requirements.txt").read_text(encoding="utf-8").splitlines()
    requisitos = [l for l in requisitos if l.strip() and not l.lstrip().startswith("#")]
    (DESTINO / "requirements.txt").write_text("\n".join(requisitos) + "\n", encoding="utf-8", newline="\n")
    (DESTINO / ".gitattributes").write_text("*.h5 filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8", newline="\n")

    print(f"Space ensamblado en {DESTINO}")
    for ruta in sorted(DESTINO.rglob("*")):
        if ruta.is_file() and ruta.suffix in (".py", ".md", ".txt", ".h5") and "static" not in ruta.parts[-4:-1]:
            print(f"  {ruta.relative_to(DESTINO)}  ({ruta.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
