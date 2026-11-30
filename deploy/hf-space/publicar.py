"""Publica AlbaBird en Hugging Face: el repositorio de modelo con los pesos y el Space (SDK Gradio, ZeroGPU).

Usa el token guardado con ``huggingface-cli login`` (nunca lo pide ni lo escribe). Desde la raíz del repo::

    python deploy/hf-space/publicar.py modelo               # pesos, especies, atribución y ficha -> repositorio de modelo
    python deploy/hf-space/publicar.py espacio              # ensambla build/space y lo sube (por defecto)
    python deploy/hf-space/publicar.py todo                 # primero el modelo y luego el Space
    python deploy/hf-space/publicar.py espacio --solo-ensamblar   # prepara la carpeta sin subir nada

El Space descarga los pesos del repositorio de modelo al arrancar (``MODEL_REPO``), así que el modelo se publica
primero y rara vez hace falta repetirlo. Si el Space ya existe, actualiza sus ficheros y borra los pesos antiguos.
Los 452 MB de pesos solo se suben con ``modelo``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
APP = RAIZ / "aplicación_TFG_AlbaBird"
ESPACIO = RAIZ / "build" / "space"
FICHA_MODELO = Path(__file__).resolve().parent / "modelo" / "README.md"
REPO_ESPACIO = "chispa4013/albabird"
REPO_MODELO = "chispa4013/albabird-xception"
FICHERO_PESOS = "xception_50_especies.weights.h5"  # el mismo nombre que FICHERO_MODELO_HUB de la app


def publicar_modelo(api, repo: str) -> None:
    from huggingface_hub import CommitOperationAdd

    pesos = sorted((APP / "static" / "models").glob("*.h5"))
    if len(pesos) != 1 or pesos[0].stat().st_size < 100_000_000:
        raise SystemExit("Faltan los pesos del modelo (o son un puntero de LFS): ejecuta `git lfs pull`.")
    ficheros = {
        FICHERO_PESOS: pesos[0],
        "especies.json": APP / "static" / "models" / "especies.json",
        "atribucion_grabaciones.txt": APP / "static" / "datos" / "Reconocimiento_pruebas_finales.txt",
        "README.md": FICHA_MODELO,
    }
    api.create_repo(repo, repo_type="model", exist_ok=True)
    operaciones = [CommitOperationAdd(destino, str(origen)) for destino, origen in ficheros.items()]
    print(api.create_commit(repo, operaciones, repo_type="model",
                            commit_message="Pesos Xception de 50 especies, lista de clases, ficha y atribución"))
    print(f"Modelo: https://huggingface.co/{repo}")


def publicar_espacio(api, repo: str, sdk_version: str) -> None:
    # Con cuenta gratuita, un Space Gradio solo puede ir en ZeroGPU (CPU Basic y Docker exigen plan de pago)
    api.create_repo(repo, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", exist_ok=True)
    print(api.upload_folder(folder_path=str(ESPACIO), repo_id=repo, repo_type="space",
                            delete_patterns=["albabird/static/models/*.h5"],  # los pesos ya no viajan con el Space
                            commit_message="AlbaBird: app Gradio; los pesos se descargan del repositorio de modelo"))
    print(f"Space: https://huggingface.co/spaces/{repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("que", nargs="?", choices=["modelo", "espacio", "todo"], default="espacio")
    parser.add_argument("--repo", default=REPO_ESPACIO, help="usuario/nombre del Space")
    parser.add_argument("--repo-modelo", default=REPO_MODELO, help="usuario/nombre del repositorio de modelo")
    parser.add_argument("--sdk-version", default="6.32.0")
    parser.add_argument("--solo-ensamblar", action="store_true", help="solo prepara build/space")
    args = parser.parse_args()

    if args.que in ("espacio", "todo"):
        subprocess.run([sys.executable, str(RAIZ / "tools" / "preparar_space.py"), "--sdk-version", args.sdk_version], check=True)
        if args.solo_ensamblar:
            return

    from huggingface_hub import HfApi

    api = HfApi()
    print("Sesión de Hugging Face:", api.whoami()["name"])
    if args.que in ("modelo", "todo"):
        publicar_modelo(api, args.repo_modelo)
    if args.que in ("espacio", "todo"):
        publicar_espacio(api, args.repo, args.sdk_version)


if __name__ == "__main__":
    main()
