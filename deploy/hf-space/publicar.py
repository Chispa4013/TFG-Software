"""Publica AlbaBird en un Space de Hugging Face: SDK Gradio y ZeroGPU (lo único gratuito con cuenta normal).

Usa el token guardado con ``huggingface-cli login`` (nunca lo pide ni lo escribe). Desde la raíz del repo::

    python deploy/hf-space/publicar.py                     # ensambla build/space y lo sube
    python deploy/hf-space/publicar.py --repo usuario/otro # otro nombre de Space
    python deploy/hf-space/publicar.py --solo-ensamblar    # prepara la carpeta sin subir nada

Sube los 452 MB de pesos (Git LFS lo gestiona huggingface_hub). Si el Space ya existe, actualiza sus ficheros.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
ESPACIO = RAIZ / "build" / "space"
REPO_POR_DEFECTO = "chispa4013/albabird"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=REPO_POR_DEFECTO, help="usuario/nombre del Space")
    parser.add_argument("--sdk-version", default="6.32.0")
    parser.add_argument("--solo-ensamblar", action="store_true")
    args = parser.parse_args()

    subprocess.run([sys.executable, str(RAIZ / "tools" / "preparar_space.py"), "--sdk-version", args.sdk_version], check=True)
    if args.solo_ensamblar:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    print("Sesión de Hugging Face:", api.whoami()["name"])
    # Con cuenta gratuita, un Space Gradio solo puede ir en ZeroGPU (CPU Basic y Docker exigen plan de pago)
    api.create_repo(args.repo, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", exist_ok=True)
    print(api.upload_folder(folder_path=str(ESPACIO), repo_id=args.repo, repo_type="space",
                            commit_message="AlbaBird: app Gradio con el modelo Xception"))
    print(f"Listo: https://huggingface.co/spaces/{args.repo}")


if __name__ == "__main__":
    main()
