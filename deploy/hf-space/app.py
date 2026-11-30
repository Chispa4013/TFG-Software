"""Space de Hugging Face de AlbaBird: identifica aves de la península ibérica por su canto.

SDK Gradio con hardware ZeroGPU: es lo único gratuito con una cuenta normal (Docker y CPU Basic exigen plan de
pago). El análisis corre en la CPU del Space con TensorFlow; ZeroGPU solo exige que exista una función decorada
con ``@spaces.GPU``, así que se declara una que nunca se llama y no gasta cuota de GPU.

Reutiliza sin copiarlo el código de la aplicación Flask (carpeta ``albabird/``): preprocesado idéntico al del
entrenamiento, agregación de predicciones, lista de especies y carga del modelo. Se ensambla con
``python tools/preparar_space.py`` y se publica con ``python deploy/hf-space/publicar.py``.

Variables de entorno opcionales: ``MAX_UPLOAD_MB`` (30), ``MAX_DURACION_S`` (180), ``MODEL_REPO`` (repositorio
de los pesos) y ``MODEL_REVISION`` (versión concreta de los pesos).
"""
from __future__ import annotations

import importlib.util
import logging
import os
import sys
import threading
from pathlib import Path

try:  # en ZeroGPU tiene que importarse antes que cualquier biblioteca de aprendizaje automático
    import spaces

    @spaces.GPU
    def requisito_de_zerogpu():
        """Nunca se llama: ZeroGPU exige al menos una función decorada y el análisis usa la CPU."""
except ImportError:  # en local no está
    spaces = None

import gradio as gr  # noqa: E402
import librosa  # noqa: E402

AQUI = Path(__file__).resolve().parent

# Los pesos no viajan con el Space: la app los descarga al arrancar de este repositorio de modelo
os.environ.setdefault("MODEL_REPO", "chispa4013/albabird-xception")
RAIZ = AQUI / "albabird"
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI))

# La carpeta de la app tiene un app.py propio (Flask): se carga con otro nombre para no chocar con este fichero.
_especificacion = importlib.util.spec_from_file_location("albabird_app", RAIZ / "app.py")
nucleo = importlib.util.module_from_spec(_especificacion)
sys.modules["albabird_app"] = nucleo
_especificacion.loader.exec_module(nucleo)

from estilo import (HEAD, TEMA, cabecera_html, css, fondo_html, hero_html, info_html, pie_html,  # noqa: E402
                    resultado_html)

registro = logging.getLogger("albabird")
ESPECIES = sorted(nucleo.diccionario_especies.values())
threading.Thread(target=nucleo.obtener_modelo, daemon=True).start()  # el primer análisis no espera a cargar el modelo


def validar(ruta: str | None) -> str:
    """Comprueba el audio antes de procesarlo y devuelve su ruta; si no vale, un mensaje claro en pantalla."""
    if not ruta:
        raise gr.Error("Selecciona un archivo de audio antes de identificar.")
    if Path(ruta).suffix.lower() not in nucleo.EXTENSIONES_PERMITIDAS:
        raise gr.Error("Formato no admitido. Formatos válidos: " + ", ".join(sorted(nucleo.EXTENSIONES_PERMITIDAS)) + ".")
    if os.path.getsize(ruta) > nucleo.MAX_UPLOAD_MB * 1024 * 1024:
        raise gr.Error(f"El archivo supera el máximo de {nucleo.MAX_UPLOAD_MB} MB.")
    try:
        duracion = librosa.get_duration(path=ruta)
    except Exception:
        raise gr.Error("No se ha podido leer el archivo como audio.") from None
    if duracion > nucleo.MAX_DURACION_S:
        raise gr.Error(f"El audio dura {duracion:.0f} s y el máximo es {nucleo.MAX_DURACION_S} s.")
    return ruta


def identificar(ruta: str | None, progreso: gr.Progress = gr.Progress()) -> str:
    ruta = validar(ruta)
    try:
        imagenes = nucleo.audio_a_imagenes(ruta, progreso=lambda etapa, fraccion: progreso(fraccion, desc=etapa))
        if len(imagenes) == 0:
            return resultado_html([], "No se ha detectado ningún canto en el audio. "
                                      "Prueba con una grabación más larga o con menos silencio.")
        progreso(0.92, desc="Identificando la especie")
        resultado = nucleo.agregar(nucleo.obtener_modelo().predict(imagenes, batch_size=16, verbose=0))
    except Exception:
        registro.exception("Error al procesar el audio")
        raise gr.Error("No se ha podido procesar el audio.") from None
    aviso = "" if nucleo.es_fiable(resultado) else "Resultado poco fiable: el modelo no está seguro de ninguna especie."
    return resultado_html(nucleo.construir_resultados(resultado), aviso)


def crear_app() -> gr.Blocks:
    # delete_cache=(cada, antigüedad) en segundos: Gradio borra los audios subidos de su caché temporal
    with gr.Blocks(title="AlbaBird · Identifica aves por su canto", delete_cache=(3600, 3600)) as app:
        gr.HTML(fondo_html(), padding=False, elem_classes="sin-caja")
        gr.HTML(cabecera_html(), padding=False, elem_classes="sin-caja")
        gr.HTML(hero_html(), padding=False, elem_classes="sin-caja")
        audio = gr.Audio(sources=["upload"], type="filepath", label="Grabación del canto del ave")
        boton = gr.Button("Identificar ave", variant="primary")
        salida = gr.HTML(padding=False, elem_id="resultado")
        boton.click(identificar, audio, salida, concurrency_limit=1)
        gr.HTML(info_html(ESPECIES, nucleo.MAX_UPLOAD_MB, nucleo.MAX_DURACION_S), padding=False, elem_classes="sin-caja")
        gr.HTML(pie_html(), padding=False, elem_classes="sin-caja")
    return app


if __name__ == "__main__":
    crear_app().queue(default_concurrency_limit=1, max_size=10).launch(
        theme=TEMA, css=css(), head=HEAD, max_file_size=f"{nucleo.MAX_UPLOAD_MB}mb")
