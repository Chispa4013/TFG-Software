import json
import logging
import os
import re
import secrets
import threading
import time
import uuid
from pathlib import Path

import librosa
import tensorflow as tf
from flask import Flask, request, render_template, redirect, url_for, session, jsonify
from werkzeug.exceptions import RequestEntityTooLarge

from preprocesado import audio_a_imagenes
from agregacion import agregar, es_fiable

BASE_DIR = Path(__file__).resolve().parent
RUTA_ESPECIES = BASE_DIR / 'static' / 'models' / 'especies.json'
RUTA_MODELO = Path(os.environ.get(
    'MODEL_PATH',
    BASE_DIR / 'static' / 'models' / 'Modelo_xception_50_aumento_datos_division_class_weights_72%.weights.h5'))

# Los pesos están en Git LFS (esta carpeta) y en un repositorio de modelo de Hugging Face. Se usan los locales si son
# los reales; si no (p. ej. en un Space, que no los lleva), se descargan de MODEL_REPO.
REPO_MODELO = os.environ.get('MODEL_REPO')  # p. ej. chispa4013/albabird-xception
REVISION_MODELO = os.environ.get('MODEL_REVISION')  # commit del repositorio de modelo; sin definir, la última versión
FICHERO_MODELO_HUB = 'xception_50_especies.weights.h5'
TAMANO_MINIMO_PESOS = 100_000_000  # un puntero de Git LFS sin descargar pesa unos 130 bytes

app = Flask(__name__)
EXTENSIONES_PERMITIDAS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
MAX_UPLOAD_MB = int(os.environ.get('MAX_UPLOAD_MB', '30'))
MAX_DURACION_S = int(os.environ.get('MAX_DURACION_S', '180'))
MAX_EDAD_SUBIDAS_S = 3600  # las subidas que nadie procesó se borran pasado este tiempo
NOMBRE_SUBIDA = re.compile(r'^[0-9a-f]{32}\.[a-z0-9]{3,4}$')

app.config['UPLOAD_FOLDER'] = BASE_DIR / 'uploads'
app.config['UPLOAD_FOLDER'].mkdir(parents=True, exist_ok=True)
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024

# Las sesiones se firman con SECRET_KEY. Sin ella se usa una clave aleatoria por proceso: válido en local,
# pero con varios workers (gunicorn) las sesiones no se compartirían, así que en producción hay que definirla.
app.secret_key = os.environ.get('SECRET_KEY')
if not app.secret_key:
    app.secret_key = secrets.token_hex(32)
    logging.getLogger(__name__).warning('SECRET_KEY no definida: se usa una clave aleatoria de este proceso.')


# Especies en el orden de salida del modelo (= orden alfabético de las carpetas de entrenamiento)
with open(RUTA_ESPECIES, encoding='utf-8') as f:
    ESPECIES = json.load(f)

diccionario_especies = {i: (e['comun'], e['cientifico']) for i, e in enumerate(ESPECIES)}
diccionario_imagenes = {i: f"imagenes_especies/{i + 1}.jpg" for i in range(len(ESPECIES))}


def leer_creditos_fotos():
    """Líneas «N - autor, licencia, enlace» de Reconocimiento_fotos.txt -> {N: (texto, enlace)}."""
    creditos = {}
    ruta = BASE_DIR / 'static' / 'imagenes_especies' / 'Reconocimiento_fotos.txt'
    for linea in ruta.read_text(encoding='utf-8').splitlines():
        m = re.match(r'^(\d+) - (.*?),? ?(https?://\S+)$', linea)
        if m:
            texto = re.sub(r'\s*-?\s*https?://\S+', '', m.group(2)).strip(' ,-')
            creditos[int(m.group(1))] = (texto, m.group(3))
    return creditos


CREDITOS_FOTOS = leer_creditos_fotos()


_modelo = None
_bloqueo = threading.Lock()


def ruta_pesos():
    """Ruta de los pesos: los locales si son los reales; si no, se descargan de MODEL_REPO (se guardan en caché)."""
    if RUTA_MODELO.is_file() and RUTA_MODELO.stat().st_size > TAMANO_MINIMO_PESOS:
        return RUTA_MODELO
    if REPO_MODELO:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(REPO_MODELO, FICHERO_MODELO_HUB, revision=REVISION_MODELO))
    raise FileNotFoundError(f'No están los pesos del modelo en {RUTA_MODELO}: ejecuta `git lfs pull` o define MODEL_REPO.')


def cargar_modelo():
    """Construye la arquitectura del entrenamiento y carga los pesos entrenados.

    weights=None: los pesos de ImageNet se sobrescriben con los del fichero, no hace falta descargarlos.
    """
    input_shape = (255, 255, 3)

    base = tf.keras.applications.xception.Xception(include_top=False, input_shape=input_shape, weights=None)

    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.applications.xception.preprocess_input(inputs)
    x = base(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(len(ESPECIES), activation="softmax")(x)

    modelo = tf.keras.Model(inputs, outputs)
    modelo.load_weights(ruta_pesos())
    return modelo


def obtener_modelo():
    """Modelo compartido, cargado una sola vez y a demanda (seguro con varios hilos)."""
    global _modelo
    with _bloqueo:
        if _modelo is None:
            _modelo = cargar_modelo()
    return _modelo


def pagina_subida(mensaje, codigo=400):
    return render_template('upload.html', error=mensaje, **datos_portada()), codigo


def datos_portada():
    return dict(max_mb=MAX_UPLOAD_MB, max_duracion=MAX_DURACION_S, formatos=sorted(EXTENSIONES_PERMITIDAS),
                especies=sorted(diccionario_especies.values()))


@app.errorhandler(RequestEntityTooLarge)
def archivo_demasiado_grande(_):
    return pagina_subida(f'El archivo supera el máximo de {MAX_UPLOAD_MB} MB.', 413)


def limpiar_subidas_antiguas():
    limite = time.time() - MAX_EDAD_SUBIDAS_S
    for fichero in Path(app.config['UPLOAD_FOLDER']).iterdir():
        try:
            if fichero.is_file() and fichero.stat().st_mtime < limite:
                fichero.unlink()
        except OSError:
            pass


# Trabajos de identificación en segundo plano. Viven en memoria de este proceso: con gunicorn hay que usar
# un único worker (con hilos), porque otro worker no vería los trabajos.
TRABAJOS = {}
_bloqueo_trabajos = threading.Lock()
_turno = threading.Lock()  # la identificación se hace de una en una; el resto espera en cola


def actualizar_trabajo(id_trabajo, **cambios):
    with _bloqueo_trabajos:
        if id_trabajo in TRABAJOS:
            TRABAJOS[id_trabajo].update(cambios)


def construir_resultados(resultado):
    """[(clase, probabilidad)] -> lista de diccionarios para la plantilla."""
    salida = []
    for clase, probabilidad in resultado:
        credito, enlace = CREDITOS_FOTOS.get(clase + 1, ('', ''))
        salida.append({'comun': diccionario_especies[clase][0], 'cientifico': diccionario_especies[clase][1],
                       'porcentaje': round(probabilidad * 100, 1), 'foto': diccionario_imagenes[clase],
                       'credito': credito, 'enlace': enlace})
    return salida


def ejecutar_trabajo(id_trabajo, ruta):
    """Procesa el audio, guarda el resultado en el trabajo y borra el fichero (también si falla)."""
    try:
        with _turno:
            def progreso(etapa, fraccion):
                actualizar_trabajo(id_trabajo, estado='en_curso', etapa=etapa, progreso=fraccion)

            imagenes = audio_a_imagenes(ruta, progreso=progreso)
            if len(imagenes) == 0:
                actualizar_trabajo(id_trabajo, estado='listo', etapa='Terminado', progreso=1.0, resultados=[],
                                   aviso='No se ha detectado ningún canto en el audio. '
                                         'Prueba con una grabación más larga o con menos silencio.')
                return
            progreso('Identificando la especie', 0.92)
            resultado = agregar(obtener_modelo().predict(imagenes, batch_size=16, verbose=0))
            actualizar_trabajo(
                id_trabajo, estado='listo', etapa='Terminado', progreso=1.0, resultados=construir_resultados(resultado),
                aviso='' if es_fiable(resultado) else 'Resultado poco fiable: el modelo no está seguro de ninguna especie.')
    except Exception:
        logging.getLogger(__name__).exception('Error al procesar el audio')
        actualizar_trabajo(id_trabajo, estado='error', etapa='Error', progreso=1.0, resultados=[],
                           aviso='No se ha podido procesar el audio.')
    finally:
        Path(ruta).unlink(missing_ok=True)


def iniciar_trabajo(ruta):
    ahora = time.time()
    with _bloqueo_trabajos:
        for id_viejo in [k for k, v in TRABAJOS.items() if ahora - v['creado'] > MAX_EDAD_SUBIDAS_S]:
            del TRABAJOS[id_viejo]
        id_trabajo = uuid.uuid4().hex
        TRABAJOS[id_trabajo] = {'estado': 'en_cola', 'etapa': 'En cola', 'progreso': 0.0, 'creado': ahora}
    threading.Thread(target=ejecutar_trabajo, args=(id_trabajo, ruta), daemon=True).start()
    return id_trabajo


@app.route('/')
def index():
    return render_template('upload.html', error=None, **datos_portada())


@app.route('/upload', methods=['POST'])
def upload_file():
    archivo = request.files.get('file')
    if archivo is None or archivo.filename == '':
        return pagina_subida('Selecciona un archivo de audio antes de clasificar.')

    # El nombre que envía el cliente no se usa para nada salvo para la extensión
    extension = Path(archivo.filename).suffix.lower()
    if extension not in EXTENSIONES_PERMITIDAS:
        return pagina_subida('Formato no admitido. Formatos válidos: ' + ', '.join(sorted(EXTENSIONES_PERMITIDAS)) + '.')

    limpiar_subidas_antiguas()
    nombre = uuid.uuid4().hex + extension
    ruta = Path(app.config['UPLOAD_FOLDER']) / nombre
    archivo.save(ruta)

    try:
        duracion = librosa.get_duration(path=str(ruta))
    except Exception:
        ruta.unlink(missing_ok=True)
        return pagina_subida('No se ha podido leer el archivo como audio.')
    if duracion > MAX_DURACION_S:
        ruta.unlink(missing_ok=True)
        return pagina_subida(f'El audio dura {duracion:.0f} s y el máximo es {MAX_DURACION_S} s.')

    for clave in ('resultados', 'aviso'):
        session.pop(clave, None)
    session['trabajo'] = iniciar_trabajo(ruta)  # solo un identificador: la cookie no revela rutas del servidor
    return redirect(url_for('loading'))


@app.route('/loading')
def loading():
    if session.get('trabajo') not in TRABAJOS:
        return redirect(url_for('result'))
    return render_template('loading.html')


@app.route('/estado')
def estado():
    trabajo = TRABAJOS.get(session.get('trabajo'))
    if trabajo is None:
        return jsonify(estado='desconocido', etapa='', progreso=0), 404
    return jsonify(estado=trabajo['estado'], etapa=trabajo['etapa'], progreso=round(trabajo['progreso'], 3))


@app.route('/result')
def result():
    id_trabajo = session.get('trabajo')
    trabajo = TRABAJOS.get(id_trabajo)
    if trabajo is not None:
        if trabajo['estado'] not in ('listo', 'error'):
            return redirect(url_for('loading'))
        session['resultados'] = trabajo['resultados']  # recargar la página no recalcula
        session['aviso'] = trabajo['aviso']
        with _bloqueo_trabajos:
            TRABAJOS.pop(id_trabajo, None)
    session.pop('trabajo', None)
    if 'resultados' not in session:
        return redirect(url_for('index'))
    return render_template('result.html', resultados=session['resultados'], aviso=session.get('aviso', ''))


if __name__ == "__main__":
    debug = os.environ.get('FLASK_DEBUG') == '1'
    if not debug:
        obtener_modelo()  # con el reloader de debug se cargaría dos veces: allí se carga en la primera petición
    app.run(host=os.environ.get('HOST', '127.0.0.1'), port=int(os.environ.get('PORT', '5001')), debug=debug)
