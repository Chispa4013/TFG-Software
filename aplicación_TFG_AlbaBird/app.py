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
from flask import Flask, request, render_template, redirect, url_for, session
from werkzeug.exceptions import RequestEntityTooLarge

from preprocesado import audio_a_imagenes
from agregacion import agregar, es_fiable

BASE_DIR = Path(__file__).resolve().parent
RUTA_MODELO = Path(os.environ.get(
    'MODEL_PATH',
    BASE_DIR / 'static' / 'models' / 'Modelo_xception_50_aumento_datos_division_class_weights_72%.weights.h5'))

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


lista_pajaros = [
    ('Gavilán común', 'Accipiter_nisus'),
    ('Mito común', 'Aegithalos_caudatus'),
    ('Alondra común', 'Alauda_arvensis'),
    ('Perdiz roja', 'Alectoris_rufa'),
    ('Ánade real', 'Anas_platyrhynchos'),
    ('Bisbita común', 'Anthus_pratensis'),
    ('Vencejo común', 'Apus_apus'),
    ('Garza real', 'Ardea_cinerea'),
    ('Búho chico', 'Asio_otus'),
    ('Busardo ratonero', 'Buteo_buteo'),
    ('Jilguero europeo', 'Carduelis_carduelis'),
    ('Cetia ruiseñor', 'Cettia_cetti'),
    ('Chorlitejo chico', 'Charadrius_dubius'),
    ('Aguilucho cenizo', 'Circus_pygargus'),
    ('Paloma bravía', 'Columba_livia'),
    ('Cuervo grande', 'Corvus_corax'),
    ('Cuco común', 'Cuculus_canorus'),
    ('Herrerillo común', 'Cyanistes_caeruleus'),
    ('Avión común', 'Delichon_urbicum'),
    ('Escribano soteño', 'Emberiza_cirlus'),
    ('Petirrojo europeo', 'Erithacus_rubecula'),
    ('Cernícalo vulgar', 'Falco_tinnunculus'),
    ('Papamoscas cerrojillo', 'Ficedula_hypoleuca'),
    ('Cogujada común', 'Galerida_cristata'),
    ('Golondrina común', 'Hirundo_rustica'),
    ('Alcaudón común', 'Lanius_meridionalis'),
    ('Terrera común', 'Lullula_arborea'),
    ('Ruiseñor común', 'Luscinia_megarhynchos'),
    ('Abejaruco europeo', 'Merops_apiaster'),
    ('Milano negro', 'Milvus_migrans'),
    ('Papamoscas gris', 'Muscicapa_striata'),
    ('Oropéndola europea', 'Oriolus_oriolus'),
    ('Carbonero común', 'Parus_major'),
    ('Gorrión común', 'Passer_domesticus'),
    ('Abejero europeo', 'Pernis_apivorus'),
    ('Colirrojo tizón', 'Phoenicurus_ochruros'),
    ('Mosquitero común', 'Phylloscopus_collybita'),
    ('Urraca común', 'Pica_pica'),
    ('Chorlito dorado europeo', 'Pluvialis_apricaria'),
    ('Chova piquirroja', 'Pyrrhocorax_pyrrhocorax'),
    ('Reyezuelo sencillo', 'Regulus_regulus'),
    ('Tarabilla común', 'Saxicola_rubicola'),
    ('Becada común', 'Scolopax_rusticola'),
    ('Tórtola europea', 'Streptopelia_turtur'),
    ('Estornino pinto', 'Sturnus_vulgaris'),
    ('Vencejo real', 'Tachymarptis_melba'),
    ('Chochín común', 'Troglodytes_troglodytes'),
    ('Mirlo común', 'Turdus_merula'),
    ('Abubilla europea', 'Upupa_epops'),
    ('Avefría europea', 'Vanellus_vanellus')
]



# Crear el diccionario
diccionario_especies = {}
diccionario_imagenes = {}


for i in range(0, len(lista_pajaros)):
    diccionario_especies[i] = lista_pajaros[i]
    diccionario_imagenes[i] = "static/imagenes_especies/"+ str(i+1) +".jpg"

_modelo = None
_bloqueo = threading.Lock()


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
    outputs = tf.keras.layers.Dense(50, activation="softmax")(x)

    modelo = tf.keras.Model(inputs, outputs)
    modelo.load_weights(RUTA_MODELO)
    return modelo


def obtener_modelo():
    """Modelo compartido, cargado una sola vez y a demanda (seguro con varios hilos)."""
    global _modelo
    with _bloqueo:
        if _modelo is None:
            _modelo = cargar_modelo()
    return _modelo


@app.route('/')
def index():
    return render_template('upload.html')

def pagina_subida(mensaje, codigo=400):
    return render_template('upload.html', error=mensaje), codigo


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

    for clave in ('conclusion', 'img_paths', 'aviso'):
        session.pop(clave, None)
    session['archivo'] = nombre  # solo el nombre generado: la cookie no revela rutas del servidor
    return redirect(url_for('loading'))


@app.route('/loading')
def loading():
    return render_template('loading.html', redirect_url=url_for('result'))


@app.route('/result')
def result():
    nombre = session.get('archivo')
    if nombre:
        inferencia(nombre)
    if 'conclusion' not in session:
        return redirect(url_for('index'))
    return render_template('result.html', conclusion=session['conclusion'], image_paths=session['img_paths'],
                           aviso=session.get('aviso', ''))


def inferencia(nombre):
    """Procesa la subida, guarda el resultado en la sesión y borra el audio (recargar la página no recalcula)."""
    ruta = Path(app.config['UPLOAD_FOLDER']) / nombre
    session.pop('archivo', None)
    if not NOMBRE_SUBIDA.match(nombre) or not ruta.is_file():
        return
    try:
        imagenes = audio_a_imagenes(ruta)
    except Exception:
        logging.getLogger(__name__).exception('Error al procesar el audio')
        session['conclusion'], session['img_paths'] = [], []
        session['aviso'] = 'No se ha podido procesar el audio.'
        return
    finally:
        ruta.unlink(missing_ok=True)

    if len(imagenes) == 0:
        session['conclusion'] = []
        session['img_paths'] = []
        session['aviso'] = 'No se ha detectado ningún canto en el audio. Prueba con una grabación más larga o con menos silencio.'
        return

    resultado = agregar(obtener_modelo().predict(imagenes, batch_size=16, verbose=0))

    session['conclusion'] = [
        f"{prob * 100:.2f}% Nombre común: {diccionario_especies[clase][0]} Nombre científico: {diccionario_especies[clase][1]}"
        for clase, prob in resultado
    ]
    session['img_paths'] = [diccionario_imagenes[clase] for clase, _ in resultado]
    session['aviso'] = '' if es_fiable(resultado) else 'Resultado poco fiable: el modelo no está seguro de ninguna especie.'


if __name__ == "__main__":
    debug = os.environ.get('FLASK_DEBUG') == '1'
    if not debug:
        obtener_modelo()  # con el reloader de debug se cargaría dos veces: allí se carga en la primera petición
    app.run(host=os.environ.get('HOST', '127.0.0.1'), port=int(os.environ.get('PORT', '5001')), debug=debug)
