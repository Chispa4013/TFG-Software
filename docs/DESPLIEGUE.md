# Despliegue en Hugging Face Spaces

Estado: **preparado y probado en local; sin publicar** (issue #7). Esta guía dice qué se hizo, cómo publicarlo, qué está verificado y qué solo se sabrá al publicar.

## Por qué Gradio con ZeroGPU

En la pantalla de creación de Spaces de la cuenta (captura del 30-11-2026): **Docker aparece como «Paid»**, CPU Basic y Custom Hardware están deshabilitados y **ZeroGPU figura como «Free»** con el SDK Gradio. Coincide con informes de la comunidad desde mediados de 2026; la documentación de Hugging Face todavía anuncia CPU Basic como gratuita, así que puede cambiar: comprobarlo antes de publicar. Es el mismo camino que ya sigue el Space de AVIA (SDK Gradio, `space_hardware="zero-a10g"`).

La app necesita **2 GB de RAM como mínimo** (medido: 0,9 GB con el modelo cargado y 1,9 GB de pico con una grabación de 88 s), lo que descarta las plataformas gratuitas de 512 MB.

## Qué se publica

| Pieza | Dónde | Qué hace |
|---|---|---|
| `deploy/hf-space/app.py` | raíz del Space | Interfaz `gr.Blocks`: subida de audio, progreso real, resultado con el top 3 |
| `deploy/hf-space/estilo.py` | raíz del Space | Tema, CSS y HTML; el parque de ciudad de fondo (día y atardecer) y los logotipos van incrustados |
| `albabird/` | copia de `aplicación_TFG_AlbaBird/` | Se reutiliza tal cual: preprocesado, agregación, lista de especies, carga del modelo y límites. No se duplica nada |
| `requirements.txt` | raíz del Space | Los de la memoria, con `setuptools<81` |
| `README.md` | raíz del Space | Cabecera del Space (`sdk: gradio`, Python 3.10) |

El análisis corre en la **CPU** con TensorFlow. ZeroGPU exige al menos una función decorada con `@spaces.GPU`, así que `app.py` declara una que nunca se llama y no gasta cuota de GPU. La cola procesa un audio cada vez (`default_concurrency_limit=1`); Gradio borra cada hora los audios subidos de su caché (`delete_cache`).

## Cómo publicar

Desde la raíz del repo, con `git lfs pull` hecho y la sesión guardada con `huggingface-cli login` (el script nunca pide ni escribe el token):

```bash
.venv-space/Scripts/python.exe deploy/hf-space/publicar.py --solo-ensamblar   # revisa build/space sin subir nada
.venv-space/Scripts/python.exe deploy/hf-space/publicar.py                    # crea el Space chispa4013/albabird y sube todo
```

`--repo usuario/nombre` cambia el Space. El entorno `.venv-space` se crea con `python -m venv .venv-space` y `pip install gradio spaces -r requirements.txt`. Sube 452 MB de pesos; el primer arranque en Hugging Face instala TensorFlow y puede tardar varios minutos.

Para probar el Space en marcha (local o publicado): `deploy/hf-space/probar_local.py ruta/audio.mp3 [url]`.

## Verificado en local

Con Gradio 6.32.0, TensorFlow 2.16.1 y las versiones de la memoria en un entorno limpio (`pip check` sin conflictos):

- Grabaciones reales de mosquitero común por la API del Space: 64 % (5 s), 90 % (88 s), 18 % con aviso de poco fiable (WAV de 61 s). Idéntico a la web Flask.
- Silencio: mensaje «No se ha detectado ningún canto». Un `.txt`: error claro de formato.
- Interfaz revisada con capturas en claro y oscuro, escritorio y 500 px de ancho.
- 5 tests del HTML y el estilo (`tests/test_space.py`, en `.venv-space`): escapado de datos, tres especies con foto y crédito, 50 especies, fondos incrustados y sin recursos de terceros.

## Sin verificar (solo se sabrá al publicar)

- Que ZeroGPU **acepte un Space sin torch** y con una función `@spaces.GPU` que nunca se llama. Tu Space de AVIA usa torch, así que no sirve de precedente para esto.
- Que la imagen de Hugging Face (Python 3.10) instale las versiones fijadas sin conflictos y que el Space tenga la RAM necesaria.
- El tiempo de arranque en frío (importar TensorFlow y cargar el modelo, unos 20 s en local) y si el Space se duerme por inactividad.
- La cuota: los informes hablan de unos 3,5 a 5 minutos de GPU al día para cuentas gratuitas; esta app no debería consumir nada porque no usa la GPU.
- El micrófono no está activado (solo subida de ficheros).

## Si falla

Mirar primero los registros del Space (pestaña Logs): `Build` para la instalación y `Container` para el arranque.

| Síntoma | Qué probar |
|---|---|
| `No @spaces.GPU function detected` | Comprobar que `import spaces` ocurre antes que el resto y que `requisito_de_zerogpu` está decorada |
| Error por versión de torch / ZeroGPU | Añadir `torch==2.8.0` a los requisitos, como en AVIA (ZeroGPU solo admite ciertas versiones) |
| `No module named 'pkg_resources'` | `setuptools<81` (ya fijado): librosa 0.10.1 lo necesita y las versiones recientes lo han quitado |
| Se queda sin memoria | Reducir el máximo de duración (`MAX_DURACION_S`) o procesar en lotes más pequeños |

**Plan B: sustituir TensorFlow por el backend torch de Keras.** Medido en local con tus pesos y 7 espectrogramas reales: mismas clases y diferencia máxima de probabilidad de 0,0004 respecto a TensorFlow. Supondría `torch==2.8.0` y `keras` en lugar de `tensorflow`, `KERAS_BACKEND=torch`, y cambiar `tf.keras` por `keras` en `cargar_modelo()`. El modelo seguiría ejecutándose en CPU: usar la GPU de ZeroGPU con Keras no está probado. Nota: `noisereduce` importa `torch` si está instalado; en esta máquina Windows el torch de un entorno nuevo no arranca (error de DLL), por lo que esa comparación se hizo con el Python 3.10 global.

## Otros caminos (si Hugging Face deja de servir)

Un servidor de pago pequeño con Docker (2 a 4 GB de RAM) o ejecutarla en un equipo propio con un túnel. La app Flask original sigue funcionando para eso: `python aplicación_TFG_AlbaBird/app.py`, con un único worker si se usa gunicorn.
