# Despliegue en Hugging Face Spaces

Estado: **publicado y funcionando** en https://huggingface.co/spaces/chispa4013/albabird (dirección directa: https://chispa4013-albabird.hf.space), issues #7 y #16. Los pesos del modelo viven en su propio repositorio: https://huggingface.co/chispa4013/albabird-xception. Esta guía dice qué se hizo, cómo publicarlo, qué está verificado y qué queda por saber.

## Por qué Gradio con ZeroGPU

En la pantalla de creación de Spaces de la cuenta (captura del 30-11-2026): **Docker aparece como «Paid»**, CPU Basic y Custom Hardware están deshabilitados y **ZeroGPU figura como «Free»** con el SDK Gradio. Coincide con informes de la comunidad desde mediados de 2026; la documentación de Hugging Face todavía anuncia CPU Basic como gratuita, así que puede cambiar: comprobarlo antes de publicar. Es el mismo camino que ya sigue el Space de AVIA (SDK Gradio, `space_hardware="zero-a10g"`).

La app necesita **2 GB de RAM como mínimo** (medido: 0,9 GB con el modelo cargado y 1,9 GB de pico con una grabación de 88 s), lo que descarta las plataformas gratuitas de 512 MB.

## Qué se publica

| Pieza | Dónde | Qué hace |
|---|---|---|
| `deploy/hf-space/app.py` | raíz del Space | Interfaz `gr.Blocks`: subida de audio, progreso real, resultado con el top 3 |
| `deploy/hf-space/estilo.py` | raíz del Space | Tema, CSS y HTML; el parque de ciudad de fondo (día y atardecer) y los logotipos van incrustados |
| `albabird/` | copia de `aplicación_TFG_AlbaBird/` sin los pesos | Se reutiliza tal cual: preprocesado, agregación, lista de especies, carga del modelo y límites. No se duplica nada |
| [`chispa4013/albabird-xception`](https://huggingface.co/chispa4013/albabird-xception) | repositorio de modelo | Pesos (452 MB), `especies.json`, atribución de las grabaciones y la ficha (contrato de entrada, arquitectura, métricas con sus límites, licencia CC BY-NC-SA 4.0). Fuente de la ficha: `deploy/hf-space/modelo/README.md` |
| `requirements.txt` | raíz del Space | Los de la memoria, con `setuptools<81` |
| `README.md` | raíz del Space | Cabecera del Space (`sdk: gradio`, Python 3.10) |

El Space **descarga los pesos al arrancar** del repositorio de modelo (`MODEL_REPO`, y `MODEL_REVISION` para fijar una versión). La app usa los pesos locales si son los reales (más de 100 MB, no un puntero de Git LFS), así que la web Flask local sigue funcionando sin red; los pesos también siguen en Git LFS en GitHub.

El análisis corre en la **CPU** con TensorFlow. ZeroGPU exige al menos una función decorada con `@spaces.GPU`, así que `app.py` declara una que nunca se llama y no gasta cuota de GPU. La cola procesa un audio cada vez (`default_concurrency_limit=1`); Gradio borra cada hora los audios subidos de su caché (`delete_cache`).

## Cómo publicar

Desde la raíz del repo, con `git lfs pull` hecho y la sesión guardada con `huggingface-cli login` (el script nunca pide ni escribe el token):

```bash
python deploy/hf-space/publicar.py modelo                  # pesos, especies, atribución y ficha -> repositorio de modelo (rara vez hace falta)
python deploy/hf-space/publicar.py espacio                 # ensambla build/space y actualiza el Space (por defecto)
python deploy/hf-space/publicar.py todo                    # primero el modelo y luego el Space
python deploy/hf-space/publicar.py espacio --solo-ensamblar   # revisa build/space sin subir nada
```

`--repo` y `--repo-modelo` cambian los nombres. Al actualizar el Space se borran sus pesos antiguos. El script solo necesita `huggingface_hub`: se ejecuta desde un entorno temporal (`python -m venv .venv-tmp` y `pip install huggingface_hub websockets`) que se borra al terminar. Para los tests del Space (`tests/test_space.py`) hace falta además `gradio`. Los 452 MB de pesos solo se suben con `modelo`; el primer arranque del Space instala TensorFlow y puede tardar varios minutos.

Para probar un Space en marcha (local o publicado): `deploy/hf-space/probar_local.py ruta/audio.mp3 [url]` por la API, y `deploy/hf-space/probar_navegador.py` con un navegador real (necesita `pip install websockets`). Para la web Flask no hay nada que desplegar aparte de lo anterior.

## Verificado

**En local**, con Gradio 6.32.0, TensorFlow 2.16.1 y las versiones de la memoria en un entorno limpio (`pip check` sin conflictos): resultados idénticos a la web Flask, mensajes de error claros y 5 tests del HTML y el estilo (`tests/test_space.py`, en `.venv-space`).

**En el Space publicado** (30-11-2026), con grabaciones reales de mosquitero común y la dirección pública:

| Audio | Resultado | Tiempo |
|---|---|---|
| mp3 de 5 s | Mosquitero común 64 %, carbonero 19 %, ruiseñor 3 % | 13 s la primera vez (arranque), 5 s después |
| mp3 de 88 s | Mosquitero común 90 % | 25 s |
| wav de 61 s | Mosquitero común 18 % con aviso de «poco fiable» | 3 s |

- Construyó sin errores en unos 2 minutos y arrancó en `zero-a10g`. **ZeroGPU aceptó la app sin torch** y con la función `@spaces.GPU` que nunca se llama; la RAM bastó para la grabación de 88 s.
- **Modelo en su propio repositorio** (30-11-2026): el SHA-256 de los pesos en Hugging Face (`2053c57f…`) es idéntico al del fichero local, con el mismo tamaño; el Space, ya sin ningún `.h5` en su repositorio, los descarga al arrancar y analiza igual (mosquitero común, 16,7 s el primer análisis en frío).
- Probado con un **navegador real** (`deploy/hf-space/probar_navegador.py`): sube el audio, pulsa el botón y el resultado aparece en su tarjeta, en móvil de 390 px y en escritorio, sin desbordamiento horizontal.
- Ese navegador destapó dos fallos que las capturas estáticas no mostraban, ya corregidos: el bloque del resultado no tenía tarjeta (Gradio quita la caja a los `gr.HTML` sin relleno) y, en un Space, Gradio aplica sus estilos con más prioridad que los propios (título pequeño, logotipo como enlace azul, etiqueta sin color).

## Por saber

- Si el Space se duerme por inactividad y cuánto tarda en despertar (en el arranque en frío el primer análisis tarda unos 13 s).
- La cuota de ZeroGPU de las cuentas gratuitas (los informes hablan de 3,5 a 5 minutos de GPU al día): la app no pide GPU, así que no debería gastar.
- El micrófono no está activado (solo subida de ficheros).
- Que Hugging Face mantenga ZeroGPU gratuito para cuentas normales: ya cambió una vez con Docker y CPU Basic.

## Si falla

Mirar primero los registros del Space (pestaña Logs): `Build` para la instalación y `Container` para el arranque.

| Síntoma | Qué probar |
|---|---|
| `No @spaces.GPU function detected` | Comprobar que `import spaces` ocurre antes que el resto y que `requisito_de_zerogpu` está decorada |
| Error por versión de torch / ZeroGPU | Añadir `torch==2.8.0` a los requisitos, como en AVIA (ZeroGPU solo admite ciertas versiones) |
| Falla la descarga de los pesos al arrancar | Comprobar que el repositorio de modelo existe y es público, el nombre en `MODEL_REPO` y el fichero `xception_50_especies.weights.h5`; en los registros aparecerá el error de `hf_hub_download` |
| `No module named 'pkg_resources'` | `setuptools<81` (ya fijado): librosa 0.10.1 lo necesita y las versiones recientes lo han quitado |
| Se queda sin memoria | Reducir el máximo de duración (`MAX_DURACION_S`) o procesar en lotes más pequeños |

**Plan B: sustituir TensorFlow por el backend torch de Keras.** Medido en local con tus pesos y 7 espectrogramas reales: mismas clases y diferencia máxima de probabilidad de 0,0004 respecto a TensorFlow. Supondría `torch==2.8.0` y `keras` en lugar de `tensorflow`, `KERAS_BACKEND=torch`, y cambiar `tf.keras` por `keras` en `cargar_modelo()`. El modelo seguiría ejecutándose en CPU: usar la GPU de ZeroGPU con Keras no está probado. Nota: `noisereduce` importa `torch` si está instalado; en esta máquina Windows el torch de un entorno nuevo no arranca (error de DLL), por lo que esa comparación se hizo con el Python 3.10 global.

## Otros caminos (si Hugging Face deja de servir)

Un servidor de pago pequeño con Docker (2 a 4 GB de RAM) o ejecutarla en un equipo propio con un túnel. La app Flask original sigue funcionando para eso: `python aplicación_TFG_AlbaBird/app.py`, con un único worker si se usa gunicorn.
