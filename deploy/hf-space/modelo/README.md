---
license: cc-by-nc-sa-4.0
language:
  - es
library_name: keras
tags:
  - audio
  - bird-song
  - bioacoustics
  - xeno-canto
  - spectrogram
  - xception
  - transfer-learning
---

# AlbaBird · Xception para 50 aves de la península ibérica

Clasificador de aves por su canto: una red Xception (transfer learning desde ImageNet) que recibe el
mel-espectrograma de un fragmento de audio, dibujado como imagen, y devuelve la probabilidad de cada una de
50 especies. Es el modelo de un Trabajo Fin de Grado de la Escuela Superior de Ingeniería Informática de
Albacete. Demo: [Space chispa4013/albabird](https://huggingface.co/spaces/chispa4013/albabird). Código y
documentación: [github.com/Chispa4013/TFG-Software](https://github.com/Chispa4013/TFG-Software).

| Fichero | Contenido |
|---|---|
| `xception_50_especies.weights.h5` | Pesos (Keras 3, formato `.weights.h5`, 452 MB) |
| `especies.json` | Las 50 especies en el orden de salida del modelo (alfabético por nombre científico) |
| `atribucion_grabaciones.txt` | Grabaciones de Xeno-canto usadas: identificador, licencia y autor |

## Arquitectura

Xception (ImageNet, sin cabeza) con entrada de 255 × 255 × 3, `preprocess_input` de Xception dentro del
modelo, `Dropout(0,5)`, `Flatten`, `Dense(128, relu)`, `Dropout(0,5)`, `Dense(256, relu)`, `Dropout(0,5)` y
`Dense(50, softmax)`: 37 684 698 parámetros. Los ficheros solo contienen los pesos: hay que reconstruir esa
arquitectura y llamar a `load_weights`; la función está en
[`cargar_modelo()`](https://github.com/Chispa4013/TFG-Software/blob/dev/aplicaci%C3%B3n_TFG_AlbaBird/app.py).

```python
from huggingface_hub import hf_hub_download
ruta = hf_hub_download("chispa4013/albabird-xception", "xception_50_especies.weights.h5")
# modelo = <arquitectura anterior>; modelo.load_weights(ruta)
```

Cargan con el backend TensorFlow (2.16.1, el del entrenamiento) y también con el de torch de Keras 3: en 7
espectrogramas reales las clases coinciden y la diferencia máxima de probabilidad es de 0,0004.

## Entrada

La imagen debe generarse **exactamente** como en el entrenamiento, o el modelo recibe una escala de frecuencias
distinta de la que aprendió. Cadena: audio a frecuencia nativa, centrado y normalizado, remuestreo a 16 kHz,
reducción de ruido (a 22 050 Hz), troceo por energía (`top_db=10`), mel en dB de cada fragmento (`n_fft=2048`,
`hop=512`, 128 bandas), dibujo como JPG y redimensionado bilineal a 255 × 255, con valores de 0 a 255. La
implementación de referencia, con tests que la comparan con el código del entrenamiento, es
[`preprocesado.py`](https://github.com/Chispa4013/TFG-Software/blob/dev/aplicaci%C3%B3n_TFG_AlbaBird/preprocesado.py).
La predicción de una grabación es la media de las probabilidades de sus fragmentos.

## Rendimiento

La memoria del TFG (capítulo 7) da para el Xception con todas las capas descongeladas, que es el elegido,
**73,5 % de acierto en prueba** (precisión 0,696, sensibilidad 0,705, F1 macro 0,686) y 72,5 % en validación.
Esas métricas se midieron sobre el espectrograma del audio completo, no sobre fragmentos con media como hace la
app, así que no describen el uso real; medirlo está pendiente. El nombre del fichero original (`…72%`) concuerda
con la validación, pero el entrenamiento de estos pesos no está en el repositorio y no se ha podido comprobar
que sean exactamente los de ese experimento.

Comprobación manual: 8 de 8 grabaciones de mosquitero común dan esa especie como primera opción (37 % a 99 %).
Es una muestra pequeña, de una sola especie, y podría solaparse con las de entrenamiento.

## Límites

- Solo reconoce las 50 especies de `especies.json`; con otro canto devolverá una de ellas igualmente.
- Las probabilidades no están calibradas. La app avisa como «poco fiable» por debajo de 0,30, un umbral
  provisional.
- Entrenado con grabaciones de calidad A de Xeno-canto: el audio de campo ruidoso puede rendir peor.

## Datos y licencia

Entrenado con 5 252 grabaciones de [Xeno-canto](https://xeno-canto.org) citadas en
`atribucion_grabaciones.txt` (se descartaron las de licencia sin derivados). Casi todas son CC BY-NC-SA 4.0 (5 015)
o 3.0 (153); el resto, CC BY-SA (27), CC BY-NC (5) y CC0, dominio público (52). Por eso estos pesos se publican con **CC BY-NC-SA 4.0: sin uso
comercial, con atribución y compartiendo igual**. Las fotografías de la demo no forman parte del modelo.
