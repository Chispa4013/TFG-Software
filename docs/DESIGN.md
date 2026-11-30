# AlbaBird — Diseño: arquitectura y pipeline

> Estado: documento de diseño **descriptivo (as-is)** + **propuesta (to-be)** para la reformulación.
> Fuentes: `app.py`, ambos notebooks y la memoria del TFG (capítulos 3–8). Problemas referenciados como `KI-NN` → [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## 1. Objetivo

Identificar la especie de ave (50 especies comunes de la península ibérica, foco Albacete/SAO) a partir de una grabación de su canto, y ofrecerlo en una web sencilla.

**Enfoque**: tratar el audio como imagen. Cada grabación se limpia, se trocea en fragmentos con actividad sonora, cada fragmento se convierte en un mel-espectrograma en escala dB y se clasifica con una CNN pre-entrenada en ImageNet (Xception) con fine-tuning. La predicción de la grabación es la agregación de las de sus fragmentos.

**Resultado reportado** (memoria, Tabla 12): test acc **0.735**, F1 macro **0.686** — medido sobre espectrogramas de audio completo, no sobre la cadena de la app (KI-04).

## 2. Vista general

```mermaid
flowchart LR
  subgraph Offline["Offline — notebooks"]
    XC[(Xeno-canto API v2)] -->|JSON + MP3| PRE[Pre-procesamiento.ipynb<br/>descarga · limpieza · troceo · aumento]
    PRE -->|JPG mel por clase<br/>train/validation/test| DS[(Dataset de imágenes<br/>subido a Kaggle)]
    DS --> TR[tfg-trabajo.ipynb<br/>VGG19 · Xception · CNN propia · ensemble]
    TR -->|.weights.h5| W[(Pesos Xception<br/>452 MB · Git LFS)]
  end
  subgraph Online["Online — aplicación_TFG_AlbaBird"]
    U((Usuario)) -->|sube audio| F[Flask app.py]
    F --> P[Preprocesado<br/>copia divergente KI-01]
    P --> M[Xception + cabeza densa]
    W -.load_weights.-> M
    M --> AG[Voto mayoritario]
    AG -->|% por especie + foto| U
  end
```

Componentes:

| Componente | Tecnología | Responsabilidad |
|---|---|---|
| Adquisición | `requests` + API Xeno-canto v2 | Buscar grabaciones por nombre científico, filtrar, descargar, registrar licencias |
| Preprocesado | librosa, noisereduce, pydub, matplotlib | Normalizar, re-muestrear, reducir ruido, trocear, mel → JPG, aumento |
| Entrenamiento | TensorFlow/Keras 3 en Kaggle (GPU) | Comparar arquitecturas, evaluar, exportar pesos |
| Servicio | Flask + Jinja, sesión por cookie | Subida, inferencia síncrona, presentación de resultados |
| Créditos | `.txt` en `static/` | Atribución CC de audios (Xeno-canto) y fotos (Wikimedia) |

## 3. Pipeline de datos (offline)

```mermaid
flowchart TD
  A[50 nombres científicos] --> B[GET /api/2/recordings?query=…]
  B --> C{Filtro<br/>q == A<br/>sin especies de fondo also<br/>licencia sin ND}
  C --> D[Muestreo aleatorio sin reemplazo<br/>125 por especie → 80/10/10<br/>⚠ sin semilla KI-20]
  D --> E[Descargar MP3 → WAV]
  E --> F["Centrar + normalizar [-1,1]<br/>resample → 16 kHz"]
  F --> G["noisereduce<br/>(cargado a 22.05 kHz)"]
  G --> H["librosa.effects.split<br/>top_db=10 · frame 8192 · hop 4096"]
  H --> I["Mel por fragmento<br/>n_fft 2048 · hop 512 · 128 mels → dB(ref=max)"]
  I --> J[specshow 32×32in → JPG]
  G --> K{¿train?}
  K -->|sí| L["Aumento: time-shift ≤3 s<br/>pitch +4 semitonos"] --> H
  G --> N["Mel del audio completo<br/>(usado en val/test)"]
```

Decisiones clave del TFG:

- **Split por grabación antes de trocear** (bien hecho): los fragmentos de una misma grabación no se reparten entre train y test, lo que evita la fuga de datos típica señalada en BirdCLEF.
- **Calidad A y sin especies de fondo**: etiquetas limpias, pero sesgo hacia grabaciones "de estudio" frente a audio real de campo.
- **Troceo por energía** (`top_db=10`): fragmentos de duración variable → imágenes con escala temporal distinta tras redimensionar a 255×255.
- **Aumento solo en train** (shift + pitch), duplica ×3 los datos de train.

Volumen: train **50 941** imágenes (troceadas + aumento), validación **508**, test **508** (audio completo, ~10 por especie).

### 3.1 Contrato train ↔ inferencia

| Paso | Entrenamiento (notebook) | Inferencia (app.py) | Issue |
|---|---|---|---|
| Carga inicial | `sr=None` (nativo) | 22 050 Hz | KI-02 |
| Centrado | `y - mean(y)` | — | KI-02 |
| Normalización | `util.normalize` | `util.normalize` | ✔ |
| Resample | → 16 kHz | → 16 kHz | ✔ |
| Reducción de ruido | a **22 050 Hz** (re-load) | a **16 000 Hz** | **KI-01** |
| Troceo y mel | a **22 050 Hz** | a **16 000 Hz** | **KI-01** |
| Render | specshow → JPG | specshow → JPG en memoria → JPG | KI-03 |
| Resize a 255×255 | bilinear | nearest | KI-03 |
| Unidad evaluada | val/test: audio completo | fragmentos + voto | **KI-04** |

> **Estado (#1):** la tabla describe la app *antes* de #1. Desde `aplicación_TFG_AlbaBird/preprocesado.py` las filas de carga a ruido/mel y resize coinciden con el entrenamiento (verificado con tests, ver skill `pipeline-audio`). Sigue abierta la fila «Unidad evaluada» (#8).

## 4. Modelo

Xception (ImageNet, `include_top=False`, entrada 255×255×3) → `Dropout(0.5)` → `Flatten` → `Dense(128, relu)` → `Dropout(0.5)` → `Dense(256, relu)` → `Dropout(0.5)` → `Dense(50, softmax)`.
`preprocess_input` de Xception va dentro del grafo. Adam lr=1e-3, `sparse_categorical_crossentropy`, batch 32.

Comparativa (test, división + aumento, memoria cap. 7):

| Modelo | Acc | F1 macro | Nota |
|---|---|---|---|
| CNN propia (6 conv) | 0.465 | 0.370 | salida sigmoid (KI-35) |
| VGG19 | 0.021 | 0.000 | no converge (KI-34) |
| Xception 110 capas congeladas | 0.691 | 0.646 | lo que hay en el notebook |
| **Xception todo descongelado** | **0.735** | **0.686** | desplegado; entrenamiento no versionado (KI-30) |
| Ensemble one-vs-all | 0.425* | 0.353* | *experimento con división sin aumento |

## 5. Clases (orden = índice de salida)

Orden alfabético por nombre científico (lo impone `image_dataset_from_directory`). Foto: `static/imagenes_especies/{índice+1}.jpg`.

| # | Científico | Común (app) | | # | Científico | Común (app) |
|---|---|---|---|---|---|---|
| 0 | Accipiter nisus | Gavilán común | | 25 | Lanius meridionalis | Alcaudón real (corregido, KI-15) |
| 1 | Aegithalos caudatus | Mito común | | 26 | Lullula arborea | Totovía (corregido, KI-15) |
| 2 | Alauda arvensis | Alondra común | | 27 | Luscinia megarhynchos | Ruiseñor común |
| 3 | Alectoris rufa | Perdiz roja | | 28 | Merops apiaster | Abejaruco europeo |
| 4 | Anas platyrhynchos | Ánade real | | 29 | Milvus migrans | Milano negro |
| 5 | Anthus pratensis | Bisbita común | | 30 | Muscicapa striata | Papamoscas gris |
| 6 | Apus apus | Vencejo común | | 31 | Oriolus oriolus | Oropéndola europea |
| 7 | Ardea cinerea | Garza real | | 32 | Parus major | Carbonero común |
| 8 | Asio otus | Búho chico | | 33 | Passer domesticus | Gorrión común |
| 9 | Buteo buteo | Busardo ratonero | | 34 | Pernis apivorus | Abejero europeo |
| 10 | Carduelis carduelis | Jilguero europeo | | 35 | Phoenicurus ochruros | Colirrojo tizón |
| 11 | Cettia cetti | Ruiseñor bastardo | | 36 | Phylloscopus collybita | Mosquitero común |
| 12 | Charadrius dubius | Chorlitejo chico | | 37 | Pica pica | Urraca común |
| 13 | Circus pygargus | Aguilucho cenizo | | 38 | Pluvialis apricaria | Chorlito dorado europeo |
| 14 | Columba livia | Paloma bravía | | 39 | Pyrrhocorax pyrrhocorax | Chova piquirroja |
| 15 | Corvus corax | Cuervo grande | | 40 | Regulus regulus | Reyezuelo sencillo |
| 16 | Cuculus canorus | Cuco común | | 41 | Saxicola rubicola | Tarabilla común |
| 17 | Cyanistes caeruleus | Herrerillo común | | 42 | Scolopax rusticola | Chocha perdiz |
| 18 | Delichon urbicum | Avión común | | 43 | Streptopelia turtur | Tórtola europea |
| 19 | Emberiza cirlus | Escribano soteño | | 44 | Sturnus vulgaris | Estornino pinto |
| 20 | Erithacus rubecula | Petirrojo europeo | | 45 | Tachymarptis melba | Vencejo real |
| 21 | Falco tinnunculus | Cernícalo vulgar | | 46 | Troglodytes troglodytes | Chochín común |
| 22 | Ficedula hypoleuca | Papamoscas cerrojillo | | 47 | Turdus merula | Mirlo común |
| 23 | Galerida cristata | Cogujada común | | 48 | Upupa epops | Abubilla europea |
| 24 | Hirundo rustica | Golondrina común | | 49 | Vanellus vanellus | Avefría europea |

## 6. Aplicación web (as-is)

> **Estado (#5):** el diagrama siguiente es el original. Ahora `/upload` valida y lanza un trabajo en segundo plano (hilo, de uno en uno), `/loading` consulta `/estado` y `/result` muestra el top 3 con foto y crédito; la interfaz es `base.html` + CSS/JS propios sobre un fondo ilustrado de parque de ciudad (de día; al atardecer con el tema oscuro), generado por `tools/generar_parque.py`. El despliegue previsto es un Space de Hugging Face (Gradio + ZeroGPU): ver `docs/DESPLIEGUE.md`.

```mermaid
sequenceDiagram
  actor U as Usuario
  participant F as Flask
  participant FS as static/
  participant M as Modelo (global)
  U->>F: GET /
  F-->>U: upload.html
  U->>F: POST /upload (multipart file)
  F->>FS: guardar uploads/<filename> ⚠ KI-07
  F-->>U: 302 → /loading (session.filepath)
  U->>F: GET /loading
  F-->>U: loading.html (redirige a los 200 ms)
  U->>F: GET /result
  F->>F: process_audio (librosa, noisereduce)
  F->>FS: results/image_<uuid>_<i>.jpg (nunca se borran)
  loop por fragmento ⚠ KI-09
    F->>M: predict(1×255×255×3)
  end
  F->>F: voto mayoritario → % por especie
  F-->>U: result.html (carrusel Swiper: foto + texto)
```

Rutas: `GET /` · `POST /upload` · `GET /loading` · `GET /result`. Estado en la cookie de sesión: `filepath`, `conclusion`, `img_paths`.
Arranque: `cd aplicación_TFG_AlbaBird && python app.py` (puerto 5001). Sin tests, sin config externa.

## 7. Arquitectura objetivo (propuesta para la reformulación)

Principios: **un único preprocesado** compartido, **artefacto de modelo autodescrito**, evaluación **igual que producción**, servicio sin estado.

```text
albabird/
  config.py          # parámetros de audio/modelo (dataclass), leídos de YAML/env
  audio.py           # load → normalize → resample → denoise → segment → features  (ÚNICO)
  features.py        # mel → tensor (sin matplotlib); versión del preprocesado
  data/xenocanto.py  # cliente API v3 (clave en XC_API_KEY), paginación, reintentos, caché
  data/build.py      # CLI: descarga + split por grabación (rng con semilla) + manifest.csv
  train.py           # CLI: entrena desde manifest; guarda modelo + class_names.json + config
  evaluate.py        # métricas a nivel de fragmento Y de grabación (misma agregación que la app)
  inference.py       # Predictor: batch de fragmentos → media de probabilidades → top-k + umbral
web/
  app.py             # create_app(); carga Predictor una vez; validación de subida
  templates/ static/
tests/               # unitarios de audio.py (shapes, sr), predictor con audio de ejemplo, rutas Flask
notebooks/           # exploración; importan albabird.*, no redefinen funciones
artifacts/           # model.keras + class_names.json + preprocess.json (fuera de git o LFS)
```

```mermaid
flowchart LR
  subgraph Core["albabird (paquete)"]
    CFG[config] --> AU[audio.py] --> FE[features.py]
  end
  XC[(Xeno-canto v3)] --> BUILD[data/build.py] --> MAN[(manifest.csv<br/>split por grabación)]
  MAN --> TRAIN[train.py] --> ART[(artifacts/<br/>model + class_names + preprocess.json)]
  BUILD --> AU
  TRAIN --> FE
  ART --> EVAL[evaluate.py]
  ART --> PRED[inference.Predictor]
  PRED --> WEB[web/app.py]
  FE --> PRED
```

Cambios de mayor impacto, en orden:

1. **Paridad** (KI-01…04): extraer `audio.py` y usarlo en app y notebook. Primero replicar el pipeline viejo para no invalidar los pesos actuales; medir la precisión real a nivel de grabación con la cadena de la app.
2. **Agregación** (KI-05): media de probabilidades por grabación, top-3, umbral de confianza → "no concluyente".
3. **Servicio robusto** (KI-06…12): `create_app`, subida segura, predicción en batch, borrar temporales, config por entorno.
4. **Reproducibilidad** (KI-20, 21, 30): manifest versionado, semilla, script de entrenamiento del modelo final, `class_names.json` junto a los pesos.
5. **Mejora del modelo** (re-entrenar):
   - Ventanas fijas (p. ej. 3–5 s con solape) en vez de troceo por energía, como BirdNET (3 s) y BirdCLEF (5 s).
   - Features como tensor (log-mel directo, sin JPG), `fmin≈150 Hz`, `fmax` acorde al sr; SpecAugment/mixup.
   - Cabeza `GlobalAveragePooling2D` en vez de `Flatten`; EfficientNet-B0 como backbone ligero.
   - Línea base fuerte: **embeddings de BirdNET** (o modelos bioacústicos pre-entrenados) + clasificador lineal sobre las 50 clases.
   - Datos de campo y clase "ruido/otro" para robustez.

## 8. Decisiones registradas (ADR-lite)

| # | Decisión | Motivo (TFG) | Revisar |
|---|---|---|---|
| D1 | Audio → imagen + CNN ImageNet | Transfer learning con pocos datos | Features bioacústicos (BirdNET) suelen rendir más |
| D2 | Xeno-canto, calidad A, sin fondo, sin ND | Licencias reutilizables, etiquetas limpias | Migrar a API v3 |
| D3 | Troceo por energía `top_db=10` | Elimina silencios | Ventanas fijas con solape |
| D4 | Xception todo descongelado | Mejor val/test (0.725/0.735) | Medir a nivel de grabación |
| D5 | Flask monolítico, inferencia síncrona | Demo local para el TFG | Predictor + cola si se publica |

## 9. Referencias

- Anthropic — [Skill authoring best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices) (estructura de las skills de `.claude/skills/`).
- Xeno-canto — [API v2 (la usada)](https://www.xeno-canto.org/explore/api) · [API 2.0 article](https://www.xeno-canto.org/article/153) · cliente con notas sobre v3 y clave: [xenocanto-api (PyPI)](https://pypi.org/project/xenocanto-api/) · [suwo::query_xenocanto](https://docs.ropensci.org/suwo/reference/query_xenocanto.html).
- BirdNET — [birdnet.cornell.edu](https://birdnet.cornell.edu/) · [documentación de modelos](https://birdnet-team.github.io/birdnet/models.html) (48 kHz, ventanas de 3 s, dos mel de 96 bandas, backbone tipo EfficientNet).
- BirdCLEF — working notes (CEUR) con configuraciones log-mel típicas (≈32 kHz, n_fft 2048, hop 512, 128 mels), agregación de ventanas y selección de ventanas en grabaciones largas: [Vol-3497 paper-175](https://ceur-ws.org/Vol-3497/paper-175.pdf), [Vol-3740 paper-193](https://ceur-ws.org/Vol-3740/paper-193.pdf), [Vol-3740 paper-211](https://ceur-ws.org/Vol-3740/paper-211.pdf). Parámetros orientativos: comprobar en cada paper.
- Riesgo de fuga al separar por clip en vez de por grabación: señalado en la literatura BirdCLEF y en guías de Kaggle (p. ej. [slides BirdCLEF 2026](https://www.lamsade.dauphine.fr/~ebenhamou/Becoming_a_Kaggle_Master/static/slides/Birdclef_2026.pdf)).
- Memoria del TFG: `Trabajo_TFG_Javier_Senabre.pdf` (ver skill `consultar-memoria`).
