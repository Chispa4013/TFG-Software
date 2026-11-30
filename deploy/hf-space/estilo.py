"""Aspecto del Space de AlbaBird: el parque de ciudad de la web Flask, con tarjetas claras encima.

Todo viaja con el Space (fondos y logotipos incrustados en el CSS y el HTML), así que visitarlo no contacta
con terceros. Claro y oscuro: el oscuro es el mismo parque al atardecer (botón de la cabecera).
"""
from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import gradio as gr

RAIZ = Path(__file__).resolve().parent / "albabird"
ESTATICOS = RAIZ / "static"
GITHUB = "https://github.com/Chispa4013/TFG-Software"
CREDITOS_AUDIOS = f"{GITHUB}/blob/dev/aplicaci%C3%B3n_TFG_AlbaBird/static/datos/Reconocimiento_pruebas_finales.txt"
CREDITOS_FOTOS = f"{GITHUB}/blob/dev/aplicaci%C3%B3n_TFG_AlbaBird/static/imagenes_especies/Reconocimiento_fotos.txt"

TEMA = gr.themes.Base(
    primary_hue=gr.themes.colors.emerald,
    neutral_hue=gr.themes.colors.stone,
    radius_size=gr.themes.sizes.radius_md,
    font=[gr.themes.Font(f) for f in ("system-ui", "Segoe UI", "Roboto", "sans-serif")],
).set(
    body_background_fill="transparent", body_background_fill_dark="transparent",
    button_primary_background_fill="#1f4d3a", button_primary_background_fill_dark="#9fe0c2",
    button_primary_background_fill_hover="#0b7d6f", button_primary_background_fill_hover_dark="#4fd8bd",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#08140f",
)


@lru_cache(maxsize=None)
def datos_uri(ruta: str, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(Path(ruta).read_bytes()).decode()


def _uri_fondo(nombre: str) -> str:
    return datos_uri(str(ESTATICOS / "img" / nombre), "image/svg+xml")


_CSS = """
:root { --fondo:#bfe3f7; --superficie:#ffffff; --tinta:#0b1a2e; --suave:#46546b; --linea:#d6e0d8; --primario:#1f4d3a;
        --acento:#0b7d6f; --pista:#e2eadf; --aviso-fondo:#fff2dd; --aviso-tinta:#8a4300; }
.dark { --fondo:#0a0d25; --superficie:#131730; --tinta:#eef0fb; --suave:#a4acc9; --linea:#2b3258; --primario:#9fe0c2;
        --acento:#4fd8bd; --pista:#262c50; --aviso-fondo:#33260f; --aviso-tinta:#ffc27a; }
body, .gradio-container, .gradio-container .main, .gradio-container .wrap { background: transparent !important; }
#parque { position: fixed; inset: 0; z-index: -1; background: var(--fondo) url("__DIA__") center bottom / cover no-repeat; }
.dark #parque { background-image: url("__NOCHE__"); }
.gradio-container { max-width: 1100px !important; width: 100% !important; margin-left: auto !important; margin-right: auto !important;
  color: var(--tinta); font-size: 16px; }
.gradio-container footer { display: none !important; }
.sin-caja, .sin-caja > .block { background: transparent !important; border: none !important; box-shadow: none !important; }
.gradio-container .block:not(.sin-caja):not(.hide-container) { background: color-mix(in srgb, var(--superficie) 93%, transparent) !important;
  border: 1px solid var(--linea) !important; border-radius: 16px !important; backdrop-filter: blur(10px); }
.cab { display: flex; align-items: center; justify-content: space-between; padding: 6px 0; }
.marca { display: inline-flex; align-items: center; gap: 10px; color: var(--tinta); font-weight: 800; font-size: 19px; text-decoration: none; }
.marca svg { width: 28px; height: 28px; color: var(--acento); }
.tema { background: color-mix(in srgb, var(--superficie) 78%, transparent); color: var(--tinta); border: 1px solid var(--linea);
  border-radius: 999px; min-height: 44px; padding: 0 16px; font: inherit; font-size: 14px; cursor: pointer; }
.hero { max-width: 40rem; padding: clamp(10px, 3vw, 36px) 0 6px; }
.hero h1 { font-size: clamp(30px, 4.4vw, 48px); line-height: 1.1; letter-spacing: -.02em; font-weight: 800; margin: 0; color: var(--tinta); }
.hero p { font-size: 18px; margin: 14px 0 0; color: var(--tinta); }
.gradio-container .primary { min-height: 48px; font-weight: 700; }
.tarjeta, .panel, .gracias, .pie, .resultado { background: color-mix(in srgb, var(--superficie) 93%, transparent); border: 1px solid var(--linea);
  border-radius: 16px; padding: clamp(16px, 3vw, 26px); color: var(--tinta); backdrop-filter: blur(10px); }
.resultado { margin-bottom: 20px; }
.cols { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 20px; margin-bottom: 20px; }
.cols > .panel { margin: 0; }
.panel h2 { font-size: clamp(22px, 2.6vw, 28px); margin: 0 0 8px; }
.panel p { margin: 0 0 10px; color: var(--tinta); }
.pasos { list-style: none; margin: 12px 0 0; padding: 0; display: grid; gap: 14px; }
.pasos li { display: grid; grid-template-columns: 2.2em minmax(0, 1fr); gap: 12px; align-items: start; }
.pasos b { display: grid; place-items: center; width: 2.2em; height: 2.2em; border-radius: 50%; background: var(--pista); color: var(--primario); }
.panel details { border-top: 1px solid var(--linea); padding-top: 12px; margin-top: 12px; }
.panel summary { cursor: pointer; font-weight: 700; }
.especies { columns: 2; list-style: none; padding: 0; margin: 10px 0 0; font-size: 15px; }
.especies li { break-inside: avoid; padding: 2px 0; } .especies i { color: var(--suave); }
.gracias { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin-bottom: 20px; }
.gracias figure { margin: 0; text-align: center; font-size: 14px; color: var(--suave); }
.gracias .logo { background: #fff; border: 1px solid var(--linea); border-radius: 12px; height: 96px; display: grid; place-items: center; padding: 12px; margin-bottom: 8px; }
.gracias .logo { overflow: hidden; }
.gracias .logo img { max-height: 68px !important; max-width: 100% !important; width: auto !important; height: auto !important; object-fit: contain; }
.aviso { background: var(--aviso-fondo); color: var(--aviso-tinta); border-radius: 12px; padding: 12px 16px; font-weight: 600; margin-bottom: 14px; }
.principal { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 6fr); gap: 24px; align-items: center; }
.principal .foto { aspect-ratio: 4/3; width: 100%; object-fit: cover; border-radius: 12px; }
.etiqueta { color: var(--acento); font-weight: 800; font-size: 14px; margin-bottom: 6px; }
.resultado h2 { font-size: clamp(22px, 2.6vw, 28px); margin: 0; color: var(--tinta); }
.cientifico { font-style: italic; color: var(--suave); font-size: 18px; margin: 6px 0 16px; }
.medida { display: grid; grid-template-columns: minmax(0, 1fr) 4.2em; gap: 12px; align-items: center; }
.medida .barra { height: 14px; background: var(--pista); border-radius: 999px; overflow: hidden; }
.medida .barra span { display: block; height: 100%; background: var(--acento); border-radius: inherit; }
.medida strong { font-size: 22px; text-align: right; white-space: nowrap; color: var(--tinta); }
.credito { color: var(--suave); font-size: 12.5px; margin: 14px 0 0; overflow-wrap: anywhere; }
.credito a, .pie a, .nota a { color: var(--primario); }
.otras { list-style: none; margin: 8px 0 0; padding: 0; }
.otras li { display: grid; grid-template-columns: 84px minmax(0, 1fr); gap: 16px; align-items: center; padding: 12px 0; border-top: 1px solid var(--linea); }
.otras img { width: 84px; height: 64px; object-fit: cover; border-radius: 8px; }
.otras .medida .barra span { background: var(--primario); } .otras .medida strong { font-size: 17px; }
.otras .nombre { font-weight: 700; margin: 0 0 6px; color: var(--tinta); } .otras .nombre i { display: block; font-weight: 400; color: var(--suave); font-size: 14px; }
.nota { color: var(--suave); font-size: 14px; margin: 12px 0 0; }
.pie { color: var(--suave); font-size: 14px; } .pie p { margin: 0 0 6px; }
/* En un Space, Gradio aplica sus propios estilos con más prioridad: se refuerzan los que importan */
.gradio-container .hero h1 { font-size: clamp(30px, 4.4vw, 48px) !important; line-height: 1.1 !important; font-weight: 800 !important;
  letter-spacing: -.02em !important; margin: 0 !important; color: var(--tinta) !important; }
.gradio-container .hero p { font-size: 18px !important; margin: 14px 0 0 !important; color: var(--tinta) !important; }
.gradio-container a.marca { color: var(--tinta) !important; text-decoration: none !important; font-weight: 800 !important; }
.gradio-container button.tema { background: color-mix(in srgb, var(--superficie) 78%, transparent) !important; color: var(--tinta) !important;
  border: 1px solid var(--linea) !important; border-radius: 999px !important; padding: 0 16px !important; min-height: 44px !important; font-size: 14px !important; }
.gradio-container .panel h2 { font-size: clamp(22px, 2.6vw, 28px) !important; font-weight: 750 !important; margin: 0 0 8px !important; color: var(--tinta) !important; }
.gradio-container .resultado h2 { font-size: clamp(22px, 2.6vw, 28px) !important; font-weight: 750 !important; margin: 0 !important; color: var(--tinta) !important; }
.gradio-container .resultado h3 { font-size: 18px !important; font-weight: 700 !important; }
.gradio-container .etiqueta { color: var(--acento) !important; font-weight: 800 !important; }
.gradio-container .cientifico { font-style: italic !important; font-size: 18px !important; margin: 6px 0 16px !important; color: var(--suave) !important; }
.gradio-container .medida strong { font-size: 22px !important; color: var(--tinta) !important; }
.gradio-container .otras .medida strong { font-size: 17px !important; }
.gradio-container .pie a, .gradio-container .credito a, .gradio-container .nota a { color: var(--primario) !important; }
@media (max-width: 820px) { .principal, .cols { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 560px) { .especies { columns: 1; } .gracias { grid-template-columns: minmax(0, 1fr); } .gracias .logo { height: 92px; }
  .otras li { grid-template-columns: 64px minmax(0, 1fr); gap: 12px; } .otras img { width: 64px; height: 52px; } }
"""

HEAD = """<script>
(function () {
  function guardado() { try { return localStorage.getItem('tema'); } catch (e) { return null; } }
  function aplicar() {
    var t = guardado();
    var oscuro = t ? t === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
    document.body.classList.toggle('dark', oscuro);
  }
  document.addEventListener('DOMContentLoaded', aplicar);
  document.addEventListener('click', function (e) {
    if (!e.target.closest('#tema-btn')) return;
    var oscuro = document.body.classList.toggle('dark');
    try { localStorage.setItem('tema', oscuro ? 'dark' : 'light'); } catch (x) { /* solo dura esta visita */ }
  });
})();
</script>"""


def css() -> str:
    return _CSS.replace("__DIA__", _uri_fondo("parque-dia.svg")).replace("__NOCHE__", _uri_fondo("parque-noche.svg"))


def fondo_html() -> str:
    return '<div id="parque"></div>'


def cabecera_html() -> str:
    return ('<header class="cab"><a class="marca" href="#" aria-label="AlbaBird">'
            '<svg viewBox="0 0 28 28" aria-hidden="true"><g fill="currentColor"><rect x="2" y="12" width="3" height="8" rx="1.5"/>'
            '<rect x="7" y="6" width="3" height="16" rx="1.5"/><rect x="12" y="10" width="3" height="12" rx="1.5"/>'
            '<rect x="17" y="3" width="3" height="20" rx="1.5"/><rect x="22" y="9" width="3" height="10" rx="1.5"/></g></svg>AlbaBird</a>'
            '<button class="tema" id="tema-btn" type="button" aria-label="Cambiar entre tema claro y oscuro">Tema claro / oscuro</button></header>')


def hero_html() -> str:
    return ('<div class="hero"><h1>¿Qué ave está cantando?</h1><p>Sube una grabación y una red neuronal te dice a cuál de las 50 '
            'especies ibéricas que conoce se parece más.</p></div>')


def info_html(especies: list[tuple[str, str]], max_mb: int, max_duracion: int) -> str:
    lista = "".join(f"<li>{html.escape(c)} <i>{html.escape(s)}</i></li>" for c, s in especies)
    logos = "".join(
        f'<figure><div class="logo"><img src="{datos_uri(str(ESTATICOS / "Agradecimientos" / fichero), mime)}" alt="{html.escape(alt)}"></div>{html.escape(texto)}</figure>'
        for fichero, mime, alt, texto in (
            ("Esii.jfif", "image/jpeg", "Escuela Superior de Ingeniería Informática de Albacete", "Especial gracias a la Escuela Superior de Informática de Albacete"),
            ("SAO.jfif", "image/jpeg", "Sociedad Albacetense de Ornitología", "Especial gracias a la Sociedad Albacetense de Ornitología"),
            ("Xeno-canto.png", "image/png", "Xeno-canto", "Especial gracias a Xeno-canto")))
    return f"""
<div class="cols"><div class="panel"><h2>Cómo funciona</h2><ol class="pasos">
<li><b>1</b><span><strong>Sube la grabación.</strong> Funciona mejor si el ave se oye con claridad y hay poco ruido de fondo. Máximo {max_mb} MB y {max_duracion} segundos.</span></li>
<li><b>2</b><span><strong>Se limpia y se trocea.</strong> Cada fragmento con canto se convierte en un espectrograma, la imagen de sus frecuencias.</span></li>
<li><b>3</b><span><strong>La red neuronal opina.</strong> Se promedian sus respuestas y verás las tres especies más probables.</span></li></ol></div>
<div class="panel"><h2>Qué especies reconoce</h2><p>Cincuenta aves comunes de la península ibérica. Si el canto es de otra especie, el resultado no será fiable.</p>
<details><summary>Ver las {len(especies)} especies</summary><ul class="especies">{lista}</ul></details></div></div>
<div class="gracias">{logos}</div>"""


def pie_html() -> str:
    return (f'<div class="pie"><p><a href="{CREDITOS_FOTOS}" target="_blank" rel="noopener">Créditos de las fotografías</a> · '
            f'<a href="{CREDITOS_AUDIOS}" target="_blank" rel="noopener">Créditos de las grabaciones usadas para entrenar el modelo</a> · '
            f'<a href="{GITHUB}" target="_blank" rel="noopener">Código</a></p>'
            '<p>Página creada por Javier Senabre Urrea para el Trabajo Fin de Grado.</p></div>')


def _foto(ruta_relativa: str) -> str:
    return datos_uri(str(ESTATICOS / ruta_relativa), "image/jpeg")


def _medida(porcentaje: float) -> str:
    return (f'<div class="medida"><div class="barra" role="img" aria-label="Probabilidad {porcentaje:.0f} por ciento">'
            f'<span style="width:{porcentaje}%"></span></div><strong>{porcentaje:.0f} %</strong></div>')


def resultado_html(resultados: list[dict], aviso: str = "") -> str:
    partes = ['<div class="resultado">']
    if aviso:
        partes.append(f'<p class="aviso" role="status">{html.escape(aviso)}</p>')
    if resultados:
        r = resultados[0]
        credito = (f'<p class="credito">Foto: {html.escape(r["credito"])} · <a href="{html.escape(r["enlace"])}" target="_blank" rel="noopener">fuente</a></p>'
                   if r["credito"] else "")
        partes.append(f'<div class="principal"><img class="foto" src="{_foto(r["foto"])}" alt="{html.escape(r["comun"])} ({html.escape(r["cientifico"])})">'
                      f'<div><p class="etiqueta">Especie más probable</p><h2>{html.escape(r["comun"])}</h2>'
                      f'<p class="cientifico">{html.escape(r["cientifico"])}</p>{_medida(r["porcentaje"])}{credito}</div></div>')
        if len(resultados) > 1:
            filas = "".join(
                f'<li><img src="{_foto(o["foto"])}" alt="{html.escape(o["comun"])} ({html.escape(o["cientifico"])})">'
                f'<div><p class="nombre">{html.escape(o["comun"])} <i>{html.escape(o["cientifico"])}</i></p>{_medida(o["porcentaje"])}</div></li>'
                for o in resultados[1:])
            partes.append(f'<h3 style="margin:22px 0 0;color:var(--tinta)">Otras posibilidades</h3><ol class="otras">{filas}</ol>')
        partes.append('<p class="nota">Las probabilidades son la media de las respuestas del modelo sobre todos los cantos detectados. '
                      'Es una estimación, no una certeza.</p>')
    partes.append("</div>")
    return "".join(partes)
