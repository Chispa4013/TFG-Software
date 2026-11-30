"""Genera las ilustraciones de fondo de la web: un parque de ciudad de día y al atardecer.

Uso (desde la raíz del repo):  python tools/generar_parque.py
Escribe aplicación_TFG_AlbaBird/static/img/parque-dia.svg y parque-noche.svg. La semilla es fija, así que
el resultado es siempre el mismo. Solo usa la biblioteca estándar.
"""
import math
import random
from pathlib import Path

DESTINO = Path(__file__).resolve().parent.parent / "aplicación_TFG_AlbaBird" / "static" / "img"
W, H, HORIZONTE = 1600, 900, 540

PALETAS = {
    "dia": dict(cielo1="#5aaee6", cielo2="#aedaf7", cielo3="#fff0cf", sol="#fff6d2", halo="#fff1b8", nube="#ffffff", nube_op=0.92,
                edificio="#a7bfd8", edificio_op=0.8, ventana="#ffe9a0", ventana_op=0, lejos="#79a876",
                copa0="#3b8544", copa1="#54a554", copa2="#86ca69", cesped1="#a6da78", cesped2="#7cc161", cesped3="#62ab4e",
                sendero="#ecdfc3", borde="#cfbf9d", tronco="#72492b", tronco2="#52341e", madera="#8c5b36", agua="#82c2e8",
                agua_luz="#dcf1fb", ave="#27324d", sombra="#1d4a2a", sombra_op=0.22, estrella_op=0, farola_op=0,
                flores=["#f7a8c4", "#ffd84a", "#ffffff", "#c9a7f0"], seto="#2f7a3c"),
    "noche": dict(cielo1="#070b25", cielo2="#1a2760", cielo3="#8a6a96", sol="#f3f0df", halo="#9fb0ff", nube="#9aa3d8", nube_op=0.16,
                  edificio="#171d40", edificio_op=0.95, ventana="#ffd978", ventana_op=0.9, lejos="#1b3638",
                  copa0="#0d2528", copa1="#15393a", copa2="#235447", cesped1="#1d4a3a", cesped2="#153b30", cesped3="#0f2e26",
                  sendero="#4b4a66", borde="#38374f", tronco="#2c1e19", tronco2="#1b130f", madera="#3e2b23", agua="#1a3a66",
                  agua_luz="#4c79ab", ave="#d3daf7", sombra="#000000", sombra_op=0.35, estrella_op=1, farola_op=1,
                  flores=["#a56b85", "#a89147", "#b8bdd0", "#7c68a8"], seto="#12332b"),
}


def generar(nombre, p):
    r = random.Random(1069)
    o = []
    add = o.append

    def circ(cx, cy, rad, fill, op=1.0):
        add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{fill}"' + (f' opacity="{op}"' if op != 1 else "") + "/>")

    def copa(cx, cy, rad, ancho=1.0):
        """Copa de árbol con luz desde arriba a la derecha: masa oscura, masa media desplazada y brillos."""
        puntos = [(r.uniform(-0.55, 0.55) * rad * ancho, r.uniform(-0.45, 0.4) * rad) for _ in range(9)]
        for color, dx, dy, escala, n in ((p["copa0"], 0, 0, 0.62, 9), (p["copa1"], 0.07, -0.09, 0.55, 8), (p["copa2"], 0.16, -0.2, 0.34, 5)):
            for x, y in puntos[:n]:
                circ(cx + x + dx * rad, cy + y + dy * rad, rad * escala * r.uniform(0.85, 1.15), color)

    def arbol(x, base, alto, rad, ancho=1.0):
        add(f'<ellipse cx="{x + rad * 0.25:.0f}" cy="{base}" rx="{rad * 0.9:.0f}" ry="{rad * 0.14:.0f}" fill="{p["sombra"]}" opacity="{p["sombra_op"]}"/>')
        g = max(4, rad * 0.07)
        add(f'<path d="M{x - g * 1.6:.1f} {base} Q{x - g * 0.4:.1f} {base - alto * 0.5:.1f} {x - g:.1f} {base - alto:.1f} L{x + g:.1f} {base - alto:.1f} '
            f'Q{x + g * 0.6:.1f} {base - alto * 0.5:.1f} {x + g * 1.6:.1f} {base}Z" fill="{p["tronco"]}"/>')
        add(f'<path d="M{x + g * 0.3:.1f} {base} Q{x + g * 0.5:.1f} {base - alto * 0.5:.1f} {x + g * 0.4:.1f} {base - alto:.1f} L{x + g:.1f} {base - alto:.1f} '
            f'Q{x + g * 0.6:.1f} {base - alto * 0.5:.1f} {x + g * 1.6:.1f} {base}Z" fill="{p["tronco2"]}"/>')
        copa(x, base - alto - rad * 0.35, rad, ancho)

    def nube(x, y, s):
        for dx, dy, rx, ry in ((0, 0, 70, 22), (-45, 7, 45, 16), (52, 8, 50, 17), (14, -14, 40, 20)):
            add(f'<ellipse cx="{x + dx * s:.0f}" cy="{y + dy * s:.0f}" rx="{rx * s:.0f}" ry="{ry * s:.0f}" fill="{p["nube"]}" opacity="{p["nube_op"]}"/>')

    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMax slice">')
    add('<defs>'
        f'<linearGradient id="cielo" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="{HORIZONTE + 30}">'
        f'<stop offset="0" stop-color="{p["cielo1"]}"/><stop offset=".6" stop-color="{p["cielo2"]}"/><stop offset="1" stop-color="{p["cielo3"]}"/></linearGradient>'
        f'<radialGradient id="halo"><stop offset="0" stop-color="{p["halo"]}" stop-opacity=".8"/><stop offset="1" stop-color="{p["halo"]}" stop-opacity="0"/></radialGradient>'
        f'<linearGradient id="cesped" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{p["cesped1"]}"/><stop offset="1" stop-color="{p["cesped2"]}"/></linearGradient>'
        f'<linearGradient id="agua" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{p["agua_luz"]}"/><stop offset="1" stop-color="{p["agua"]}"/></linearGradient>'
        '<radialGradient id="farola"><stop offset="0" stop-color="#ffe49a" stop-opacity=".85"/><stop offset="1" stop-color="#ffe49a" stop-opacity="0"/></radialGradient>'
        '</defs>')
    add(f'<rect width="{W}" height="{H}" fill="url(#cielo)"/>')

    # astros, estrellas y nubes
    for _ in range(70):
        circ(r.uniform(0, W), r.uniform(0, 330), r.uniform(0.8, 1.8), "#ffffff", round(r.uniform(0.35, 0.9) * p["estrella_op"], 2)) if p["estrella_op"] else r.random()
    sx, sy = (1230, 215) if p["estrella_op"] else (1250, 290)
    circ(sx, sy, 240, "url(#halo)")
    circ(sx, sy, 34 if p["estrella_op"] else 40, p["sol"])
    for x, y, s in ((480, 48, 0.8), (1010, 150, 1.0), (1390, 92, 0.9), (400, 330, 1.0), (880, 345, 0.9)):  # nada detrás del texto de cabecera
        nube(x, y, s)
    for x, y, s in ((1060, 235, 1.0), (1112, 212, 0.8), (1172, 246, 0.7)):  # aves en vuelo, a la derecha del texto
        add(f'<path d="M{x - 14 * s:.0f} {y} Q{x - 7 * s:.0f} {y - 9 * s:.0f} {x} {y} Q{x + 7 * s:.0f} {y - 9 * s:.0f} {x + 14 * s:.0f} {y}" fill="none" stroke="{p["ave"]}" stroke-width="{2.4 * s:.1f}" stroke-linecap="round"/>')

    # silueta de ciudad: edificios, una torre de iglesia y un bloque alto
    x = 250
    while x < 1350:
        w, h = r.uniform(28, 64), r.uniform(26, 105)
        add(f'<rect x="{x:.0f}" y="{HORIZONTE + 14 - h:.0f}" width="{w:.0f}" height="{h:.0f}" fill="{p["edificio"]}" opacity="{p["edificio_op"]}"/>')
        for _ in range(int(h * w / 420)):
            add(f'<rect x="{x + r.uniform(4, w - 8):.0f}" y="{HORIZONTE + 14 - h + r.uniform(5, h - 12):.0f}" width="4" height="5" fill="{p["ventana"]}" opacity="{p["ventana_op"]}"/>')
        x += w + r.uniform(2, 12)
    add(f'<rect x="1040" y="{HORIZONTE - 112}" width="30" height="126" fill="{p["edificio"]}" opacity="{p["edificio_op"]}"/>'
        f'<path d="M1034 {HORIZONTE - 112} L1055 {HORIZONTE - 160} L1076 {HORIZONTE - 112}Z" fill="{p["edificio"]}" opacity="{p["edificio_op"]}"/>')
    add(f'<rect x="560" y="{HORIZONTE - 150}" width="46" height="170" fill="{p["edificio"]}" opacity="{p["edificio_op"]}"/>')

    # arbolado lejano
    x = -40
    while x < W + 60:
        rad = r.uniform(34, 56)
        circ(x, HORIZONTE + 6 + r.uniform(-8, 8), rad, p["lejos"])
        circ(x + rad * 0.2, HORIZONTE - 6 + r.uniform(-6, 6), rad * 0.7, p["copa1"], 0.55)
        x += rad * 0.95
    # césped en tres planos
    add(f'<path d="M0 {HORIZONTE + 12} Q400 {HORIZONTE - 14} 800 {HORIZONTE + 8} T1600 {HORIZONTE - 2} L1600 {H} L0 {H}Z" fill="url(#cesped)"/>')
    add(f'<path d="M0 640 Q260 585 600 650 L500 {H} L0 {H}Z" fill="{p["cesped2"]}"/>')
    add(f'<path d="M1600 615 Q1270 575 960 665 L1090 {H} L1600 {H}Z" fill="{p["cesped3"]}"/>')

    # estanque con reflejo
    add(f'<ellipse cx="330" cy="700" rx="170" ry="38" fill="{p["borde"]}" opacity=".5"/><ellipse cx="330" cy="698" rx="160" ry="32" fill="url(#agua)"/>'
        f'<ellipse cx="365" cy="692" rx="70" ry="7" fill="#ffffff" opacity=".35"/>')

    # sendero sinuoso hacia el fondo
    add(f'<path d="M788 {HORIZONTE + 6} C776 600 706 640 650 700 S520 820 462 {H} L1138 {H} C1030 830 950 760 912 706 S836 600 818 {HORIZONTE + 6}Z" fill="{p["sendero"]}"/>')
    add(f'<path d="M788 {HORIZONTE + 6} C776 600 706 640 650 700 S520 820 462 {H}" fill="none" stroke="{p["borde"]}" stroke-width="5"/>')
    add(f'<path d="M818 {HORIZONTE + 6} C836 600 912 706 912 706 S1030 830 1138 {H}" fill="none" stroke="{p["borde"]}" stroke-width="5"/>')

    # flores y matas de hierba en el césped, fuera del sendero
    colocadas = 0
    while colocadas < 90:
        y = r.uniform(HORIZONTE + 40, H - 8)
        x = r.uniform(0, W)
        izq, der = 790 - (y - HORIZONTE) * 0.9, 815 + (y - HORIZONTE) * 0.9
        if izq - 14 < x < der + 14 or (150 < x < 500 and 664 < y < 736):
            continue
        k = 2 + (y - HORIZONTE) / 120
        circ(x, y, k, r.choice(p["flores"]))
        colocadas += 1
    for _ in range(60):
        y = r.uniform(HORIZONTE + 60, H - 4)
        x = r.uniform(0, W)
        if 790 - (y - HORIZONTE) * 0.9 - 14 < x < 815 + (y - HORIZONTE) * 0.9 + 14:
            continue
        s = 5 + (y - HORIZONTE) / 40
        add(f'<path d="M{x - s:.0f} {y:.0f} L{x - s * 0.4:.0f} {y - s * 2:.0f} L{x:.0f} {y:.0f} L{x + s * 0.5:.0f} {y - s * 2.4:.0f} L{x + s:.0f} {y:.0f}Z" fill="{p["cesped3"]}" opacity=".85"/>')

    # árboles medianos, banco y farola
    for x, base, alto, rad in ((95, 690, 70, 64), (470, 640, 50, 52), (1215, 650, 60, 58), (1330, 690, 78, 72)):
        arbol(x, base, alto, rad)
    bx, by = 1030, 770  # banco
    add(f'<ellipse cx="{bx}" cy="{by + 14}" rx="70" ry="9" fill="{p["sombra"]}" opacity="{p["sombra_op"]}"/>'
        f'<rect x="{bx - 56}" y="{by - 26}" width="112" height="9" rx="2" fill="{p["madera"]}"/><rect x="{bx - 56}" y="{by - 12}" width="112" height="10" rx="2" fill="{p["madera"]}"/>'
        f'<rect x="{bx - 50}" y="{by - 2}" width="7" height="18" fill="{p["tronco2"]}"/><rect x="{bx + 43}" y="{by - 2}" width="7" height="18" fill="{p["tronco2"]}"/>'
        f'<rect x="{bx - 58}" y="{by - 40}" width="116" height="7" rx="2" fill="{p["madera"]}"/><rect x="{bx - 50}" y="{by - 40}" width="6" height="40" fill="{p["tronco2"]}"/><rect x="{bx + 44}" y="{by - 40}" width="6" height="40" fill="{p["tronco2"]}"/>')
    lx, ly = 1180, 720  # farola
    add(f'<circle cx="{lx}" cy="{ly - 150}" r="130" fill="url(#farola)" opacity="{p["farola_op"]}"/>'
        f'<rect x="{lx - 3}" y="{ly - 150}" width="6" height="150" fill="{p["tronco2"]}"/><rect x="{lx - 9}" y="{ly - 6}" width="18" height="6" fill="{p["tronco2"]}"/>'
        f'<rect x="{lx - 10}" y="{ly - 170}" width="20" height="22" rx="4" fill="#fff3c8"/><path d="M{lx - 14} {ly - 170} L{lx} {ly - 184} L{lx + 14} {ly - 170}Z" fill="{p["tronco2"]}"/>')

    # grandes árboles de los lados; el de la derecha tiene una rama con dos pájaros
    arbol(70, H + 20, 330, 150, 1.05)
    add(f'<path d="M1500 {H + 20} Q1492 600 1500 440 L1522 440 Q1520 600 1534 {H + 20}Z" fill="{p["tronco"]}"/>'
        f'<path d="M1514 {H + 20} Q1512 600 1516 440 L1522 440 Q1520 600 1534 {H + 20}Z" fill="{p["tronco2"]}"/>'
        f'<path d="M1506 560 Q1420 548 1296 524 L1298 532 Q1420 566 1508 584Z" fill="{p["tronco"]}"/>')
    copa(1510, 350, 210, 1.05)
    for px, azul in ((1338, True), (1372, False)):  # un herrerillo y un gorrión sobre la rama
        py = 523 if px == 1338 else 529
        cuerpo, vientre = ("#4a78c8", "#f1d541") if azul else ("#8a6a4a", "#d8c8a8")
        add(f'<path d="M{px - 16} {py - 2} L{px - 28} {py + 4} L{px - 14} {py + 5}Z" fill="{cuerpo}"/>'
            f'<ellipse cx="{px}" cy="{py - 8}" rx="15" ry="10" fill="{cuerpo}"/><ellipse cx="{px + 2}" cy="{py - 5}" rx="10" ry="6" fill="{vientre}"/>'
            f'<circle cx="{px + 11}" cy="{py - 17}" r="7" fill="{cuerpo}"/><circle cx="{px + 13}" cy="{py - 18}" r="1.4" fill="#10131f"/>'
            f'<path d="M{px + 17} {py - 17} L{px + 23} {py - 15} L{px + 17} {py - 14}Z" fill="#e2a23a"/>')
    # setos del primer plano
    for x, y, rad in ((-20, H - 10, 90), (140, H + 20, 80), (1480, H + 5, 95), (1640, H - 20, 100), (1320, H + 30, 70)):
        circ(x, y, rad, p["seto"])
        circ(x + rad * 0.15, y - rad * 0.18, rad * 0.7, p["copa0"])
    add("</svg>")
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    DESTINO.mkdir(parents=True, exist_ok=True)
    for nombre, paleta in (("dia", PALETAS["dia"]), ("noche", PALETAS["noche"])):
        ruta = DESTINO / f"parque-{nombre}.svg"
        ruta.write_text(generar(nombre, paleta), encoding="utf-8", newline="\n")
        print(ruta.name, ruta.stat().st_size // 1024, "KB")
