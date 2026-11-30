"""Prueba un Space de AlbaBird con un navegador real: sube un audio, pulsa «Identificar ave» y captura el resultado.

Maneja Edge sin ventana con el protocolo de depuración (CDP). Necesita ``pip install websockets``.

    python deploy/hf-space/probar_navegador.py URL AUDIO CAPTURA.png [light|dark] [ancho] [alto]

URL: http://127.0.0.1:7860 (local) o https://<usuario>-albabird.hf.space. Imprime el tiempo hasta el resultado,
el peso y tamaño del título, el subrayado del logotipo, la especie, los márgenes laterales del contenido (deben ser
iguales si está centrado) y si hay desbordamiento horizontal. Con
páginas muy altas la captura puede tardar: usar alto 1100 en escritorio. Variable EDGE para otra ruta de Edge.
"""
import os
import base64, json, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
from websockets.sync.client import connect

url, audio, salida, tema = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
ancho, alto = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (1280, 1700)
EDGE = os.environ.get("EDGE", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
PUERTO = 9333
perfil = tempfile.mkdtemp()
edge = subprocess.Popen([EDGE, "--headless=new", "--disable-gpu", f"--remote-debugging-port={PUERTO}", f"--user-data-dir={perfil}",
                         f"--window-size={ancho},{alto}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(40):
        try:
            objetivos = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PUERTO}/json"))
            pagina = next(o for o in objetivos if o["type"] == "page")
            break
        except Exception:
            time.sleep(0.5)
    ws = connect(pagina["webSocketDebuggerUrl"], max_size=None, open_timeout=15)
    print("CDP conectado", flush=True)
    ident = [0]

    def cmd(metodo, **params):
        ident[0] += 1
        ws.send(json.dumps({"id": ident[0], "method": metodo, "params": params}))
        while True:
            m = json.loads(ws.recv(timeout=150))
            if m.get("id") == ident[0]:
                if "error" in m:
                    raise RuntimeError(f"{metodo}: {m['error']}")
                return m.get("result", {})

    def js(expr):
        r = cmd("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        return r.get("result", {}).get("value")

    cmd("Page.enable"); cmd("DOM.enable")
    cmd("Emulation.setDeviceMetricsOverride", width=ancho, height=alto, deviceScaleFactor=1, mobile=ancho < 600)
    cmd("Page.navigate", url=f"{url}/?__theme={tema}")
    for _ in range(120):
        if js("!!document.querySelector('input[type=file]') && !!document.querySelector('.hero h1')"):
            break
        time.sleep(0.5)
    else:
        raise SystemExit("la página no cargó")
    raiz = cmd("DOM.getDocument")["root"]["nodeId"]
    nodo = cmd("DOM.querySelector", nodeId=raiz, selector="input[type=file]")["nodeId"]
    print("CDP subiendo audio", flush=True)
    cmd("DOM.setFileInputFiles", files=[audio], nodeId=nodo)
    time.sleep(3)
    print("CDP pulsando el botón", flush=True)
    js("[...document.querySelectorAll('button')].find(b => b.textContent.includes('Identificar ave')).click()")
    t0 = time.time()
    for _ in range(240):
        if js("!!document.querySelector('#resultado .principal, #resultado .aviso')"):
            break
        time.sleep(0.5)
    else:
        print("CDP sin resultado; texto:", (js("document.body.innerText") or "")[:300])
    print(f"CDP resultado en {time.time() - t0:.1f} s | titulo h1:", js("getComputedStyle(document.querySelector('.hero h1')).fontWeight + ' ' + getComputedStyle(document.querySelector('.hero h1')).fontSize"),
          "| marca:", js("getComputedStyle(document.querySelector('a.marca')).textDecorationLine"),
          "| h2 resultado:", js("(document.querySelector('#resultado h2')||{}).textContent"))
    print("CDP márgenes izquierdo/derecho del contenido (px):", js("(() => { const r = document.querySelector('.gradio-container').getBoundingClientRect(); return Math.round(r.left) + ' / ' + Math.round(innerWidth - r.right); })()"), flush=True)
    js("document.querySelector('#resultado') && document.querySelector('#resultado').scrollIntoView({block:'start'})")
    time.sleep(1.5)
    ancho_pag = js("Math.max(document.documentElement.scrollWidth, window.innerWidth)")
    alto_pag = js("document.documentElement.scrollHeight")
    cmd("Emulation.setDeviceMetricsOverride", width=ancho, height=min(alto_pag, 2600), deviceScaleFactor=1, mobile=ancho < 600)
    time.sleep(1)
    Path(salida).write_bytes(base64.b64decode(cmd("Page.captureScreenshot", format="png")["data"]))
    print("CDP desborde horizontal:", ancho_pag > ancho, "| captura:", salida)
finally:
    edge.terminate()
    try:
        edge.wait(timeout=15)
    except subprocess.TimeoutExpired:
        edge.kill()
    shutil.rmtree(perfil, ignore_errors=True)  # el perfil temporal de Edge llega a pesar cientos de MB
