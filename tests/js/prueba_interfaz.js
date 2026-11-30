// Prueba de la lógica de los scripts de la interfaz con un DOM simulado (sin navegador ni dependencias).
// Ejecutar desde la raíz del repo: node tests/js/prueba_interfaz.js
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const JS = path.join(__dirname, '..', '..', 'aplicación_TFG_AlbaBird', 'static', 'js');
const esperar = async (n = 6) => { for (let i = 0; i < n; i++) await new Promise((r) => setImmediate(r)); };

function elemento(extra) {
    return Object.assign({
        dataset: {}, style: {}, hidden: false, textContent: '', attrs: {}, listeners: {}, disabled: false,
        setAttribute(k, v) { this.attrs[k] = v; },
        addEventListener(evento, f) { this.listeners[evento] = f; },
        classList: { clases: new Set(), add(c) { this.clases.add(c); }, remove(c) { this.clases.delete(c); } },
    }, extra);
}

function ejecutar(archivo, ids, extra = {}) {
    const ctx = {
        document: { getElementById: (id) => ids[id] || null, querySelector: () => null, documentElement: { dataset: {} } },
        window: { location: { href: '' }, matchMedia: () => ({ matches: false }), addEventListener() {}, devicePixelRatio: 1 },
        localStorage: { guardado: {}, setItem(k, v) { this.guardado[k] = v; } },
        pendientes: [],
        setTimeout: (f) => { ctx.pendientes.push(f); },
        ...extra,
    };
    vm.createContext(ctx);
    vm.runInContext(fs.readFileSync(path.join(JS, archivo), 'utf8'), ctx);
    return ctx;
}

const respuesta = (estado, datos) => Promise.resolve({ status: estado, json: () => Promise.resolve(datos) });

async function progreso() {
    const ids = { carga: elemento({ dataset: { estado: '/estado', resultado: '/result' } }), etapa: elemento(), relleno: elemento(),
                  barra: elemento(), fallo: elemento({ hidden: true }) };
    const guion = [() => respuesta(200, { estado: 'en_curso', etapa: 'Reduciendo el ruido', progreso: 0.15 }),
                   () => respuesta(200, { estado: 'listo', etapa: 'Terminado', progreso: 1 })];
    let llamadas = 0;
    const ctx = ejecutar('progreso.js', ids, { fetch: () => guion[llamadas++]() });
    await esperar();
    assert.strictEqual(ids.etapa.textContent, 'Reduciendo el ruido');
    assert.strictEqual(ids.relleno.style.width, '15%');
    assert.strictEqual(ids.barra.attrs['aria-valuenow'], 15);
    assert.strictEqual(ctx.window.location.href, '', 'no debe saltar al resultado antes de terminar');
    ctx.pendientes.shift()();
    await esperar();
    assert.strictEqual(ctx.window.location.href, '/result');

    const ctx404 = ejecutar('progreso.js', { carga: elemento({ dataset: { estado: '/estado', resultado: '/result' } }), etapa: elemento(),
        relleno: elemento(), barra: elemento(), fallo: elemento({ hidden: true }) }, { fetch: () => respuesta(404, {}) });
    await esperar();
    assert.strictEqual(ctx404.window.location.href, '/result', 'sin trabajo debe ir a /result');

    const idsFallo = { carga: elemento({ dataset: { estado: '/estado', resultado: '/result' } }), etapa: elemento(), relleno: elemento(),
                       barra: elemento(), fallo: elemento({ hidden: true }) };
    const ctxFallo = ejecutar('progreso.js', idsFallo, { fetch: () => Promise.reject(new Error('red')) });
    for (let i = 0; i < 6 && ctxFallo.pendientes.length + 1; i++) { await esperar(); const f = ctxFallo.pendientes.shift(); if (f) f(); }
    await esperar();
    assert.strictEqual(idsFallo.fallo.hidden, false, 'tras 5 fallos seguidos muestra el error');
}

function subida() {
    const ids = {
        formulario: elemento({ dataset: { maxMb: '30', formatos: '.wav,.mp3' } }),
        archivo: elemento({ files: [] }), zona: elemento(), 'nombre-archivo': elemento({ hidden: true }),
        error: elemento({ hidden: true }), enviar: elemento({ textContent: 'Identificar ave' }),
    };
    ejecutar('subida.js', ids);
    assert.strictEqual(ids.enviar.disabled, true, 'sin archivo el botón empieza desactivado');

    const elegir = (nombre, tamano) => { ids.archivo.files = [{ name: nombre, size: tamano }]; ids.archivo.listeners.change(); };
    elegir('notas.txt', 10);
    assert.match(ids.error.textContent, /Formato no admitido/);
    assert.strictEqual(ids.error.hidden, false);
    assert.strictEqual(ids.enviar.disabled, true);
    elegir('canto.mp3', 40 * 1048576);
    assert.match(ids.error.textContent, /supera el máximo de 30 MB/);
    elegir('CANTO.MP3', 2 * 1048576);
    assert.strictEqual(ids.error.hidden, true);
    assert.strictEqual(ids.enviar.disabled, false);
    assert.match(ids['nombre-archivo'].textContent, /CANTO\.MP3 \(2\.0 MB\)/);

    let evitado = false;
    elegir('notas.txt', 10);
    ids.formulario.listeners.submit({ preventDefault() { evitado = true; } });
    assert.ok(evitado, 'un envío inválido se cancela');

    elegir('canto.wav', 1024);
    ids.formulario.listeners.submit({ preventDefault() { throw new Error('no debe cancelar un envío válido'); } });
    assert.strictEqual(ids.enviar.textContent, 'Subiendo…');

    ids.archivo.files = [];
    ids.zona.listeners.drop({ preventDefault() {}, dataTransfer: { files: [{ name: 'a.wav', size: 5 }] } });
    assert.strictEqual(ids.archivo.files[0].name, 'a.wav', 'soltar un archivo lo carga en el formulario');
    assert.strictEqual(ids.enviar.disabled, false);
}

function tema() {
    const boton = elemento();
    const ctx = ejecutar('tema.js', { tema: boton });
    boton.listeners.click();
    assert.strictEqual(ctx.document.documentElement.dataset.tema, 'dark');
    boton.listeners.click();
    assert.strictEqual(ctx.document.documentElement.dataset.tema, 'light');
    assert.strictEqual(ctx.localStorage.guardado.tema, 'light');
}

(async () => {
    await progreso(); console.log('ok  progreso.js: avance real, redirección, 404 y fallos de red');
    subida(); console.log('ok  subida.js: validación, botón, envío y arrastrar y soltar');
    tema(); console.log('ok  tema.js: alternancia y persistencia');
})().catch((e) => { console.error('FALLO', e.message); process.exit(1); });
