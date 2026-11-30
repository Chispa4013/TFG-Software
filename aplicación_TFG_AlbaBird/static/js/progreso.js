// Página de carga: consulta el avance real del análisis y pasa al resultado cuando termina.
(function () {
    var carga = document.getElementById('carga');
    if (!carga) return;
    var etapa = document.getElementById('etapa');
    var relleno = document.getElementById('relleno');
    var barra = document.getElementById('barra');
    var fallo = document.getElementById('fallo');
    var fallos = 0;

    function pintar(datos) {
        var pct = Math.round((datos.progreso || 0) * 100);
        etapa.textContent = datos.etapa || '';
        relleno.style.width = pct + '%';
        barra.setAttribute('aria-valuenow', pct);
    }
    function consultar() {
        fetch(carga.dataset.estado, { headers: { Accept: 'application/json' }, cache: 'no-store' })
            .then(function (r) {
                if (r.status === 404) { window.location.href = carga.dataset.resultado; return null; }
                return r.json();
            })
            .then(function (datos) {
                if (!datos) return;
                fallos = 0;
                pintar(datos);
                if (datos.estado === 'listo' || datos.estado === 'error') {
                    window.location.href = carga.dataset.resultado;
                } else {
                    setTimeout(consultar, 600);
                }
            })
            .catch(function () {
                fallos += 1;
                if (fallos >= 5) { fallo.hidden = false; } else { setTimeout(consultar, 1500); }
            });
    }
    consultar();
})();
