// Zona de subida: arrastrar y soltar, validación previa en el navegador y estado del botón.
// El servidor vuelve a validar todo: esto solo evita esperar a un error evidente.
(function () {
    var formulario = document.getElementById('formulario');
    if (!formulario) return;
    var entrada = document.getElementById('archivo');
    var zona = document.getElementById('zona');
    var nombre = document.getElementById('nombre-archivo');
    var error = document.getElementById('error');
    var boton = document.getElementById('enviar');
    var maxBytes = parseInt(formulario.dataset.maxMb, 10) * 1024 * 1024;
    var formatos = formulario.dataset.formatos.split(',');

    function mostrarError(texto) {
        error.textContent = texto || '';
        error.hidden = !texto;
    }
    function tamano(bytes) {
        return bytes >= 1048576 ? (bytes / 1048576).toFixed(1) + ' MB' : Math.max(1, Math.round(bytes / 1024)) + ' KB';
    }
    function validar() {
        var fichero = entrada.files[0];
        if (!fichero) { nombre.hidden = true; boton.disabled = true; return false; }
        nombre.textContent = fichero.name + ' (' + tamano(fichero.size) + ')';
        nombre.hidden = false;
        var extension = (fichero.name.match(/\.[^.]+$/) || [''])[0].toLowerCase();
        if (formatos.indexOf(extension) === -1) {
            mostrarError('Formato no admitido. Formatos válidos: ' + formatos.join(', ') + '.');
            boton.disabled = true; return false;
        }
        if (fichero.size > maxBytes) {
            mostrarError('El archivo supera el máximo de ' + formulario.dataset.maxMb + ' MB.');
            boton.disabled = true; return false;
        }
        mostrarError(''); boton.disabled = false; return true;
    }

    boton.disabled = !entrada.files.length;
    entrada.addEventListener('change', validar);
    ['dragenter', 'dragover'].forEach(function (nombreEvento) {
        zona.addEventListener(nombreEvento, function (e) { e.preventDefault(); zona.classList.add('sobre'); });
    });
    ['dragleave', 'drop'].forEach(function (nombreEvento) {
        zona.addEventListener(nombreEvento, function (e) { e.preventDefault(); zona.classList.remove('sobre'); });
    });
    zona.addEventListener('drop', function (e) {
        if (e.dataTransfer && e.dataTransfer.files.length) {
            entrada.files = e.dataTransfer.files;
            validar();
        }
    });
    formulario.addEventListener('submit', function (e) {
        if (!validar()) { e.preventDefault(); if (!entrada.files.length) mostrarError('Selecciona un archivo de audio antes de clasificar.'); return; }
        boton.disabled = true; boton.textContent = 'Subiendo…';
    });
})();
