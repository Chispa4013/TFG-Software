// Alterna entre tema claro y oscuro; sin elección guardada se respeta el del sistema.
(function () {
    var boton = document.getElementById('tema');
    if (!boton) return;
    function efectivo() {
        var t = document.documentElement.dataset.tema;
        if (t) return t;
        return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }
    boton.addEventListener('click', function () {
        var nuevo = efectivo() === 'dark' ? 'light' : 'dark';
        document.documentElement.dataset.tema = nuevo;
        try { localStorage.setItem('tema', nuevo); } catch (e) { /* sin almacenamiento: solo dura esta visita */ }
    });
})();
