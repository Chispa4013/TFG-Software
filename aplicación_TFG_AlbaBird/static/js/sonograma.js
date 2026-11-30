// Dibuja en la banda superior un espectrograma ilustrativo (siempre el mismo): ruido de fondo y varios cantos.
(function () {
    var lienzo = document.querySelector('.sonograma');
    if (!lienzo || !lienzo.getContext) return;
    var ctx = lienzo.getContext('2d');
    var rampa = [[14, 18, 60], [30, 60, 130], [24, 130, 150], [40, 180, 140], [170, 220, 90]];

    function azar(semilla) {
        return function () { semilla = semilla * 16807 % 2147483647; return (semilla - 1) / 2147483646; };
    }
    function color(v) {
        var x = Math.min(0.999, Math.max(0, v)) * (rampa.length - 1), i = Math.floor(x), f = x - i;
        var a = rampa[i], b = rampa[i + 1];
        return 'rgb(' + [0, 1, 2].map(function (k) { return Math.round(a[k] + (b[k] - a[k]) * f); }).join(',') + ')';
    }
    function dibujar() {
        var dpr = window.devicePixelRatio || 1, w = lienzo.clientWidth, h = lienzo.clientHeight;
        if (!w || !h) return;
        lienzo.width = w * dpr; lienzo.height = h * dpr;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        var r = azar(1069), paso = 3;
        ctx.fillStyle = color(0); ctx.fillRect(0, 0, w, h);
        for (var x = 0; x < w; x += paso) {
            for (var y = 0; y < h; y += paso) {
                ctx.fillStyle = color(r() * 0.14 * (1 - 0.5 * y / h));
                ctx.fillRect(x, y, paso, paso);
            }
        }
        var n = Math.max(6, Math.round(w / 110));
        for (var k = 0; k < n; k++) {
            var x0 = (k + 0.2 + r() * 0.6) * w / n, dur = 40 + r() * 60;
            var f0 = 0.2 + r() * 0.5, f1 = f0 + (r() - 0.5) * 0.5, arco = (r() - 0.5) * 0.4;
            for (var armonico = 1; armonico <= 3; armonico++) {
                for (var t = 0; t <= 1; t += 0.02) {
                    var fr = (f0 + (f1 - f0) * t + arco * Math.sin(Math.PI * t)) * armonico * 0.55;
                    var yy = h * (1 - fr);
                    if (yy < 0 || yy > h) continue;
                    ctx.fillStyle = color(0.35 + (1 - Math.abs(t - 0.5) * 1.2) / armonico * 0.65);
                    ctx.fillRect(x0 + t * dur, yy, paso + 1, paso + 1);
                }
            }
        }
    }
    dibujar();
    window.addEventListener('resize', dibujar);
})();
