/* Live coarse-to-fine pyramid demo for slides.html.
   Runs the final method from main.py in the browser on plate 01007a (scaled x0.5 so the page stays small):
   build a Gaussian pyramid ([1,4,6,4,1]/16 blur, keep every 2nd pixel), take Sobel gradient magnitude at every
   level, search +/-15 at the coarsest level, then at each finer level double the shift and refine by +/-2 using
   zero-mean NCC on a crop of at least 10% per side. G and R are both aligned to B. */
(function () {
  "use strict";
  var root = document.getElementById("pyr-demo");
  if (!root) return;
  var $ = function (id) { return document.getElementById(id); };
  var frame = root.closest(".frame");
  var cv = $("pd-canvas"), cctx = cv.getContext("2d");
  var reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;

  var levels = [], nL = 0, ready = false, loading = false, started = false, playing = false, done = false;
  var L, k, win, scores, shift, best, tried, hold = 0, acc = 0, speedMul = 1, grads, crop, summaries;
  var tBuild = 0, tGrad = 0, tSearch = 0, tL0 = 0, nL0 = 0;   /* wall-clock compute time, in ms */
  var CH = ["G", "R"];
  var COARSE_R = 15, FINE_R = 2, MIN_SIZE = 150, CROP_FRAC = 0.10, VIEW_MARGIN = 0.08;

  /* ---------- pyramid maths (mirrors main.py) ---------- */
  function refl(i, n) { if (i < 0) i = -i; if (i >= n) i = 2 * n - 2 - i; return i; }
  function blur(src, w, h) {
    var tmp = new Float32Array(w * h), dst = new Float32Array(w * h), a = 1 / 16, b = 4 / 16, c = 6 / 16, x, y;
    for (y = 0; y < h; y++) {
      var row = y * w;
      for (x = 0; x < w; x++) {
        tmp[row + x] = a * src[row + refl(x - 2, w)] + b * src[row + refl(x - 1, w)] + c * src[row + x] +
                       b * src[row + refl(x + 1, w)] + a * src[row + refl(x + 2, w)];
      }
    }
    for (y = 0; y < h; y++) {
      var y0 = refl(y - 2, h) * w, y1 = refl(y - 1, h) * w, y2 = y * w, y3 = refl(y + 1, h) * w, y4 = refl(y + 2, h) * w;
      for (x = 0; x < w; x++) dst[y2 + x] = a * tmp[y0 + x] + b * tmp[y1 + x] + c * tmp[y2 + x] + b * tmp[y3 + x] + a * tmp[y4 + x];
    }
    return dst;
  }
  function downsample(src, w, h) {
    var bl = blur(src, w, h), w2 = Math.ceil(w / 2), h2 = Math.ceil(h / 2), out = new Float32Array(w2 * h2);
    for (var y = 0; y < h2; y++) for (var x = 0; x < w2; x++) out[y * w2 + x] = bl[(2 * y) * w + 2 * x];
    return out;
  }
  function sobel(src, w, h) {
    var out = new Float32Array(w * h);
    for (var y = 0; y < h; y++) {
      var ym = (y > 0 ? y - 1 : 0) * w, yc = y * w, yp = (y < h - 1 ? y + 1 : h - 1) * w;
      for (var x = 0; x < w; x++) {
        var xm = x > 0 ? x - 1 : 0, xp = x < w - 1 ? x + 1 : w - 1;
        var a = src[ym + xm], b = src[ym + x], c = src[ym + xp], d = src[yc + xm], f = src[yc + xp],
            g = src[yp + xm], hh = src[yp + x], i = src[yp + xp];
        var gx = (c + 2 * f + i) - (a + 2 * d + g), gy = (g + 2 * hh + i) - (a + 2 * b + c);
        out[yc + x] = Math.sqrt(gx * gx + gy * gy);
      }
    }
    return out;
  }

  /* ---------- load data lazily (1.6 MB) ---------- */
  function load() {
    if (loading || ready) return;
    loading = true;
    setStatus("Loading the plate (1.6 MB)…");
    var s = document.createElement("script");
    s.src = "slides_assets/plate_pyramid.js";
    s.onload = decode;
    s.onerror = function () { setStatus("Could not load slides_assets/plate_pyramid.js"); };
    document.head.appendChild(s);
  }
  function decode() {
    var P = window.PLATE_PYR, names = ["B", "G", "R"], base = { w: P.w, h: P.h, ch: {} }, left = 3;
    names.forEach(function (n) {
      var im = new Image();
      im.onload = function () {
        var c = document.createElement("canvas"); c.width = P.w; c.height = P.h;
        var x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0);
        var d = x.getImageData(0, 0, P.w, P.h).data, a = new Float32Array(P.w * P.h);
        for (var i = 0; i < a.length; i++) a[i] = d[i * 4] / 255;
        base.ch[n] = a;
        if (--left === 0) build(base);
      };
      im.src = P[n];
    });
  }
  function build(base) {
    var tb = performance.now();
    levels = [base];
    while (Math.min(levels[levels.length - 1].h, levels[levels.length - 1].w) >= 2 * MIN_SIZE) {
      var p = levels[levels.length - 1], q = { w: Math.ceil(p.w / 2), h: Math.ceil(p.h / 2), ch: {} };
      ["B", "G", "R"].forEach(function (n) { q.ch[n] = downsample(p.ch[n], p.w, p.h); });
      levels.push(q);
    }
    nL = levels.length; tBuild = performance.now() - tb;
    buildTracker();
    ready = true; loading = false;
    reset(false);
    if (frame.classList.contains("active") && !reduce) reset(true);
  }

  /* ---------- search state ---------- */
  function winFor(center) { var r = L === nL - 1 ? COARSE_R : FINE_R; return { cx: center[0], cy: center[1], r: r, n: 2 * r + 1 }; }
  function startLevel() {
    var lv = levels[L], c0 = L === nL - 1 ? { G: [0, 0], R: [0, 0] } : { G: [best.G[0] * 2, best.G[1] * 2], R: [best.R[0] * 2, best.R[1] * 2] };
    win = { G: winFor(c0.G), R: winFor(c0.R) };
    scores = { G: new Float32Array(win.G.n * win.G.n).fill(NaN), R: new Float32Array(win.R.n * win.R.n).fill(NaN) };
    var tg = performance.now();
    grads = { B: sobel(lv.ch.B, lv.w, lv.h), G: sobel(lv.ch.G, lv.w, lv.h), R: sobel(lv.ch.R, lv.w, lv.h) };
    crop = {};
    tGrad += performance.now() - tg;
    CH.forEach(function (c) {
      var w = win[c], largest = Math.max(Math.abs(w.cx - w.r), Math.abs(w.cx + w.r), Math.abs(w.cy - w.r), Math.abs(w.cy + w.r));
      var m = Math.max(10 + largest, Math.floor(CROP_FRAC * Math.min(lv.h, lv.w)));
      var sb = 0, sbb = 0, n = 0;
      for (var y = m; y < lv.h - m; y++) for (var x = m; x < lv.w - m; x++) { var b = grads.B[y * lv.w + x]; sb += b; sbb += b * b; n++; }
      crop[c] = { m: m, sb: sb, sbb: sbb, n: n };
    });
    k = 0; acc = 0;
    CH.forEach(function (c) { shift[c] = [c === "G" ? win.G.cx : win.R.cx, c === "G" ? win.G.cy : win.R.cy]; });
    setStatus(L === nL - 1
      ? "Level " + L + " (coarsest): search ±" + COARSE_R + " around (0, 0)"
      : "Level " + L + ": prediction = 2 × previous, refine ±" + FINE_R);
    renderTracker();
    render(-1, -1);
  }
  function timedZncc(c, dx, dy) {
    var t0 = performance.now(), v = zncc(c, dx, dy), dt = performance.now() - t0;
    tSearch += dt;
    if (L === 0) { tL0 += dt; nL0++; }
    return v;
  }
  function zncc(c, dx, dy) {
    var lv = levels[L], w = lv.w, h = lv.h, cr = crop[c], m = cr.m, src = grads[c], gb = grads.B, sa = 0, saa = 0, sab = 0;
    for (var y = m; y < h - m; y++) {
      var rb = y * w, ra = (y - dy) * w - dx;
      for (var x = m; x < w - m; x++) { var a = src[ra + x], b = gb[rb + x]; sa += a; saa += a * a; sab += a * b; }
    }
    var num = sab - sa * cr.sb / cr.n, den = Math.sqrt((saa - sa * sa / cr.n) * (cr.sbb - cr.sb * cr.sb / cr.n));
    return den === 0 ? -1 : num / den;
  }
  function bestIdx(c) {
    var arr = scores[c], bi = -1;
    for (var i = 0; i < arr.length; i++) if (!isNaN(arr[i]) && (bi < 0 || arr[i] > arr[bi])) bi = i;
    return bi;
  }
  function idxToShift(c, i) { var w = win[c]; return [w.cx - w.r + i % w.n, w.cy - w.r + Math.floor(i / w.n)]; }

  function reset(autoplay) {
    if (!ready) return;
    L = nL - 1; best = { G: [0, 0], R: [0, 0] }; shift = { G: [0, 0], R: [0, 0] };
    tGrad = 0; tSearch = 0; tL0 = 0; nL0 = 0;
    tried = 0; done = false; started = !!autoplay; playing = !!autoplay; hold = 0; summaries = [];
    startLevel();
    if (!autoplay) setStatus("Press Play: the pyramid search starts at the smallest image");
    $("pd-final").textContent = "";
    render(-1, -1);
  }
  function finishLevel() {
    CH.forEach(function (c) {
      var bi = bestIdx(c), s = idxToShift(c, bi);
      best[c] = s; shift[c] = s;
    });
    summaries[L] = { G: best.G.slice(), R: best.R.slice() };
    tried += win.G.n * win.G.n;
    render(bestIdx("G"), bestIdx("R"));
    renderTracker();
    if (L === 0) {
      done = true; playing = false;
      var m = Math.max(Math.abs(best.G[0]), Math.abs(best.G[1]), Math.abs(best.R[0]), Math.abs(best.R[1])), single = Math.pow(2 * m + 1, 2);
      setStatus("Done: G " + fs(best.G) + ", R " + fs(best.R) + " on the plate at this size");
      var nCoarse = (2 * COARSE_R + 1) * (2 * COARSE_R + 1), nFine = (2 * FINE_R + 1) * (2 * FINE_R + 1);
      $("pd-tried").innerHTML = "Per channel, all " + nL + " levels together, the pyramid tries <b>" + tried.toLocaleString() + "</b> shifts (" +
        nCoarse + " + " + (nL - 1) + " × " + nFine + "); a single-scale search reaching ±" + m + " needs <b>" + single.toLocaleString() + "</b>.";
      $("pd-time").innerHTML = timeHtml(true);
      $("pd-final").textContent = "At the full 3800×3238 scan these double to about G (" + best.G[0] * 2 + ", " + best.G[1] * 2 + "), R (" + best.R[0] * 2 + ", " + best.R[1] * 2 +
        "). The report's full-resolution result is G (14, 60), R (13, 129).";
      $("pd-sr").textContent = "Pyramid alignment complete. Green " + fs(best.G) + ", red " + fs(best.R);
      updateButtons();
      return;
    }
    hold = performance.now() + 1100;
    L--; startLevel();
  }
  function fmt(ms) { return ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(2) + " s"; }
  function timeHtml(final) {
    var total = tBuild + tGrad + tSearch;
    var h = "Compute time (this browser): <b>" + fmt(total) + "</b> (pyramid " + fmt(tBuild) + " + edges " + fmt(tGrad) + " + search " + fmt(tSearch) + ")";
    if (final && nL0 > 0) {
      var m = Math.max(Math.abs(best.G[0]), Math.abs(best.G[1]), Math.abs(best.R[0]), Math.abs(best.R[1])), single = Math.pow(2 * m + 1, 2);
      h += ". A single-scale search at the largest size: about <b>" + fmt(tL0 / nL0 * single) + "</b> per channel (estimated from the time of one shift here)";
    }
    return h + ".";
  }
  function fs(s) { return "(" + s[0] + ", " + s[1] + ")"; }

  function loop(now) {
    requestAnimationFrame(loop);
    if (!playing || !ready || root.offsetParent === null || now < hold) return;
    var n = win.G.n * win.G.n, rate = (L === nL - 1 ? 14 : 0.6) * speedMul;
    acc += rate;
    var steps = Math.floor(acc), lastG = -1, lastR = -1;
    acc -= steps;
    for (var i = 0; i < steps && k < n; i++, k++) {
      CH.forEach(function (c) {
        var s = idxToShift(c, k);
        scores[c][k] = timedZncc(c, s[0], s[1]); shift[c] = s;
      });
      lastG = lastR = k;
    }
    if (lastG >= 0) render(lastG, lastR);
    if (k >= n) finishLevel();
  }
  requestAnimationFrame(loop);

  /* ---------- drawing ---------- */
  var out, outKey = "";
  function drawComposite() {
    var lv = levels[L], mx = Math.floor(VIEW_MARGIN * lv.w), my = Math.floor(VIEW_MARGIN * lv.h), cw = lv.w - 2 * mx, chh = lv.h - 2 * my;
    if (outKey !== cw + "x" + chh) { cv.width = cw; cv.height = chh; out = cctx.createImageData(cw, chh); outKey = cw + "x" + chh; }
    var d = out.data, p = 0, g = shift.G, r = shift.R, B = lv.ch.B, G = lv.ch.G, R = lv.ch.R;
    for (var y = my; y < lv.h - my; y++) {
      var rr = (y - r[1]) * lv.w - r[0], rg = (y - g[1]) * lv.w - g[0], rb = y * lv.w;
      for (var x = mx; x < lv.w - mx; x++) { d[p++] = R[rr + x] * 255; d[p++] = G[rg + x] * 255; d[p++] = B[rb + x] * 255; d[p++] = 255; }
    }
    cctx.putImageData(out, 0, 0);
  }
  var STOPS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  function cmap(t) {
    t = Math.max(0, Math.min(1, t)) * (STOPS.length - 1);
    var i = Math.min(STOPS.length - 2, Math.floor(t)), f = t - i, a = STOPS[i], b = STOPS[i + 1];
    return "rgb(" + Math.round(a[0] + (b[0] - a[0]) * f) + "," + Math.round(a[1] + (b[1] - a[1]) * f) + "," + Math.round(a[2] + (b[2] - a[2]) * f) + ")";
  }
  function drawHeat(c, cur) {
    var cvs = $("pd-heat-" + c), ctx = cvs.getContext("2d"), arr = scores[c], n = win[c].n, mn = Infinity, mx = -Infinity, i;
    for (i = 0; i < arr.length; i++) if (!isNaN(arr[i])) { if (arr[i] < mn) mn = arr[i]; if (arr[i] > mx) mx = arr[i]; }
    var s = cvs.width / n;
    ctx.fillStyle = "#e6e6e1"; ctx.fillRect(0, 0, cvs.width, cvs.height);
    for (i = 0; i < arr.length; i++) {
      if (isNaN(arr[i])) continue;
      ctx.fillStyle = cmap(mx > mn ? (arr[i] - mn) / (mx - mn) : 0.5);
      ctx.fillRect((i % n) * s, Math.floor(i / n) * s, Math.ceil(s), Math.ceil(s));
    }
    var b = bestIdx(c);
    if (b >= 0) {
      var bx = (b % n + .5) * s, by = (Math.floor(b / n) + .5) * s, q = Math.min(6, s / 2);
      ctx.strokeStyle = "#e11d1d"; ctx.lineWidth = 2; ctx.beginPath();
      ctx.moveTo(bx - q, by - q); ctx.lineTo(bx + q, by + q); ctx.moveTo(bx + q, by - q); ctx.lineTo(bx - q, by + q); ctx.stroke();
    }
    if (cur >= 0) {
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.strokeRect((cur % n) * s + 1, Math.floor(cur / n) * s + 1, Math.max(2, s - 2), Math.max(2, s - 2));
      ctx.strokeStyle = "#000"; ctx.lineWidth = 1; ctx.strokeRect((cur % n) * s + .5, Math.floor(cur / n) * s + .5, Math.max(1, s - 1), Math.max(1, s - 1));
    }
  }
  function readout(c, cur) {
    var key = c.toLowerCase(), arr = scores[c], bi = bestIdx(c), scale = Math.pow(2, L);
    $("pd-" + key + "-try").textContent = cur >= 0 && !isNaN(arr[cur]) ? fs(idxToShift(c, cur)) + "  ·  " + arr[cur].toFixed(4) : "–";
    $("pd-" + key + "-best").textContent = bi < 0 ? "not tried yet" : fs(idxToShift(c, bi)) + "  ·  " + arr[bi].toFixed(4);
    var s = bi < 0 ? shift[c] : idxToShift(c, bi);
    $("pd-" + key + "-plate").textContent = L === 0 ? "" : "= (" + s[0] * scale + ", " + s[1] * scale + ") in level 0 pixels (×" + scale + ")";
  }
  function render(cg, cr) {
    drawComposite(); drawHeat("G", cg); drawHeat("R", cr); readout("G", cg); readout("R", cr);
    if (!done) $("pd-time").innerHTML = timeHtml(false);
    if (!done) $("pd-tried").innerHTML = "Shifts tried per channel so far: <b>" + (tried + Math.max(0, k)).toLocaleString() + "</b>";
    updateButtons();
  }
  function setStatus(t) { $("pd-status").textContent = t; }
  function updateButtons() {
    $("pd-play").textContent = playing ? "Pause" : (done ? "Replay" : (started ? "Resume" : "Play"));
  }

  /* ---------- level tracker ---------- */
  function buildTracker() {
    var host = $("pd-tracker"); host.innerHTML = "";
    for (var l = nL - 1; l >= 0; l--) {
      var d = document.createElement("div"); d.className = "pd-step"; d.id = "pd-step-" + l;
      d.innerHTML = "<b>LEVEL " + l + "</b><span>" + levels[l].w + "×" + levels[l].h + "</span><span class=\"r\"></span>";
      host.appendChild(d);
    }
  }
  function renderTracker() {
    for (var l = 0; l < nL; l++) {
      var el = $("pd-step-" + l); if (!el) continue;
      var st = summaries && summaries[l];
      el.className = "pd-step" + (st ? " done" : (l === L && started ? " now" : ""));
      el.lastChild.textContent = st ? "G" + fs(st.G).replace(/ /g, "") + " R" + fs(st.R).replace(/ /g, "") : "";
    }
  }

  /* ---------- controls ---------- */
  $("pd-play").onclick = function () {
    if (!ready) return;
    if (done) { reset(true); return; }
    playing = !playing; started = true; renderTracker(); updateButtons();
  };
  $("pd-restart").onclick = function () { reset(true); };
  $("pd-next").onclick = function () {
    if (!ready || done) return;
    started = true; playing = true;
    var n = win.G.n * win.G.n;
    for (; k < n; k++) CH.forEach(function (c) { var s = idxToShift(c, k); scores[c][k] = timedZncc(c, s[0], s[1]); });
    finishLevel();
  };
  var speeds = [0.25, 1, 4, 16], sp = $("pd-speed");
  sp.onchange = function () { speedMul = speeds[sp.selectedIndex]; };

  document.addEventListener("slidechange", function () {
    var active = frame.classList.contains("active");
    if (active) { if (!ready) load(); else if (!started && !reduce) reset(true); }
    else { playing = false; if (ready) updateButtons(); }
  });
  if (frame.classList.contains("active")) load();
})();
