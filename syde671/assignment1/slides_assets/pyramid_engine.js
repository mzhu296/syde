/* Coarse-to-fine alignment engine shared by the pyramid demos in slides.html.
   Mirrors main.py: Gaussian pyramid ([1,4,6,4,1]/16 blur, keep every 2nd pixel), +/-15 search at the coarsest
   level, then double the shift and refine by +/-2 at each finer level. G and R are aligned to B.
   cfg = { edges: Sobel gradient magnitude instead of pixels,
           zeroMean: zero-mean NCC instead of plain NCC,
           cropFrac: fraction of each side ignored when scoring (0 = only the minimum margin) } */
window.PyrEngine = (function () {
  "use strict";
  var MIN_SIZE = 150, COARSE_R = 15, FINE_R = 2, BORDER = 10;
  var plates = {}, waiting = {};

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

  /* ---------- plate loading (script is fetched lazily, then decoded and pyramid-built) ---------- */
  function loadPlate(src, globalName, cb, onerr) {
    if (plates[globalName]) { cb(plates[globalName]); return; }
    if (waiting[globalName]) { waiting[globalName].push(cb); return; }
    waiting[globalName] = [cb];
    function go() { decode(window[globalName], globalName); }
    if (window[globalName]) { go(); return; }
    var s = document.createElement("script");
    s.src = src; s.onload = go;
    s.onerror = function () { delete waiting[globalName]; if (onerr) onerr(); };
    document.head.appendChild(s);
  }
  function decode(P, name) {
    var base = { w: P.w, h: P.h, ch: {} }, left = 3;
    ["B", "G", "R"].forEach(function (n) {
      var im = new Image();
      im.onload = function () {
        var c = document.createElement("canvas"); c.width = P.w; c.height = P.h;
        var x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0);
        var d = x.getImageData(0, 0, P.w, P.h).data, a = new Float32Array(P.w * P.h);
        for (var i = 0; i < a.length; i++) a[i] = d[i * 4] / 255;
        base.ch[n] = a;
        if (--left === 0) finish(base, name);
      };
      im.src = P[n];
    });
  }
  function finish(base, name) {
    var t0 = performance.now(), levels = [base];
    while (Math.min(levels[levels.length - 1].h, levels[levels.length - 1].w) >= 2 * MIN_SIZE) {
      var p = levels[levels.length - 1], q = { w: Math.ceil(p.w / 2), h: Math.ceil(p.h / 2), ch: {} };
      ["B", "G", "R"].forEach(function (n) { q.ch[n] = downsample(p.ch[n], p.w, p.h); });
      levels.push(q);
    }
    var plate = { levels: levels, nL: levels.length, tBuild: performance.now() - t0 };
    plates[name] = plate;
    var cbs = waiting[name] || []; delete waiting[name];
    cbs.forEach(function (f) { f(plate); });
  }

  /* ---------- a search run ---------- */
  function Run(plate, cfg) { this.plate = plate; this.cfg = cfg; this.reset(); }
  var CH = ["G", "R"];
  Run.prototype.reset = function () {
    this.nL = this.plate.nL; this.L = this.nL - 1;
    this.best = { G: [0, 0], R: [0, 0] }; this.shift = { G: [0, 0], R: [0, 0] };
    this.tried = 0; this.hist = []; this.done = false; this.last = null;
    this.tGrad = 0; this.tSearch = 0; this.tL0 = 0; this.nL0 = 0;
    this.startLevel();
  };
  function winFor(center, r) { return { cx: center[0], cy: center[1], r: r, n: 2 * r + 1 }; }
  Run.prototype.startLevel = function () {
    var self = this, lv = this.plate.levels[this.L], coarse = this.L === this.nL - 1, r = coarse ? COARSE_R : FINE_R;
    var c0 = coarse ? { G: [0, 0], R: [0, 0] } : { G: [this.best.G[0] * 2, this.best.G[1] * 2], R: [this.best.R[0] * 2, this.best.R[1] * 2] };
    this.win = { G: winFor(c0.G, r), R: winFor(c0.R, r) };
    this.nCand = this.win.G.n * this.win.G.n;
    this.scores = { G: new Float32Array(this.nCand).fill(NaN), R: new Float32Array(this.nCand).fill(NaN) };
    var t0 = performance.now();
    this.feat = this.cfg.edges
      ? { B: sobel(lv.ch.B, lv.w, lv.h), G: sobel(lv.ch.G, lv.w, lv.h), R: sobel(lv.ch.R, lv.w, lv.h) }
      : { B: lv.ch.B, G: lv.ch.G, R: lv.ch.R };
    this.crop = {};
    CH.forEach(function (c) {
      var w = self.win[c], largest = Math.max(Math.abs(w.cx - w.r), Math.abs(w.cx + w.r), Math.abs(w.cy - w.r), Math.abs(w.cy + w.r));
      var m = Math.max(BORDER + largest, Math.floor(self.cfg.cropFrac * Math.min(lv.h, lv.w)));
      var sb = 0, sbb = 0, n = 0, gb = self.feat.B;
      for (var y = m; y < lv.h - m; y++) for (var x = m; x < lv.w - m; x++) { var b = gb[y * lv.w + x]; sb += b; sbb += b * b; n++; }
      self.crop[c] = { m: m, sb: sb, sbb: sbb, n: n };
    });
    this.tGrad += performance.now() - t0;
    this.k = 0;
    CH.forEach(function (c) { self.shift[c] = [self.win[c].cx, self.win[c].cy]; });
  };
  Run.prototype.idxToShift = function (c, i) { var w = this.win[c]; return [w.cx - w.r + i % w.n, w.cy - w.r + Math.floor(i / w.n)]; };
  Run.prototype.bestIdx = function (c) {
    var arr = this.scores[c], bi = -1;
    for (var i = 0; i < arr.length; i++) if (!isNaN(arr[i]) && (bi < 0 || arr[i] > arr[bi])) bi = i;
    return bi;
  };
  Run.prototype.score = function (c, dx, dy) {
    var lv = this.plate.levels[this.L], w = lv.w, h = lv.h, cr = this.crop[c], m = cr.m, src = this.feat[c], gb = this.feat.B;
    var sa = 0, saa = 0, sab = 0;
    for (var y = m; y < h - m; y++) {
      var rb = y * w, ra = (y - dy) * w - dx;
      for (var x = m; x < w - m; x++) { var a = src[ra + x], b = gb[rb + x]; sa += a; saa += a * a; sab += a * b; }
    }
    var num, den;
    if (this.cfg.zeroMean) { num = sab - sa * cr.sb / cr.n; den = Math.sqrt((saa - sa * sa / cr.n) * (cr.sbb - cr.sb * cr.sb / cr.n)); }
    else { num = sab; den = Math.sqrt(saa * cr.sbb); }
    return den === 0 ? -1 : num / den;
  };
  /* score up to n more candidates (both channels); returns the index of the last one scored, or -1 */
  Run.prototype.step = function (n) {
    var last = -1;
    for (var i = 0; i < n && this.k < this.nCand; i++, this.k++) {
      for (var j = 0; j < 2; j++) {
        var c = CH[j], s = this.idxToShift(c, this.k), t0 = performance.now();
        this.scores[c][this.k] = this.score(c, s[0], s[1]);
        var dt = performance.now() - t0; this.tSearch += dt;
        if (this.L === 0) { this.tL0 += dt; this.nL0++; }
        this.shift[c] = s;
      }
      last = this.k;
    }
    return last;
  };
  Run.prototype.levelDone = function () { return this.k >= this.nCand; };
  /* pick the best shift at this level; returns a snapshot of the finished level and advances to the next one */
  Run.prototype.finishLevel = function () {
    var self = this, snap = { L: this.L, win: this.win, scores: this.scores, best: {}, cur: {} };
    CH.forEach(function (c) {
      var bi = self.bestIdx(c), s = self.idxToShift(c, bi);
      snap.best[c] = s; snap.cur[c] = bi; self.best[c] = s; self.shift[c] = s;
    });
    this.hist[this.L] = { G: this.best.G.slice(), R: this.best.R.slice() };
    this.tried += this.nCand;
    if (this.L === 0) { this.done = true; this.last = snap; snap.done = true; return snap; }
    this.L--; this.startLevel(); snap.done = false;
    return snap;
  };
  Run.prototype.runAll = function () { while (!this.done) { this.step(this.nCand); this.finishLevel(); } return this; };
  /* best minus worst score in a finished window: how sharp the peak is */
  function spread(arr) {
    var mn = Infinity, mx = -Infinity;
    for (var i = 0; i < arr.length; i++) if (!isNaN(arr[i])) { if (arr[i] < mn) mn = arr[i]; if (arr[i] > mx) mx = arr[i]; }
    return mx - mn;
  }
  Run.prototype.spreads = function () { return this.last ? { G: spread(this.last.scores.G), R: spread(this.last.scores.R) } : null; };

  return { loadPlate: loadPlate, Run: Run, spread: spread, COARSE_R: COARSE_R, FINE_R: FINE_R };
})();
