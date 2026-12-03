/* Live coarse-to-fine pyramid demo (slide 7).
   Runs the pyramid search from main.py in the browser with plain NCC on raw pixel brightness, the same score as the
   earlier slides, on plate 01007a scaled x0.5. See pyramid_engine.js for the search itself. */
(function () {
  "use strict";
  var root = document.getElementById("pyr-demo");
  if (!root || !window.PyrEngine) return;
  var $ = function (id) { return document.getElementById(id); };
  var frame = root.closest(".frame");
  var cv = $("pd-canvas"), cctx = cv.getContext("2d");
  var reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  var CFG = { edges: false, zeroMean: false, cropFrac: 0 };
  var VIEW_MARGIN = 0.08;

  var plate = null, run = null, loading = false, started = false, playing = false, hold = 0, acc = 0, speedMul = 1;
  var out, outKey = "";

  function fs(s) { return "(" + s[0] + ", " + s[1] + ")"; }
  function fmt(ms) { return ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(2) + " s"; }
  function setStatus(t) { $("pd-status").textContent = t; }

  function load() {
    if (loading || plate) return;
    loading = true;
    setStatus("Loading the plate (1.6 MB)…");
    PyrEngine.loadPlate("slides_assets/plate_pyramid.js", "PLATE_PYR", function (p) {
      plate = p; loading = false; buildTracker(); reset(false);
      if (frame.classList.contains("active") && !reduce) reset(true);
    }, function () { setStatus("Could not load slides_assets/plate_pyramid.js"); });
  }

  function reset(autoplay) {
    if (!plate) return;
    run = new PyrEngine.Run(plate, CFG);
    started = !!autoplay; playing = !!autoplay; hold = 0; acc = 0;
    $("pd-final").textContent = "";
    setStatus(autoplay ? statusFor() : "Press Play: the pyramid search starts at the smallest image");
    render(null);
  }
  function statusFor() {
    return run.L === run.nL - 1
      ? "Level " + run.L + " (coarsest): search ±" + PyrEngine.COARSE_R + " around (0, 0)"
      : "Level " + run.L + ": prediction = 2 × previous, refine ±" + PyrEngine.FINE_R;
  }

  /* ---------- drawing ---------- */
  function drawComposite() {
    var lv = plate.levels[run.L], mx = Math.floor(VIEW_MARGIN * lv.w), my = Math.floor(VIEW_MARGIN * lv.h), cw = lv.w - 2 * mx, chh = lv.h - 2 * my;
    if (outKey !== cw + "x" + chh) { cv.width = cw; cv.height = chh; out = cctx.createImageData(cw, chh); outKey = cw + "x" + chh; }
    var d = out.data, p = 0, g = run.shift.G, r = run.shift.R, B = lv.ch.B, G = lv.ch.G, R = lv.ch.R;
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
  /* view = { win, scores, cur:{G,R} } : either the live level or a finished-level snapshot */
  function drawHeat(c, view) {
    var cvs = $("pd-heat-" + c), ctx = cvs.getContext("2d"), arr = view.scores[c], n = view.win[c].n, mn = Infinity, mx = -Infinity, i;
    for (i = 0; i < arr.length; i++) if (!isNaN(arr[i])) { if (arr[i] < mn) mn = arr[i]; if (arr[i] > mx) mx = arr[i]; }
    var s = cvs.width / n;
    ctx.fillStyle = "#e6e6e1"; ctx.fillRect(0, 0, cvs.width, cvs.height);
    for (i = 0; i < arr.length; i++) {
      if (isNaN(arr[i])) continue;
      ctx.fillStyle = cmap(mx > mn ? (arr[i] - mn) / (mx - mn) : 0.5);
      ctx.fillRect((i % n) * s, Math.floor(i / n) * s, Math.ceil(s), Math.ceil(s));
    }
    var b = -1; for (i = 0; i < arr.length; i++) if (!isNaN(arr[i]) && (b < 0 || arr[i] > arr[b])) b = i;
    if (b >= 0) {
      var bx = (b % n + .5) * s, by = (Math.floor(b / n) + .5) * s, q = Math.min(6, s / 2);
      ctx.strokeStyle = "#e11d1d"; ctx.lineWidth = 2; ctx.beginPath();
      ctx.moveTo(bx - q, by - q); ctx.lineTo(bx + q, by + q); ctx.moveTo(bx + q, by - q); ctx.lineTo(bx - q, by + q); ctx.stroke();
    }
    var cur = view.cur ? view.cur[c] : -1;
    if (cur >= 0) {
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.strokeRect((cur % n) * s + 1, Math.floor(cur / n) * s + 1, Math.max(2, s - 2), Math.max(2, s - 2));
      ctx.strokeStyle = "#000"; ctx.lineWidth = 1; ctx.strokeRect((cur % n) * s + .5, Math.floor(cur / n) * s + .5, Math.max(1, s - 1), Math.max(1, s - 1));
    }
  }
  function readout(c, view, L) {
    var key = c.toLowerCase(), arr = view.scores[c], win = view.win[c], bi = -1, i;
    for (i = 0; i < arr.length; i++) if (!isNaN(arr[i]) && (bi < 0 || arr[i] > arr[bi])) bi = i;
    function sh(ix) { return [win.cx - win.r + ix % win.n, win.cy - win.r + Math.floor(ix / win.n)]; }
    var cur = view.cur ? view.cur[c] : -1, scale = Math.pow(2, L);
    $("pd-" + key + "-try").textContent = cur >= 0 && !isNaN(arr[cur]) ? fs(sh(cur)) + "  ·  " + arr[cur].toFixed(4) : "–";
    $("pd-" + key + "-best").textContent = bi < 0 ? "not tried yet" : fs(sh(bi)) + "  ·  " + arr[bi].toFixed(4);
    var s = bi < 0 ? run.shift[c] : sh(bi);
    $("pd-" + key + "-plate").textContent = L === 0 ? "" : "= (" + s[0] * scale + ", " + s[1] * scale + ") in level 0 pixels (×" + scale + ")";
  }
  function timeHtml(final) {
    var total = plate.tBuild + run.tGrad + run.tSearch;
    var h = "Compute time (this browser): <b>" + fmt(total) + "</b> (pyramid " + fmt(plate.tBuild) + " + setup " + fmt(run.tGrad) + " + search " + fmt(run.tSearch) + ")";
    if (final && run.nL0 > 0) {
      var m = Math.max(Math.abs(run.best.G[0]), Math.abs(run.best.G[1]), Math.abs(run.best.R[0]), Math.abs(run.best.R[1])), single = Math.pow(2 * m + 1, 2);
      h += ". A single-scale search at the largest size: about <b>" + fmt(run.tL0 / run.nL0 * single) + "</b> per channel (estimated from the time of one shift here)";
    }
    return h + ".";
  }
  /* snap: finished-level snapshot, or null for the live level */
  function render(snap) {
    var view = snap || { win: run.win, scores: run.scores, cur: { G: run.k - 1, R: run.k - 1 } };
    var L = snap ? snap.L : run.L;
    drawComposite(); drawHeat("G", view); drawHeat("R", view); readout("G", view, L); readout("R", view, L);
    $("pd-time").innerHTML = timeHtml(run.done);
    if (!run.done) $("pd-tried").innerHTML = "Shifts tried per channel so far: <b>" + (run.tried + Math.max(0, run.k)).toLocaleString() + "</b>";
    renderTracker(); updateButtons();
  }
  function updateButtons() { $("pd-play").textContent = playing ? "Pause" : (run && run.done ? "Replay" : (started ? "Resume" : "Play")); }

  /* ---------- level tracker ---------- */
  function buildTracker() {
    var host = $("pd-tracker"); host.innerHTML = "";
    for (var l = plate.nL - 1; l >= 0; l--) {
      var d = document.createElement("div"); d.className = "pd-step"; d.id = "pd-step-" + l;
      d.innerHTML = "<b>LEVEL " + l + "</b><span>" + plate.levels[l].w + "×" + plate.levels[l].h + "</span><span class=\"r\"></span>";
      host.appendChild(d);
    }
  }
  function renderTracker() {
    if (!run) return;
    for (var l = 0; l < plate.nL; l++) {
      var el = $("pd-step-" + l); if (!el) continue;
      var st = run.hist[l];
      el.className = "pd-step" + (st ? " done" : (l === run.L && started ? " now" : ""));
      el.lastChild.textContent = st ? "G" + fs(st.G).replace(/ /g, "") + " R" + fs(st.R).replace(/ /g, "") : "";
    }
  }

  function finishAndShow() {
    var snap = run.finishLevel();
    if (run.done) {
      playing = false;
      var b = run.best;
      setStatus("Done: G " + fs(b.G) + ", R " + fs(b.R) + " on the plate at this size");
      var nC = (2 * PyrEngine.COARSE_R + 1) * (2 * PyrEngine.COARSE_R + 1), nF = (2 * PyrEngine.FINE_R + 1) * (2 * PyrEngine.FINE_R + 1);
      var m = Math.max(Math.abs(b.G[0]), Math.abs(b.G[1]), Math.abs(b.R[0]), Math.abs(b.R[1]));
      $("pd-tried").innerHTML = "Per channel, all " + run.nL + " levels together, the pyramid tries <b>" + run.tried.toLocaleString() + "</b> shifts (" +
        nC + " + " + (run.nL - 1) + " × " + nF + "); a single-scale search reaching ±" + m + " needs <b>" + Math.pow(2 * m + 1, 2).toLocaleString() + "</b>.";
      $("pd-final").textContent = "At the full 3800×3238 scan these double to about G (" + b.G[0] * 2 + ", " + b.G[1] * 2 + "), R (" + b.R[0] * 2 + ", " + b.R[1] * 2 +
        "). The report's raw-pixel pyramid result is G (6, 61), R (12, 129).";
      $("pd-sr").textContent = "Pyramid alignment complete. Green " + fs(b.G) + ", red " + fs(b.R);
      render(snap);
      return;
    }
    render(snap);
    hold = performance.now() + 1100;
    setStatus(statusFor());
  }

  function loop(now) {
    requestAnimationFrame(loop);
    if (!playing || !run || root.offsetParent === null || now < hold) return;
    var rate = (run.L === run.nL - 1 ? 14 : 0.6) * speedMul;
    acc += rate;
    var steps = Math.floor(acc); acc -= steps;
    if (steps > 0) { var last = run.step(steps); if (last >= 0) render(null); }
    if (run.levelDone()) finishAndShow();
  }
  requestAnimationFrame(loop);

  /* ---------- controls ---------- */
  $("pd-play").onclick = function () {
    if (!run) return;
    if (run.done) { reset(true); return; }
    playing = !playing; started = true; if (playing && run.k === 0) setStatus(statusFor()); renderTracker(); updateButtons();
  };
  $("pd-restart").onclick = function () { reset(true); };
  $("pd-next").onclick = function () {
    if (!run || run.done) return;
    started = true; playing = true;
    run.step(run.nCand); finishAndShow();
  };
  var speeds = [0.25, 1, 4, 16], sp = $("pd-speed");
  sp.onchange = function () { speedMul = speeds[sp.selectedIndex]; };

  document.addEventListener("slidechange", function () {
    var active = frame.classList.contains("active");
    if (active) { if (!plate) load(); else if (!started && !reduce) reset(true); }
    else { playing = false; if (run) updateButtons(); }
  });
  if (frame.classList.contains("active")) load();
})();
