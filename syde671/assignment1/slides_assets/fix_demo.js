/* Live "fix" demo (slide 11).
   Three switches (edge features, zero-mean NCC, 10% crop) and a Run button. Each run is the real pyramid search from
   main.py (see pyramid_engine.js) on plate 01657u scaled x0.5. The result is compared with the all-three-on run. */
(function () {
  "use strict";
  var root = document.getElementById("fix-demo");
  if (!root || !window.PyrEngine) return;
  var $ = function (id) { return document.getElementById(id); };
  var frame = root.closest(".frame");
  var cv = $("fx-canvas"), cctx = cv.getContext("2d");
  var reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  var FINAL = { edges: true, zeroMean: true, cropFrac: 0.10 };
  var ZOOM_W = 0.2126, ZOOM_H = 0.1868;      /* centre detail, 400 x 300 px at level 0 */

  var plate = null, run = null, ref = null, loading = false, playing = false, busy = false, hold = 0, auto = false;
  var queue = [], rows = [], out, outKey = "", firstShown = false, cfgNow = null;

  function fs(s) { return "(" + s[0] + ", " + s[1] + ")"; }
  function cfgFromSwitches() { return { edges: $("fx-edges").checked, zeroMean: $("fx-zm").checked, cropFrac: $("fx-crop").checked ? 0.10 : 0 }; }
  function setSwitches(c) { $("fx-edges").checked = c.edges; $("fx-zm").checked = c.zeroMean; $("fx-crop").checked = c.cropFrac > 0; }
  function nameOf(c) {
    var p = []; if (c.edges) p.push("edges"); if (c.zeroMean) p.push("zero-mean"); if (c.cropFrac > 0) p.push("crop");
    return p.length === 3 ? "All three (final)" : (p.length === 0 ? "None (baseline)" : p.join(" + "));
  }
  function setStatus(t) { $("fx-status").textContent = t; }

  function load() {
    if (loading || plate) return;
    loading = true;
    setStatus("Loading the plate (0.9 MB)…");
    PyrEngine.loadPlate("slides_assets/plate_pyramid_01657u.js", "PLATE_PYR_01657U", function (p) {
      plate = p; loading = false;
      setStatus("Preparing the reference run…");
      setTimeout(function () {                                  /* let the status paint first */
        ref = new PyrEngine.Run(plate, FINAL).runAll();
        root.classList.add("ready");
        run = new PyrEngine.Run(plate, cfgFromSwitches()); busy = false;
        render(null);
        setStatus("Choose switches and press Run");
        if (frame.classList.contains("active") && !reduce && !firstShown) autoDemo();
      }, 30);
    }, function () { setStatus("Could not load slides_assets/plate_pyramid_01657u.js"); });
  }

  /* ---------- running ---------- */
  function start(cfg) {
    if (!plate || !ref) return;
    setSwitches(cfg); cfgNow = cfg;
    run = new PyrEngine.Run(plate, cfg);
    playing = true; busy = true; hold = 0;
    setStatus("Running: " + nameOf(cfg));
    $("fx-run").disabled = true;
    render(null);
  }
  function autoDemo() {
    firstShown = true; auto = true;
    queue = [{ edges: false, zeroMean: false, cropFrac: 0 }, FINAL];
    start(queue.shift());
  }
  function finishRun() {
    playing = false; busy = false; $("fx-run").disabled = false;
    var b = run.best, rb = ref.best;
    var err = Math.max(Math.abs(b.G[0] - rb.G[0]), Math.abs(b.G[1] - rb.G[1]), Math.abs(b.R[0] - rb.R[0]), Math.abs(b.R[1] - rb.R[1]));
    var sp = run.spreads(), spread = (sp.G + sp.R) / 2;
    rows.push({ name: nameOf(cfgNow), G: b.G, R: b.R, err: err, spread: spread });
    if (rows.length > 6) rows.shift();
    setStatus(err === 0 ? "Matches the final result" : "Off by " + err + " px from the final result");
    $("fx-sr").textContent = nameOf(cfgNow) + ": green " + fs(b.G) + ", red " + fs(b.R) + ", " + (err === 0 ? "matches the final result" : err + " pixels off the final result");
    render(run.last); renderTable();
    if (queue.length) { var nxt = queue.shift(); setTimeout(function () { if (auto) start(nxt); }, 1600); }
    else auto = false;
  }

  /* ---------- drawing ---------- */
  function drawComposite() {
    var lv = plate.levels[run.L], zw = Math.round(ZOOM_W * lv.w), zh = Math.round(ZOOM_H * lv.h);
    var x0 = Math.floor((lv.w - zw) / 2), y0 = Math.floor((lv.h - zh) / 2);
    if (outKey !== zw + "x" + zh) { cv.width = zw; cv.height = zh; out = cctx.createImageData(zw, zh); outKey = zw + "x" + zh; }
    var d = out.data, p = 0, g = run.shift.G, r = run.shift.R, B = lv.ch.B, G = lv.ch.G, R = lv.ch.R;
    for (var y = y0; y < y0 + zh; y++) {
      var rr = (y - r[1]) * lv.w - r[0], rg = (y - g[1]) * lv.w - g[0], rb = y * lv.w;
      for (var x = x0; x < x0 + zw; x++) { d[p++] = R[rr + x] * 255; d[p++] = G[rg + x] * 255; d[p++] = B[rb + x] * 255; d[p++] = 255; }
    }
    cctx.putImageData(out, 0, 0);
  }
  var STOPS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  function cmap(t) {
    t = Math.max(0, Math.min(1, t)) * (STOPS.length - 1);
    var i = Math.min(STOPS.length - 2, Math.floor(t)), f = t - i, a = STOPS[i], b = STOPS[i + 1];
    return "rgb(" + Math.round(a[0] + (b[0] - a[0]) * f) + "," + Math.round(a[1] + (b[1] - a[1]) * f) + "," + Math.round(a[2] + (b[2] - a[2]) * f) + ")";
  }
  function drawHeat(c, view) {
    var cvs = $("fx-heat-" + c), ctx = cvs.getContext("2d"), arr = view.scores[c], n = view.win[c].n, mn = Infinity, mx = -Infinity, i;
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
  }
  function render(snap) {
    if (!run) return;
    var view = snap || { win: run.win, scores: run.scores };
    drawComposite(); drawHeat("G", view); drawHeat("R", view);
    var lvl = snap ? snap.L : run.L;
    $("fx-lvl").textContent = busy || snap ? "Level " + lvl + " of " + (plate.nL - 1) + "  ·  G " + fs(run.shift.G) + "  R " + fs(run.shift.R) : "";
  }
  function renderTable() {
    var tb = $("fx-rows"); tb.innerHTML = "";
    rows.slice().reverse().forEach(function (r, i) {
      var tr = document.createElement("tr"); if (r.err === 0) tr.className = "ok"; else tr.className = "bad";
      function td(t) { var d = document.createElement("td"); d.textContent = t; tr.appendChild(d); }
      td(r.name); td(fs(r.G)); td(fs(r.R)); td(r.err === 0 ? "0 px" : r.err + " px"); td(r.spread.toFixed(3));
      tb.appendChild(tr);
    });
  }

  function loop(now) {
    requestAnimationFrame(loop);
    if (!playing || !run || root.offsetParent === null || now < hold) return;
    var n = run.L === run.nL - 1 ? 70 : 4;
    var last = run.step(n); if (last >= 0) render(null);
    if (run.levelDone()) {
      var snap = run.finishLevel();
      if (run.done) { finishRun(); return; }
      render(snap); hold = performance.now() + 280;
    }
  }
  requestAnimationFrame(loop);

  /* ---------- controls ---------- */
  $("fx-run").onclick = function () { if (busy) return; auto = false; queue = []; firstShown = true; start(cfgFromSwitches()); };
  $("fx-base").onclick = function () { if (busy) return; auto = false; queue = []; setSwitches({ edges: false, zeroMean: false, cropFrac: 0 }); setStatus("Baseline selected. Press Run"); };
  $("fx-final").onclick = function () { if (busy) return; auto = false; queue = []; setSwitches(FINAL); setStatus("All three selected. Press Run"); };
  ["fx-edges", "fx-zm", "fx-crop"].forEach(function (id) { $(id).onchange = function () { if (!busy) { auto = false; queue = []; setStatus("Press Run to try this combination"); } }; });

  document.addEventListener("slidechange", function () {
    var active = frame.classList.contains("active");
    if (active) {
      if (!plate) load();
      else if (!firstShown && !reduce && ref) autoDemo();
    } else { auto = false; queue = []; }
  });
  if (frame.classList.contains("active")) load();
})();
