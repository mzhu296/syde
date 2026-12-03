/* Live alignment demo for slides.html.
   Re-runs the exhaustive search from main.py (align_l2 / align_ncc) in the browser on the "cathedral" plate:
   for every integer shift in [-15, 15]^2 it rolls G (then R) onto B, scores the 20-px-cropped overlap with
   L2 and NCC, and shows the composite, both scores, and a heatmap of every shift tried. */
(function () {
  "use strict";
  var root = document.getElementById("align-demo");
  if (!root || !window.CATHEDRAL_PLATE) return;

  var R_ = 15, N = 2 * R_ + 1, CELLS = N * N, BORDER = 20;
  var $ = function (id) { return document.getElementById(id); };
  var cv = $("dm-canvas"), cctx = cv.getContext("2d");
  var hm = $("dm-heat"), hctx = hm.getContext("2d");
  var reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;

  var W, H, B, G, R, outW, outH, bb2;
  var chans, cache, shift, view = "G", metric = "ncc";
  var stage = 0, k = 0, playing = false, holdUntil = 0, acc = 0, started = false, done = false;
  var perFrame = 3, out, tScore = 0, nScore = 0;

  /* ---------- load + split ---------- */
  var img = new Image();
  img.onload = function () {
    var c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
    var x = c.getContext("2d"); x.drawImage(img, 0, 0);
    var d = x.getImageData(0, 0, c.width, c.height).data;
    W = c.width; H = Math.floor(c.height / 3);
    function ch(row0) { var a = new Float32Array(W * H); for (var i = 0; i < W * H; i++) a[i] = d[(row0 * W + i) * 4] / 255; return a; }
    B = ch(0); G = ch(H); R = ch(2 * H);
    chans = { G: G, R: R };
    outW = W - 2 * BORDER; outH = H - 2 * BORDER;
    cv.width = outW; cv.height = outH;
    out = cctx.createImageData(outW, outH);
    bb2 = 0;
    for (var y = BORDER; y < H - BORDER; y++) for (var xx = BORDER; xx < W - BORDER; xx++) { var b = B[y * W + xx]; bb2 += b * b; }
    reset(false);
    root.classList.add("ready");
    var fr = root.closest(".frame");
    if (fr && fr.classList.contains("active") && !reduce) reset(true);
  };
  img.src = window.CATHEDRAL_PLATE;

  /* ---------- scoring (same maths as main.py: np.roll, 20 px crop) ---------- */
  function score(chn, dx, dy) {
    var idx = (dy + R_) * N + (dx + R_);
    if (!isNaN(cache[chn].l2[idx])) return idx;
    var t0 = performance.now(), src = chans[chn], sd = 0, ab = 0, aa = 0;
    for (var y = BORDER; y < H - BORDER; y++) {
      var rb = y * W, ra = (y - dy) * W - dx;
      for (var x = BORDER; x < W - BORDER; x++) {
        var a = src[ra + x], b = B[rb + x], t = a - b;
        sd += t * t; ab += a * b; aa += a * a;
      }
    }
    cache[chn].l2[idx] = Math.sqrt(sd);
    cache[chn].ncc[idx] = ab / Math.sqrt(aa * bb2);
    tScore += performance.now() - t0; nScore++;
    return idx;
  }
  function bests(chn) {
    var c = cache[chn], bl = -1, bn = -1;
    for (var i = 0; i < CELLS; i++) {
      if (isNaN(c.l2[i])) continue;
      if (bl < 0 || c.l2[i] < c.l2[bl]) bl = i;
      if (bn < 0 || c.ncc[i] > c.ncc[bn]) bn = i;
    }
    return { l2: bl, ncc: bn };
  }
  function cellToShift(i) { return [i % N - R_, Math.floor(i / N) - R_]; }

  /* ---------- drawing ---------- */
  function drawComposite() {
    var d = out.data, gdx = shift.G[0], gdy = shift.G[1], rdx = shift.R[0], rdy = shift.R[1], p = 0;
    for (var y = BORDER; y < H - BORDER; y++) {
      var rr = (y - rdy) * W - rdx, rg = (y - gdy) * W - gdx, rb = y * W;
      for (var x = BORDER; x < W - BORDER; x++) {
        d[p++] = R[rr + x] * 255; d[p++] = G[rg + x] * 255; d[p++] = B[rb + x] * 255; d[p++] = 255;
      }
    }
    cctx.putImageData(out, 0, 0);
  }
  var STOPS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  function cmap(t) {
    t = Math.max(0, Math.min(1, t)) * (STOPS.length - 1);
    var i = Math.min(STOPS.length - 2, Math.floor(t)), f = t - i, a = STOPS[i], b = STOPS[i + 1];
    return "rgb(" + Math.round(a[0] + (b[0] - a[0]) * f) + "," + Math.round(a[1] + (b[1] - a[1]) * f) + "," + Math.round(a[2] + (b[2] - a[2]) * f) + ")";
  }
  function drawHeat(curIdx) {
    var arr = cache[view][metric], mn = Infinity, mx = -Infinity, i;
    for (i = 0; i < CELLS; i++) if (!isNaN(arr[i])) { if (arr[i] < mn) mn = arr[i]; if (arr[i] > mx) mx = arr[i]; }
    var s = hm.width / N;
    hctx.fillStyle = "#e6e6e1"; hctx.fillRect(0, 0, hm.width, hm.height);
    for (i = 0; i < CELLS; i++) {
      if (isNaN(arr[i])) continue;
      var t = mx > mn ? (arr[i] - mn) / (mx - mn) : 0.5;
      if (metric === "l2") t = 1 - t;           /* brighter = better for both metrics */
      hctx.fillStyle = cmap(t);
      hctx.fillRect((i % N) * s, Math.floor(i / N) * s, Math.ceil(s), Math.ceil(s));
    }
    var b = bests(view)[metric];
    if (b >= 0) {
      hctx.strokeStyle = "#e11d1d"; hctx.lineWidth = 2;
      var bx = (b % N + .5) * s, by = (Math.floor(b / N) + .5) * s;
      hctx.beginPath(); hctx.moveTo(bx - 6, by - 6); hctx.lineTo(bx + 6, by + 6); hctx.moveTo(bx + 6, by - 6); hctx.lineTo(bx - 6, by + 6); hctx.stroke();
    }
    if (curIdx >= 0) {
      hctx.strokeStyle = "#fff"; hctx.lineWidth = 2;
      hctx.strokeRect((curIdx % N) * s + 1, Math.floor(curIdx / N) * s + 1, s - 2, s - 2);
      hctx.strokeStyle = "#000"; hctx.lineWidth = 1;
      hctx.strokeRect((curIdx % N) * s + .5, Math.floor(curIdx / N) * s + .5, s - 1, s - 1);
    }
  }
  function fmtShift(s) { return "(" + s[0] + ", " + s[1] + ")"; }
  function sign(n) { return n < 0 ? "−" + Math.abs(n) : String(n); }
  function timeText() {
    if (!nScore) return "Compute time (this browser): \u2013";
    var per = tScore / nScore;
    return "Compute time (this browser): " + (tScore < 1000 ? Math.round(tScore) + " ms" : (tScore / 1000).toFixed(2) + " s") +
      " for " + nScore.toLocaleString() + " shifts \u00b7 " + per.toFixed(2) + " ms per shift";
  }
  function updateReadouts(curIdx) {
    $("dm-time").textContent = timeText();
    var c = cache[view], bst = bests(view);
    if (curIdx >= 0 && !isNaN(c.l2[curIdx])) {
      $("dm-l2").textContent = c.l2[curIdx].toFixed(2);
      $("dm-ncc").textContent = c.ncc[curIdx].toFixed(4);
    } else { $("dm-l2").textContent = "–"; $("dm-ncc").textContent = "–"; }
    $("dm-l2-best").textContent = bst.l2 < 0 ? "not tried yet" : c.l2[bst.l2].toFixed(2) + " at " + fmtShift(cellToShift(bst.l2));
    $("dm-ncc-best").textContent = bst.ncc < 0 ? "not tried yet" : c.ncc[bst.ncc].toFixed(4) + " at " + fmtShift(cellToShift(bst.ncc));
    var s = shift[view];
    $("dm-shift").textContent = "dx = " + sign(s[0]) + "   dy = " + sign(s[1]);
    $("dm-dx").value = s[0]; $("dm-dy").value = s[1];
    $("dm-dxv").textContent = sign(s[0]); $("dm-dyv").textContent = sign(s[1]);
    $("dm-heat-cap").textContent = (view === "G" ? "Green" : "Red") + " → Blue: every shift tried";
    var vb = document.querySelectorAll("#align-demo [data-view]");
    for (var i = 0; i < vb.length; i++) vb[i].setAttribute("aria-pressed", String(vb[i].dataset.view === view));
    var mb = document.querySelectorAll("#align-demo [data-metric]");
    for (i = 0; i < mb.length; i++) mb[i].setAttribute("aria-pressed", String(mb[i].dataset.metric === metric));
    $("dm-play").textContent = playing ? "Pause" : (done ? "Replay" : (started ? "Resume" : "Play"));
  }
  function setStatus(t, announce) {
    $("dm-status").textContent = t;
    if (announce) $("dm-sr").textContent = announce;
  }
  function render(curIdx) { drawComposite(); drawHeat(curIdx); updateReadouts(curIdx); }

  /* ---------- state ---------- */
  function reset(autoplay) {
    cache = { G: { l2: new Float32Array(CELLS).fill(NaN), ncc: new Float32Array(CELLS).fill(NaN) },
              R: { l2: new Float32Array(CELLS).fill(NaN), ncc: new Float32Array(CELLS).fill(NaN) } };
    shift = { G: [0, 0], R: [0, 0] };
    tScore = 0; nScore = 0;
    view = "G"; stage = 0; k = 0; acc = 0; holdUntil = 0; done = false; started = !!autoplay; playing = !!autoplay;
    setStatus(autoplay ? "Stage 1 of 2: aligning GREEN to BLUE" : "Press Play: the red and green exposures start unaligned", "");
    render(-1);
  }
  function finishStage() {
    var chn = stage === 0 ? "G" : "R", b = bests(chn).ncc, s = cellToShift(b);
    shift[chn] = s; view = chn;
    var name = chn === "G" ? "Green" : "Red";
    render(b);
    if (stage === 0) {
      setStatus("Best NCC shift for GREEN: " + fmtShift(s), name + " aligned at " + fmtShift(s));
      stage = 1; k = 0; holdUntil = performance.now() + 1300;
      setTimeout(function () { if (playing && stage === 1) { view = "R"; setStatus("Stage 2 of 2: aligning RED to BLUE", ""); } }, 1300);
    } else {
      setStatus("Done: G " + fmtShift(shift.G) + ", R " + fmtShift(shift.R) + " (matches the report)", "Alignment complete. Green " + fmtShift(shift.G) + ", red " + fmtShift(shift.R));
      stage = 2; playing = false; done = true; updateReadouts(b);
    }
  }
  function frame(now) {
    requestAnimationFrame(frame);
    if (!playing || !B || root.offsetParent === null || now < holdUntil) return;
    if (stage === 1 && view !== "R") view = "R";
    acc += perFrame;
    var chn = stage === 0 ? "G" : "R", n = Math.floor(acc), last = -1;
    acc -= n;
    for (var i = 0; i < n && k < CELLS; i++, k++) {
      var s = cellToShift(k);
      shift[chn] = s; last = score(chn, s[0], s[1]);
    }
    if (last >= 0) render(last);
    if (k >= CELLS) finishStage();
  }
  requestAnimationFrame(frame);

  /* ---------- controls ---------- */
  $("dm-play").onclick = function () {
    if (done) { reset(true); return; }
    playing = !playing; started = true;
    if (playing && stage === 0 && k === 0) setStatus("Stage 1 of 2: aligning GREEN to BLUE", "");
    updateReadouts(-1);
  };
  $("dm-restart").onclick = function () { reset(true); };
  var speeds = [0.75, 3, 12, 48];
  var sp = $("dm-speed");
  sp.onchange = function () { perFrame = speeds[sp.selectedIndex]; };
  Array.prototype.forEach.call(document.querySelectorAll("#align-demo [data-view]"), function (b) {
    b.onclick = function () {
      playing = false; view = b.dataset.view;
      var s = shift[view]; setStatus("Your turn: drag the sliders to try shifts for " + (view === "G" ? "GREEN" : "RED"), "");
      render(score(view, s[0], s[1]));
    };
  });
  Array.prototype.forEach.call(document.querySelectorAll("#align-demo [data-metric]"), function (b) {
    b.onclick = function () { metric = b.dataset.metric; var s = shift[view]; render((s[1] + R_) * N + (s[0] + R_)); };
  });
  function manual() {
    if (!B) return;
    playing = false;
    var dx = +$("dm-dx").value, dy = +$("dm-dy").value;
    shift[view] = [dx, dy];
    var idx = score(view, dx, dy);
    setStatus("Your turn: drag the sliders to try shifts for " + (view === "G" ? "GREEN" : "RED"), "");
    render(idx);
  }
  $("dm-dx").oninput = manual; $("dm-dy").oninput = manual;

  /* autoplay the first time the slide is shown (not with reduced motion) */
  document.addEventListener("slidechange", function (e) {
    var f = root.closest(".frame");
    var active = f && f.classList.contains("active");
    if (active && !started && !reduce && B) { reset(true); }
    if (!active) { playing = false; if (B && cache) updateReadouts(-1); }
  });
})();
