/* DeconstruX · neural-network — page interactions, from scratch in JS */

(() => {
  "use strict";

  const DATA = window.NN_DATA;
  if (!DATA) return;

  const $ = (sel) => document.querySelector(sel);

  const COLORS = {
    amber: "#f2b544",
    sky: "#7dd3fc",
    rose: "#fb7185",
    green: "#34d399",
    ink: "#ece9e2",
    muted: "#98a2b3",
    dim: "#6b7280",
    line: "rgba(255,255,255,.10)",
    grid: "rgba(255,255,255,.055)",
    gridStrong: "rgba(255,255,255,.10)",
  };
  const MONO = '11px "SFMono-Regular", Menlo, Consolas, monospace';
  const SANS = '11px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';

  /* ───────── data ───────── */

  function decode(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const view = new DataView(bytes.buffer);
    const out = new Float32Array(bytes.length / 4);
    for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
  }

  const W = {
    w1: decode(DATA.weights.w1),
    b1: decode(DATA.weights.b1),
    w2: decode(DATA.weights.w2),
    b2: decode(DATA.weights.b2),
  };

  const sigmoid = (z) => 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, z))));

  function forward(pixels) {
    const x = new Float32Array(784);
    for (let i = 0; i < 784; i++) x[i] = (pixels[i] / 255) * 0.99 + 0.01;
    const h = new Float32Array(100);
    for (let j = 0; j < 100; j++) {
      let z = W.b1[j];
      const row = j * 784;
      for (let i = 0; i < 784; i++) z += W.w1[row + i] * x[i];
      h[j] = sigmoid(z);
    }
    const o = new Float32Array(10);
    for (let k = 0; k < 10; k++) {
      let z = W.b2[k];
      const row = k * 100;
      for (let j = 0; j < 100; j++) z += W.w2[row + j] * h[j];
      o[k] = sigmoid(z);
    }
    return { x, h, o };
  }

  function gradients(fwd, label) {
    const target = new Float32Array(10).fill(0.01);
    target[label] = 0.99;
    const dOut = new Float32Array(10);
    for (let k = 0; k < 10; k++) {
      const o = fwd.o[k];
      dOut[k] = (o - target[k]) * o * (1 - o);
    }
    const dHid = new Float32Array(100);
    for (let j = 0; j < 100; j++) {
      let sum = 0;
      for (let k = 0; k < 10; k++) sum += dOut[k] * W.w2[k * 100 + j];
      const h = fwd.h[j];
      dHid[j] = sum * h * (1 - h);
    }
    return { target, dOut, dHid };
  }

  /* ───────── canvas helpers ───────── */

  function fit(canvas, cssHeight) {
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(1, Math.round(rect.width || canvas.parentElement.clientWidth));
    const height = Math.max(1, Math.round(cssHeight || rect.height || 200));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, w: width, h: height };
  }

  function text(ctx, value, x, y, color = COLORS.dim, align = "left", font = MONO) {
    ctx.fillStyle = color;
    ctx.font = font;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillText(value, x, y);
  }

  /* ───────── 00 · warmup ───────── */

  const LINE_PTS = [
    [0.10, 0.82],
    [0.22, 1.02],
    [0.35, 1.08],
    [0.48, 1.40],
    [0.60, 1.52],
    [0.72, 1.80],
    [0.85, 1.94],
  ];

  function drawLineDemo() {
    const canvas = $("#lineCanvas");
    if (!canvas) return;
    const wEl = $("#lineW");
    const bEl = $("#lineB");
    const wgt = wEl ? Number(wEl.value) : 1.6;
    const bias = bEl ? Number(bEl.value) : 0.6;

    const { ctx, w, h } = fit(canvas, 230);
    const m = { l: 30, r: 14, t: 14, b: 24 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const X = (x) => m.l + x * pw;
    const Y = (y) => m.t + (1 - y / 3.2) * ph;

    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    for (let y = 0; y <= 3; y++) {
      ctx.beginPath();
      ctx.moveTo(X(0), Y(y));
      ctx.lineTo(X(1), Y(y));
      ctx.stroke();
      text(ctx, String(y), m.l - 7, Y(y), COLORS.dim, "right");
    }
    for (let x = 0; x <= 1; x += 0.5) {
      ctx.beginPath();
      ctx.moveTo(X(x), Y(0));
      ctx.lineTo(X(x), Y(3.2));
      ctx.stroke();
      text(ctx, x.toFixed(1), X(x), h - 11, COLORS.dim, "center");
    }

    // 每个点到直线的竖直误差
    ctx.save();
    ctx.beginPath();
    ctx.rect(m.l, m.t, pw, ph);
    ctx.clip();

    ctx.strokeStyle = "rgba(251,113,133,.45)";
    ctx.setLineDash([3, 3]);
    for (const [x, y] of LINE_PTS) {
      const yHat = wgt * x + bias;
      ctx.beginPath();
      ctx.moveTo(X(x), Y(y));
      ctx.lineTo(X(x), Y(yHat));
      ctx.stroke();
    }
    ctx.setLineDash([]);

    ctx.strokeStyle = COLORS.amber;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(X(0), Y(bias));
    ctx.lineTo(X(1), Y(wgt + bias));
    ctx.stroke();

    for (const [x, y] of LINE_PTS) {
      ctx.beginPath();
      ctx.arc(X(x), Y(y), 3.5, 0, Math.PI * 2);
      ctx.fillStyle = COLORS.ink;
      ctx.fill();
    }
    ctx.restore();

    if ($("#lineWOut")) $("#lineWOut").textContent = wgt.toFixed(1);
    if ($("#lineBOut")) $("#lineBOut").textContent = bias.toFixed(1);
    if ($("#lineEq")) {
      $("#lineEq").textContent = `ŷ = ${wgt.toFixed(1)}x ${bias < 0 ? "−" : "+"} ${Math.abs(bias).toFixed(1)}`;
    }
  }

  const XOR_PTS = [
    [0.25, 0.25, 0],
    [0.25, 0.75, 1],
    [0.75, 0.25, 1],
    [0.75, 0.75, 0],
  ];

  function drawXor() {
    const canvas = $("#xorCanvas");
    if (!canvas) return;
    const wEl = $("#xorW");
    const bEl = $("#xorB");
    const wgt = wEl ? Number(wEl.value) : 0;
    const bias = bEl ? Number(bEl.value) : 0.5;

    const { ctx, w, h } = fit(canvas, 230);
    const m = { l: 30, r: 14, t: 14, b: 24 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const X = (x) => m.l + x * pw;
    const Y = (y) => m.t + (1 - y) * ph;
    const lineY = (x) => wgt * x + bias;

    ctx.save();
    ctx.beginPath();
    ctx.rect(m.l, m.t, pw, ph);
    ctx.clip();

    // 线以上判 1，线以下判 0
    ctx.fillStyle = "rgba(242,181,68,.10)";
    ctx.beginPath();
    ctx.moveTo(X(0), Y(lineY(0)));
    ctx.lineTo(X(1), Y(lineY(1)));
    ctx.lineTo(X(1), Y(1));
    ctx.lineTo(X(0), Y(1));
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = "rgba(125,211,252,.07)";
    ctx.beginPath();
    ctx.moveTo(X(0), Y(lineY(0)));
    ctx.lineTo(X(1), Y(lineY(1)));
    ctx.lineTo(X(1), Y(0));
    ctx.lineTo(X(0), Y(0));
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    for (let t = 0; t <= 1; t += 0.5) {
      ctx.beginPath();
      ctx.moveTo(X(0), Y(t));
      ctx.lineTo(X(1), Y(t));
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(X(t), Y(0));
      ctx.lineTo(X(t), Y(1));
      ctx.stroke();
    }

    ctx.strokeStyle = COLORS.rose;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(X(0), Y(lineY(0)));
    ctx.lineTo(X(1), Y(lineY(1)));
    ctx.stroke();
    ctx.restore();

    text(ctx, "x₁", w - m.r, h - 11, COLORS.dim, "right");
    text(ctx, "x₂", m.l - 7, m.t + 2, COLORS.dim, "right");

    let miss = 0;
    for (const [x, y, label] of XOR_PTS) {
      const pred = y > lineY(x) ? 1 : 0;
      const wrong = pred !== label;
      if (wrong) miss++;
      ctx.beginPath();
      ctx.rect(X(x) - 4, Y(y) - 4, 8, 8);
      ctx.fillStyle = label ? COLORS.amber : COLORS.sky;
      ctx.fill();
      if (wrong) {
        ctx.strokeStyle = COLORS.rose;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(X(x), Y(y), 8, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    if ($("#xorWOut")) $("#xorWOut").textContent = wgt.toFixed(1);
    if ($("#xorBOut")) $("#xorBOut").textContent = bias.toFixed(1);
    if ($("#xorMiss")) $("#xorMiss").textContent = String(miss);
  }

  function bindWarmup() {
    const pairs = [
      ["#lineW", "#lineB", drawLineDemo],
      ["#xorW", "#xorB", drawXor],
    ];
    for (const [a, b, draw] of pairs) {
      const ea = $(a);
      const eb = $(b);
      if (!ea || !eb) continue;
      ea.addEventListener("input", draw);
      eb.addEventListener("input", draw);
    }
  }

  /* ───────── 01 · predictor ───────── */

  const PRED = {
    points: [
      [0.08, 1.16],
      [0.22, 1.47],
      [0.38, 1.73],
      [0.55, 2.12],
      [0.72, 2.43],
      [0.88, 2.79],
    ],
    w: 0,
    b: 0,
    lr: 0.1,
  };

  function drawPredictor() {
    const canvas = $("#predictorCanvas");
    if (!canvas) return;
    const { ctx, w, h } = fit(canvas, 300);
    const m = { l: 38, r: 20, t: 14, b: 26 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const X = (x) => m.l + x * pw;
    const Y = (y) => m.t + (1 - y / 3.2) * ph;

    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    for (let y = 0; y <= 3; y++) {
      ctx.beginPath();
      ctx.moveTo(X(0), Y(y));
      ctx.lineTo(X(1), Y(y));
      ctx.stroke();
      text(ctx, y.toFixed(0), m.l - 8, Y(y), COLORS.dim, "right");
    }
    for (let x = 0; x <= 1; x += 0.25) {
      ctx.beginPath();
      ctx.moveTo(X(x), Y(0));
      ctx.lineTo(X(x), Y(3.2));
      ctx.stroke();
      text(ctx, x.toFixed(2), X(x), h - 12, COLORS.dim, "center");
    }

    ctx.strokeStyle = COLORS.amber;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(X(0), Y(PRED.b));
    ctx.lineTo(X(1), Y(PRED.w + PRED.b));
    ctx.stroke();

    for (const [x, y] of PRED.points) {
      ctx.beginPath();
      ctx.arc(X(x), Y(y), 3.5, 0, Math.PI * 2);
      ctx.fillStyle = COLORS.ink;
      ctx.fill();
    }

    let mse = 0;
    for (const [x, y] of PRED.points) {
      const e = PRED.w * x + PRED.b - y;
      mse += e * e;
    }
    mse /= PRED.points.length;

    $("#predW").textContent = PRED.w.toFixed(2);
    $("#predB").textContent = PRED.b.toFixed(2);
    $("#predErr").textContent = mse.toFixed(4);
  }

  function predictorStep() {
    let dw = 0;
    let db = 0;
    for (const [x, y] of PRED.points) {
      const e = PRED.w * x + PRED.b - y;
      dw += (2 * e * x) / PRED.points.length;
      db += (2 * e) / PRED.points.length;
    }
    PRED.w -= PRED.lr * dw;
    PRED.b -= PRED.lr * db;
  }

  let predTimer = null;
  let predPlaying = false;

  function predSpeed() {
    const el = $("#predSpeed");
    return el ? Math.max(1, Number(el.value)) : 6;
  }

  function armPredTimer() {
    clearInterval(predTimer);
    predTimer = setInterval(() => {
      predictorStep();
      drawPredictor();
    }, 1000 / predSpeed());
  }

  function setPredPlaying(on) {
    predPlaying = on;
    clearInterval(predTimer);
    predTimer = null;
    const btn = $("#predAuto");
    if (btn) {
      btn.textContent = on ? "暂停" : "自动播放";
      btn.setAttribute("aria-pressed", String(on));
    }
    if (on) {
      predictorStep();
      drawPredictor();
      armPredTimer();
    }
  }

  /* ───────── 02 · one-hot ───────── */

  function buildOnehot() {
    const host = $("#onehot");
    if (!host) return;
    for (let d = 0; d < 10; d++) {
      const cell = document.createElement("div");
      cell.className = "cell" + (d === 3 ? " on" : "");
      cell.innerHTML = `<span class="val">${d === 3 ? "0.99" : "0.01"}</span><span class="cls">${d}</span>`;
      host.appendChild(cell);
    }
  }

  /* ───────── 03 · sigmoid ───────── */

  let sigZ = 0;

  function drawSigmoid() {
    const canvas = $("#sigmoidCanvas");
    if (!canvas) return;
    const { ctx, w, h } = fit(canvas, 260);
    const m = { l: 34, r: 14, t: 14, b: 26 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const X = (z) => m.l + ((z + 6) / 12) * pw;
    const Y = (a) => m.t + (1 - a) * ph;

    ctx.strokeStyle = COLORS.grid;
    for (const z of [-6, -3, 0, 3, 6]) {
      ctx.beginPath();
      ctx.moveTo(X(z), Y(0));
      ctx.lineTo(X(z), Y(1));
      ctx.stroke();
      text(ctx, z.toFixed(0), X(z), h - 12, COLORS.dim, "center");
    }
    for (const a of [0, 0.5, 1]) {
      ctx.beginPath();
      ctx.moveTo(X(-6), Y(a));
      ctx.lineTo(X(6), Y(a));
      ctx.stroke();
      text(ctx, a.toFixed(1), m.l - 7, Y(a), COLORS.dim, "right");
    }

    ctx.strokeStyle = COLORS.amber;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const z = -6 + (i / 120) * 12;
      const x = X(z);
      const y = Y(sigmoid(z));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    const a = sigmoid(sigZ);
    const px = X(sigZ);
    const py = Y(a);
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = COLORS.line;
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(px, Y(0));
    ctx.moveTo(px, py);
    ctx.lineTo(X(-6), py);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.beginPath();
    ctx.arc(px, py, 5, 0, Math.PI * 2);
    ctx.fillStyle = COLORS.sky;
    ctx.fill();
    ctx.strokeStyle = "#090c11";
    ctx.lineWidth = 2;
    ctx.stroke();

    text(ctx, "σ(z)", 10, 14, COLORS.amber, "left");
    text(ctx, a.toFixed(3), Math.min(px + 10, w - 40), Math.max(py - 12, 12), COLORS.sky);
    $("#sigZ").textContent = sigZ.toFixed(1);
    $("#sigOut").textContent = a.toFixed(3);
  }

  /* ───────── 04 · gradient descent ───────── */

  const DESC = { theta: 0, lr: 0.1 };
  const loss1d = (t) => (t - 1.2) ** 2 + 0.4;

  function drawDescent() {
    const canvas = $("#descentCanvas");
    if (!canvas) return;
    const { ctx, w, h } = fit(canvas, 300);
    const m = { l: 34, r: 14, t: 16, b: 28 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const X = (t) => m.l + ((t + 0.6) / 4.0) * pw;
    const Y = (l) => m.t + (1 - l / 5) * ph;

    ctx.strokeStyle = COLORS.grid;
    for (let l = 0; l <= 4; l++) {
      ctx.beginPath();
      ctx.moveTo(X(-0.6), Y(l));
      ctx.lineTo(X(3.4), Y(l));
      ctx.stroke();
      text(ctx, l.toFixed(0), m.l - 7, Y(l), COLORS.dim, "right");
    }
    for (let t = -0.5; t <= 3.4; t += 1) {
      ctx.beginPath();
      ctx.moveTo(X(t), Y(0));
      ctx.lineTo(X(t), Y(5));
      ctx.stroke();
      text(ctx, t.toFixed(1), X(t), h - 12, COLORS.dim, "center");
    }

    ctx.strokeStyle = COLORS.amber;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (let i = 0; i <= 160; i++) {
      const t = -0.6 + (i / 160) * 4;
      const x = X(t);
      const y = Y(Math.min(5, loss1d(t)));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    const t = DESC.theta;
    const g = 2 * (t - 1.2);
    const l = loss1d(t);

    if (t > -0.6 && t < 3.4) {
      // tangent
      const x1 = X(t - 0.55);
      const y1 = Y(l - g * 0.55);
      const x2 = X(t + 0.55);
      const y2 = Y(l + g * 0.55);
      ctx.strokeStyle = "rgba(125,211,252,.45)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      const next = t - DESC.lr * g;
      if (next > -0.6 && next < 3.4) {
        ctx.strokeStyle = COLORS.rose;
        ctx.beginPath();
        ctx.moveTo(X(t), Y(l));
        ctx.lineTo(X(next), Y(loss1d(next)));
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(X(next), Y(loss1d(next)), 4, 0, Math.PI * 2);
        ctx.strokeStyle = COLORS.rose;
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(X(t), Y(l), 5, 0, Math.PI * 2);
      ctx.fillStyle = COLORS.sky;
      ctx.fill();
    } else {
      text(ctx, "θ 已飞出画面", w / 2, h / 2, COLORS.rose, "center");
    }

    $("#descentTheta").textContent = t.toFixed(2);
    $("#descentLoss").textContent = l.toFixed(3);
    $("#descentGrad").textContent = g.toFixed(2);
  }

  function descentStep() {
    DESC.theta = DESC.theta - DESC.lr * 2 * (DESC.theta - 1.2);
  }

  /* ───────── 06 · forward ───────── */

  const state = { digit: 3, fwd: null };

  function currentSample() {
    return DATA.samples.find((s) => s.label === state.digit) || DATA.samples[0];
  }

  function buildPicker() {
    const host = $("#digitPicker");
    if (!host) return;
    for (let d = 0; d < 10; d++) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = String(d);
      btn.setAttribute("aria-pressed", String(d === state.digit));
      if (d === state.digit) btn.classList.add("active");
      btn.addEventListener("click", () => {
        state.digit = d;
        for (const el of host.children) {
          el.classList.toggle("active", Number(el.textContent) === d);
          el.setAttribute("aria-pressed", String(Number(el.textContent) === d));
        }
        state.fwd = forward(currentSample().pixels);
        renderForward();
        renderBackprop();
      });
      host.appendChild(btn);
    }
  }

  function drawDigit(canvas, pixels, size) {
    const { ctx, w } = fit(canvas, size);
    const cell = w / 28;
    ctx.fillStyle = "#070a0e";
    ctx.fillRect(0, 0, w, w);
    for (let i = 0; i < 784; i++) {
      const v = pixels[i];
      if (v < 4) continue;
      const r = Math.min(255, 230 + v * 0.1);
      const g = Math.min(255, 225 + v * 0.1);
      const b = Math.min(255, 210 + v * 0.12);
      ctx.fillStyle = `rgba(${r | 0},${g | 0},${b | 0},${(v / 255) * 0.98})`;
      const x = (i % 28) * cell;
      const y = Math.floor(i / 28) * cell;
      ctx.fillRect(x, y, cell + 0.4, cell + 0.4);
    }
  }

  function renderForward() {
    if (!state.fwd) state.fwd = forward(currentSample().pixels);
    const fwd = state.fwd;

    drawDigit($("#digitCanvas"), currentSample().pixels, 196);

    const hid = fit($("#hiddenCanvas"), 120);
    {
      const { ctx, w, h } = hid;
      const base = h - 12;
      const bw = w / 100;
      for (let i = 0; i < 100; i++) {
        const v = fwd.h[i];
        const bh = Math.max(1, v * (h - 22));
        ctx.fillStyle = `rgba(242,181,68,${0.25 + 0.75 * v})`;
        ctx.fillRect(i * bw, base - bh, Math.max(1.5, bw - 1.2), bh);
      }
      ctx.strokeStyle = COLORS.line;
      ctx.beginPath();
      ctx.moveTo(0, base + 0.5);
      ctx.lineTo(w, base + 0.5);
      ctx.stroke();
      text(ctx, "0", 0, h - 4, COLORS.dim);
      text(ctx, "1", 0, 8, COLORS.dim);
    }

    const out = fit($("#outputCanvas"), 230);
    {
      const { ctx, w, h } = out;
      const rowH = h / 10;
      let best = 0;
      for (let k = 1; k < 10; k++) if (fwd.o[k] > fwd.o[best]) best = k;
      const barX = 26;
      const barW = Math.max(30, w - 92);
      for (let k = 0; k < 10; k++) {
        const y = k * rowH + rowH / 2;
        const p = fwd.o[k];
        ctx.fillStyle = "rgba(255,255,255,.04)";
        ctx.fillRect(barX, y - 6, barW, 12);
        ctx.fillStyle = k === best ? COLORS.amber : "rgba(152,162,179,.45)";
        ctx.fillRect(barX, y - 6, Math.max(1, Math.min(1, p) * barW), 12);
        text(ctx, String(k), 8, y, k === best ? COLORS.amber : COLORS.muted);
        text(ctx, (p * 100).toFixed(1) + "%", w - 6, y, k === best ? COLORS.amber : COLORS.dim, "right");
      }
      $("#forwardVerdict").textContent = `预测 ${best} · 输出值 ${fwd.o[best].toFixed(2)}`;
    }
  }

  /* ───────── 07 · backprop ───────── */

  let backFwd = null;

  function renderBackprop() {
    const sample = currentSample();
    backFwd = forward(sample.pixels);
    const { dOut, dHid } = gradients(backFwd, sample.label);
    $("#backDigit").textContent = String(sample.label);

    const oc = fit($("#deltaOutCanvas"), 190);
    {
      const { ctx, w, h } = oc;
      const rowH = h / 10;
      const mid = w * 0.5;
      const half = w * 0.38;
      let maxAbs = 1e-6;
      for (let k = 0; k < 10; k++) maxAbs = Math.max(maxAbs, Math.abs(dOut[k]));
      for (let k = 0; k < 10; k++) {
        const y = k * rowH + rowH / 2;
        const v = dOut[k];
        const len = (Math.abs(v) / maxAbs) * half;
        ctx.fillStyle = v >= 0 ? "rgba(125,211,252,.85)" : "rgba(251,113,133,.85)";
        ctx.fillRect(v >= 0 ? mid : mid - len, y - 5, Math.max(1, len), 10);
        text(ctx, String(k), 4, y, COLORS.muted);
        text(ctx, v.toFixed(4), w - 4, y, COLORS.dim, "right");
      }
      ctx.strokeStyle = COLORS.line;
      ctx.beginPath();
      ctx.moveTo(mid + 0.5, 0);
      ctx.lineTo(mid + 0.5, h);
      ctx.stroke();
      text(ctx, "δ", 10, 10, COLORS.dim);
    }

    const hc = fit($("#deltaHiddenCanvas"), 160);
    {
      const { ctx, w, h } = hc;
      const top = Array.from(dHid)
        .map((v, i) => ({ i, v }))
        .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
        .slice(0, 10);
      const maxAbs = Math.abs(top[0].v) || 1;
      const rowH = h / 10;
      for (let r = 0; r < 10; r++) {
        const { i, v } = top[r];
        const y = r * rowH + rowH / 2;
        const len = (Math.abs(v) / maxAbs) * (w - 76);
        text(ctx, "#" + i, 2, y, COLORS.muted);
        ctx.fillStyle = "rgba(255,255,255,.04)";
        ctx.fillRect(34, y - 5, w - 76, 10);
        ctx.fillStyle = v >= 0 ? "rgba(125,211,252,.85)" : "rgba(251,113,133,.85)";
        ctx.fillRect(v >= 0 ? 34 : 34, y - 5, Math.max(1, len), 10);
        text(ctx, v.toFixed(3), w - 2, y, COLORS.dim, "right");
      }
    }
  }

  /* ───────── 09 · gallery ───────── */

  function buildGallery() {
    const host = $("#gallery");
    if (!host) return;
    DATA.gallery.forEach((item) => {
      const fig = document.createElement("figure");
      const canvas = document.createElement("canvas");
      canvas.width = 56;
      canvas.height = 56;
      const cap = document.createElement("figcaption");
      cap.textContent = String(item.label);
      fig.appendChild(canvas);
      fig.appendChild(cap);
      const holder = { canvas, pixels: item.pixels };
      fig._item = holder;
      host.appendChild(fig);
    });
  }

  function renderGallery() {
    const host = $("#gallery");
    if (!host) return;
    for (const fig of host.children) {
      const { canvas, pixels } = fig._item;
      const size = Math.max(40, Math.round(canvas.getBoundingClientRect().width));
      drawDigit(canvas, pixels, size);
    }
  }

  /* ───────── 10 · draw pad ───────── */

  const PAD = {
    src: document.createElement("canvas"),
    size: 280,
    drawing: false,
    last: null,
    probs: null,
    guess: null,
  };
  PAD.src.width = PAD.size;
  PAD.src.height = PAD.size;
  const padSrcCtx = PAD.src.getContext("2d");
  padSrcCtx.fillStyle = "#000";
  padSrcCtx.fillRect(0, 0, PAD.size, PAD.size);
  padSrcCtx.strokeStyle = "#fff";
  padSrcCtx.fillStyle = "#fff";
  padSrcCtx.lineCap = "round";
  padSrcCtx.lineJoin = "round";
  padSrcCtx.lineWidth = 17;

  function blitPad() {
    const canvas = $("#padCanvas");
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const size = Math.max(120, Math.round(rect.width));
    const { ctx } = fit(canvas, size);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(PAD.src, 0, 0, size, size);
  }

  function padPoint(evt) {
    const rect = $("#padCanvas").getBoundingClientRect();
    return {
      x: ((evt.clientX - rect.left) / rect.width) * PAD.size,
      y: ((evt.clientY - rect.top) / rect.height) * PAD.size,
    };
  }

  function padDown(evt) {
    evt.preventDefault();
    PAD.drawing = true;
    PAD.last = padPoint(evt);
    $("#padCanvas").setPointerCapture(evt.pointerId);
    padMove(evt);
  }

  function padMove(evt) {
    if (!PAD.drawing) return;
    evt.preventDefault();
    const p = padPoint(evt);
    padSrcCtx.beginPath();
    padSrcCtx.moveTo(PAD.last.x, PAD.last.y);
    padSrcCtx.lineTo(p.x, p.y);
    padSrcCtx.stroke();
    padSrcCtx.beginPath();
    padSrcCtx.arc(p.x, p.y, padSrcCtx.lineWidth / 2, 0, Math.PI * 2);
    padSrcCtx.fill();
    PAD.last = p;
    blitPad();
    schedulePadPredict();
  }

  function padUp(evt) {
    if (!PAD.drawing) return;
    PAD.drawing = false;
    PAD.last = null;
    try { $("#padCanvas").releasePointerCapture(evt.pointerId); } catch (_) { /* noop */ }
    schedulePadPredict();
  }

  let padQueued = false;

  function schedulePadPredict() {
    if (padQueued) return;
    padQueued = true;
    requestAnimationFrame(() => {
      padQueued = false;
      predictPad();
    });
  }

  function centerDigit(pixels) {
    const tmp = document.createElement("canvas");
    tmp.width = 28;
    tmp.height = 28;
    const tctx = tmp.getContext("2d", { willReadFrequently: true });
    tctx.fillStyle = "#000";
    tctx.fillRect(0, 0, 28, 28);
    tctx.imageSmoothingEnabled = true;
    tctx.imageSmoothingQuality = "high";
    tctx.drawImage(PAD.src, 0, 0, PAD.size, PAD.size, 0, 0, 28, 28);

    const raw = tctx.getImageData(0, 0, 28, 28).data;
    let minX = 28, minY = 28, maxX = -1, maxY = -1;
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        if (raw[(y * 28 + x) * 4] > 12) {
          minX = Math.min(minX, x);
          maxX = Math.max(maxX, x);
          minY = Math.min(minY, y);
          maxY = Math.max(maxY, y);
        }
      }
    }
    if (maxX < 0) return null;

    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const scale = 20 / Math.max(bw, bh);
    const dw = Math.max(1, bw * scale);
    const dh = Math.max(1, bh * scale);
    const out = document.createElement("canvas");
    out.width = 28;
    out.height = 28;
    const octx = out.getContext("2d", { willReadFrequently: true });
    octx.fillStyle = "#000";
    octx.fillRect(0, 0, 28, 28);
    octx.imageSmoothingEnabled = true;
    octx.imageSmoothingQuality = "high";
    octx.drawImage(tmp, minX, minY, bw, bh, (28 - dw) / 2, (28 - dh) / 2, dw, dh);

    const data = octx.getImageData(0, 0, 28, 28).data;
    const flat = new Uint8Array(784);
    let ink = 0;
    for (let i = 0; i < 784; i++) {
      flat[i] = data[i * 4];
      if (flat[i] > 20) ink++;
    }
    return ink > 4 ? flat : null;
  }

  function renderPadBars(probs, best) {
    const { ctx, w, h } = fit($("#drawBars"), 250);
    const rowH = h / 10;
    const barX = 26;
    const barW = Math.max(40, w - 92);
    for (let k = 0; k < 10; k++) {
      const y = k * rowH + rowH / 2;
      ctx.fillStyle = "rgba(255,255,255,.04)";
      ctx.fillRect(barX, y - 6, barW, 12);
      if (probs) {
        ctx.fillStyle = k === best ? COLORS.amber : "rgba(152,162,179,.4)";
        ctx.fillRect(barX, y - 6, Math.max(1, probs[k] * barW), 12);
      }
      text(ctx, String(k), 8, y, k === best ? COLORS.amber : COLORS.muted);
      text(
        ctx,
        probs ? (probs[k] * 100).toFixed(0) + "%" : "—",
        w - 6,
        y,
        k === best ? COLORS.amber : COLORS.dim,
        "right"
      );
    }
  }

  function predictPad() {
    const pixels = centerDigit();
    if (!pixels) {
      PAD.probs = null;
      PAD.guess = null;
      $("#drawGuess").innerHTML = "—";
      $("#drawCaption").textContent = "画完之后，这里会显示十个输出值和置信度。";
      renderPadBars(null, -1);
      return;
    }
    const fwd = forward(pixels);
    PAD.probs = fwd.o;
    let best = 0;
    for (let k = 1; k < 10; k++) if (fwd.o[k] > fwd.o[best]) best = k;
    PAD.guess = best;
    $("#drawGuess").innerHTML = `${best}<span>输出值 ${fwd.o[best].toFixed(2)}</span>`;

    const top = Array.from(fwd.o)
      .map((p, k) => ({ k, p }))
      .sort((a, b) => b.p - a.p)
      .slice(0, 3)
      .map(({ k, p }) => `${k} ${(p * 100).toFixed(0)}%`)
      .join(" · ");
    $("#drawCaption").textContent = `前三名：${top}。笔画裁出后居中到 28 × 28 画布，内容缩到 20 × 20。`;

    renderPadBars(fwd.o, best);
  }

  function clearPad() {
    padSrcCtx.fillStyle = "#000";
    padSrcCtx.fillRect(0, 0, PAD.size, PAD.size);
    PAD.probs = null;
    PAD.guess = null;
    blitPad();
    predictPad();
  }

  /* ───────── 11 · training ───────── */

  function drawCurve() {
    const canvas = $("#curveCanvas");
    if (!canvas) return;
    const { ctx, w, h } = fit(canvas, 300);
    const hist = DATA.history;
    const m = { l: 42, r: 46, t: 34, b: 26 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const maxLoss = Math.max(...hist.map((d) => d.train_loss)) * 1.08;
    const X = (i) => m.l + (i / (hist.length - 1 || 1)) * pw;
    const YL = (v) => m.t + (1 - v / maxLoss) * ph;
    const YA = (v) => m.t + (1 - (v - 90) / 10) * ph;

    ctx.strokeStyle = COLORS.gridStrong;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = m.t + (i / 4) * ph;
      ctx.beginPath();
      ctx.moveTo(m.l, y);
      ctx.lineTo(w - m.r, y);
      ctx.stroke();
      const lossVal = maxLoss * (1 - i / 4);
      const accVal = 90 + 10 * (1 - i / 4);
      text(ctx, lossVal.toFixed(3), m.l - 6, y, "rgba(251,113,133,.7)", "right");
      text(ctx, accVal.toFixed(0) + "%", w - m.r + 6, y, "rgba(242,181,68,.7)", "left");
    }
    hist.forEach((d, i) => text(ctx, String(d.epoch), X(i), h - 12, COLORS.dim, "center"));

    const line = (points, color, dash = []) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.setLineDash(dash);
      ctx.beginPath();
      points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
      ctx.setLineDash([]);
      for (const [x, y] of points) {
        ctx.beginPath();
        ctx.arc(x, y, 2.6, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      }
    };

    line(hist.map((d, i) => [X(i), YA(d.train_acc * 100)]), COLORS.amber);
    line(hist.map((d, i) => [X(i), YA(d.test_acc * 100)]), COLORS.sky);
    line(hist.map((d, i) => [X(i), YL(d.train_loss)]), COLORS.rose, [5, 4]);

    const legend = [
      ["训练准确率", COLORS.amber],
      ["测试准确率", COLORS.sky],
      ["训练损失", COLORS.rose],
    ];
    let lx = m.l;
    for (const [label, color] of legend) {
      ctx.fillStyle = color;
      ctx.fillRect(lx, 12, 8, 3);
      text(ctx, label, lx + 12, 14, COLORS.muted);
      lx += 12 + ctx.measureText(label).width * 0.82 + 22;
    }

    text(ctx, "损失", 8, 18, COLORS.rose);
    text(ctx, "准确率", w - 8, 18, COLORS.amber, "right");
  }

  const gridHover = { cell: -1 };

  function drawWeightGrid() {
    const canvas = $("#weightGrid");
    if (!canvas) return;
    const size = Math.max(240, Math.round(canvas.getBoundingClientRect().width));
    const { ctx } = fit(canvas, size);
    const cell = size / 10;
    const inner = cell - 2;
    for (let j = 0; j < 100; j++) {
      const cx = (j % 10) * cell + 1;
      const cy = Math.floor(j / 10) * cell + 1;
      let maxAbs = 0;
      const row = j * 784;
      for (let i = 0; i < 784; i++) maxAbs = Math.max(maxAbs, Math.abs(W.w1[row + i]));
      maxAbs = Math.max(maxAbs, 1e-6);
      const px = inner / 28;
      for (let i = 0; i < 784; i++) {
        const v = W.w1[row + i] / maxAbs;
        if (Math.abs(v) < 0.03) continue;
        const a = Math.pow(Math.abs(v), 0.7);
        ctx.fillStyle = v >= 0
          ? `rgba(242,181,68,${a})`
          : `rgba(125,211,252,${a})`;
        ctx.fillRect(
          cx + (i % 28) * px,
          cy + Math.floor(i / 28) * px,
          px + 0.4,
          px + 0.4
        );
      }
    }
    if (gridHover.cell >= 0) {
      const j = gridHover.cell;
      ctx.strokeStyle = COLORS.amber;
      ctx.lineWidth = 1.5;
      ctx.strokeRect((j % 10) * cell + 0.5, Math.floor(j / 10) * cell + 0.5, cell - 1, cell - 1);
    }
  }

  function bindWeightHover() {
    const canvas = $("#weightGrid");
    if (!canvas) return;
    canvas.addEventListener("mousemove", (evt) => {
      const rect = canvas.getBoundingClientRect();
      const x = evt.clientX - rect.left;
      const y = evt.clientY - rect.top;
      const cell = Math.floor((y / rect.height) * 10) * 10 + Math.floor((x / rect.width) * 10);
      if (cell === gridHover.cell) return;
      gridHover.cell = cell >= 0 && cell < 100 ? cell : -1;
      const readout = document.querySelector(".weight-card .demo-readout");
      if (gridHover.cell >= 0 && readout) {
        readout.textContent = `神经元 #${String(gridHover.cell).padStart(2, "0")} · 28×28 权重`;
      } else if (readout) {
        readout.textContent = "每格 28 × 28 权重";
      }
      drawWeightGrid();
    });
    canvas.addEventListener("mouseleave", () => {
      gridHover.cell = -1;
      const readout = document.querySelector(".weight-card .demo-readout");
      if (readout) readout.textContent = "每格 28 × 28 权重";
      drawWeightGrid();
    });
  }

  /* ───────── 12 · tuning ───────── */

  function drawTuning(canvasSel, items, xLabels, fmtX) {
    const canvas = $(canvasSel);
    if (!canvas || !items) return;
    const { ctx, w, h } = fit(canvas, 240);
    const m = { l: 40, r: 14, t: 18, b: 30 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const yMin = 88;
    const yMax = 96.5;
    const keys = items.map((d, i) => Math.log(fmtX(d) || i + 1));
    const kmin = Math.min(...keys);
    const kmax = Math.max(...keys);
    const X = (i) => m.l + ((keys[i] - kmin) / (kmax - kmin || 1)) * pw;
    const Y = (v) => m.t + (1 - ((v * 100) - yMin) / (yMax - yMin)) * ph;

    ctx.strokeStyle = COLORS.gridStrong;
    for (let v = 88; v <= 96; v += 2) {
      const y = Y(v);
      ctx.beginPath();
      ctx.moveTo(m.l, y);
      ctx.lineTo(w - m.r, y);
      ctx.stroke();
      text(ctx, v + "%", m.l - 6, y, COLORS.muted, "right");
    }

    ctx.strokeStyle = COLORS.amber;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    items.forEach((item, i) => {
      const x = X(i);
      const y = Y(item.test_acc);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    items.forEach((item, i) => {
      const x = X(i);
      const y = Y(item.test_acc);
      ctx.beginPath();
      ctx.arc(x, y, 3.4, 0, Math.PI * 2);
      ctx.fillStyle = COLORS.amber;
      ctx.fill();
      text(ctx, (item.test_acc * 100).toFixed(1), x, y - 10, COLORS.ink, "center");
      text(ctx, xLabels[i], x, h - 12, COLORS.muted, "center");
    });

    text(ctx, "准确率", 8, 12, COLORS.dim);
  }

  /* ───────── hero dots ───────── */

  function buildHeroDots() {
    const input = document.querySelector(".input-dots");
    const hidden = document.querySelector(".hidden-dots");
    const output = document.querySelector(".output-dots");
    if (!input || !hidden || !output) return;
    const ns = "http://www.w3.org/2000/svg";
    const dot = (x, y, r) => {
      const c = document.createElementNS(ns, "circle");
      c.setAttribute("cx", x);
      c.setAttribute("cy", y);
      c.setAttribute("r", r);
      return c;
    };
    for (let row = 0; row < 7; row++) {
      for (let col = 0; col < 4; col++) {
        input.appendChild(dot(76 + col * 16, 108 + row * 28, 2.4));
      }
    }
    for (let row = 0; row < 10; row++) {
      for (let col = 0; col < 10; col++) {
        hidden.appendChild(dot(258 + col * 6.2, 108 + row * 16, 1.7));
      }
    }
    for (let i = 0; i < 10; i++) {
      output.appendChild(dot(466, 108 + i * 22, 4));
    }
  }

  /* ───────── nav ───────── */

  function setupNav() {
    const links = Array.from(document.querySelectorAll(".topnav a"));
    const map = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
    const sections = Array.from(document.querySelectorAll("section[id]")).filter((s) => map.has(s.id));
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          for (const a of links) a.classList.remove("active");
          const link = map.get(entry.target.id);
          if (link) link.classList.add("active");
        }
      },
      { rootMargin: "-20% 0px -70% 0px", threshold: 0 }
    );
    sections.forEach((s) => observer.observe(s));
  }

  /* ───────── init & resize ───────── */

  function renderAll() {
    drawLineDemo();
    drawXor();
    drawPredictor();
    drawSigmoid();
    drawDescent();
    renderForward();
    renderBackprop();
    renderGallery();
    blitPad();
    renderPadBars(PAD.probs, PAD.guess ?? -1);
    drawCurve();
    drawWeightGrid();
    if (DATA.experiments) {
      drawTuning("#lrChart", DATA.experiments.learning_rate, DATA.experiments.learning_rate.map((d) => String(d.lr)), (d) => d.lr);
      drawTuning("#hiddenChart", DATA.experiments.hidden_nodes, DATA.experiments.hidden_nodes.map((d) => String(d.hidden)), (d) => d.hidden);
    }
  }

  function boot() {
    buildHeroDots();
    buildOnehot();
    buildPicker();
    buildGallery();
    bindWeightHover();
    bindWarmup();
    setupNav();

    state.fwd = forward(currentSample().pixels);

    $("#predLr").addEventListener("input", (e) => {
      PRED.lr = Number(e.target.value);
      $("#predLrOut").textContent = PRED.lr.toFixed(2);
    });
    $("#predStep").addEventListener("click", () => { predictorStep(); drawPredictor(); });
    $("#predSpeed").addEventListener("input", () => {
      $("#predSpeedOut").textContent = `${predSpeed()} 步/秒`;
      if (predPlaying) armPredTimer();
    });
    $("#predAuto").addEventListener("click", () => setPredPlaying(!predPlaying));
    $("#predReset").addEventListener("click", () => {
      setPredPlaying(false);
      PRED.w = 0; PRED.b = 0; drawPredictor();
    });

    $("#sigSlider").addEventListener("input", (e) => {
      sigZ = Number(e.target.value);
      $("#sigSliderOut").textContent = sigZ.toFixed(1);
      drawSigmoid();
    });

    $("#descentLr").addEventListener("input", (e) => {
      DESC.lr = Number(e.target.value);
      $("#descentLrOut").textContent = DESC.lr.toFixed(2);
    });
    $("#descentStep").addEventListener("click", () => { descentStep(); drawDescent(); });
    $("#descentRun").addEventListener("click", () => {
      for (let i = 0; i < 20; i++) descentStep();
      drawDescent();
    });
    $("#descentReset").addEventListener("click", () => {
      DESC.theta = 0; drawDescent();
    });

    const pad = $("#padCanvas");
    pad.addEventListener("pointerdown", padDown);
    pad.addEventListener("pointermove", padMove);
    pad.addEventListener("pointerup", padUp);
    pad.addEventListener("pointercancel", padUp);
    pad.addEventListener("pointerleave", (e) => { if (PAD.drawing) padUp(e); });
    $("#clearPad").addEventListener("click", clearPad);

    $("#trainAcc").textContent = (DATA.meta.test_acc * 100).toFixed(1) + "%";

    renderAll();

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(renderAll, 120);
    });
  }

  boot();
})();
