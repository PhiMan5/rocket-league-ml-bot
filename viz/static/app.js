"use strict";
// Live neural-network dashboard. No dependencies: plain canvas + WebSocket.

const params = new URLSearchParams(location.search);
const OVERLAY = params.get("overlay") === "1";
if (OVERLAY) { document.body.classList.add("overlay"); document.documentElement.style.background = "transparent"; }

const css = getComputedStyle(document.documentElement);
const C = {
  surface: css.getPropertyValue("--surface-1").trim(),
  surface2: css.getPropertyValue("--surface-2").trim(),
  text: css.getPropertyValue("--text-primary").trim(),
  text2: css.getPropertyValue("--text-secondary").trim(),
  grid: css.getPropertyValue("--grid").trim(),
  pos: css.getPropertyValue("--series-1").trim(),
  neg: css.getPropertyValue("--neg").trim(),
};

const state = {
  source: params.get("source") || "training",
  userPickedSource: params.has("source"),
  network: {},      // source -> network message
  acts: {},         // source -> activations message
  history: [],
  lastGameMsg: 0,
};

// While the live training match plays, the network panels follow its watched car.
function currentActs() {
  const r = state.acts.replay;
  if (state.source === "training" && r && Date.now() - r._t < 1500) return r;
  return state.acts[state.source];
}

// ---------- helpers ----------
const $ = (id) => document.getElementById(id);
const tip = $("tip");
function showTip(text, ev) {
  tip.textContent = text;
  tip.hidden = false;
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + w > innerWidth - 4) x = ev.clientX - w - pad;
  if (y + h > innerHeight - 4) y = ev.clientY - h - pad;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function hideTip() { tip.hidden = true; }

function fmtNum(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(2) + "B";
  if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(1) + "k";
  if (a !== 0 && a < 1e-3) return v.toExponential(1);
  return Number(v.toPrecision(digits)).toString();
}
// Enough decimals that neighbouring ticks never print the same label.
function fmtTick(v, range) {
  const a = Math.abs(v);
  if (a >= 1e4 || (a > 0 && a < 1e-3 && range < 1e-3)) return fmtNum(v, 3);
  const decimals = Math.max(0, Math.min(6, Math.ceil(-Math.log10(range / 3)) + 1));
  return v.toFixed(decimals);
}
function hexToRgb(h) {
  h = h.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
}
const RGB = { pos: hexToRgb(C.pos), neg: hexToRgb(C.neg), off: hexToRgb("#262626"), hot: hexToRgb("#cce3fd") };
function mix(a, b, t) { return a.map((v, i) => Math.round(v + (b[i] - v) * t)); }
// Sequential blue: silent -> blue -> pale blue for the very top.
function seqColor(t) {
  t = Math.max(0, Math.min(1, t));
  const c = t < 0.75 ? mix(RGB.off, RGB.pos, t / 0.75) : mix(RGB.pos, RGB.hot, (t - 0.75) / 0.25);
  return `rgb(${c})`;
}
// Diverging: red (negative) <- gray -> blue (positive)
function divColor(t) {
  t = Math.max(-1, Math.min(1, t));
  const c = t >= 0 ? mix(RGB.off, RGB.pos, t) : mix(RGB.off, RGB.neg, -t);
  return `rgb(${c})`;
}
function setupCanvas(cv, cssW, cssH) {
  const dpr = window.devicePixelRatio || 1;
  if (cssW) cv.style.width = cssW + "px";
  if (cssH) cv.style.height = cssH + "px";
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return [ctx, w, h];
}
function bucket(vec, size) {
  const out = [];
  for (let i = 0; i < vec.length; i += size) {
    let s = 0, n = 0;
    for (let j = i; j < Math.min(i + size, vec.length); j++) { s += vec[j]; n++; }
    out.push(s / n);
  }
  return out;
}
function percentile(arr, p) {
  const a = arr.map(Math.abs).sort((x, y) => x - y);
  return a.length ? a[Math.min(a.length - 1, Math.floor(p * a.length))] : 0;
}

// ---------- source switch ----------
document.querySelectorAll(".source button").forEach((b) => {
  b.addEventListener("click", () => { state.userPickedSource = true; setSource(b.dataset.source); });
});
function setSource(src) {
  state.source = src;
  document.querySelectorAll(".source button").forEach((b) => b.classList.toggle("on", b.dataset.source === src));
  $("match-card").hidden = src === "game";
  renderAll();
}

// ---------- network graph ----------
let netLayout = null;
function drawNetwork() {
  const cv = $("net");
  const [ctx, W, H] = setupCanvas(cv);
  const net = state.network[state.source] || state.network.training || state.network.game;
  const act = currentActs();
  netLayout = null;
  if (!net) {
    ctx.fillStyle = C.text2; ctx.font = "13px system-ui";
    ctx.fillText(state.source === "game"
      ? "Waiting for the in-game bot… start a match (python play.py)."
      : "Waiting for training… start it with python train.py", 20, 30);
    return;
  }
  const sizes = net.layer_sizes, bsz = net.bucket_sizes;
  const disp = sizes.map((n, i) => Math.ceil(n / bsz[i]));
  const left = OVERLAY ? 90 : 120, right = OVERLAY ? 150 : 210, top = 18, bottom = 30;
  const colX = sizes.map((_, i) => left + (W - left - right) * (i / (sizes.length - 1)));
  const nodes = disp.map((n, li) => {
    const span = H - top - bottom;
    const gap = span / Math.max(n, 1);
    return Array.from({ length: n }, (_, k) => ({ x: colX[li], y: top + gap * (k + 0.5) }));
  });
  const r = Math.max(2.5, Math.min(6, (H - top - bottom) / Math.max(...disp) / 2 - 1));

  // node values (normalised per layer)
  const vals = disp.map((n) => new Array(n).fill(0));
  const norm = disp.map((n) => new Array(n).fill(0));
  if (act && act.layers && act.layers.length === sizes.length) {
    act.layers.forEach((layer, li) => {
      const b = bucket(li === 0 ? layer.map(Math.abs) : layer, bsz[li]);
      vals[li] = bucket(layer, bsz[li]);
      const m = li === sizes.length - 1 ? Math.max(...b, 1e-6) : Math.max(percentile(b, 0.98), 1e-6);
      norm[li] = b.map((v) => Math.min(1, Math.abs(v) / m));
    });
  }

  // edges: the strongest aggregated weights, emphasised by how active their source neuron is
  ctx.lineWidth = 1;
  net.layers.forEach((L, li) => {
    const agg = L.agg; const edges = [];
    let maxW = 1e-9;
    for (let o = 0; o < agg.length; o++) for (let i = 0; i < agg[o].length; i++) {
      const w = agg[o][i]; if (w === null) continue;
      const s = Math.abs(w) * (0.3 + norm[li][i]);
      edges.push([s, o, i, w]); if (s > maxW) maxW = s;
    }
    edges.sort((a, b) => b[0] - a[0]);
    const keep = edges.slice(0, OVERLAY ? 220 : 380);
    for (let k = keep.length - 1; k >= 0; k--) {
      const [s, o, i, w] = keep[k];
      const a = nodes[li][i], b = nodes[li + 1][o];
      const t = s / maxW;
      ctx.strokeStyle = w >= 0 ? `rgba(${RGB.pos},${0.06 + 0.6 * t * t})` : `rgba(${RGB.neg},${0.06 + 0.6 * t * t})`;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
  });

  // nodes, each with a 2px surface ring so overlapping lines don't merge into them
  nodes.forEach((col, li) => col.forEach((p, k) => {
    ctx.beginPath(); ctx.arc(p.x, p.y, r + 1.5, 0, Math.PI * 2); ctx.fillStyle = C.surface; ctx.fill();
    ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.fillStyle = act ? seqColor(norm[li][k]) : "#3a3a3a"; ctx.fill();
  }));

  // highlight the chosen action
  if (act) {
    const outB = Math.floor(act.chosen / bsz[bsz.length - 1]);
    const p = nodes[nodes.length - 1][outB];
    if (p) { ctx.strokeStyle = C.text; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(p.x, p.y, r + 4, 0, Math.PI * 2); ctx.stroke(); }
  }

  // column titles
  ctx.font = "11px system-ui"; ctx.textAlign = "center"; ctx.fillStyle = C.text2;
  const names = ["input", ...net.layers.map((l) => l.name)];
  colX.forEach((x, i) => ctx.fillText(`${names[i]} (${sizes[i]})`, x, H - 10));

  // input groups on the left
  ctx.textAlign = "right"; ctx.font = "11px system-ui";
  let start = 0;
  for (const [g, n] of net.input_groups) {
    const a = Math.floor(start / bsz[0]), b = Math.max(a, Math.ceil((start + n) / bsz[0]) - 1);
    const y0 = nodes[0][a].y, y1 = nodes[0][Math.min(b, nodes[0].length - 1)].y;
    ctx.fillStyle = C.text2; ctx.fillText(g, colX[0] - r - 12, (y0 + y1) / 2 + 4);
    ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(colX[0] - r - 7, y0); ctx.lineTo(colX[0] - r - 7, y1); ctx.stroke();
    start += n;
  }

  // top actions on the right
  if (act && act.top_actions) {
    ctx.textAlign = "left";
    const usedY = []; // several actions can share one drawn output node: don't stack their labels
    act.top_actions.slice(0, 3).forEach(([idx, label, p], k) => {
      const node = nodes[nodes.length - 1][Math.floor(idx / bsz[bsz.length - 1])];
      if (usedY.some(y => Math.abs(y - node.y) < 14)) return;
      usedY.push(node.y);
      ctx.fillStyle = k === 0 ? C.text : C.text2;
      ctx.font = (k === 0 ? "600 " : "") + "12px system-ui";
      const maxW = right - r - 16;
      let text = `${(p * 100).toFixed(0)}% ${label}`;
      while (ctx.measureText(text).width > maxW && text.length > 4) text = text.slice(0, -2) + "…";
      ctx.fillText(text, node.x + r + 10, node.y + 4);
    });
  }
  netLayout = { nodes, r, net, act, vals, bsz };
}

$("net").addEventListener("mousemove", (ev) => {
  if (!netLayout) return hideTip();
  const rect = ev.target.getBoundingClientRect();
  const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
  let best = null, bd = 12 * 12;
  netLayout.nodes.forEach((col, li) => col.forEach((p, k) => {
    const d = (p.x - mx) ** 2 + (p.y - my) ** 2;
    if (d < bd) { bd = d; best = [li, k]; }
  }));
  if (!best) return hideTip();
  const [li, k] = best; const { net, act, bsz } = netLayout;
  const a = k * bsz[li], b = Math.min(net.layer_sizes[li], a + bsz[li]);
  let lines = [];
  const lname = li === 0 ? "input" : net.layers[li - 1].name;
  lines.push(`${lname}: neuron${b - a > 1 ? "s" : ""} ${a}${b - a > 1 ? "–" + (b - 1) : ""}`);
  if (li === 0) lines.push(net.input_labels.slice(a, b).join(", "));
  if (li === net.layer_sizes.length - 1) {
    for (let i = a; i < b; i++) lines.push(`${net.action_labels[i]}${act ? ": " + (act.layers[li][i] * 100).toFixed(1) + "%" : ""}`);
  } else if (act) {
    lines.push(`activation ${b - a > 1 ? "(mean) " : ""}${fmtNum(netLayout.vals[li][k])}`);
  }
  showTip(lines.join("\n"), ev);
});
$("net").addEventListener("mouseleave", hideTip);

// ---------- decision ----------
function drawDecision() {
  const act = currentActs();
  $("decision-caption").textContent = state.source === "game"
    ? "What the bot is doing right now in Rocket League"
    : act && act.source === "replay" ? "The watched blue car in the live training match"
    : "For a sample situation from the latest training batch";
  const ol = $("actions");
  if (!act) { ol.innerHTML = `<li class="empty">No data yet</li>`; $("entropy").textContent = "–"; $("game-info").textContent = ""; return; }
  ol.innerHTML = act.top_actions.map(([idx, label, p]) => `
    <li class="${idx === act.chosen ? "chosen" : ""}">
      <span class="name">${label}</span><span class="p">${(p * 100).toFixed(1)}%</span>
      <span class="bar"><i style="width:${Math.max(1, p * 100).toFixed(1)}%"></i></span>
    </li>`).join("");
  $("entropy").textContent = `${act.entropy.toFixed(2)} / ${Math.log(act.layers[act.layers.length - 1].length).toFixed(2)} max`;
  const g = act.game;
  const parts = [];
  if (g) {
    if (g.score_blue !== undefined) parts.push(`Score ${g.score_blue}–${g.score_orange}`);
    if (g.car_speed !== undefined) parts.push(`speed ${Math.round(g.car_speed)} uu/s`, `boost ${Math.round(g.boost)}`);
    parts.push(`model ${g.checkpoint}`);
  }
  $("game-info").textContent = parts.join(" · ");
}

// ---------- heatmaps ----------
function drawHeatmaps() {
  const box = $("heatmaps");
  const net = state.network[state.source] || state.network.training || state.network.game;
  const act = currentActs();
  if (!act || !net) { box.innerHTML = `<div class="empty">No activations yet</div>`; return; }
  const names = ["input", ...net.layers.map((l) => l.name)];
  if (box.children.length !== act.layers.length || box.querySelector(".empty")) {
    box.innerHTML = act.layers.map((_, i) => `<div class="heatmap"><figure><figcaption>${names[i]} · ${act.layers[i].length}</figcaption><canvas data-layer="${i}"></canvas></figure></div>`).join("");
    box.querySelectorAll("canvas").forEach((cv) => {
      cv.addEventListener("mousemove", heatTip); cv.addEventListener("mouseleave", hideTip);
    });
  }
  const cell = OVERLAY ? 7 : 10;
  box.querySelectorAll("canvas").forEach((cv) => {
    const li = +cv.dataset.layer; const v = act.layers[li];
    const cols = li === 0 ? 20 : Math.ceil(Math.sqrt(v.length * 2));
    const rows = Math.ceil(v.length / cols);
    const [ctx] = setupCanvas(cv, cols * cell, rows * cell);
    const isOut = li === act.layers.length - 1;
    const m = isOut ? Math.max(...v, 1e-6) : Math.max(percentile(v, 0.98), 1e-6);
    v.forEach((x, i) => {
      ctx.fillStyle = li === 0 ? divColor(x / m) : seqColor(x / m);
      ctx.fillRect((i % cols) * cell, Math.floor(i / cols) * cell, cell - 1, cell - 1);
    });
    cv._meta = { cols, cell, li };
  });
}
function heatTip(ev) {
  const cv = ev.target, m = cv._meta; const act = currentActs();
  const net = state.network[state.source] || state.network.training || state.network.game;
  if (!m || !act) return;
  const r = cv.getBoundingClientRect();
  const i = Math.floor((ev.clientY - r.top) / m.cell) * m.cols + Math.floor((ev.clientX - r.left) / m.cell);
  const v = act.layers[m.li][i]; if (v === undefined) return hideTip();
  let label = `neuron ${i}`;
  if (m.li === 0 && net) label = net.input_labels[i];
  if (m.li === act.layers.length - 1 && net) label = net.action_labels[i];
  let extra = "";
  if (act.batch_mean) extra = `\nbatch average ${fmtNum(act.batch_mean[m.li][i])}`;
  showTip(`${label}\nvalue ${m.li === act.layers.length - 1 ? (v * 100).toFixed(2) + "%" : fmtNum(v)}${extra}`, ev);
}

// ---------- per-layer learning cards ----------
function drawLayers() {
  const box = $("layers");
  const net = state.network.training;
  const act = state.acts.training;
  if (!net) { box.innerHTML = `<div class="empty">Starts once training sends its first iteration.</div>`; return; }
  box.innerHTML = net.layers.map((L, i) => {
    const dead = act && act.dead_fraction && i < act.dead_fraction.length ? (act.dead_fraction[i] * 100).toFixed(1) + "%" : "–";
    const active = act && act.active_fraction && i < act.active_fraction.length ? (act.active_fraction[i] * 100).toFixed(0) + "%" : "–";
    const change = L.relative_change === null ? "–" : (L.relative_change * 100).toFixed(3) + "%";
    return `<div class="layer"><h3>${L.name} <span style="color:${C.text2};font-weight:400">${L.in}→${L.out}</span></h3>
      <div class="row">weight change this iteration <b>${change}</b></div>
      ${i < net.layers.length - 1 ? `<div class="row">dead neurons <b>${dead}</b></div><div class="row">firing on average <b>${active}</b></div>` : ""}
      <div class="row">weight spread (std) <b>${fmtNum(L.weight_std)}</b></div>
      <canvas data-i="${i}"></canvas></div>`;
  }).join("");
  box.querySelectorAll("canvas").forEach((cv) => {
    const L = net.layers[+cv.dataset.i];
    const [ctx, W, H] = setupCanvas(cv);
    const n = L.hist_counts.length, max = Math.max(...L.hist_counts, 1), bw = W / n;
    L.hist_counts.forEach((c, k) => {
      const mid = (L.hist_edges[k] + L.hist_edges[k + 1]) / 2;
      const h = (c / max) * (H - 12);
      ctx.fillStyle = mid >= 0 ? C.pos : C.neg;
      ctx.fillRect(k * bw + 1, H - 12 - h, Math.max(1, bw - 2), h);
    });
    ctx.fillStyle = C.text2; ctx.font = "10px system-ui";
    ctx.textAlign = "left"; ctx.fillText(fmtNum(L.hist_edges[0], 2), 0, H - 1);
    ctx.textAlign = "right"; ctx.fillText(fmtNum(L.hist_edges[n], 2), W, H - 1);
  });
}

// ---------- training curves ----------
const CHARTS = [
  ["Policy Reward", "Average reward per episode"],
  ["Mean Step Reward", "Average reward per step"],
  ["Policy Entropy", "Policy entropy (exploration)"],
  ["Value Function Loss", "Critic loss"],
  ["Mean KL Divergence", "KL divergence (update size)"],
  ["SB3 Clip Fraction", "PPO clip fraction"],
  ["Policy Update Magnitude", "Policy update magnitude"],
  ["Steps per Second", "Steps per second (overall)"],
  ["Simulation Steps per Second", "Steps per second while simulating"],
  ["Collection Seconds", "Seconds simulating per iteration"],
  ["Update Seconds", "Seconds updating the network per iteration"],
];
function ema(values, alpha) {
  let s = null; return values.map((v) => (v === null || v === undefined ? s : (s = s === null ? v : s + alpha * (v - s))));
}
function drawCharts() {
  const box = $("charts");
  if (!box.children.length) {
    box.innerHTML = CHARTS.map(([k, t]) => `<div class="chart"><h3>${t}<span data-v="${k}"></span></h3><canvas data-k="${k}"></canvas></div>`).join("");
    box.querySelectorAll("canvas").forEach((cv) => { cv.addEventListener("mousemove", chartHover); cv.addEventListener("mouseleave", () => { hideTip(); drawCharts(); }); });
  }
  box.querySelectorAll("canvas").forEach((cv) => drawChart(cv));
}
function chartData(key) {
  const pts = state.history.filter((p) => p[key] !== null && p[key] !== undefined && p.timestep !== null);
  const step = Math.max(1, Math.floor(pts.length / 800));
  const xs = [], ys = [];
  for (let i = 0; i < pts.length; i += step) { xs.push(pts[i].timestep); ys.push(pts[i][key]); }
  return { xs, ys, sm: ema(ys, Math.min(1, 8 / Math.max(ys.length, 8))) };
}
function drawChart(cv, hoverIdx = null) {
  const key = cv.dataset.k;
  const [ctx, W, H] = setupCanvas(cv);
  const { xs, ys, sm } = chartData(key);
  const label = cv.parentElement.querySelector("span[data-v]");
  label.textContent = ys.length ? fmtNum(ys[ys.length - 1]) : "";
  if (ys.length < 2) { ctx.fillStyle = C.text2; ctx.font = "12px system-ui"; ctx.fillText("waiting for data…", 8, H / 2); return; }
  const pl = 44, pr = 8, pt = 8, pb = 20;
  let lo = Math.min(...ys), hi = Math.max(...ys);
  if (hi === lo) { hi += 1; lo -= 1; }
  const padY = (hi - lo) * 0.08; lo -= padY; hi += padY;
  const x0 = xs[0], x1 = xs[xs.length - 1] === x0 ? x0 + 1 : xs[xs.length - 1];
  const X = (x) => pl + (W - pl - pr) * (x - x0) / (x1 - x0);
  const Y = (y) => pt + (H - pt - pb) * (1 - (y - lo) / (hi - lo));
  ctx.font = "10px system-ui"; ctx.fillStyle = C.text2; ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
  for (let k = 0; k <= 3; k++) {
    const v = lo + (hi - lo) * k / 3, y = Y(v);
    ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(W - pr, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(fmtTick(v, hi - lo), pl - 6, y + 3);
  }
  ctx.textAlign = "left"; ctx.fillText(fmtNum(x0), pl, H - 4);
  ctx.textAlign = "right"; ctx.fillText(fmtNum(x1) + " steps", W - pr, H - 4);
  // raw (faint) then smoothed (2px)
  ctx.strokeStyle = `rgba(${RGB.pos},0.3)`; ctx.lineWidth = 1; ctx.beginPath();
  ys.forEach((y, i) => (i ? ctx.lineTo(X(xs[i]), Y(y)) : ctx.moveTo(X(xs[i]), Y(y)))); ctx.stroke();
  ctx.strokeStyle = C.pos; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.beginPath();
  sm.forEach((y, i) => (i ? ctx.lineTo(X(xs[i]), Y(y)) : ctx.moveTo(X(xs[i]), Y(y)))); ctx.stroke();
  if (hoverIdx !== null) {
    const x = X(xs[hoverIdx]);
    ctx.strokeStyle = C.text2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, pt); ctx.lineTo(x, H - pb); ctx.stroke();
    ctx.fillStyle = C.surface2; ctx.beginPath(); ctx.arc(x, Y(sm[hoverIdx]), 6, 0, 7); ctx.fill();
    ctx.fillStyle = C.pos; ctx.beginPath(); ctx.arc(x, Y(sm[hoverIdx]), 4, 0, 7); ctx.fill();
  }
  cv._chart = { xs, ys, sm, X, pl, pr, W };
}
function chartHover(ev) {
  const cv = ev.target; const m = cv._chart; if (!m) return;
  const r = cv.getBoundingClientRect(); const mx = ev.clientX - r.left;
  let best = 0, bd = Infinity;
  m.xs.forEach((x, i) => { const d = Math.abs(m.X(x) - mx); if (d < bd) { bd = d; best = i; } });
  drawChart(cv, best);
  showTip(`${fmtNum(m.xs[best])} steps\nvalue ${fmtNum(m.ys[best])}\nsmoothed ${fmtNum(m.sm[best])}`, ev);
}
$("clear-history").addEventListener("click", () => {
  if (ws && ws.readyState === 1) ws.send("clear-history");
});

// ---------- header ----------
function drawHeader() {
  const last = state.history[state.history.length - 1] || {};
  const act = state.acts[state.source];
  $("s-ts").textContent = fmtNum(last.timestep ?? (act && act.timestep));
  $("s-sps").textContent = fmtNum(last["Steps per Second"]);
  $("s-hours").textContent = last["Training Hours"] != null ? last["Training Hours"].toFixed(2) + " h" : "–";
  $("s-reward").textContent = fmtNum(last["Policy Reward"]);
}

// ---------- live training match ----------
const TEAM_RGB = ["#338ced", "#e76624"];
const live = { queue: [], ep: null, start: 0, speed: 1, lastReq: 0, lastFrame: -1,
  view: localStorage.getItem("mlbot-view") || "3d", cam: "overview", field3d: null, loading3d: false, failed3d: false,
  paused: localStorage.getItem("mlbot-live-paused") === "1", lastDraw: 0 };
const LIVE_FPS = 30; // the match view is capped so it leaves the GPU to training
function setPaused(p) {
  live.paused = p; localStorage.setItem("mlbot-live-paused", p ? "1" : "0");
  $("pause-live").textContent = p ? "▶ resume" : "⏸ pause";
  if (!p) { // continue with the newest match (or replay the current one)
    if (live.queue.length) nextEpisode(); else { live.start = performance.now(); live.lastFrame = -1; }
  }
}
$("pause-live").addEventListener("click", () => setPaused(!live.paused));
function setView(v) {
  live.view = v; localStorage.setItem("mlbot-view", v);
  document.querySelectorAll("[data-view]").forEach((x) => x.classList.toggle("on", x.dataset.view === v));
  $("field").hidden = v !== "2d"; $("field3d").hidden = v !== "3d"; $("cam-buttons").hidden = v !== "3d";
  if (v === "3d" && !live.field3d && !live.loading3d) {
    live.loading3d = true;
    import("/static/field3d.js")
      .then((m) => { live.field3d = m.createField3D($("field3d")); })
      .catch((e) => { console.error("3D view unavailable", e); live.failed3d = true; setView("2d"); });
  }
}
document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
document.querySelectorAll("[data-cam]").forEach((b) => b.addEventListener("click", () => {
  live.cam = b.dataset.cam;
  document.querySelectorAll("[data-cam]").forEach((x) => x.classList.toggle("on", x === b));
}));
setView(live.view);
setPaused(live.paused);
function queueEpisode(ep) {
  live.queue.push(ep);
  if (live.queue.length > 2) live.queue.shift(); // keep only the newest ones
}
document.querySelectorAll(".speed button[data-speed]").forEach((b) => b.addEventListener("click", () => {
  const f = liveFrame();
  live.speed = +b.dataset.speed;
  if (live.ep) live.start = performance.now() - (f / live.ep.fps) * 1000 / live.speed;
  document.querySelectorAll(".speed button[data-speed]").forEach((x) => x.classList.toggle("on", x === b));
}));
$("skip").addEventListener("click", () => { if (live.queue.length) nextEpisode(); });
function nextEpisode() {
  live.ep = live.queue.pop() || null; live.queue.length = 0;
  live.start = performance.now(); live.lastFrame = -1;
}
function liveFrame() {
  if (!live.ep) return 0;
  return (performance.now() - live.start) / 1000 * live.ep.fps * live.speed;
}
function stepLive() {
  if (state.source === "game") return;
  if (live.paused) {
    $("live-info").textContent = "Paused: the match view uses no GPU now. Training keeps running.";
    $("live-goal").textContent = "";
    return;
  }
  const now = performance.now();
  if (now - live.lastDraw < 1000 / LIVE_FPS) return;
  live.lastDraw = now;
  const ep = live.ep;
  const n = ep ? ep.frames.length : 0;
  const hold = ep ? 1.5 * ep.fps : 0; // show the final frame (goal!) for 1.5 s
  if ((!ep || liveFrame() >= n - 1 + hold) && live.queue.length) nextEpisode();
  if (live.view === "3d" && live.field3d) {
    live.field3d.resize();
    if (live.ep) live.field3d.update(live.ep, Math.min(liveFrame(), live.ep.frames.length - 1), live.cam);
  } else if (live.view === "2d") drawField();
  updateLiveInfo();
  // ask the hub for the network's activations on the shown frame, ~8x per second
  if (live.ep && ws && ws.readyState === 1 && performance.now() - live.lastReq > 125) {
    const f = Math.min(Math.floor(liveFrame()), live.ep.actions.length - 1);
    if (f !== live.lastFrame && f >= 0) {
      ws.send(JSON.stringify({ type: "replay-frame", episode: live.ep.id, frame: f }));
      live.lastFrame = f; live.lastReq = performance.now();
    }
  }
}
function updateLiveInfo() {
  const ep = live.ep, info = $("live-info"), goal = $("live-goal");
  if (!ep) { info.textContent = "Waiting for a training match… (starts a few seconds after train.py)"; goal.textContent = ""; return; }
  const n = ep.frames.length, fr = Math.min(liveFrame(), n - 1);
  const secs = (f) => `${Math.floor(f / ep.fps / 60)}:${String(Math.floor(f / ep.fps) % 60).padStart(2, "0")}`;
  const A = ep.frames[Math.floor(fr)];
  info.textContent = `stage ${ep.stage || "–"}  ·  ${secs(fr)} / ${secs(n - 1)}  ·  reward of watched car ${A[4].toFixed(1)}  ·  ${live.speed}×`;
  const scored = fr >= n - 1 && ep.goal_team !== null && ep.goal_team !== undefined;
  goal.textContent = scored ? `GOAL ${ep.goal_team === 0 ? "BLUE" : "ORANGE"}!` : "";
  goal.style.color = scored ? TEAM_RGB[ep.goal_team] : "";
}
function drawField() {
  const cv = $("field");
  const [ctx, W, H] = setupCanvas(cv);
  const ep = live.ep;
  // game y (goal to goal) runs left->right, game x runs top->bottom
  const s = Math.min((W - 20) / 12200, (H - 20) / 8400);
  const P = (x, y) => [W / 2 + y * s, H / 2 + x * s];
  // goals
  [[-1, 0], [1, 1]].forEach(([side, team]) => {
    const [gx0, gy0] = P(-893, side * 5120), [gx1, gy1] = P(893, side * 6000);
    ctx.fillStyle = TEAM_RGB[team] + "33";
    ctx.fillRect(Math.min(gx0, gx1), gy0, Math.abs(gx1 - gx0), gy1 - gy0);
  });
  // field outline (octagon with cut corners)
  const c = 1152, X = 4096, Y = 5120;
  const pts = [[-X + c, -Y], [X - c, -Y], [X, -Y + c], [X, Y - c], [X - c, Y], [-X + c, Y], [-X, Y - c], [-X, -Y + c]];
  ctx.beginPath(); pts.forEach(([x, y], i) => { const [px, py] = P(x, y); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
  ctx.closePath(); ctx.fillStyle = "#1d1f1d"; ctx.fill(); ctx.strokeStyle = "#3a3a3a"; ctx.lineWidth = 2; ctx.stroke();
  ctx.strokeStyle = "#2e2e2e"; ctx.lineWidth = 1;
  let [ax, ay] = P(-X, 0), [bx, by] = P(X, 0);
  ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
  const [ccx, ccy] = P(0, 0); ctx.beginPath(); ctx.arc(ccx, ccy, 1000 * s, 0, 7); ctx.stroke();

  if (!ep) return;
  const fr = Math.min(liveFrame(), ep.frames.length - 1);
  const i0 = Math.floor(fr), i1 = Math.min(i0 + 1, ep.frames.length - 1), t = fr - i0;
  const A = ep.frames[i0], B = ep.frames[i1];
  const lerp = (k) => A[k] + (B[k] - A[k]) * t;
  // boost pads
  const mask = A[3];
  ep.pads.forEach(([x, y, big], k) => {
    const [px, py] = P(x, y);
    ctx.beginPath(); ctx.arc(px, py, (big ? 160 : 90) * s, 0, 7);
    ctx.fillStyle = (Math.floor(mask / 2 ** k) % 2) ? "#f2a600" : "#3a3a3a"; ctx.fill();
  });
  // ball trail
  ctx.strokeStyle = "rgba(239,239,239,0.25)"; ctx.lineWidth = 2; ctx.beginPath();
  for (let k = Math.max(0, i0 - 15); k <= i0; k++) {
    const [px, py] = P(ep.frames[k][0], ep.frames[k][1]);
    k === Math.max(0, i0 - 15) ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
  }
  ctx.stroke();
  // cars
  ep.cars.forEach((car, ci) => {
    const o = 5 + ci * (ep.car_stride || 6);
    const flags = A[o + 5];
    if (flags & 1) return; // demolished
    const [px, py] = P(lerp(o), lerp(o + 1));
    let yaw = A[o + 3], yb = B[o + 3];
    if (Math.abs(yb - yaw) < Math.PI) yaw += (yb - yaw) * t;
    const z = lerp(o + 2), air = flags & 2, scale = 1 + Math.min(z, 2000) / 2500;
    const L = Math.max(14, 118 * s * scale), Wd = Math.max(10, 84 * s * scale);
    if (air) { ctx.fillStyle = "rgba(0,0,0,0.35)"; ctx.fillRect(px - L / 2, py - Wd / 2, L, Wd); }
    ctx.save(); ctx.translate(px, py); ctx.rotate(Math.atan2(Math.cos(yaw), Math.sin(yaw)));
    ctx.fillStyle = TEAM_RGB[car.team];
    ctx.beginPath(); ctx.roundRect(-L / 2, -Wd / 2, L, Wd, 3); ctx.fill();
    ctx.fillStyle = "rgba(255,255,255,0.85)"; ctx.fillRect(L / 2 - 4, -Wd / 4, 3, Wd / 2); // nose
    if (car.watched) { ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.strokeRect(-L / 2 - 3, -Wd / 2 - 3, L + 6, Wd + 6); }
    ctx.restore();
    if (flags & 4) { ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(px, py, L, 0, 7); ctx.stroke(); }
    // boost bar
    const boost = A[o + 4];
    ctx.fillStyle = "#333"; ctx.fillRect(px - 15, py + Wd / 2 + 6, 30, 4);
    ctx.fillStyle = "#f2a600"; ctx.fillRect(px - 15, py + Wd / 2 + 6, 30 * boost / 100, 4);
    if (air) { ctx.fillStyle = C.text2; ctx.font = "10px system-ui"; ctx.textAlign = "center"; ctx.fillText(`${Math.round(z)} uu`, px, py - Wd / 2 - 8); }
  });
  // ball (shadow, then ball scaled by height)
  const bxp = lerp(0), byp = lerp(1), bz = lerp(2);
  const [qx, qy] = P(bxp, byp);
  const br = Math.max(6, 93 * s * (1 + Math.min(bz, 2000) / 1500));
  ctx.fillStyle = "rgba(0,0,0,0.4)"; ctx.beginPath(); ctx.arc(qx, qy, Math.max(5, 93 * s), 0, 7); ctx.fill();
  ctx.fillStyle = "#efefef"; ctx.beginPath(); ctx.arc(qx, qy - Math.min(bz, 2000) * s * 0.15, br, 0, 7); ctx.fill();
}

// ---------- render loop (throttled to animation frames) ----------
let dirty = { net: true, charts: true };
function renderAll() { dirty.net = dirty.charts = true; }
function frame() {
  if (dirty.net) { drawNetwork(); drawDecision(); drawHeatmaps(); drawLayers(); drawHeader(); dirty.net = false; }
  if (dirty.charts) { if (!OVERLAY) drawCharts(); drawHeader(); dirty.charts = false; }
  if (!OVERLAY) stepLive();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
addEventListener("resize", renderAll);

// ---------- websocket ----------
let ws = null, retry = 500;
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => { retry = 500; $("conn").className = "conn on"; $("conn").textContent = "live"; };
  ws.onclose = () => {
    $("conn").className = "conn off"; $("conn").textContent = "reconnecting…";
    setTimeout(connect, retry); retry = Math.min(retry * 2, 5000);
  };
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    switch (msg.type) {
      case "history": state.history = msg.points; dirty.charts = true; break;
      case "metrics": state.history.push({ timestep: msg.timestep, time: msg.time, ...msg.values });
        if (state.history.length > 20000) state.history.shift(); dirty.charts = true; break;
      case "network": state.network[msg.source] = msg; dirty.net = true; break;
      case "episode": queueEpisode(msg); break;
      case "activations":
        msg._t = Date.now();
        state.acts[msg.source] = msg; dirty.net = true;
        if (msg.source === "game") {
          state.lastGameMsg = Date.now();
          if (!state.userPickedSource && state.source !== "game") setSource("game");
        }
        break;
    }
  };
}
// fall back to training view when the game stops sending
setInterval(() => {
  if (!state.userPickedSource && state.source === "game" && Date.now() - state.lastGameMsg > 10000) setSource("training");
}, 2000);
setSource(state.source);
connect();
