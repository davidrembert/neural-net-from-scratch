const wide = {
  size: [10.5, 5.6], pad: [0.45, 1.15], padSize: 3.3, guess: [0.45, 4.62], clear: [1.32, 4.62],
  layer1: [5.45, 0.55, 2.8, 2.4], layer2: [7.45, 0.55, 2.8, 1.5],
  out: 9.35, gap: 0.44, text: 1, density: 1
};
const tall = {
  size: [5, 8.05], pad: [1.025, 0.1], padSize: 2.95, guess: [4.05, 2.46], clear: [4.05, 0],
  layer1: [4.2, 0.4, 2.5, 2.3], layer2: [5.55, 0.4, 2.5, 1.5],
  out: 6.95, gap: 0.47, text: 1.3, density: 0.6
};
const FIRE = [1.05, 1.57, 2.09];
const FONT = '"Helvetica Neue", Helvetica, Arial, sans-serif';
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const phone = matchMedia("(max-width: 699px)");

const topCanvas = document.getElementById("top");
const ctx = topCanvas.getContext("2d");
const pad = document.getElementById("pad");
const guessButton = document.getElementById("guess");
const clearButton = document.getElementById("clear");
const digitBox = document.getElementById("digits");

let layout = wide;
let unit = 1;
let nodes1 = [], nodes2 = [], outputs = [];
let rank1 = [], rank2 = [];
let glow1 = [], glow2 = [];
let result = null;
let from = { s: 1, x: 0, y: 0 };
let strokes = [];
let focus = -1;
let baseLines = 0;
let time = 0;
let still = true;
let center = 0, centerGoal = 0;
let dim = 0.4;
let running = false;
let lastFrame = 0;

const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const random = n => {
  const v = Math.sin(n * 12.9898) * 43758.5453;
  return v - Math.floor(v);
};
const smooth = (a, b, v) => {
  v = clamp((v - a) / (b - a));
  return v * v * (3 - 2 * v);
};
const white = a => `rgba(255, 255, 255, ${clamp(a)})`;
const swap = p => layout === tall ? [p[1], p[0]] : p;

function sortNeurons() {
  const w2 = params[1].w, w3 = params[2].w;
  const rank = scores => {
    const order = scores.map((s, i) => [s, i]).sort((a, b) => a[0] - b[0]);
    const ranks = [];
    order.forEach(([, i], r) => ranks[i] = r);
    return ranks;
  };
  rank2 = rank(Array.from({ length: 128 }, (_, i) => {
    const row = w3.subarray(i * 10, i * 10 + 10);
    const m = Math.max(...row);
    return row.indexOf(m) * 10 - m;
  }));
  rank1 = rank(Array.from({ length: 256 }, (_, i) => {
    let sum = 0, total = 0;
    for (let j = 0; j < 128; j++) {
      const v = Math.max(0, w2[i * 128 + j]) ** 3;
      sum += v * rank2[j];
      total += v;
    }
    return sum / total;
  }));
}

function placeNeurons() {
  const curve = ([start, bend, middle, half], ranks) => ranks.map(r => {
    const t = 2 * (r + 0.5) / ranks.length - 1;
    return [start + bend * (1 - t * t), middle + t * half];
  });
  nodes1 = curve(layout.layer1, rank1);
  nodes2 = curve(layout.layer2, rank2);
  outputs = Array.from({ length: 10 }, (_, i) => [layout.out, layout.layer1[2] + (i - 4.5) * layout.gap]);
}

function pixelAt(i) {
  const q = layout.padSize / 28;
  return swap([layout.pad[0] + (i % 28 + 0.5) * q, layout.pad[1] + (Math.floor(i / 28) + 0.5) * q]);
}

function strongest(n, score, count) {
  const all = [];
  for (let i = 0; i < n; i++) {
    const s = score(i);
    if (s > 0) all.push([s, i]);
  }
  return all.sort((a, b) => b[0] - a[0]).slice(0, count);
}

function addLayer(values, layer, from, to, reference, base, gain, scale) {
  const { nout, w } = params[layer];
  const active = [];
  values.forEach((v, i) => { if (v > (layer === 0 ? 0.3 : 0)) active.push(i); });
  const best = new Float32Array(reference);
  for (const i of active) {
    for (let j = 0; j < nout; j++) {
      const c = values[i] * w[i * nout + j];
      if (c <= best[reference - 1]) continue;
      let k = reference - 1;
      while (k > 0 && best[k - 1] < c) {
        best[k] = best[k - 1];
        k--;
      }
      best[k] = c;
    }
  }
  const max = best[reference - 1] || best[0] || 1;
  for (const i of active) {
    const start = from(i);
    for (let j = 0; j < nout; j++) {
      const seed = random(i * 3.7 + j * 1.13 + layer * 17);
      const s = clamp(values[i] * w[i * nout + j] / max) * scale(j);
      if (s < 0.2 && layer < 2 && seed > layout.density) continue;
      addLine(start, to[j], base + gain * s ** 2.2, 0.25 + 1.2 * s ** 1.5, layer, seed, 0);
    }
  }
}

function addPaths() {
  lineCount = baseLines;
  const { x, h1, h2, probs, best } = result;
  const [w1, w2, w3] = params.map(p => p.w);
  for (let d = 0; d < 10; d++) {
    if (focus >= 0 ? d !== focus : probs[d] < 0.02) continue;
    const p = focus >= 0 ? 1 : probs[d];
    const bright = focus >= 0 || d === best ? 1 : 0.55;
    const second = strongest(128, i => h2[i] * w3[i * 10 + d], Math.floor(3 + 11 * p));
    for (const [c3, h] of second) {
      const u = c3 / second[0][0];
      addLine(nodes2[h], outputs[d], bright * (0.4 + 0.6 * u), 0.5 + 2.2 * u * Math.sqrt(p), 2, random(h + d * 7), 1);
      const first = strongest(256, i => h1[i] * w2[i * 128 + h], 4);
      for (const [c2, g] of first) {
        const z = u * c2 / first[0][0];
        addLine(nodes1[g], nodes2[h], bright * (0.2 + 0.65 * z), 0.35 + 1.2 * z, 1, random(g + h * 3), 1);
        for (const [, i] of strongest(784, i => x[i] > 0.3 ? x[i] * w1[i * 256 + g] : 0, 3)) {
          addLine(pixelAt(i), nodes1[g], bright * (0.12 + 0.5 * z), 0.3 + 0.7 * z, 0, random(i + g * 5), 1);
        }
      }
    }
  }
  uploadLines();
}

function addRestingNetwork() {
  lineCount = 0;
  const w2 = params[1].w;
  for (let j = 0; j < 256; j++) {
    for (let k = 0; k < 14; k++) {
      const seed = random(j * 7.3 + k * 2.1);
      const row = 4 + Math.floor(random(seed * 91 + k) * 20);
      const column = 6 + Math.floor(seed * 16);
      addLine(pixelAt(row * 28 + column), nodes1[j], 0.1 + 0.12 * random(seed * 37), 0.4, 0, seed, 0);
    }
    for (let k = 0; k < 128; k++) {
      const v = clamp(w2[j * 128 + k] / 0.35);
      addLine(nodes1[j], nodes2[k], 0.003 + 0.3 * v * v, 0.35 + 0.4 * v, 1, random(j * 3.7 + k * 1.13), 0);
    }
  }
  for (let j = 0; j < 128; j++) {
    for (let d = 0; d < 10; d++) addLine(nodes2[j], outputs[d], 0.05, 0.3, 2, random(j * 5.1 + d), 0);
  }
  uploadLines();
}

function buildLines() {
  if (!params.length) return;
  if (!result) {
    addRestingNetwork();
    return;
  }
  const { x, h1, h2, probs } = result;
  lineCount = 0;
  addLayer(x, 0, pixelAt, nodes1, 3, 0.007, 0.525, () => 1);
  addLayer(h1, 1, i => nodes1[i], nodes2, 8, 0.009, 0.5, () => 1);
  addLayer(h2, 2, i => nodes2[i], outputs, 5, 0.06, 0.7, d => Math.max(0.1, Math.sqrt(probs[d])));
  baseLines = lineCount;
  addPaths();
  const scaled = v => {
    const max = Float32Array.from(v).sort()[v.length - 4] || 1;
    return Array.from(v, a => Math.min(1, a / max));
  };
  glow1 = scaled(h1);
  glow2 = scaled(h2);
}

const light = document.createElement("canvas");
light.width = light.height = 64;
{
  const c = light.getContext("2d");
  const g = c.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, white(1));
  g.addColorStop(0.12, white(0.55));
  g.addColorStop(0.4, white(0.13));
  g.addColorStop(1, white(0));
  c.fillStyle = g;
  c.fillRect(0, 0, 64, 64);
}

function drawLight(p, r, a) {
  if (a < 0.01) return;
  const [x, y] = swap(p);
  ctx.globalAlpha = clamp(a);
  ctx.drawImage(light, x - r, y - r, 2 * r, 2 * r);
  ctx.globalAlpha = 1;
}

function drawNeurons(layer, nodes, values) {
  for (let i = 0; i < nodes.length; i++) {
    if (values[i] <= 0) continue;
    const p = values[i] ** 1.3;
    const since = still ? 9 : time - FIRE[layer] - random(i * 5.3 + layer * 9) * 0.05;
    const fire = since > 0 ? Math.exp(-since * 5.5) : 0;
    let level = 1;
    let size = 1;
    if (since < 0) {
      const flicker = time < 0.75 ? 0.5 + random(Math.floor(time * 14) * 2.3 + i * 7.1) : 1;
      const charge = smooth(-0.36, 0, since);
      level = 0.3 * smooth(0.1, 0.3, time) * flicker + 0.75 * charge * charge;
      size = 1 - 0.35 * charge;
    }
    level *= dim;
    drawLight(nodes[i], 0.13 + 0.12 * p, 0.3 * (0.018 + 0.1 * p) * (level + fire * 1.6));
    drawLight(nodes[i], (0.036 + 0.144 * p) * size * (1 + fire * 0.12), 0.5 * ((0.05 + 0.45 * p) * level + fire * 0.45 * (0.15 + 0.85 * p)));
  }
}

function drawPad() {
  const [px, py] = layout.pad;
  const size = layout.padSize;
  ctx.strokeStyle = "#4a4d4f";
  ctx.lineWidth = 1 / unit * (window.devicePixelRatio || 1);
  ctx.strokeRect(px, py, size, size);

  const q = size / 28;
  ctx.save();
  ctx.beginPath();
  ctx.rect(px, py, size, size);
  ctx.clip();
  ctx.translate(px, py);
  ctx.scale(q, q);
  ctx.globalAlpha = 1 - center;
  trace(ctx, strokes, PEN);
  ctx.restore();
  if (!result) return;

  const s = from.s * (1 - center) + center;
  const w = q * s;
  for (let i = 0; i < 784; i++) {
    if (result.x[i] < 0.05) continue;
    const x = px + q * ((i % 28 + 0.5) * s + from.x * (1 - center));
    const y = py + q * ((Math.floor(i / 28) + 0.5) * s + from.y * (1 - center));
    ctx.globalAlpha = center;
    ctx.fillStyle = "#0f1011";
    ctx.fillRect(x - w / 2, y - w / 2, w, w);
    ctx.fillStyle = white(result.x[i]);
    ctx.fillRect(x - w * 0.45, y - w * 0.45, w * 0.9, w * 0.9);
  }
  ctx.globalAlpha = 1;
}

function drawDigits() {
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const arrived = still ? 1 : smooth(-0.05, 0.2, time - FIRE[2]);
  const close = result && [...result.probs].sort((a, b) => b - a)[1] > 0.15;
  for (let d = 0; d < 10; d++) {
    let p = result ? result.probs[d] * arrived : 0;
    if (result && !still && time < 0.75) {
      p = 0.55 * random(Math.floor(time * 14) * 3.1 + d * 7.7) ** 2 * (1 - smooth(0.55, 0.75, time));
    }
    let grey = 0.45 + 0.55 * Math.min(1, p * 1.5);
    if (focus >= 0) grey = d === focus ? 1 : 0.4;
    ctx.fillStyle = `rgb(${grey * 255}, ${grey * 255}, ${grey * 255})`;
    ctx.font = `${p > 0.03 || d === focus ? 500 : 400} ${(0.17 + 0.36 * p ** 1.15) * layout.text}px ${FONT}`;
    const [x, y] = swap([outputs[d][0] + 0.36, outputs[d][1]]);
    ctx.fillText(d, x, y + 0.01);

    if (result && (d === focus || focus < 0 && close && result.probs[d] > 0.1)) {
      const v = result.probs[d] * 100;
      const text = v < 1 ? "<1%" : v > 99 && v < 100 ? ">99%" : Math.round(v) + "%";
      ctx.font = `400 ${0.13 * layout.text}px ${FONT}`;
      ctx.globalAlpha = arrived;
      if (layout === tall) {
        ctx.fillText(text, x, y + 0.42);
      } else {
        ctx.textAlign = "left";
        ctx.fillText(text, x + 0.24, y + 0.01);
        ctx.textAlign = "center";
      }
      ctx.globalAlpha = 1;
    }
  }
}

function flowAmount() {
  if (calm.matches || !result) return 0;
  if (focus >= 0) return 1;
  return still ? 0 : smooth(2.35, 3.05, time) * (1 - smooth(40, 43, time));
}

function draw() {
  const q = layout.padSize / 28;
  const corner = swap(layout.pad);
  const shift = swap([from.x, from.y]);
  drawLines({
    time, dim, unit, center, still: +still, flow: flowAmount(), idle: +!result, tall: +(layout === tall),
    size: [canvas.width, canvas.height], layer1: layout.layer1, layer2: layout.layer2,
    from: [from.s, from.s, corner[0] * (1 - from.s) + q * shift[0], corner[1] * (1 - from.s) + q * shift[1]]
  });
  ctx.setTransform(unit, 0, 0, unit, 0, 0);
  ctx.clearRect(0, 0, ...layout.size);
  drawPad();
  if (result) {
    ctx.globalCompositeOperation = "lighter";
    drawNeurons(0, nodes1, glow1);
    drawNeurons(1, nodes2, glow2);
    ctx.globalCompositeOperation = "source-over";
  }
  drawDigits();
}

function frame(now) {
  const dt = Math.min(0.05, (now - lastFrame) / 1000);
  lastFrame = now;
  time += dt;
  const dimGoal = !result ? 0.4 : focus >= 0 ? 0.28 : 1;
  center += (centerGoal - center) * Math.min(1, dt * 11);
  dim += (dimGoal - dim) * Math.min(1, dt * 9);
  if (Math.abs(centerGoal - center) < 0.004) center = centerGoal;
  if (Math.abs(dimGoal - dim) < 0.004) dim = dimGoal;
  draw();
  running = center !== centerGoal || dim !== dimGoal || flowAmount() > 0 || (result !== null && !still && time < 3.1);
  if (running) requestAnimationFrame(frame);
}

function wake() {
  if (running || !params.length) return;
  running = true;
  lastFrame = performance.now();
  requestAnimationFrame(frame);
}

function play() {
  time = 0;
  still = calm.matches;
  centerGoal = 1;
  wake();
}

function setFocus(d) {
  if (!result) d = -1;
  if (d === focus) return;
  focus = d;
  still = d >= 0 || calm.matches;
  time = Math.max(time, 3.1);
  if (result) addPaths();
  wake();
}

function resize() {
  layout = phone.matches ? tall : wide;
  const box = topCanvas.getBoundingClientRect();
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  for (const c of [canvas, topCanvas]) {
    c.width = Math.round(box.width * ratio);
    c.height = Math.round(box.height * ratio);
  }
  unit = canvas.width / layout.size[0];

  const put = (element, x, y, w, h) => {
    element.style.left = x / layout.size[0] * 100 + "%";
    element.style.top = y / layout.size[1] * 100 + "%";
    if (w) element.style.width = w / layout.size[0] * 100 + "%";
    if (h) element.style.height = h / layout.size[1] * 100 + "%";
  };
  put(pad, ...layout.pad, layout.padSize, layout.padSize);
  put(guessButton, ...layout.guess);
  put(clearButton, ...layout.clear);
  placeNeurons();
  [...digitBox.children].forEach((b, d) => {
    const across = outputs[d] ? outputs[d][1] : 0;
    const [x, y] = swap([layout.out + 0.08, across - layout.gap / 2]);
    const [w, h] = swap([0.95, layout.gap]);
    put(b, x, y, w, h);
  });
  buildLines();
  if (params.length) {
    running = false;
    wake();
  }
}
