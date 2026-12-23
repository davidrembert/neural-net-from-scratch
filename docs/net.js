const sizes = [784, 256, 128, 10];
let params = [];

async function loadParams() {
  const res = await fetch("params.bin");
  if (!res.ok) throw new Error("params.bin not found");
  const all = new Float32Array(await res.arrayBuffer());
  let pos = 0;
  for (let l = 0; l < 3; l++) {
    const nin = sizes[l];
    const nout = sizes[l + 1];
    const w = all.subarray(pos, pos + nin * nout);
    pos += nin * nout;
    const b = all.subarray(pos, pos + nout);
    pos += nout;
    params.push({ nin, nout, w, b });
  }
}

function linear(x, { nin, nout, w, b }) {
  const out = Float32Array.from(b);
  for (let i = 0; i < nin; i++) {
    if (x[i] === 0) continue;
    for (let j = 0; j < nout; j++) {
      out[j] += x[i] * w[i * nout + j];
    }
  }
  return out;
}

function relu(x) {
  return x.map(v => Math.max(0, v));
}

function softmax(x) {
  const m = Math.max(...x);
  const e = Array.from(x, v => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}

function forward(x) {
  const h1 = relu(linear(x, params[0]));
  const h2 = relu(linear(h1, params[1]));
  const probs = softmax(linear(h2, params[2]));
  return { x, h1, h2, probs, best: probs.indexOf(Math.max(...probs)) };
}

const PEN = 2.2;
const grid = document.createElement("canvas");
grid.width = grid.height = 280;
const gridCtx = grid.getContext("2d", { willReadFrequently: true });

function trace(c, strokes, width) {
  c.lineWidth = width;
  c.lineCap = "round";
  c.lineJoin = "round";
  c.strokeStyle = "white";
  for (const stroke of strokes) {
    c.beginPath();
    c.moveTo(stroke[0][0] - 0.01, stroke[0][1]);
    for (const p of stroke) c.lineTo(...p);
    c.stroke();
  }
}

function prepare(strokes) {
  const xs = strokes.flat().map(p => p[0]);
  const ys = strokes.flat().map(p => p[1]);
  const x0 = xs.reduce((a, b) => Math.min(a, b));
  const y0 = ys.reduce((a, b) => Math.min(a, b));
  const w = xs.reduce((a, b) => Math.max(a, b)) - x0;
  const h = ys.reduce((a, b) => Math.max(a, b)) - y0;
  const scale = (20 - PEN) / Math.max(w, h, 4);
  const edge = 4 + PEN / 2;

  gridCtx.setTransform(1, 0, 0, 1, 0, 0);
  gridCtx.clearRect(0, 0, 280, 280);
  gridCtx.setTransform(10 * scale, 0, 0, 10 * scale, 10 * (edge - x0 * scale), 10 * (edge - y0 * scale));
  trace(gridCtx, strokes, PEN / scale);
  const pixels = gridCtx.getImageData(0, 0, 280, 280).data;

  const small = new Float32Array(784);
  for (let y = 0; y < 280; y++) {
    for (let x = 0; x < 280; x++) {
      small[Math.floor(y / 10) * 28 + Math.floor(x / 10)] += pixels[(y * 280 + x) * 4 + 3] / 25500;
    }
  }

  let total = 0, mx = 0, my = 0;
  small.forEach((v, i) => {
    total += v;
    mx += v * (i % 28);
    my += v * Math.floor(i / 28);
  });
  const dx = Math.round(14 - mx / total);
  const dy = Math.round(14 - my / total);

  const x = new Float32Array(784);
  small.forEach((v, i) => {
    const tx = i % 28 + dx;
    const ty = Math.floor(i / 28) + dy;
    if (tx >= 0 && tx < 28 && ty >= 0 && ty < 28) x[ty * 28 + tx] = v;
  });
  return { x, from: { s: 1 / scale, x: x0 - (edge + dx) / scale, y: y0 - (edge + dy) / scale } };
}
