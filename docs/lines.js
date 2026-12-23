const vertexShader = `#version 300 es
in vec2 corner;
in vec4 ends;
in vec4 info;
in float path;
uniform vec4 layer1, layer2, from;
uniform vec2 size;
uniform float unit, center, tall;
out float along, across, halfWidth, strength, seed, layer, onPath, dStart, dEnd, overStart, overEnd;

float random(float x) { return fract(sin(x * 127.1 + 3.7) * 43758.5453); }

vec2 scatter(vec2 p, vec4 l, float s, float amount) {
  float shift = (random(s) + random(s + 1.3) + random(s + 2.9) - 1.5) * amount * 1.3;
  float t = clamp((p.y + shift - l.z) / l.w, -1.03, 1.03);
  return vec2(l.x + l.y * (1.0 - t * t) + (random(s + 5.1) - 0.5) * amount * 0.6, l.z + t * l.w);
}

void main() {
  layer = info.z;
  seed = info.w;
  onPath = path;
  vec2 a = ends.xy, b = ends.zw;
  float amount = 0.045 * (path > 0.5 ? 0.45 : 1.0);
  if (layer < 0.5) {
    a = mix(a * from.xy + from.zw, a, center);
    b = scatter(b, layer1, seed * 31.0 + 1.0, amount);
  } else {
    a = scatter(a, layer < 1.5 ? layer1 : layer2, seed * 17.0 + 9.0, amount);
    if (layer < 1.5) b = scatter(b, layer2, seed * 31.0 + 1.0, amount);
  }

  float len = max(length(b - a), 0.001);
  vec2 dir = (b - a) / len;
  overStart = layer > 0.5 ? 0.13 * (0.35 + 0.65 * random(seed * 5.0 + 2.0)) : 0.0;
  overEnd = layer < 1.5 ? 0.13 * (0.35 + 0.65 * random(seed * 7.0 + 4.0)) : 0.0;
  dStart = mix(-overStart, len + overEnd, corner.x);
  dEnd = len - dStart;
  along = clamp(dStart / len, 0.0, 1.0);

  float w = info.y * unit;
  halfWidth = max(w, 1.0) * 0.5;
  across = corner.y * (halfWidth + 0.6);
  strength = info.x * min(w, 1.0);
  vec2 p = (a + dir * dStart) * unit + vec2(-dir.y, dir.x) * across;
  if (strength < 0.012) {
    if (fract(seed * 7.31) < strength / 0.012) strength = 0.012;
    else p = vec2(-99.0);
  }
  if (tall > 0.5) p = p.yx;
  gl_Position = vec4(p.x / size.x * 2.0 - 1.0, 1.0 - p.y / size.y * 2.0, 0, 1);
}`;

const fragmentShader = `#version 300 es
precision highp float;
in float along, across, halfWidth, strength, seed, layer, onPath, dStart, dEnd, overStart, overEnd;
uniform float time, still, flow, dim, idle;
out vec4 color;

float bump(float x, float w) { return exp(-x * x / (w * w)); }

void main() {
  float show = 1.0, glow = 0.0;
  if (still < 0.5) {
    float q = max(0.0, time - 0.7) / 0.52;
    float front = time < 0.7 ? -1.0 : floor(q) + smoothstep(0.0, 0.68, fract(q)) * 1.02;
    float x = layer + along;
    if (onPath > 0.5) {
      show = smoothstep(0.0, 0.1, front - x);
      glow = bump(front - x, 0.12) * 1.8;
    } else {
      float flicker = fract(sin(floor(time * 14.0) * 3.1 + seed * 91.0) * 437.0) * 1.1;
      show = mix(flicker, 0.32, smoothstep(0.5, 0.9, time)) + 0.4 * smoothstep(2.25, 2.85, time);
    }
  }
  if (onPath > 0.5) {
    show *= 1.0 - 0.45 * flow;
    glow += bump(fract(along - time * 0.6 + seed) - 0.5, 0.1) * 2.6 * flow;
  } else {
    show *= dim;
  }
  float a = clamp(strength * show + glow * (0.03 + 0.5 * strength), 0.0, 1.0);
  a *= clamp(halfWidth + 0.5 - abs(across), 0.0, 1.0);
  if (layer > 0.5) a *= smoothstep(-overStart - 0.01, 0.1, dStart);
  if (layer < 1.5) a *= smoothstep(-overEnd - 0.01, 0.1, dEnd);
  if (idle > 0.5 && layer < 0.5) a *= smoothstep(0.35, 0.95, along);
  color = vec4(a);
}`;

const FLOATS = 9;
const MAX_LINES = 150000;
const data = new Float32Array(FLOATS * MAX_LINES);
const canvas = document.getElementById("lines");
const gl = canvas.getContext("webgl2", { alpha: false, antialias: false });
let lineCount = 0;
let uniform = {};

function setupLines() {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertexShader], [gl.FRAGMENT_SHADER, fragmentShader]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    console.error(gl.getProgramInfoLog(program));
  }
  gl.useProgram(program);

  uniform = {};
  const n = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const name = gl.getActiveUniform(program, i).name;
    uniform[name] = gl.getUniformLocation(program, name);
  }

  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, -1, 1, -1, 0, 1, 1, 1]), gl.STATIC_DRAW);
  const corner = gl.getAttribLocation(program, "corner");
  gl.enableVertexAttribArray(corner);
  gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);

  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  for (const [name, count, offset] of [["ends", 4, 0], ["info", 4, 4], ["path", 1, 8]]) {
    const a = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(a);
    gl.vertexAttribPointer(a, count, gl.FLOAT, false, FLOATS * 4, offset * 4);
    gl.vertexAttribDivisor(a, 1);
  }
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
}

function addLine(a, b, strength, width, layer, seed, path) {
  if (lineCount >= MAX_LINES) return;
  const i = lineCount * FLOATS;
  data[i] = a[0];
  data[i + 1] = a[1];
  data[i + 2] = b[0];
  data[i + 3] = b[1];
  data[i + 4] = strength;
  data[i + 5] = width * 0.0139;
  data[i + 6] = layer;
  data[i + 7] = seed;
  data[i + 8] = path;
  lineCount++;
}

function uploadLines() {
  if (gl) gl.bufferData(gl.ARRAY_BUFFER, data.subarray(0, lineCount * FLOATS), gl.DYNAMIC_DRAW);
}

function drawLines(values) {
  if (!gl) return;
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(15 / 255, 16 / 255, 17 / 255, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  for (const name in values) {
    const v = values[name];
    if (v.length === 4) gl.uniform4fv(uniform[name], v);
    else if (v.length === 2) gl.uniform2fv(uniform[name], v);
    else gl.uniform1f(uniform[name], v);
  }
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, lineCount);
}

if (gl) setupLines();
