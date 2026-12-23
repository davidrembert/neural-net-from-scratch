const hint = document.getElementById("hint");
let drawing = false;
let mouse = false;

function reset() {
  result = null;
  focus = -1;
  still = true;
  center = centerGoal = 0;
  hint.textContent = "";
  guessButton.disabled = !strokes.length || !params.length;
  buildLines();
  wake();
}

function guess() {
  const input = prepare(strokes);
  from = input.from;
  result = forward(input.x);
  guessButton.disabled = true;
  hint.textContent = `I think it's a ${result.best}. Pick any number to see what points to it.`;
  buildLines();
  play();
}

function position(e) {
  const box = pad.getBoundingClientRect();
  return [(e.clientX - box.left) / box.width * 28, (e.clientY - box.top) / box.height * 28].map(v => clamp(v, 0, 28));
}

function stop() {
  drawing = false;
}

pad.addEventListener("pointerdown", e => {
  if (e.button !== 0 || drawing) return;
  pad.setPointerCapture(e.pointerId);
  drawing = true;
  strokes.push([position(e)]);
  reset();
});
pad.addEventListener("pointermove", e => {
  if (!drawing) return;
  const moves = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
  for (const m of moves.length ? moves : [e]) strokes.at(-1).push(position(m));
  wake();
});
pad.addEventListener("pointerup", stop);
pad.addEventListener("pointercancel", stop);
guessButton.addEventListener("click", guess);
clearButton.addEventListener("click", () => {
  strokes = [];
  reset();
});

for (let d = 0; d < 10; d++) {
  const b = document.createElement("button");
  b.setAttribute("aria-label", `Show what points to ${d}`);
  b.addEventListener("pointerenter", e => {
    mouse = e.pointerType === "mouse";
    if (mouse && !drawing) setFocus(d);
  });
  b.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") setFocus(-1); });
  b.addEventListener("click", e => { if (!mouse || e.detail === 0) setFocus(focus === d ? -1 : d); });
  b.addEventListener("blur", () => setFocus(-1));
  digitBox.append(b);
}

window.addEventListener("resize", resize);
if (gl) {
  canvas.addEventListener("webglcontextlost", e => e.preventDefault());
  canvas.addEventListener("webglcontextrestored", () => {
    setupLines();
    resize();
  });
}

loadParams().then(() => {
  sortNeurons();
  resize();
  guessButton.disabled = !strokes.length;
}).catch(() => {
  hint.textContent = "Couldn't load the network. Please reload the page.";
});
