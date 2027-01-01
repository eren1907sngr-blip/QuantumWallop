"use strict";
{
const $ = id => document.getElementById(id);
const INK = "#05292b";
const fmt = n => n.toLocaleString("en-US");

/* ---- The review list as an atom ------------------------------------------------------------
   Transaction at list position p sits at radius R*sqrt(p/n), one golden angle after the last,
   so equal areas hold equal numbers of transactions and "review the first k" is a circle. */
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const order16 = s => { const v = new DataView(bytes(s).buffer); return Uint16Array.from({ length: v.byteLength / 2 }, (_, i) => v.getUint16(2 * i, true)); };
const { n, illicit: total } = RANKS;
const packed = bytes(RANKS.bits);
const bad = Uint8Array.from({ length: n }, (_, i) => packed[i >> 3] >> (7 - (i & 7)) & 1);
const orders = { arrival: Uint16Array.from({ length: n }, (_, i) => i) };
for (const k of ["quantum", "boosting", "logistic"]) orders[k] = order16(RANKS[k]);

const ux = new Float32Array(n), uy = new Float32Array(n);        // unit-disc place of each list position
for (let p = 0; p < n; p++) {
  const r = Math.sqrt((p + .5) / n), a = p * 2.399963;
  ux[p] = r * Math.cos(a); uy[p] = r * Math.sin(a);
}
const x = new Float32Array(n), y = new Float32Array(n);          // where each transaction is now
const fromX = new Float32Array(n), fromY = new Float32Array(n);
const place = new Uint16Array(n);                                // list position of each transaction

const stage = $("stage"), canvas = $("cloud"), ctx = canvas.getContext("2d");
const grip = $("grip"), range = $("count"), readout = $("readout");
const still = matchMedia("(prefers-reduced-motion:reduce)");
let W = 0, H = 0, R = 0, cx = 0, cy = 0, current = "quantum", frame = 0;

const ring = () => R * Math.sqrt(range.value / n);

function draw() {
  ctx.clearRect(0, 0, W, H);
  const dot = R * Math.sqrt(1 / n) * .66;
  for (const flag of [0, 1]) {
    ctx.fillStyle = flag ? INK : "#fff";
    const r = flag ? dot * 1.25 : dot;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      if (bad[i] !== flag) continue;
      const px = cx + x[i] * R, py = cy + y[i] * R;
      if (px < -4 || py < -4 || px > W + 4 || py > H + 4) continue;
      ctx.moveTo(px + r, py); ctx.arc(px, py, r, 0, 6.2832);
    }
    ctx.fill();
  }
  const q = ring();
  ctx.lineWidth = 13; ctx.strokeStyle = "#02d0d5"; ctx.beginPath(); ctx.arc(cx, cy, q + 6, 0, 6.2832); ctx.stroke();
  ctx.lineWidth = 3; ctx.strokeStyle = INK; ctx.beginPath(); ctx.arc(cx, cy, q + 6, 0, 6.2832); ctx.stroke();
  grip.style.transform = `translate(${Math.min(cx + q + 6, W - grip.offsetWidth - 6)}px,${cy}px) translateY(-50%)`;
}

function tell() {
  const k = +range.value, o = orders[current];
  let hit = 0;
  for (let p = 0; p < k; p++) hit += bad[o[p]];
  const b = t => Object.assign(document.createElement("b"), { textContent: t });
  readout.replaceChildren(b(fmt(k)), " reviewed, ", b(fmt(hit)), ` of them illicit. That is ${Math.round(100 * hit / total)}% of all ${fmt(total)} illicit transactions.`);
  range.setAttribute("aria-valuetext", `${fmt(k)} transactions`);
}

function sortBy(key, ms = 1100) {
  current = key;
  orders[key].forEach((t, p) => { place[t] = p; });
  fromX.set(x); fromY.set(y);
  cancelAnimationFrame(frame);
  const start = performance.now();
  const step = now => {
    const t = still.matches || !ms ? 1 : Math.min(1, Math.max(0, now - start) / ms);
    const e = t < .5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2;
    for (let i = 0; i < n; i++) {
      x[i] = fromX[i] + (ux[place[i]] - fromX[i]) * e;
      y[i] = fromY[i] + (uy[place[i]] - fromY[i]) * e;
    }
    draw();
    if (t < 1) frame = requestAnimationFrame(step);
  };
  step(start);
}

function size() {
  W = stage.clientWidth; H = stage.clientHeight;
  const d = Math.min(devicePixelRatio || 1, 2), wide = innerWidth > 1080;
  canvas.width = W * d; canvas.height = H * d; ctx.setTransform(d, 0, 0, d, 0, 0);
  R = wide ? Math.min(H / 2 - 4, W - 190) : W * .72;
  cx = wide ? R : W / 2; cy = H / 2;
  draw();
}

$("controls").addEventListener("change", e => { if (e.target.name === "order") { sortBy(e.target.value); tell(); } });
$("controls").addEventListener("submit", e => e.preventDefault());
const review = () => { tell(); draw(); drawCurves(); };
range.addEventListener("input", review);
grip.addEventListener("pointerdown", e => {
  grip.setPointerCapture(e.pointerId);
  const offset = e.clientX - stage.getBoundingClientRect().left - cx - ring();
  const move = m => {
    const r = Math.max(0, m.clientX - stage.getBoundingClientRect().left - cx - offset);
    range.value = n * (r / R) ** 2;                              // the input clamps and rounds
    review();
  };
  grip.addEventListener("pointermove", move);
  const stop = () => grip.removeEventListener("pointermove", move);
  grip.addEventListener("pointerup", stop, { once: true });
  grip.addEventListener("pointercancel", stop, { once: true });
});

/* One opening move: the transactions start in time order, then the quantum model sorts them. */
new ResizeObserver(size).observe(stage);
const picked = document.querySelector("[name=order]:checked").value;   // browsers restore form state on reload
x.set(ux); y.set(uy);
size(); tell();
if (still.matches) sortBy(picked, 0);
else setTimeout(() => { if (current === "quantum") sortBy(document.querySelector("[name=order]:checked").value, 1800); }, 700);

/* ---- Found against reviewed, from the same rankings as the picture -------------------------- */
const LINES = [["logistic", "Logistic regression", "#7f9798"], ["boosting", "Gradient boosting", INK], ["quantum", "Quantum model", "#008f94"]];
const found = {};
for (const [k] of LINES) {
  let sum = 0;
  found[k] = [0, ...Array.from(orders[k].subarray(0, +range.max), t => sum += bad[t])];
}
const svg = $("curves");
let px2k = null;
function drawCurves() {
  const w = svg.clientWidth, h = svg.clientHeight, L = 40, T = 12, B = 44, Rt = 4, max = +range.max, k = +range.value;
  if (!w) return;
  const X = v => L + (w - L - Rt) * v / max, Yv = v => h - B - (h - B - T) * v / 800;
  px2k = p => (p - L) / (w - L - Rt) * max;
  let s = "";
  for (const v of [0, 200, 400, 600, 800]) s += `<path d="M${L} ${Yv(v)}H${w - Rt}" stroke="${INK}" stroke-opacity="${v ? .1 : .4}"/><text x="${L - 8}" y="${Yv(v) + 5}" text-anchor="end">${v}</text>`;
  for (const v of [500, 1000, 1500, 2000]) s += `<text x="${X(v)}" y="${h - B + 20}" text-anchor="${v === max ? "end" : "middle"}">${fmt(v)}</text>`;
  s += `<text x="${L}" y="${h - 4}">Transactions reviewed</text>`;
  for (const [key, , color] of LINES) {
    let d = "M" + X(0) + " " + Yv(0);
    for (let v = 10; v <= max; v += 10) d += `L${X(v).toFixed(1)} ${Yv(found[key][v]).toFixed(1)}`;
    s += `<path d="${d}" fill="none" stroke="${color}" stroke-width="${key === "quantum" ? 4 : 2}" stroke-linejoin="round"/>`;
  }
  s += `<path d="M${X(k)} ${T}V${h - B}" stroke="${INK}" stroke-width="2"/>` + LINES.map(([key, , c]) => `<circle cx="${X(k)}" cy="${Yv(found[key][k])}" r="5" fill="${c}" stroke="#fff" stroke-width="2"/>`).join("");
  svg.innerHTML = s;
  $("curveText").innerHTML = `After ${fmt(k)} reviewed ` + [...LINES].reverse().map(([key, name, c]) => `<span><i style="background:${c}"></i>${name} <b>${found[key][k]}</b></span>`).join(" ");
}
const pick = e => { range.value = px2k(e.clientX - svg.getBoundingClientRect().left); review(); };
svg.addEventListener("pointerdown", e => { svg.setPointerCapture(e.pointerId); pick(e); });
svg.addEventListener("pointermove", e => { if (svg.hasPointerCapture(e.pointerId)) pick(e); });
new ResizeObserver(drawCurves).observe(svg);

/* ---- The circuit, as src/model.py builds it with re-uploading ------------------------------ */
{
  const Y = [70, 125, 180, 235], teal = "#02d0d5", bg = "#fff";
  const line = (x1, y1, x2, y2, c = INK, w = 1.5) => `<path d="M${x1} ${y1}L${x2} ${y2}" stroke="${c}" stroke-width="${w}"/>`;
  const box = (bx, by, w, label, fill, ink) => `<rect x="${bx}" y="${by - 19}" width="${w}" height="38" rx="5" fill="${fill}" stroke="${fill === bg ? INK : fill}" stroke-width="1.5"/><text x="${bx + w / 2}" y="${by + 5}" text-anchor="middle" fill="${ink}">${label}</text>`;
  const link = (lx, a, b) => line(lx, Y[a], lx, Y[b] + (Y[b] > Y[a] ? 11 : -11)) + `<circle cx="${lx}" cy="${Y[a]}" r="5" fill="${INK}"/><circle cx="${lx}" cy="${Y[b]}" r="11" fill="${bg}" stroke="${INK}" stroke-width="1.5"/>` + line(lx - 11, Y[b], lx + 11, Y[b]) + line(lx, Y[b] - 11, lx, Y[b] + 11);
  const cap = (tx, a) => a.map((s, i) => `<text x="${tx}" y="${286 + 20 * i}" text-anchor="middle" fill="${INK}">${s}</text>`).join("");
  let s = Y.map(v => line(20, v, 985, v)).join("");
  for (const o of [0, 430]) {
    s += Y.map((v, i) => box(50 + o, v, 84, "value " + (i + 1), teal, INK) + box(168 + o, v, 84, "weights", bg, INK)).join("");
    s += link(290 + o, 0, 1) + link(325 + o, 1, 2) + link(360 + o, 2, 3) + link(395 + o, 3, 0);
    s += cap(92 + o, o ? ["Rotated by the", "same values again"] : ["Rotated by the", "transaction"]) + cap(210 + o, ["Rotated by what", "it learned"]) + cap(342 + o, ["Each qubit linked", "to the next"]);
  }
  s += Y.map(v => box(900, v, 84, "measure", INK, "#fff") + line(985, v, 1068, 152)).join("");
  s += `<circle cx="1110" cy="152" r="44" fill="${teal}"/><text x="1110" y="149" text-anchor="middle" fill="${INK}">risk</text><text x="1110" y="167" text-anchor="middle" fill="${INK}">score</text>`;
  s += cap(942, ["Read out as", "four numbers"]) + cap(1110, ["Added up by a", "final layer"]);
  $("wires").innerHTML = s;
}

$("copy").addEventListener("click", async () => {
  const b = $("copy");
  try { await navigator.clipboard.writeText($("cmd").textContent); b.textContent = "Command copied"; }
  catch { getSelection().selectAllChildren($("cmd")); b.textContent = "Selected, press Ctrl or Cmd and C"; }
  setTimeout(() => { b.textContent = "Copy command"; }, 2500);
});
}
