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
  R = wide ? Math.min(H, W) / 2 - 4 : W * .72;
  cx = wide ? R : W / 2; cy = H / 2;
  draw();
}

$("controls").addEventListener("change", e => { if (e.target.name === "order") { sortBy(e.target.value); tell(); } });
$("controls").addEventListener("submit", e => e.preventDefault());
const review = () => { tell(); draw(); };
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

/* ---- Opening ---------------------------------------------------------------------------------
   The atom from the logo starts to spin, then dissolves into dots, and every dot flies to one
   pixel of the picture at the top. A click, key or scroll skips it. */
async function opening() {
  const root = document.documentElement, art = $("art");
  const sheet = document.createElement("canvas"), c = sheet.getContext("2d");
  const skips = ["pointerdown", "keydown", "wheel", "touchstart", "scroll", "resize"];
  let start = 0, id = 0, over = false;
  const finish = () => {
    over = true;
    cancelAnimationFrame(id);
    for (const s of skips) removeEventListener(s, finish);
    sheet.remove(); root.classList.remove("opening", "drawn");
    sortInView();
  };
  if (scrollY > 0) return finish();
  for (const s of skips) addEventListener(s, finish, { passive: true });

  const AW = art.width = 182, AH = art.height = 110, groups = new Map();   // colour -> [column, row, ...]
  let count = 0;
  try {
    await art.decode();
    const copy = Object.assign(document.createElement("canvas"), { width: AW, height: AH }).getContext("2d");
    copy.drawImage(art, 0, 0, AW, AH);
    const { data } = copy.getImageData(0, 0, AW, AH);
    for (let i = 0; i < AW * AH; i++) {
      if (!data[4 * i + 3]) continue;
      const key = data.slice(4 * i, 4 * i + 3).join(" ");
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(i % AW, Math.floor(i / AW), i % AW, Math.floor(i / AW));   // two dots a pixel, for a full symbol
      count += 2;
    }
  } catch { return finish(); }                                   // no picture, no opening
  if (over) return;

  const SPIN = 1500, SPREAD = 450, FLY = 950, END = SPIN + SPREAD + FLY;
  const sx = new Float32Array(count), sy = new Float32Array(count), wait = new Float32Array(count);
  for (let i = 0; i < count; i++) {                              // places on the symbol, in units of its half height
    const t = Math.random() * 6.2832, across = (Math.random() - .5) * 2.6;
    let px, py;
    if (Math.random() < .07) { const r = 4 * Math.sqrt(Math.random()); px = r * Math.cos(t); py = r * Math.sin(t); }
    else {
      const co = Math.cos(t), si = Math.sin(t), long = Math.hypot(21 * co, 9 * si);
      if (Math.random() * 21 > long) { i--; continue; }          // even spacing along the ellipse
      const ex = 9 * co + across * 21 * co / long, ey = 21 * si + across * 9 * si / long, a = (i % 3) * Math.PI / 3;
      px = ex * Math.cos(a) - ey * Math.sin(a); py = ex * Math.sin(a) + ey * Math.cos(a);
    }
    sx[i] = px / 24; sy[i] = py / 24; wait[i] = SPIN + Math.random() * SPREAD;
  }
  sheet.id = "opening"; sheet.setAttribute("aria-hidden", "true");
  document.body.append(sheet);
  const d = Math.min(devicePixelRatio || 1, 2), w = innerWidth, h = innerHeight;
  sheet.width = w * d; sheet.height = h * d; c.setTransform(d, 0, 0, d, 0, 0);
  const size = Math.min(w, h) * .3, grain = Math.max(1.6, size / 62);
  const step = now => {
    start ||= now;
    const t = now - start;
    if (t >= END) return finish();
    const box = art.getBoundingClientRect(), px = box.width / AW, turn = 2.4 * 6.2832 * (t / END) ** 2, co = Math.cos(turn), si = Math.sin(turn);
    const leave = Math.min(1, Math.max(0, (t - SPIN) / (END - SPIN))), cover = 1 - Math.min(1, Math.max(0, (t - SPIN - 250) / 700));
    c.clearRect(0, 0, w, h);
    c.globalAlpha = cover; c.fillStyle = "#02d0d5"; c.fillRect(0, 0, w, h);
    c.globalAlpha = Math.min(1, t / 250);
    const solid = 1 - Math.min(1, Math.max(0, (t - SPIN) / 300));
    if (solid) {                                                 // smooth edges while the symbol is whole
      c.save(); c.globalAlpha *= solid; c.translate(w / 2, h / 2); c.rotate(turn); c.scale(size / 24, size / 24);
      c.strokeStyle = c.fillStyle = INK; c.lineWidth = 2.9;
      for (const a of [0, 1, 2]) { c.beginPath(); c.ellipse(0, 0, 9, 21, a * Math.PI / 3, 0, 6.2832); c.stroke(); }
      c.beginPath(); c.arc(0, 0, 4.2, 0, 6.2832); c.fill(); c.restore();
    }
    let i = 0;
    for (const [key, spots] of groups) {
      const [r, g, b] = key.split(" "), mix = (from, to, k) => Math.round(from + (to - from) * leave ** k);
      c.fillStyle = `rgb(${mix(5, r, 1.3)} ${mix(41, g, .5)} ${mix(43, b, .5)})`;   // ink to white by way of teal, not grey
      c.beginPath();
      for (let s = 0; s < spots.length; s += 2, i++) {
        const p = Math.min(1, Math.max(0, (t - wait[i]) / FLY)), e = p < .5 ? 4 * p ** 3 : 1 - (2 - 2 * p) ** 3 / 2;
        const ax = w / 2 + (sx[i] * co - sy[i] * si) * size, ay = h / 2 + (sx[i] * si + sy[i] * co) * size;
        const side = grain + (px - grain) * e;
        c.rect(ax + (box.left + (spots[s] + .5) * px - ax) * e - side / 2, ay + (box.top + (spots[s + 1] + .5) * px - ay) * e - side / 2, side, side);
      }
      c.fill();
    }
    root.classList.add("drawn");                                 // the sheet now carries the cover
    id = requestAnimationFrame(step);
  };
  id = requestAnimationFrame(step);
}

/* One move: the transactions start in time order, and the quantum model sorts them once they are in view. */
function sortInView() {
  new IntersectionObserver((seen, watch) => {
    if (!seen.at(-1).isIntersecting) return;
    watch.disconnect();
    if (current === "quantum") sortBy(document.querySelector("[name=order]:checked").value, 1800);
  }, { threshold: .4 }).observe(stage);
}
new ResizeObserver(size).observe(stage);
const picked = document.querySelector("[name=order]:checked").value;   // browsers restore form state on reload
x.set(ux); y.set(uy);
size(); tell();
if (still.matches) sortBy(picked, 0);
else if (document.documentElement.classList.contains("opening")) opening();
else sortInView();

/* ---- Found against reviewed -----------------------------------------------------------------
   Starts with the saved rankings above, then loads the results of the daily training run
   (.github/workflows/leaderboard.yml): one 1 or 0 per transaction, riskiest first. */
const LIVE = "https://raw.githubusercontent.com/eren1907sngr-blip/QuantumWallop/leaderboard/leaderboard.json";
const running = hits => { let sum = 0; return [0, ...hits.map(h => sum += h)]; };      // how many found after 0, 1, 2 ... reviewed
const DAY = { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" };
let daily;
/* One dataset of the daily results: found per model, number of illicit cases, number of transactions; shows the date */
const fresh = async (name, models, max, label) => {
  daily ??= fetch(LIVE, { signal: AbortSignal.timeout(10000) }).then(answer => answer.json());
  const { updated_at, datasets: { [name]: d } } = await daily, when = new Date(updated_at);
  const hits = models.map(m => d.first_hits[m]);
  if (isNaN(when) || !(d.fraud_test > 0) || !(d.n_test >= max) || !hits.every(h => h.length >= max && /^[01]+$/.test(h))) throw 0;
  label.textContent = `Live results. Models last trained ${when.toLocaleString("en-GB", { ...DAY, hour: "2-digit", minute: "2-digit" }).replace(" at ", ", ")} UTC`;
  label.classList.add("on");
  return { found: Object.fromEntries(models.map((m, i) => [m, running(Array.from(hits[i].slice(0, max), Number))])), all: d.fraud_test, n: d.n_test, date: updated_at };
};
const near = (el, run) => new IntersectionObserver((list, watch) => { if (list.at(-1).isIntersecting) { watch.disconnect(); run(); } }, { rootMargin: "800px" }).observe(el);
{
  const MODELS = [["quantum", "Quantum model", "#00a3a8"], ["boosting", "Gradient boosting", INK], ["logistic", "Logistic regression", "#7f9798"]];
  const svg = $("curves"), slider = $("reviewed"), tip = $("tip"), plot = $("plot"), MAX = +slider.max;
  const L = 44, EDGE = 12, TOP = 12, FOOT = 2;                     // the slider's knob is 24 wide, so its centre runs inside EDGE
  let found = Object.fromEntries(MODELS.map(([k]) => [k, running(Array.from(orders[k].subarray(0, MAX), t => bad[t]))]));
  let all = total, hover = null, X, Y, height = 0;
  const share = v => `${Math.round(100 * v / all)}%`;

  $("metrics").innerHTML = MODELS.map(([k, name, c]) => `<div style="--c:${c}"><span>${name}</span><b id="m-${k}"></b><small id="s-${k}"></small></div>`).join("");
  $("ticks").innerHTML = [0, 500, 1000, 1500, 2000].map(v => `<span style="--at:${v / MAX}">${fmt(v)}</span>`).join("");

  /* The lines, drawn again only for a new size or new results */
  const lines = () => {
    const w = svg.clientWidth;
    height = svg.clientHeight;
    if (!w) return;
    const top = Math.max(200, Math.ceil(Math.max(...MODELS.map(([k]) => found[k][MAX])) / 200) * 200);
    X = v => L + (w - L - EDGE) * v / MAX; Y = v => height - FOOT - (height - FOOT - TOP) * v / top;
    let s = "";
    for (let v = 0; v <= top; v += 200) s += `<path d="M${L} ${Y(v)}H${w - EDGE}" stroke="${INK}" stroke-opacity="${v ? .1 : .4}"/><text x="${L - 10}" y="${Math.min(Y(v) + 5, height - 2)}" text-anchor="end">${v}</text>`;
    for (const [k, , c] of [...MODELS].reverse()) {
      let d = `M${X(0)} ${Y(0)}`;
      for (let v = 10; v <= MAX; v += 10) d += `L${X(v).toFixed(1)} ${Y(found[k][v]).toFixed(1)}`;
      s += `<path d="${d}" fill="none" stroke="${c}" stroke-width="${k === "quantum" ? 4 : 2}" stroke-linejoin="round"/>`;
    }
    svg.innerHTML = s + '<g id="mark"></g>';
    mark();
  };

  /* The chosen place, the place under the mouse, and the numbers */
  const mark = () => {
    const k = +slider.value, dots = v => MODELS.map(([m, , c]) => `<circle cx="${X(v)}" cy="${Y(found[m][v])}" r="5.5" fill="${c}" stroke="#fff" stroke-width="2"/>`).reverse().join("");
    for (const [m] of MODELS) {
      $("m-" + m).textContent = fmt(found[m][k]);
      $("s-" + m).textContent = `${share(found[m][k])} of all ${fmt(all)}`;
    }
    $("reviewedOut").textContent = fmt(k);
    slider.setAttribute("aria-valuetext", `${fmt(k)} reviewed. ` + MODELS.map(([m, name]) => `${name} ${found[m][k]}`).join(", "));
    if (!X) return;
    const peek = hover !== null && hover !== k;
    $("mark").innerHTML = `<path d="M${X(k)} ${TOP}V${height}" stroke="${INK}" stroke-width="2"/>${dots(k)}`
      + (peek ? `<path d="M${X(hover)} ${TOP}V${height}" stroke="${INK}" stroke-width="1.5" stroke-dasharray="4 4"/>${dots(hover)}` : "");
    tip.hidden = hover === null;
    if (hover === null) return;
    tip.innerHTML = `<b>${fmt(hover)} reviewed</b>` + [...MODELS].sort((a, b) => found[b[0]][hover] - found[a[0]][hover])
      .map(([m, name, c]) => `<span style="--c:${c}">${name}<b>${fmt(found[m][hover])}</b></span>`).join("");
    const x = X(hover), w = tip.offsetWidth, room = plot.clientWidth;
    tip.style.transform = `translate(${x + 16 + w <= room ? x + 16 : Math.max(0, x - 16 - w)}px,${Math.max(TOP, height - tip.offsetHeight - 24)}px)`;
  };

  const at = e => Math.round(Math.min(1, Math.max(0, (e.clientX - svg.getBoundingClientRect().left - X(0)) / (X(MAX) - X(0)))) * MAX / 10) * 10;
  svg.addEventListener("pointerdown", e => { svg.setPointerCapture(e.pointerId); slider.value = hover = at(e); mark(); });
  svg.addEventListener("pointermove", e => { hover = at(e); if (svg.hasPointerCapture(e.pointerId)) slider.value = hover; mark(); });
  const leave = () => { hover = null; mark(); };
  for (const type of ["pointerleave", "pointercancel"]) svg.addEventListener(type, leave);
  svg.addEventListener("pointerup", e => { if (e.pointerType !== "mouse") leave(); });
  slider.addEventListener("input", mark);
  new ResizeObserver(lines).observe(svg);
  mark();

  /* The big number and the sentence under the chart, from the numbers on show (140 = the riskiest 1%) */
  const reading = () => {
    const { quantum: q, boosting: b, logistic: l } = found, K = 140;
    const meet = q.findIndex((v, i) => i > K && l[i] >= v), more = b[MAX] > q[MAX];
    $("bitcoinHits").textContent = q[K];
    $("bitcoinText").textContent = (q[K] === K && b[K] === K ? `The quantum model and gradient boosting both find all ${K}.` : `The quantum model finds ${q[K]} and gradient boosting ${b[K]}.`)
      + (more ? " Gradient boosting finds more thereafter" : "")
      + (l[K] >= q[K] ? "" : (more ? "; l" : " L") + (meet < 0 ? "ogistic regression stays behind" : `ogistic regression catches up at about ${fmt(Math.round(meet / 100) * 100)} reviewed`)) + (more || l[K] < q[K] ? "." : "");
  };

  near(svg, async () => {
    try { ({ found, all } = await fresh("elliptic", MODELS.map(([k]) => k), MAX, $("live"))); } catch { return; /* the saved results and their date stay */ }
    lines();
    reading();
  });
}

/* ---- Card payments: one bar for each model, sorted again for every number of reviews ---------
   Starts with assets/cards.js (scripts/build_card_data.py), then the same daily results. */
{
  const slider = $("cardCount"), list = $("bars"), tip = $("cardTip"), box = $("cards"), MAX = +slider.max, rows = [...list.children];
  const names = rows.map(r => r.dataset.model), { places } = window.CARDS;
  let { n, date, fraud: all } = window.CARDS, over = null, mouse = [0, 0];
  let found = Object.fromEntries(names.map(m => { const hit = new Set(places[m]); return [m, running(Array.from({ length: MAX }, (_, i) => +hit.has(i + 1)))]; }));
  const percent = v => `${v && v < .1 ? "under 0.1" : +v.toFixed(1)}%`;

  const tell = () => {                                             // the box beside the mouse
    tip.hidden = !over;
    if (!over) return;
    const k = +slider.value, hit = found[over.dataset.model][k];
    tip.innerHTML = `<b>${over.firstElementChild.textContent}</b><span>Fraud found<b>${hit} of ${all}</b></span><span>Fraud missed<b>${all - hit}</b></span><span>False alarms<b>${fmt(k - hit)}</b></span>`;
    const r = box.getBoundingClientRect(), x = mouse[0] - r.left, y = mouse[1] - r.top, w = tip.offsetWidth;
    tip.style.transform = `translate(${x + 20 + w <= r.width ? x + 20 : Math.max(0, x - 20 - w)}px,${y + 20}px)`;
  };
  const show = () => {
    const k = +slider.value, was = rows.map(r => r.getBoundingClientRect().top);
    const order = rows.map((r, i) => i).sort((a, b) => found[names[b]][k] - found[names[a]][k] || a - b);
    rows.forEach((r, i) => {
      const hit = found[names[i]][k];
      r.querySelector("i").style.setProperty("--n", hit);
      r.querySelector("b").textContent = hit;
    });
    if (order.some((i, at) => list.children[at] !== rows[i])) {    // a row that changes place slides there
      list.append(...order.map(i => rows[i]));
      if (!still.matches) rows.forEach((r, i) => {
        r.getAnimations().forEach(a => a.cancel());
        const by = was[i] - r.getBoundingClientRect().top;
        if (by) r.animate([{ transform: `translateY(${by}px)` }, { transform: "none" }], { duration: 320, easing: "cubic-bezier(.2,.8,.2,1)" });
      });
    }
    $("cardShare").textContent = percent(100 * k / n);
    $("cardOut").textContent = fmt(k);
    slider.setAttribute("aria-valuetext", `${fmt(k)} reviewed. ` + order.map(i => `${rows[i].firstElementChild.textContent} ${found[names[i]][k]}`).join(", "));
    tell();
  };
  const fresher = () => {                                          // everything that follows the results, not the slider
    for (const id of ["cardAll", "cardTotal"]) $(id).textContent = all;
    box.style.setProperty("--all", all);
    $("cardAxis").innerHTML = [...Array(Math.ceil(all / 20)).keys()].map(i => i * 20).concat(all).map(v => `<span style="--n:${v}">${v}</span>`).join("");
    const one = names.map(m => found[m][Math.round(n / 100)]), gap = Math.max(...one) - Math.min(...one);
    $("cardGap").textContent = `${gap} case${gap === 1 ? "" : "s"}`;
    $("cardDate").textContent = new Date(date).toLocaleDateString("en-GB", DAY);
    show();
  };
  const point = e => { over = e.target.closest("li"); mouse = [e.clientX, e.clientY]; tell(); };
  list.addEventListener("pointermove", point);
  list.addEventListener("pointerdown", point);
  list.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") { over = null; tell(); } });
  document.addEventListener("pointerdown", e => { if (over && !list.contains(e.target)) { over = null; tell(); } });
  slider.addEventListener("input", show);
  $("cardLive").textContent = `Results from ${new Date(date).toLocaleDateString("en-GB", DAY)}`;
  fresher();
  near(box, async () => {
    try { ({ found, all, n, date } = await fresh("creditcard", names, MAX, $("cardLive"))); } catch { return; }
    fresher();
  });
}

/* ---- The circuit: src/model.py with re-uploading, run here on its trained weights -----------
   Four qubits are 16 complex amplitudes. Qubit 0 is the highest bit, as in PennyLane. */
const SPIN = { lo: -90, hi: 90 };
function runCircuit(angles) {
  const re = new Float64Array(16), im = new Float64Array(16);
  re[0] = 1;
  const each = (q, f) => { const m = 8 >> q; for (let i = 0; i < 16; i++) if (!(i & m)) f(i, i | m); };
  const ry = (q, t) => { const c = Math.cos(t / 2), s = Math.sin(t / 2); each(q, (i, j) => {
    [re[i], re[j]] = [c * re[i] - s * re[j], s * re[i] + c * re[j]];
    [im[i], im[j]] = [c * im[i] - s * im[j], s * im[i] + c * im[j]]; }); };
  const turn = (i, t) => { const c = Math.cos(t), s = Math.sin(t); [re[i], im[i]] = [c * re[i] - s * im[i], s * re[i] + c * im[i]]; };
  const rz = (q, t) => each(q, (i, j) => { turn(i, -t / 2); turn(j, t / 2); });
  const cnot = (a, b) => each(b, (i, j) => { if (i & (8 >> a)) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } });
  for (const layer of CIRCUIT.weights) {
    angles.forEach((t, q) => ry(q, t));
    layer.forEach(([phi, theta, omega], q) => { rz(q, phi); ry(q, theta); rz(q, omega); });
    for (let q = 0; q < 4; q++) cnot(q, (q + 1) % 4);
  }
  const z = [0, 1, 2, 3].map(q => { let e = 0; for (let i = 0; i < 16; i++) e += (i & (8 >> q) ? -1 : 1) * (re[i] ** 2 + im[i] ** 2); return e; });
  const logit = z.reduce((sum, v, q) => sum + v * CIRCUIT.head[q], CIRCUIT.bias);
  return { z, score: 1 / (1 + Math.exp(-logit)) };
}

const signed = (v, d) => (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(d);
{
  const Y = [70, 125, 180, 235], teal = "#02d0d5", bg = "#fff";
  const line = (x1, y1, x2, y2) => `<path d="M${x1} ${y1}L${x2} ${y2}" stroke="${INK}" stroke-width="1.5"/>`;
  const box = (bx, by, label, fill, ink, cls = "") => `<rect x="${bx}" y="${by - 19}" width="84" height="38" rx="5" fill="${fill}" stroke="${fill === bg ? INK : fill}" stroke-width="1.5"/><text class="${cls}" x="${bx + 42}" y="${by + 5}" text-anchor="middle" fill="${ink}">${label}</text>`;
  // the three learned turns of one qubit, each hand at its trained angle
  const knobs = (bx, by, turns) => turns.map((a, i) => { const kx = bx + 18 + 24 * i;
    return `<circle cx="${kx}" cy="${by}" r="9" fill="none" stroke="${INK}" stroke-opacity=".35" stroke-width="1.5"/><path d="M${kx} ${by}L${(kx + 9 * Math.sin(a)).toFixed(2)} ${(by - 9 * Math.cos(a)).toFixed(2)}" stroke="${INK}" stroke-width="2" stroke-linecap="round"/>`; }).join("");
  const link = (lx, a, b) => line(lx, Y[a], lx, Y[b] + (Y[b] > Y[a] ? 11 : -11)) + `<circle cx="${lx}" cy="${Y[a]}" r="5" fill="${INK}"/><circle cx="${lx}" cy="${Y[b]}" r="11" fill="${bg}" stroke="${INK}" stroke-width="1.5"/>` + line(lx - 11, Y[b], lx + 11, Y[b]) + line(lx, Y[b] - 11, lx, Y[b] + 11);
  const cap = (tx, a) => a.map((s, i) => `<text x="${tx}" y="${286 + 20 * i}" text-anchor="middle" fill="${INK}">${s}</text>`).join("");
  let s = Y.map(v => line(20, v, 985, v)).join("");
  for (const o of [0, 430]) {
    s += Y.map((v, i) => box(50 + o, v, "", teal, INK, "v" + i) + box(168 + o, v, "", bg, INK) + knobs(168 + o, v, CIRCUIT.weights[o ? 1 : 0][i])).join("");
    s += link(290 + o, 0, 1) + link(325 + o, 1, 2) + link(360 + o, 2, 3) + link(395 + o, 3, 0);
    s += cap(92 + o, o ? ["The same", "values again"] : ["Rotated by the", "transaction"]) + cap(210 + o, ["Three turns", "it learned"]) + cap(342 + o, ["Each qubit linked", "to the next"]);
  }
  s += Y.map((v, i) => box(900, v, "", INK, "#fff", "z" + i) + line(985, v, 1068, 152)).join("");
  s += `<circle cx="1110" cy="152" r="44" fill="${teal}"/><text id="score" x="1110" y="160" text-anchor="middle" fill="${INK}"></text>`;
  s += cap(942, ["Measured,", "from \u22121 to 1"]) + cap(1110, ["Combined into", "one score"]);
  $("wires").innerHTML = s;

  $("dials").innerHTML = [0, 1, 2, 3].map(q => `<label for="dial${q}">Value ${q + 1} <b></b><input type="range" id="dial${q}" min="${SPIN.lo}" max="${SPIN.hi}" step="1"></label>`).join("");
  const dials = [0, 1, 2, 3].map(q => $("dial" + q));
  const KIND = { caught: "An illicit transaction", legitimate: "A legitimate transaction", missed: "An illicit transaction the model missed" };
  let now = [0, 0, 0, 0], run = 0, scene = null, steps = null;

  const show = angles => {
    now = angles;
    const { z, score } = runCircuit(angles);
    angles.forEach((t, q) => {
      const deg = signed(Math.round(t * 180 / Math.PI), 0) + "\u00b0";
      for (const el of $("wires").querySelectorAll(".v" + q)) el.textContent = deg;
      $("wires").querySelector(".z" + q).textContent = signed(z[q], 2);
      dials[q].previousElementSibling.textContent = deg;
      dials[q].value = t * 180 / Math.PI;
    });
    $("score").textContent = score.toFixed(2);
    scene?.set(angles, z, score);
    steps?.set(angles, score);
    return score;
  };
  const choose = (key, ms) => {
    const { rank, angles } = CIRCUIT.examples[key], from = now, start = performance.now();
    cancelAnimationFrame(run);
    $("verdict").textContent = `${KIND[key]}. This circuit scores it ${runCircuit(angles).score.toFixed(2)}, and the five together rank it ${fmt(rank)} of ${fmt(n)}.`;
    const step = t => {
      const p = still.matches || !ms ? 1 : Math.min(1, Math.max(0, t - start) / ms), e = 1 - (1 - p) ** 3;
      show(angles.map((a, q) => from[q] + (a - from[q]) * e));
      if (p < 1) run = requestAnimationFrame(step);
    };
    step(start);
    if (ms) { scene?.send(); steps?.send(); }
  };
  $("probe").addEventListener("change", e => choose(e.target.value, 600));
  $("probe").addEventListener("submit", e => e.preventDefault());
  $("dials").addEventListener("input", () => {
    cancelAnimationFrame(run);
    for (const r of document.querySelectorAll("[name=tx]")) r.checked = false;
    const score = show(dials.map(d => d.value * Math.PI / 180));
    $("verdict").textContent = `Your own values. This circuit scores them ${score.toFixed(2)}.`;
  });
  choose(document.querySelector("[name=tx]:checked")?.value ?? "caught", 0);

  const goFlat = () => { scene = null; $("scene").hidden = true; $("flat").hidden = false; $("turn").hidden = true; };
  // The 3D circuit (scripts/circuit3d) loads when it is near; the flat drawing stays where it can't run
  new IntersectionObserver(async (list, watch) => {
    if (!list.at(-1).isIntersecting) return;
    watch.disconnect();
    try {
      const { circuit: mount } = await import("./assets/scenes3d.js");
      await document.fonts.load("600 20px Figtree");
      $("scene").hidden = false; $("flat").hidden = true;
      scene = mount($("scene"), CIRCUIT.weights, goFlat);
      show(now);
    } catch { goFlat(); }
  }, { rootMargin: "900px" }).observe($("probe"));

  /* The four steps above it in 3D (scripts/circuit3d/steps.js). They share the transaction and the four values */
  const stepsFlat = () => { steps = null; $("steps3d").hidden = $("stepsHint").hidden = true; $("steps").classList.remove("read"); };
  new IntersectionObserver(async (list, watch) => {
    if (!list.at(-1).isIntersecting) return;
    watch.disconnect();
    try {
      const { steps: mount } = await import("./assets/scenes3d.js");
      await document.fonts.load("600 20px Figtree");
      $("steps3d").hidden = $("stepsHint").hidden = false;
      steps = mount($("steps3d"), $("steps"), {
        next() {
          const radios = [...document.querySelectorAll("[name=tx]")], r = radios[(radios.findIndex(x => x.checked) + 1) % radios.length];
          r.checked = true;
          choose(r.value, 600);
        },
        flip(q) { dials[q].value = -dials[q].value; dials[q].dispatchEvent(new Event("input", { bubbles: true })); },
      }, stepsFlat);
      $("steps").classList.add("read");                            // the flat drawing stays for screen readers
      show(now);
    } catch { stepsFlat(); }
  }, { rootMargin: "900px" }).observe($("steps"));
}

/* The coin and the card in 3D (scripts/circuit3d/icons.js); the flat drawings stay where that can't run */
new IntersectionObserver(async (list, watch) => {
  if (!list.at(-1).isIntersecting) return;
  watch.disconnect();
  try { (await import("./assets/scenes3d.js")).icons(document.querySelectorAll(".reading .pixel")); } catch { /* flat */ }
}, { rootMargin: "700px" }).observe(document.querySelector(".reading"));

/* The chips and the private network in 3D (scripts/circuit3d/chips.js and network.js), over their flat drawings */
const inDepth = (name, mount) => near($(name), async () => {
  const swap = deep => { $(name + "3d").hidden = $(name + "Hint").hidden = !deep; $(name).toggleAttribute("hidden", deep); };
  try {
    const scenes = await import("./assets/scenes3d.js");
    await document.fonts.load("600 20px Figtree");
    swap(true);
    mount(scenes, $(name + "3d"), () => swap(false));
  } catch { swap(false); }
});
{
  const boxes = [...document.querySelectorAll(".speed dd")], seconds = boxes.map(b => +b.dataset.seconds), full = boxes.map(b => b.textContent);
  const time = (i, t, done = false) => {                           // the clock of a run counts in its box
    boxes[i].textContent = t === null || done ? full[i] : `${t.toFixed(full[i].split(".")[1].length - 2)} s`;
    boxes[i].parentElement.classList.toggle("on", t !== null && !done);
  };
  inDepth("chips", (scenes, holder, lost) => scenes.chips(holder, $("chips"), seconds, { time }, () => { boxes.forEach((b, i) => time(i, null)); lost(); }));
}
inDepth("network", (scenes, holder, lost) => scenes.network(holder, lost));

/* Copy icon and check mark: Lucide, ISC license */
$("copy").addEventListener("click", async () => {
  const b = $("copy"), word = b.querySelector("span"), icon = b.querySelector("svg"), before = icon.innerHTML;
  if (b.dataset.busy) return;
  b.dataset.busy = 1;
  try { await navigator.clipboard.writeText($("cmd").textContent); word.textContent = "Copied"; icon.innerHTML = '<path d="M20 6 9 17l-5-5"/>'; }
  catch { getSelection().selectAllChildren($("cmd")); word.textContent = "Press Ctrl or Cmd and C"; }
  setTimeout(() => { word.textContent = "Copy command"; icon.innerHTML = before; delete b.dataset.busy; }, 2000);
});
}
