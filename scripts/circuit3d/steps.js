/* The four steps of "How the circuit works" in 3D: the pixel drawings in index.html (scripts/draw_steps.py) as
   standing blocks, one pixel deep or more. site.js feeds it the four values and the score, and answers the clicks. */
import {
  BoxGeometry, CanvasTexture, Color, DirectionalLight, Group, InstancedMesh, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial,
  PCFShadowMap, PerspectiveCamera, PlaneGeometry, PMREMGenerator, Raycaster, Scene, ShadowMaterial, SRGBColorSpace,
  TorusGeometry, CylinderGeometry, Vector2, Vector3, WebGLRenderer,
} from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { fit } from "./fit.js";

const INK = "#05292b", TEAL = "#02d0d5", WHITE = "#ffffff", PX = 6;      // PX: svg units in one pixel of the drawings
const signed = v => (v < 0 ? "\u2212" : "") + Math.abs(v) + "\u00b0";
const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), part = (t, a, b) => clamp((t - a) / (b - a), 0, 1);
const ease = p => p < .5 ? 4 * p ** 3 : 1 - (2 - 2 * p) ** 3 / 2;

/* Middle of each step in x, y; x to the right, y up. The sizes are those of the drawings, in pixels */
const WIDE = { at: [[0, 0], [45, 0], [110, 1], [181, 0]], pill: [31.5, 31.5, 31.5, 31.5], box: [-16, 203, -21, 36], arrows: [[22, 0], [67, 0], [154, 0]], yaw: -.3, pitch: .2 };
const TALL = { at: [[0, 0], [0, -61], [-3, -130], [0, -191]], pill: [24, 22, 31, 18.5], box: [-41, 39, -208, 28], arrows: [[0, -28], [0, -87], [0, -160.5]], yaw: -.26, pitch: .1, tall: true };
/* Times of one run, in seconds */
const T = { cells: .7, wires: 1.25, first: 2.05, second: 2.85, dial: 3.35 };
const LINES = [16, 7, -2, -11], GATES = [[-20.3, 0], [22.7, 0], [-20.3, 2], [22.7, 2]], LINKS = [[-6, 0], [7.3, 2]], START = -29, STOP = 36;

export function mount(holder, drawings, on, lost) {
  const renderer = new WebGLRenderer({ antialias: true, alpha: true });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  const canvas = renderer.domElement;
  holder.append(canvas);
  canvas.addEventListener("webglcontextlost", lost);

  const scene = new Scene(), camera = new PerspectiveCamera(20, 1, 1, 4000);
  const pmrem = new PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), .04).texture;
  scene.environmentIntensity = .34;
  const sun = new DirectionalLight("#fff", 1.75);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.radius = 6;
  sun.shadow.normalBias = .15;
  scene.add(sun, sun.target);

  const paint = {};
  for (const c of [INK, TEAL, WHITE]) paint[c] = new MeshStandardMaterial({ color: new Color(c), roughness: c === INK ? 1 : .6 });
  const cube = new BoxGeometry(1, 1, 1);
  const world = new Group();
  scene.add(world);

  const block = (parent, color, x, y, z, w, h, d) => {
    const m = new Mesh(cube, paint[color]);
    m.position.set(x, y, z); m.scale.set(w, h, d); m.castShadow = m.receiveShadow = true;
    parent.add(m);
    return m;
  };
  /* The runs of pixels of a drawing, as boxes. `depth` gives front and back for each colour */
  const pixels = (parent, svg, depth, keep = () => true, ox = 0, oy = 0) => {
    const view = svg.viewBox.baseVal;
    for (const path of svg.querySelectorAll("path[fill]")) {
      const color = path.getAttribute("fill"), [back, front] = depth[color] ?? [0, 1];
      const runs = [...path.getAttribute("d").matchAll(/M(\d+) (\d+)h(\d+)v/g)].map(m => m.slice(1).map(v => v / PX)).filter(([x, y]) => keep(x, y));
      const mesh = new InstancedMesh(cube, paint[color], runs.length), m = new Matrix4();
      runs.forEach(([x, y, w], i) => {
        m.makeScale(w, 1, front - back).setPosition(x + w / 2 - view.width / PX / 2 - ox, view.height / PX / 2 - y - .5 - oy, (front + back) / 2);
        mesh.setMatrixAt(i, m);
      });
      mesh.castShadow = mesh.receiveShadow = true;
      parent.add(mesh);
    }
  };
  /* Text that stands on a front. Each row: [text, subscript, size, height of its middle] */
  const sign = (w, h, ground = null) => {
    const k = 14, sheet = document.createElement("canvas"), c = sheet.getContext("2d");
    sheet.width = w * k; sheet.height = h * k;
    const map = new CanvasTexture(sheet);
    map.colorSpace = SRGBColorSpace;
    map.anisotropy = renderer.capabilities.getMaxAnisotropy();
    const mesh = new Mesh(new PlaneGeometry(w, h), new MeshBasicMaterial({ map, transparent: true, depthWrite: false, toneMapped: false }));
    mesh.write = (...rows) => {
      const key = rows.join();
      if (mesh.key === key) return;
      mesh.key = key;
      c.clearRect(0, 0, sheet.width, sheet.height);
      if (ground) { c.fillStyle = ground; c.fillRect(0, 0, sheet.width, sheet.height); }
      c.fillStyle = INK; c.textBaseline = "alphabetic";
      for (const [text, sub, size, y, weight = 600] of rows) {
        const big = `${weight} ${size * k}px Figtree, sans-serif`, small = `${weight} ${size * k * .7}px Figtree, sans-serif`;
        c.font = small; const ws = c.measureText(sub).width;
        c.font = big; const wb = c.measureText(text).width, x = (sheet.width - wb - ws) / 2, base = sheet.height / 2 - y * k + size * k * .34;
        c.fillText(text, x, base);
        c.font = small; c.fillText(sub, x + wb, base + size * k * .22);
      }
      map.needsUpdate = true;
    };
    return mesh;
  };
  const put = (mesh, parent, x, y, z) => { mesh.position.set(x, y, z); parent.add(mesh); return mesh; };

  const svgs = drawings.querySelectorAll("svg"), groups = [0, 1, 2, 3].map(() => world.add(new Group()).children.at(-1));
  const [paper, cells, circuit, dial] = groups, hits = [];
  const target = (object, w, h, d, act) => {                       // what a click or tap can reach
    const m = new Mesh(new BoxGeometry(w, h, d), new MeshBasicMaterial({ visible: false }));
    m.position.z = d / 2; m.act = act; m.lift = object; object.pop = object.rise = 0;
    object.add(m); hits.push(m);
  };

  pixels(paper, svgs[0], { [WHITE]: [0, 2.4], [INK]: [0, 3.4], [TEAL]: [0, 2.9] });
  target(paper, 30, 36, 4, () => on.next());

  const tiles = [0, 1, 2, 3].map(q => {
    const g = new Group(), x = q % 2, y = q >> 1;
    g.home = [x ? 9 : -9, y ? -9 : 9];
    g.position.set(...g.home, 0);
    pixels(g, svgs[1], { [TEAL]: [0, 4], [INK]: [0, 4.8] }, (px, py) => (px >= 16) === !!x && (py >= 16) === !!y, ...g.home);
    g.text = put(sign(12, 12), g, 0, 0, 4.05);
    target(g, 14, 14, 5, () => on.flip(q));
    cells.add(g);
    return g;
  });

  /* Circuit: the frame is 68.7 x 44.7 pixels around (4, 0), like the drawing */
  {
    const [x0, x1, y0, y1] = [-30.3, 38.3, -20.5, 24.2];
    block(circuit, WHITE, (x0 + x1) / 2, (y0 + y1) / 2, .4, x1 - x0, y1 - y0, .8);
    const dash = (a, b, put1) => { const count = Math.round((b - a) / 3.5); for (let i = 0; i < count; i++) put1(a + (i + .5) * (b - a) / count); };
    for (const y of [y0, y1]) dash(x0, x1, x => { if (y === y1 || Math.abs(x - 4) > 15) block(circuit, INK, x, y, .6, 2.1, .5, 1.6); });
    for (const x of [x0, x1]) dash(y0, y1, y => block(circuit, INK, x, y, .6, .5, 2.1, 1.6));
    put(sign(27, 5, WHITE), circuit, 4, y0, 1.1).write(["Repeat twice", "", 4.1, 0]);
    LINES.forEach((y, q) => {
      block(circuit, INK, (x0 + STOP) / 2, y, 2.4, STOP - x0, .7, .7);
      put(sign(6, 6), circuit, x0 - 4.6, y, 1).write(["q", String(q), 4.2, 0, 500]);
    });
  }
  const gates = GATES.map(([x, q]) => {
    const g = new Group();
    g.position.set(x, LINES[q], 0); g.pop = g.rise = 0;
    block(g, INK, 0, 0, 2.4, 9.4, 8, 3.6); block(g, TEAL, 0, 0, 2.6, 8, 6.6, 4);
    put(sign(7, 7), g, 0, 0, 4.65).write(["R", "", 4.2, 0]);
    circuit.add(g);
    return g;
  });
  for (const [x, q] of LINKS) {
    block(circuit, INK, x, LINES[q], 2.6, 3, 3, 3.2);
    block(circuit, INK, x, LINES[q] - 3, 2.4, .7, 5, .7);
    const disc = new Mesh(new CylinderGeometry(3.3, 3.3, 2.6, 40), paint[WHITE]), ring = new Mesh(new TorusGeometry(3.3, .42, 10, 48), paint[INK]);
    disc.rotation.x = Math.PI / 2; disc.position.set(x, LINES[q + 1], 2.4); ring.position.set(x, LINES[q + 1], 3.5);
    for (const m of [disc, ring]) { m.castShadow = m.receiveShadow = true; circuit.add(m); }
    block(circuit, INK, x, LINES[q + 1], 3.8, 3, .6, .5); block(circuit, INK, x, LINES[q + 1], 3.8, .6, 3, .5);
  }
  target(circuit, 70, 46, 4, () => send());
  circuit.still = true;

  /* Dial: the needle stands in front, its foot where the drawing has it */
  pixels(dial, svgs[3], { [WHITE]: [0, 1.6], [INK]: [0, 3], [TEAL]: [0, 2.4] });
  const FOOT = [0, -7], needle = new Group();
  needle.position.set(...FOOT, 3.6);
  block(needle, INK, 7.5, 0, 0, 13, 1.1, 1);
  dial.add(needle);

  const wall = new Mesh(new PlaneGeometry(900, 900), new ShadowMaterial({ color: INK, opacity: .16 }));
  wall.position.z = -2.5; wall.receiveShadow = true;
  const arrows = [0, 1, 2].map(() => {
    const g = new Group();
    block(g, INK, 0, 0, 1.2, 8, .7, 1.2);
    for (const s of [1, -1]) { const m = block(g, INK, 2.9, s * 1.15, 1.2, 3.6, .7, 1.2); m.rotation.z = -s * Math.PI / 4; }
    world.add(g);
    return g;
  });
  world.add(wall);
  const beads = [0, 1, 2, 3].map(() => block(world, TEAL, 0, 0, 0, 2.6, 2.6, 2.6));
  for (const b of beads) { b.visible = false; b.add(new Mesh(new BoxGeometry(1.35, 1.35, .7), paint[INK])); }

  const words = [...drawings.querySelectorAll("h3")].map(h => Object.assign(document.createElement("span"), { className: "pill", textContent: h.textContent }));
  const result = document.createElement("span");
  holder.append(...words, result);

  let plan = null, last = null, seen = false, intro = 1, clock = T.dial + 1, needleAt = 0, speed = 0, goal = 0, scored = false;
  let yaw = 0, pitch = 0, lean = 0, leanTo = 0, frame = 0, before = 0, hot = null;
  const calm = matchMedia("(prefers-reduced-motion:reduce)");

  function arrange(next) {
    plan = next;
    groups.forEach((g, i) => g.position.set(...plan.at[i], 0));
    arrows.forEach((a, i) => { a.position.set(...plan.arrows[i], 0); a.rotation.z = plan.tall ? -Math.PI / 2 : 0; });
    yaw = plan.yaw; pitch = plan.pitch;
    const [x0, x1, y0, y1] = plan.box, x = (x0 + x1) / 2, y = (y0 + y1) / 2, rx = (x1 - x0) / 2 + 12, ry = (y1 - y0) / 2 + 12;
    sun.target.position.set(x, y, 0); sun.position.set(x - 45, y + 75, 120);
    const r = Math.max(rx, ry);
    Object.assign(sun.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: 10, far: 420 });
    sun.shadow.camera.updateProjectionMatrix();
  }
  const aim = (a, p) => {
    const [x0, x1, y0, y1] = plan.box;
    return fit(camera, holder, [x0, x1].flatMap(x => [y0, y1].flatMap(y => [0, 5].map(z => new Vector3(x, y, z)))), new Vector3((x0 + x1) / 2, (y0 + y1) / 2, 0), a, p);
  };
  const spot = new Vector3();
  const spotOf = (x, y, z) => { spot.set(x, y, z).project(camera); return [(spot.x + 1) / 2 * holder.clientWidth, (1 - spot.y) / 2 * holder.clientHeight]; };
  const pin = (el, [x, y], up) => { el.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) translate(-50%,${up})`; };
  function render() {
    const e = ease(intro);
    aim(yaw * e + lean, pitch * e);
    renderer.render(scene, camera);
    camera.updateMatrixWorld();
    const row = words.map((w, i) => spotOf(plan.at[i][0] + (i === 2 ? 4 : 0), plan.at[i][1] + plan.pill[i], 2));
    if (!plan.tall) { const top = Math.min(...row.map(s => s[1])); for (const s of row) s[1] = top; }  // one row, as in the drawing
    words.forEach((w, i) => pin(w, row[i], "-50%"));
    pin(result, spotOf(plan.at[3][0], plan.at[3][1] - 12.5, 2), "0");
  }

  /* Where bead q is at a moment of the run: from the transaction to its number, twice through the circuit, to the dial */
  function fly(q, t) {
    const from = plan.at[0], cell = [plan.at[1][0] + tiles[q].home[0], plan.at[1][1] + tiles[q].home[1]], c = plan.at[2];
    const wire = [c[0] + START, c[1] + LINES[q]], end = [c[0] + STOP, wire[1]], foot = [plan.at[3][0] + FOOT[0], plan.at[3][1] + FOOT[1]];
    const go = (a, b, p, high, z0 = 5, z1 = 5) => [a[0] + (b[0] - a[0]) * p, a[1] + (b[1] - a[1]) * p, z0 + (z1 - z0) * p + high * Math.sin(Math.PI * p)];
    if (t < T.cells) return [...go(from, cell, ease(part(t, .06 * q, T.cells - .18 + .06 * q)), 16), part(t, .06 * q, .06 * q + .12)];
    if (t < T.wires) return [...go(cell, wire, ease(part(t, T.cells + .1, T.wires)), 14, 6, 6), 1];
    if (t < T.second) {
      const p = t < T.first ? part(t, T.wires, T.first) : part(t, T.first, T.second);
      return [...go(wire, end, p, 0, 6, 6), t < T.first ? 1 - part(p, .95, 1) : Math.min(1, p / .05)];
    }
    return [...go(end, foot, ease(part(t, T.second, T.dial)), 12, 6, 6), 1];
  }

  const draw = () => { frame ||= requestAnimationFrame(tick); };
  function tick(now) {
    frame = 0;
    const dt = Math.min(50, now - (before || now)) / 1000;
    before = now;
    let busy = false;
    if (seen && intro < 1) { intro = Math.min(1, intro + dt / 1.2); busy = true; }
    if (clock < T.dial) {
      const was = clock;
      clock += dt; busy = true;
      if (was < T.cells && clock >= T.cells) { for (const t of tiles) t.pop = 1; values(); }
      for (const [start, stop] of [[T.wires, T.first], [T.first, T.second]]) gates.forEach((g, i) => {
        const at = start + (stop - start) * (GATES[i][0] - START) / (STOP - START);
        if (was < at && clock >= at) g.pop = 1;
      });
      if (clock >= T.dial) { goal = last.score; scored = true; }
    }
    beads.forEach((b, q) => {
      b.visible = clock < T.dial;
      if (!b.visible) return;
      const [x, y, z, s] = fly(q, clock);
      b.position.set(x, y, z); b.scale.setScalar(Math.max(.01, 2.6 * s));
    });
    for (const g of [paper, ...tiles, ...gates]) {
      g.pop = Math.max(0, g.pop - dt / .45);
      const to = hot?.lift === g ? 2.4 : 0;
      g.rise = Math.abs(to - g.rise) < .02 ? to : g.rise + (to - g.rise) * Math.min(1, dt * 14);
      g.position.z = g.rise + 4 * Math.sin(Math.PI * g.pop);
      if (g.pop || g.rise !== to) busy = true;
    }
    if (calm.matches) { needleAt = goal; speed = 0; }              // otherwise the needle swings in
    else for (let i = 0; i < 4; i++) { speed += ((goal - needleAt) * 90 - speed * 9) * dt / 4; needleAt += speed * dt / 4; }
    if (Math.abs(goal - needleAt) + Math.abs(speed) > .002) busy = true; else { needleAt = goal; speed = 0; }
    needle.rotation.z = Math.PI * (1 - clamp(needleAt, -.03, 1.03));
    result.textContent = scored ? `Fraud risk score ${clamp(needleAt, 0, 1).toFixed(2)}` : "Fraud risk score";
    if (Math.abs(leanTo - lean) > .001) { lean += (leanTo - lean) * Math.min(1, dt * 6); busy = true; }
    render();
    if (busy) draw(); else before = 0;
  }

  function values() {
    last?.angles.forEach((a, q) => tiles[q].text.write(["x", String(q + 1), 4.2, 1.9], [signed(Math.round(a * 180 / Math.PI)), "", 2.9, -2.9, 500]));
  }
  function send() {
    if (calm.matches || !seen) return;
    clock = 0; paper.pop = 1;
    draw();
  }
  function size() {
    const w = holder.clientWidth;
    if (!w) return;
    const next = w < 620 ? TALL : WIDE;
    if (next !== plan) arrange(next);
    camera.clearViewOffset(); camera.aspect = 1; camera.updateProjectionMatrix();
    const h = Math.round(w * aim(plan.yaw, plan.pitch) * 1.04);
    holder.style.height = h + "px";
    renderer.setSize(w, h, false);
    camera.clearViewOffset(); camera.aspect = w / h; camera.updateProjectionMatrix();
    draw();
  }

  const ray = new Raycaster(), finger = new Vector2();
  const under = e => {
    const r = canvas.getBoundingClientRect();
    finger.set((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2);
    ray.setFromCamera(finger, camera);
    return ray.intersectObjects(hits)[0]?.object ?? null;
  };
  const point = to => { if (to === hot) return; hot = to; canvas.classList.toggle("hot", !!to); draw(); };
  let held = null;
  canvas.addEventListener("pointerdown", e => {
    if (!e.isPrimary || e.button) return;
    canvas.setPointerCapture(e.pointerId);
    held = { x: e.clientX, y: e.clientY, far: 0, on: under(e) };
  });
  canvas.addEventListener("pointermove", e => {
    if (!held) {
      if (e.pointerType !== "mouse") return;
      point(under(e));
      if (!calm.matches) { leanTo = finger.x * -.1; draw(); }       // the scene leans a little towards the mouse
      return;
    }
    const dx = e.clientX - held.x, dy = e.clientY - held.y;
    held.x = e.clientX; held.y = e.clientY; held.far += Math.abs(dx) + Math.abs(dy);
    if (held.far < 6) return;
    yaw = clamp(yaw - dx * .006, -.95, .95);
    if (e.pointerType === "mouse") pitch = clamp(pitch + dy * .005, -.25, .8);
    draw();
  });
  canvas.addEventListener("pointerup", e => {
    if (held && held.far < 6 && held.on && held.on === under(e)) held.on.act();
    held = null;
  });
  canvas.addEventListener("pointercancel", () => { held = null; });
  canvas.addEventListener("pointerleave", () => { point(null); leanTo = 0; draw(); });

  size();
  new ResizeObserver(size).observe(holder);
  if (calm.matches) seen = true;
  else {
    intro = 0;                                                     // starts as the flat drawing, then turns into view
    new IntersectionObserver((list, watch) => {
      if (!list.at(-1).isIntersecting) return;
      watch.disconnect(); seen = true; send();
    }, { threshold: .3 }).observe(holder);
  }
  return {
    set(angles, score) {
      last = { angles, score };
      if (clock >= T.cells) values();
      if (seen && clock >= T.dial) { goal = score; scored = true; }
      draw();
    },
    send,
  };
}
