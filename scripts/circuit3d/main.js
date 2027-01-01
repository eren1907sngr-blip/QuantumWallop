/* The circuit of "How the circuit works" in 3D. site.js loads it when the section comes near and feeds it
   the numbers; without WebGL the flat drawing stays. Build: npm install && npm run build */
import {
  CanvasTexture, CapsuleGeometry, CatmullRomCurve3, Color, CylinderGeometry, DirectionalLight, Group, Mesh, MeshBasicMaterial,
  MeshStandardMaterial, PCFShadowMap, PerspectiveCamera, PlaneGeometry, PMREMGenerator, Scene, ShadowMaterial,
  SphereGeometry, SRGBColorSpace, TorusGeometry, TubeGeometry, Vector3, WebGLRenderer,
} from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";

const INK = "#05292b", TEAL = "#02d0d5", RAIL = 1.3, HIGH = 2.6;
const signed = (v, d) => (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(d);
const ease = p => p < .5 ? 4 * p ** 3 : 1 - (2 - 2 * p) ** 3 / 2;

/* Two layouts: left to right on wide screens, top to bottom on phones. `at` turns (place along the circuit, qubit) into x, z. */
const WIDE = {
  turns: [[8, 19], [47.5, 58.5]], links: [[27.5, 31, 34.5, 38], [67, 70.5, 74, 77.5]], read: 88, score: 102.5, end: 102.5,
  at: (u, q) => [u, q * 6 - 9], box: [-1.5, 108, -11.5, 17.5], yaw: -.16, pitch: .92,
};
const TALL = {
  turns: [[4, 14], [39, 49]], links: [[23, 26, 29, 32], [58, 61, 64, 67]], read: 76.5, score: 92, end: 92,
  at: (u, q) => [q * 10 - 15, u], box: [-20, 20, -3, 98], yaw: -.1, pitch: 1.02, tall: true,
};

export function mount(holder, weights, lost) {
  const renderer = new WebGLRenderer({ antialias: true, alpha: true });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  const canvas = renderer.domElement;
  holder.append(canvas);
  canvas.addEventListener("webglcontextlost", lost);

  const scene = new Scene(), camera = new PerspectiveCamera(20, 1, 1, 2000);
  const pmrem = new PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), .04).texture;
  scene.environmentIntensity = .38;
  const sun = new DirectionalLight("#fff", 1.9);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.radius = 5;
  sun.shadow.normalBias = .12;
  scene.add(sun, sun.target);

  const paint = (color, roughness = .42) => new MeshStandardMaterial({ color: new Color(color), roughness });
  const ink = paint(INK, .6), teal = paint(TEAL), white = paint("#f3f8f8", .5), grey = paint("#a9bfbf");
  const flat = (map) => new MeshBasicMaterial({ map, transparent: true, depthWrite: false, toneMapped: false });

  let plan = null, board = null, signs = null, last = null;
  let yaw = 0, pitch = 0, frame = 0, tilt = 1, seen = false, bead = 2;
  const beads = [0, 1, 2, 3].map(() => new Mesh(new SphereGeometry(.85, 24, 16), teal));

  /* A text that lies flat; write() redraws it */
  const sign = (w, h, size, color, weight = 600, ground = null) => {
    const k = 28, sheet = document.createElement("canvas"), c = sheet.getContext("2d");
    sheet.width = w * k; sheet.height = h * k;
    const map = new CanvasTexture(sheet);
    map.colorSpace = SRGBColorSpace;
    map.anisotropy = renderer.capabilities.getMaxAnisotropy();
    const mesh = new Mesh(new PlaneGeometry(w, h), flat(map));
    mesh.rotation.x = -Math.PI / 2;
    mesh.renderOrder = 2;
    mesh.write = (...rows) => {
      const text = rows.join("\n");
      if (mesh.text === text) return;
      mesh.text = text;
      c.clearRect(0, 0, sheet.width, sheet.height);
      if (ground) { c.fillStyle = ground; c.fillRect(0, 0, sheet.width, sheet.height); }
      c.fillStyle = color; c.textAlign = "center"; c.textBaseline = "middle";
      c.font = `${weight} ${size * k}px Figtree, sans-serif`;
      rows.forEach((row, i) => c.fillText(row, sheet.width / 2, sheet.height / 2 + (i - (rows.length - 1) / 2) * size * k * 1.3));
      map.needsUpdate = true;
    };
    return mesh;
  };

  function build(next) {
    plan = next;
    if (board) {
      scene.remove(board);
      board.traverse(o => { o.geometry?.dispose(); o.material?.map?.dispose(); });
    }
    board = new Group(); signs = { turn: [[], [], [], []], read: [], score: null };
    const add = (geometry, material, x, y, z, parent = board) => {
      const m = new Mesh(geometry, material);
      m.position.set(x, y, z); m.castShadow = m.receiveShadow = true;
      parent.add(m);
      return m;
    };
    const tube = (points, r, material) => add(new TubeGeometry(new CatmullRomCurve3(points.map(p => new Vector3(...p))), 40, r, 12), material, 0, 0, 0);
    const block = (material, x, z, h = HIGH) => add(new RoundedBoxGeometry(9, h, 4.3, 4, .55), material, x, h / 2, z);
    const label = (u, ...rows) => {
      const s = plan.tall ? sign(rows.join(" ").length * 1.12 + 1, 2.9, 2.05, INK, 500, "#fff") : sign(16, 5, 1.72, INK, 500);
      plan.tall ? (s.write(rows.join(" ")), s.position.set(0, RAIL + .5, u)) : (s.write(...rows), s.position.set(u, .05, 14.8));
      board.add(s);
    };

    for (let q = 0; q < 4; q++) {                                 // qubit lines
      const [x0, z0] = plan.at(plan.tall ? -2 : 0, q), [x1, z1] = plan.at(plan.read, q), [xs, zs] = plan.at(plan.score, 1.5);
      tube([[x0, RAIL, z0], [x1, RAIL, z1]], .2, ink);
      tube([[x1, RAIL, z1], [xs, RAIL, zs]], .2, ink);
    }
    plan.turns.forEach(([given, learned], layer) => {
      for (let q = 0; q < 4; q++) {
        let [x, z] = plan.at(given, q);
        block(teal, x, z);
        const s = sign(8.6, 3.6, 2.05, INK);
        s.position.set(x, HIGH + .03, z); board.add(s); signs.turn[q].push(s);
        [x, z] = plan.at(learned, q);
        block(white, x, z);
        weights[layer][q].forEach((a, i) => {                     // three dials, each hand at its trained angle
          const kx = x + (i - 1) * 2.7;
          const ring = add(new TorusGeometry(1.02, .1, 8, 40), grey, kx, HIGH + .05, z); ring.rotation.x = Math.PI / 2;
          const hand = new Group(); hand.position.set(kx, HIGH + .16, z); hand.rotation.y = -a; board.add(hand);
          add(new CapsuleGeometry(.14, .85, 4, 10), ink, 0, 0, -.45, hand).rotation.x = Math.PI / 2;
        });
      }
      [[0, 1], [1, 2], [2, 3], [3, 0]].forEach(([a, b], i) => {   // links: an arch from one qubit to the next
        const [ax, az] = plan.at(plan.links[layer][i], a), [bx, bz] = plan.at(plan.links[layer][i], b), rise = i === 3 ? 5.2 : 3.2;
        const arch = [];
        for (let k = 0; k <= 16; k++) { const t = k / 16; arch.push([ax + (bx - ax) * t, RAIL + .2 + rise * Math.sin(Math.PI * t) ** .7, az + (bz - az) * t]); }
        tube(arch, .17, ink);
        add(new SphereGeometry(.8, 24, 16), ink, ax, RAIL, az);
        add(new CylinderGeometry(1.45, 1.45, .7, 40), white, bx, RAIL, bz);
        add(new TorusGeometry(1.45, .17, 10, 40), ink, bx, RAIL + .32, bz).rotation.x = Math.PI / 2;
        add(new RoundedBoxGeometry(2.7, .16, .26, 2, .07), ink, bx, RAIL + .4, bz);
        add(new RoundedBoxGeometry(.26, .16, 2.7, 2, .07), ink, bx, RAIL + .4, bz);
      });
    });
    signs.bars = [0, 1, 2, 3].map(q => {
      const [x, z] = plan.at(plan.read, q), bar = block(ink, x, z, 1), s = sign(8.6, 3.6, 2.05, "#fff");
      bar.geometry.translate(0, .5, 0); bar.position.y = 0;
      s.position.set(x, 1, z); board.add(s); signs.read.push(s);
      return bar;
    });
    const [sx, sz] = plan.at(plan.score, 1.5);
    signs.coin = add(new CylinderGeometry(4.9, 4.9, 1, 72).translate(0, .5, 0), teal, sx, 0, sz);
    signs.score = sign(9, 5, 3.3, INK); signs.score.position.set(sx, 1, sz); board.add(signs.score);

    const t = plan.turns, l = plan.links, before = plan.tall ? 4.6 : 0, mid = g => plan.tall ? g[0] - 3.2 : (g[0] + g[3]) / 2;
    label(t[0][0] - before, "Rotated by the", "transaction"); label(t[0][1] - before, "Three turns", "it learned"); label(mid(l[0]), "Each qubit linked", "to the next");
    label(t[1][0] - before, "The same", "values again"); label(t[1][1] - before, "Three turns", "it learned"); label(mid(l[1]), "Each qubit linked", "to the next");
    label(plan.read - before, "Measured,", "from \u22121 to 1"); label(plan.score - (plan.tall ? 7.6 : 0), "Combined into", "one score");

    const [x0, x1, z0, z1] = plan.box;
    const floor = new Mesh(new PlaneGeometry(400, 400), new ShadowMaterial({ color: INK, opacity: .2 }));
    floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; board.add(floor);
    for (const b of beads) { b.castShadow = true; board.add(b); }
    scene.add(board);
    const c = new Vector3((x0 + x1) / 2, 0, (z0 + z1) / 2), reach = Math.max(x1 - x0, z1 - z0) / 2 + 8;
    sun.target.position.copy(c); sun.position.set(c.x - 40, 95, c.z - 30);
    Object.assign(sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 10, far: 220 });
    sun.shadow.camera.updateProjectionMatrix();
    yaw = plan.yaw; pitch = plan.pitch;
  }

  /* Put the camera where the whole board just fits. Returns its height over its width on screen. */
  function aim(p) {
    const [x0, x1, z0, z1] = plan.box, c = new Vector3((x0 + x1) / 2, 0, (z0 + z1) / 2);
    const corners = [x0, x1].flatMap(x => [z0, z1].flatMap(z => [0, 5].map(y => new Vector3(x, y, z))));
    const away = new Vector3(Math.sin(yaw) * Math.cos(p), Math.sin(p), Math.cos(yaw) * Math.cos(p));
    camera.clearViewOffset();
    let near = 40, far = 1500, box;
    for (let i = 0; i < 18; i++) {
      const d = (near + far) / 2;
      camera.position.copy(c).addScaledVector(away, d); camera.lookAt(c); camera.updateMatrixWorld();
      const at = corners.map(v => v.clone().project(camera)), xs = at.map(v => v.x), ys = at.map(v => v.y);
      box = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
      if (box[1] - box[0] > 1.98 || box[3] - box[2] > 1.96) near = d; else far = d;
    }
    const w = holder.clientWidth, h = holder.clientHeight || 1, ratio = (box[3] - box[2]) / (box[1] - box[0]) / camera.aspect;
    camera.setViewOffset(w, h, (box[0] + box[1]) / 4 * w, -(box[2] + box[3]) / 4 * h, w, h);
    return ratio;
  }

  function render() {
    aim(pitch + (1.5 - pitch) * (1 - ease(tilt)));
    renderer.render(scene, camera);
  }
  const draw = () => { frame ||= requestAnimationFrame(tick); };
  let before = 0;
  function tick(now) {
    frame = 0;
    const dt = Math.min(50, now - (before || now)) / 1000;
    before = now;
    if (seen && tilt < 1) tilt = Math.min(1, tilt + dt / 1.4);
    if (bead < 1) bead += dt / 1.5;
    beads.forEach((b, q) => {
      b.visible = bead < 1;
      const u = plan.end * ease(Math.min(1, bead)), turn = plan.read + 2;
      const [x, z] = plan.at(u, u < turn ? q : q + (1.5 - q) * (u - turn) / (plan.end - turn));
      b.position.set(x, RAIL, z);
    });
    render();
    if (seen && tilt < 1 || bead < 1) draw(); else before = 0;
  }

  function apply() {
    if (!last || !plan) return;
    const { angles, z, score } = last;
    angles.forEach((a, q) => {
      for (const s of signs.turn[q]) s.write(signed(Math.round(a * 180 / Math.PI), 0) + "\u00b0");
      const h = 1.4 + (z[q] + 1) * 2.1;                            // the measured value is also the height
      signs.bars[q].scale.y = h; signs.read[q].position.y = h + .03; signs.read[q].write(signed(z[q], 2));
    });
    const h = 1.4 + score * 4.2;
    signs.coin.scale.y = h; signs.score.position.y = h + .03; signs.score.write(score.toFixed(2));
    draw();
  }

  function size() {
    const w = holder.clientWidth;
    if (!w) return;
    const next = w < 620 ? TALL : WIDE;
    if (next !== plan) { build(next); apply(); }
    camera.clearViewOffset(); camera.aspect = 1; camera.updateProjectionMatrix();
    const [y0, p0] = [yaw, pitch];
    yaw = plan.yaw; pitch = plan.pitch;
    const h = Math.round(w * aim(pitch) * 1.03);
    yaw = y0; pitch = p0;
    holder.style.height = h + "px";
    renderer.setSize(w, h, false);
    camera.clearViewOffset(); camera.aspect = w / h; camera.updateProjectionMatrix();
    render();
  }

  canvas.addEventListener("pointerdown", e => {
    canvas.setPointerCapture(e.pointerId);
    let x = e.clientX, y = e.clientY;
    const move = m => {
      yaw = Math.max(-.6, Math.min(.5, yaw - (m.clientX - x) * .006));
      if (m.pointerType === "mouse") pitch = Math.max(.35, Math.min(1.5, pitch + (m.clientY - y) * .006));
      x = m.clientX; y = m.clientY;
      draw();
    };
    const stop = () => { canvas.removeEventListener("pointermove", move); };
    canvas.addEventListener("pointermove", move);
    canvas.addEventListener("pointerup", stop, { once: true });
    canvas.addEventListener("pointercancel", stop, { once: true });
  });

  const calm = matchMedia("(prefers-reduced-motion:reduce)");
  size();
  new ResizeObserver(size).observe(holder);
  if (calm.matches) seen = true;
  else {
    tilt = 0;
    new IntersectionObserver((list, watch) => {                    // starts flat, like a diagram, then tilts into view
      if (!list.at(-1).isIntersecting) return;
      watch.disconnect(); seen = true; bead = 0; draw();
    }, { threshold: .35 }).observe(holder);
  }
  return {
    set(angles, z, score) { last = { angles, z, score }; apply(); },
    send() { if (!calm.matches && seen) { bead = 0; draw(); } },
  };
}
