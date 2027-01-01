/* "No quantum computer needed" in 3D: the drawing in index.html (.chips) as blocks. A click on a chip sends one pass
   through the circuit that takes as long as it was measured to take; on.time(chip, seconds) tells the page how far it is. */
import {
  CubicBezierCurve3, CurvePath, CylinderGeometry, ExtrudeGeometry, LineCurve3, Mesh, MeshStandardMaterial, PlaneGeometry, ShadowMaterial,
  Shape, TorusGeometry, TubeGeometry, Vector3,
} from "three";
import { INK, TEAL, WHITE, clamp, stage } from "./stage.js";

const X = x => (x - 340) / 4, Y = y => (146 - y) / 4;               // from the drawing's units
const LINES = [64, 119, 173, 228], FIRST = 350, LAST = 594, SEND = .7;

export function mount(holder, drawing, seconds, on, lost) {
  let run = null;                                                  // { chip, t, met }
  const s = stage(holder, { box: [X(0), X(680), Y(292), Y(0), 0, 6], yaw: -.3, pitch: .24, lost, start: () => go(1), tick });
  const { block, solid, sign, world } = s;

  const plate = (w, h, r, d) => {
    const p = new Shape(), a = w / 2, b = h / 2;
    p.moveTo(-a + r, -b); p.lineTo(a - r, -b); p.quadraticCurveTo(a, -b, a, -b + r); p.lineTo(a, b - r); p.quadraticCurveTo(a, b, a - r, b);
    p.lineTo(-a + r, b); p.quadraticCurveTo(-a, b, -a, b - r); p.lineTo(-a, -b + r); p.quadraticCurveTo(-a, -b, -a + r, -b);
    return new ExtrudeGeometry(p, { depth: d, bevelEnabled: false, curveSegments: 8 });
  };

  const chips = [...drawing.querySelectorAll("g")].map((g, i) => {
    const top = i * 156, mid = [76, top + 68], chip = s.mover(X(mid[0]), Y(mid[1]), { w: 40, h: 36, d: 7, act: () => go(i) });
    [...g.querySelectorAll("path")].forEach((path, layer) => {
      const color = path.getAttribute("fill") === "#fff" ? WHITE : path.getAttribute("fill");
      [...path.getAttribute("d").matchAll(/M(\d+) (\d+)h(\d+)v(\d+)/g)].forEach((m, n) => {
        const [x, y, w, h] = m.slice(1).map(Number), pin = layer === 0 && n > 1, [back, front] = pin ? [1.4, 3] : [[0, 5], [1, 5.6], [5, 6.5]][layer];
        block(chip, color, (x + w / 2 - 76) / 4, (68 - y - h / 2) / 4, (back + front) / 2, w / 4, h / 4, front - back);
      });
    });
    return chip;
  });

  /* Cables, from each chip to the circuit */
  const Z = 2.2, at = (x, y) => new Vector3(X(x), Y(y), Z);
  const cables = [68, 224].map(y => {
    const c = new CurvePath(), turn = y < 146 ? 24 : -24;
    c.add(new LineCurve3(at(150, y), at(176, y)));
    c.add(new CubicBezierCurve3(at(176, y), at(192, y), at(200, y + turn / 3), at(200, y + turn)));
    c.add(new LineCurve3(at(200, y + turn), at(200, 146 - turn)));
    c.add(new CubicBezierCurve3(at(200, 146 - turn), at(200, 146 - turn / 3), at(208, 146), at(224, 146)));
    c.add(new LineCurve3(at(224, 146), at(276, 146)));
    solid(world, new TubeGeometry(c, 90, .8, 10), TEAL);
    return c;
  });

  solid(world, plate(102, 65, 4.4, 1.6), INK, X(475), Y(146), 0);
  solid(world, plate(100, 63, 3.6, 1), WHITE, X(475), Y(146), 1);
  const text = (c, k, word, size, x = 0, weight = 600) => { c.font = `${weight} ${size * k}px Figtree, sans-serif`; c.fillText(word, x * k, size * k * .35); };
  LINES.forEach(y => {
    block(world, INK, X((FIRST + LAST) / 2), Y(y), 3.4, (LAST - FIRST) / 4, .75, .75);
    sign(world, X(311), Y(y), 2.05, 12, 9, (c, k) => {
      text(c, k, "0", 6.5, 0, 400);
      c.lineWidth = .7 * k;
      c.beginPath(); c.moveTo(-3.3 * k, -3 * k); c.lineTo(-3.3 * k, 3 * k); c.moveTo(2.8 * k, -3 * k); c.lineTo(4.5 * k, 0); c.lineTo(2.8 * k, 3 * k); c.stroke();
    });
  });
  const gate = (x, y, w, h, write) => {
    const g = s.mover(X(x), Y(y));
    block(g, INK, 0, 0, 3, w, h, 3);
    const face = block(g, WHITE, 0, 0, 3.2, w - 1.5, h - 1.5, 3.4);
    sign(g, 0, 0, 4.95, w - 1.5, h - 1.5, write);
    g.x = x;
    return Object.assign(g, { face });
  };
  const gates = [
    gate(389, 64, 12, 11.5, (c, k) => text(c, k, "H", 6.5)),
    gate(518, 119, 12, 11.5, (c, k) => { text(c, k, "R", 6.5, -1); text(c, k * .62, "z", 6.5, 4, 600); }),
    gate(520, 228, 12, 11.5, (c, k) => text(c, k, "H", 6.5)),
  ];
  const meters = LINES.map(y => gate(622.5, y, 14.2, 10, (c, k) => {
    c.lineWidth = .65 * k;
    c.beginPath(); c.moveTo(-4 * k, 2.4 * k); c.quadraticCurveTo(0, -2.2 * k, 4 * k, 2.4 * k); c.moveTo(-1 * k, 2.6 * k); c.lineTo(3.4 * k, -2.2 * k);
    c.moveTo(.9 * k, -2.2 * k); c.lineTo(3.4 * k, -2.2 * k); c.lineTo(3.4 * k, .3 * k); c.stroke();
  }));
  const glow = s.paint(TEAL), plain = s.paint(WHITE);
  /* The link between two qubits */
  const link = s.mover(X(436), Y(146));
  link.x = 436;
  block(link, INK, 0, 0, 3.4, .75, 13.5, .75);
  for (const [r, d, color, y] of [[2, 2.6, INK, 119], [4.5, 2.4, TEAL, 173]]) solid(link, new CylinderGeometry(r, r, d, 40), color, 0, Y(y) - Y(146), 3.4).rotation.x = Math.PI / 2;
  solid(link, new TorusGeometry(4.5, .45, 10, 48), INK, 0, Y(173) - Y(146), 4.4);
  block(link, INK, 0, Y(173) - Y(146), 4.7, 5, .7, .5); block(link, INK, 0, Y(173) - Y(146), 4.7, .7, 5, .5);
  const stops = [...gates, link];

  const wall = new Mesh(new PlaneGeometry(900, 900), new ShadowMaterial({ color: INK, opacity: .14 }));
  wall.position.z = -2; wall.receiveShadow = true;
  world.add(wall);

  const bright = new MeshStandardMaterial({ color: TEAL, emissive: TEAL, emissiveIntensity: .35, roughness: .5 });
  const bead = block(world, WHITE, 0, 0, 0, 3.6, 3.6, 3.6), beads = LINES.map(() => block(world, bright, 0, 0, 0, 2.8, 2.8, 2.8));
  solid(bead, bead.geometry, INK).scale.setScalar(.99);
  bead.children[0].scale.set(1.25, 1.25, .8);
  for (const b of [bead, ...beads]) b.visible = false;

  const colour = done => { for (const m of meters) m.face.material = done ? glow : plain; };
  function go(chip) {
    if (run) on.time(run.chip, null);
    run = { chip, t: 0 };
    colour(false);
    chips[chip].pop = 1;
    on.time(chip, 0);
    if (s.calm.matches) { run.t = SEND + seconds[chip]; for (const g of stops) g.pop = 0; }
    s.draw();
  }
  function tick(dt) {
    if (!run) return false;
    const was = run.t - SEND, whole = seconds[run.chip];
    run.t += dt;
    const t = run.t - SEND, p = clamp(t / whole, 0, 1), place = FIRST + 8 + (LAST - FIRST - 8) * p;
    bead.visible = t < 0;
    if (t < 0) bead.position.copy(cables[run.chip].getPointAt(clamp(run.t / SEND, 0, 1)));
    beads.forEach((b, q) => { b.visible = t >= 0 && p < 1; b.position.set(X(place), Y(LINES[q]), 5.2); });
    if (t >= 0) {
      const from = FIRST + 8 + (LAST - FIRST - 8) * clamp(was / whole, -1, 1);
      if (!s.calm.matches) for (const g of stops) if (from < g.x && place >= g.x) g.pop = 1;
      on.time(run.chip, Math.min(t, whole), p === 1);
      if (p === 1) { colour(true); if (!s.calm.matches) for (const m of meters) m.pop = 1; run = null; return true; }
    }
    return true;
  }
  s.open();
}
