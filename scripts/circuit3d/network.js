/* "On your own servers" in 3D: the picture of scripts/draw_network.py as blocks. A click on a device sends a request
   through the private network to the server and back. Sizes are that picture's pixels, 170 x 118. */
import { BackSide, BoxGeometry, CylinderGeometry, InstancedMesh, Matrix4, MeshBasicMaterial, Vector3 } from "three";
import { INK, TEAL, WHITE, clamp, stage } from "./stage.js";

const X = x => x - 85, Y = y => 59 - y, SCREEN = "#e6eeee", GREY = "#5d7a7c", LINE = "#00565a";
const ROUTES = [[[41, 15], [61, 15], [61, 38]], [[20, 62], [39, 62]], [[37, 105], [62, 105], [62, 87]]];   // device to cloud
const CLOUD = [76, 62], DOOR = [[108, 62], [134, 62]], SPEED = 95;                                      // pixels a second

export function mount(holder, lost) {
  const s = stage(holder, { box: [X(0), X(171), Y(117), Y(0), -4, 8], yaw: .36, pitch: .26, lost, start: () => go(0), tick });
  const { block, solid, sign, world } = s, trips = [];

  /* Laptop, phone, tablet */
  const laptop = s.mover(X(20), Y(17), { w: 36, h: 32, d: 20, at: [0, -1, 7], act: () => go(0) });
  const lid = s.mover(0, 0);
  laptop.add(lid); lid.position.set(0, -8.5, 0); lid.rotation.x = -.12;
  block(lid, INK, 0, 10.5, -1, 30, 22, 2);
  laptop.face = block(lid, SCREEN, 0, 10.8, -.5, 26, 17.5, 1.6);
  block(laptop, INK, 0, -9.5, 9, 32, 2, 20);
  for (let row = 0; row < 3; row++) for (let i = 0; i < 12; i++) block(laptop, GREY, (i - 5.5) * 2.3, -8.4, 3.2 + row * 2.8, 1.5, .5, 1.6);
  block(laptop, GREY, 0, -8.4, 14.6, 9, .3, 4.6);
  const slab = (i, x, y, w, h, top, bottom) => {
    const g = s.mover(X(x), Y(y), { w: w + 4, h: h + 4, d: 4, act: () => go(i) });
    block(g, INK, 0, 0, 1.4, w, h, 2.8);
    g.face = block(g, SCREEN, 0, (bottom - top) / 2, 1.7, w - 3, h - top - bottom, 2.8);
    return g;
  };
  const phone = slab(1, 9.5, 62, 15, 28, 2.5, 4), tablet = slab(2, 19, 105, 33, 23, 2, 2);
  block(phone, GREY, 0, -12.2, 2.9, 4, .8, .4);
  const devices = [laptop, phone, tablet];

  /* Cloud: round lumps cut into cubes, with an ink edge from a larger copy seen from behind */
  const cloud = s.mover(X(CLOUD[0]), Y(CLOUD[1]));
  {
    const lumps = [[53, 62, 11.5], [60, 52, 11.5], [76, 50, 12.5], [92, 54, 12.5], [99, 66, 10.5], [91, 75, 10.5], [75, 75, 11.5], [59, 73, 11.5], [68, 62, 13], [84, 62, 13]], U = 1.5;
    const inside = (x, y, z) => Math.abs(z) < 7 && lumps.some(([a, b, r]) => (x - a + CLOUD[0]) ** 2 + (y + b - CLOUD[1]) ** 2 + z ** 2 < r * r);
    const full = (i, j, k) => inside(i * U, j * U, k * U), cells = [];
    for (let i = -26; i <= 26; i++) for (let j = -20; j <= 20; j++) for (let k = -8; k <= 8; k++)
      if (full(i, j, k) && !(full(i + 1, j, k) && full(i - 1, j, k) && full(i, j + 1, k) && full(i, j - 1, k) && full(i, j, k + 1) && full(i, j, k - 1))) cells.push([i, j, k]);
    const cube = new BoxGeometry(1, 1, 1), m = new Matrix4();
    for (const [material, size] of [[s.paint(WHITE), U], [new MeshBasicMaterial({ color: INK, side: BackSide }), U + 1.5]]) {
      const mesh = new InstancedMesh(cube, material, cells.length);
      cells.forEach(([i, j, k], n) => mesh.setMatrixAt(n, m.makeScale(size, size, size).setPosition(i * U, j * U, k * U)));
      if (size > U) { material.depthWrite = false; mesh.renderOrder = -1; }  // drawn first, so only its rim is left
      cloud.add(mesh);
    }
    sign(cloud, 0, 0, 7.1, 44, 22, (c, k) => { c.font = `600 ${8 * k}px Figtree, sans-serif`; c.fillText("Private", 0, -1.7 * k); c.fillText("network", 0, 7.8 * k); });
  }

  /* Server */
  const server = s.mover(X(147), Y(62));
  const [W, H, D] = [20, 38, 26], BACK = D / 2 - 6;
  block(server, "#cfdcdd", 0, 0, -BACK, W, H, D);
  block(server, "#8fa9ab", W / 2, 0, -BACK, .4, H, D); block(server, "#eef3f3", 0, H / 2, -BACK, W, .4, D);
  for (const a of [-1, 1]) for (const b of [-1, 1]) {
    block(server, INK, 0, a * H / 2, -BACK + b * D / 2, W + 1, 1, 1);
    block(server, INK, a * W / 2, 0, -BACK + b * D / 2, 1, H + 1, 1);
    block(server, INK, a * W / 2, b * H / 2, -BACK, 1, 1, D + 1);
  }
  for (const y of [13, 9, 5]) { block(server, INK, -1, y, 6.1, 12, 1.2, .5); block(server, WHITE, -1, y - 1.1, 6.05, 12, .8, .4); }
  const lamp = block(server, TEAL, 6, -13, 6.2, 2.4, 2.4, .8);
  block(server, INK, 0, -21.5, 0, 2, 5, 2); block(server, INK, 0, -25, 0, 18, 4, 4); block(server, "#cfdcdd", 0, -25, .3, 16, 2.4, 4); block(server, TEAL, 0, -25, .6, 3, 3, 4.2);

  /* Arrows */
  const bar = ([x0, y0], [x1, y1]) => block(world, LINE, X((x0 + x1) / 2), Y((y0 + y1) / 2), 0, Math.abs(x1 - x0) + 1.2, Math.abs(y1 - y0) + 1.2, 1.2);
  const tip = ([x, y], turn) => { const m = solid(world, new CylinderGeometry(2.9, 2.9, 1.8, 3), LINE, X(x), Y(y), 0); m.rotation.set(Math.PI / 2, 0, 0); m.rotation.order = "ZXY"; m.rotation.z = turn; };
  const points = [[-1, [0, -1]], [1, [1, 0]], [1, [0, 1]]];
  ROUTES.forEach((route, i) => {
    const [dx, dy] = points[i][1], end = route.at(-1), stop = [end[0] - dx * 2, end[1] + dy * 2];
    [...route.slice(0, -1), stop].forEach((p, n, all) => { if (n) bar(all[n - 1], p); });
    tip(stop, Math.atan2(dy, dx) + Math.PI / 2);
  });
  bar([112, 62], [131, 62]); tip([112, 62], -Math.PI / 2); tip([131, 62], Math.PI / 2);

  /* Requests */
  const go = i => {
    if (trips.some(t => t.i === i)) return;
    const path = [...ROUTES[i], CLOUD, ...DOOR].map(([x, y]) => new Vector3(X(x), Y(y), 0)), steps = path.slice(1).map((p, n) => p.distanceTo(path[n]));
    const cube = block(world, TEAL, 0, 0, 0, 4, 4, 4);
    solid(cube, cube.geometry, INK).scale.set(1.25, 1.25, .8);
    trips.push({ i, path, steps, far: steps.reduce((a, b) => a + b), at: 0, back: false, cube });
    if (!s.calm.matches) devices[i].pop = 1;
    s.draw();
  };
  function tick(dt) {
    for (const t of [...trips]) {
      t.at += dt * SPEED;
      if (s.calm.matches) t.at = t.far;
      if (!t.back && t.at >= t.far) { t.back = true; t.at = 0; if (!s.calm.matches) server.pop = 1; }
      else if (t.back && t.at >= t.far) {
        world.remove(t.cube); trips.splice(trips.indexOf(t), 1);
        if (!s.calm.matches) devices[t.i].pop = 1;
        devices[t.i].lit = .9;
        continue;
      }
      let d = clamp(t.back ? t.far - t.at : t.at, 0, t.far), n = 0;
      while (n < t.steps.length - 1 && d > t.steps[n]) d -= t.steps[n++];
      t.cube.position.lerpVectors(t.path[n], t.path[n + 1], d / t.steps[n]);
      t.cube.position.z = .5;
    }
    lamp.scale.z = server.pop ? 2.4 : .8;
    let busy = trips.length > 0;
    for (const d of devices) {                                     // the screen that got its answer
      d.lit = Math.max(0, (d.lit || 0) - dt);
      d.face.material = s.paint(d.lit ? TEAL : SCREEN);
      if (d.lit) busy = true;
    }
    return busy;
  }
  s.open();
}
