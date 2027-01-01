/* What the smaller 3D scenes share (chips.js, network.js): one canvas with light, camera, blocks, signs, turning and clicks. */
import {
  BoxGeometry, CanvasTexture, Color, DirectionalLight, Group, Mesh, MeshBasicMaterial, MeshStandardMaterial, PCFShadowMap,
  PerspectiveCamera, PlaneGeometry, PMREMGenerator, Raycaster, Scene, SRGBColorSpace, Vector2, Vector3, WebGLRenderer,
} from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { fit } from "./fit.js";

export const INK = "#05292b", TEAL = "#02d0d5", WHITE = "#ffffff";
export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

/* box: [x0, x1, y0, y1, z0, z1], always in view. tick(seconds) moves things and says whether more is to come. start() runs once it is seen. */
export function stage(holder, { box, yaw: yaw0, pitch: pitch0, tick, start, lost }) {
  const renderer = new WebGLRenderer({ antialias: true, alpha: true }), canvas = renderer.domElement;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  holder.append(canvas);
  canvas.addEventListener("webglcontextlost", () => { cancelAnimationFrame(frame); frame = -1; lost(); });

  const scene = new Scene(), camera = new PerspectiveCamera(20, 1, 1, 4000), world = new Group();
  scene.environment = new PMREMGenerator(renderer).fromScene(new RoomEnvironment(), .04).texture;
  scene.environmentIntensity = .34;
  scene.add(world);
  const [x0, x1, y0, y1, z0, z1] = box, middle = new Vector3((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
  const corners = [x0, x1].flatMap(x => [y0, y1].flatMap(y => [z0, z1].map(z => new Vector3(x, y, z))));
  const sun = new DirectionalLight("#fff", 1.75), r = Math.max(x1 - x0, y1 - y0) / 2 + 12;
  sun.target.position.copy(middle); sun.position.copy(middle).add(new Vector3(-45, 75, 120));
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.radius = 6;
  sun.shadow.normalBias = .15;
  Object.assign(sun.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: 10, far: 420 });
  scene.add(sun, sun.target);

  const paints = {}, cube = new BoxGeometry(1, 1, 1);
  const paint = color => paints[color] ??= new MeshStandardMaterial({ color: new Color(color), roughness: color === INK ? 1 : .6 });
  const solid = (parent, geometry, color, x = 0, y = 0, z = 0) => {
    const m = new Mesh(geometry, typeof color === "string" ? paint(color) : color);
    m.position.set(x, y, z); m.castShadow = m.receiveShadow = true;
    parent.add(m);
    return m;
  };
  const block = (parent, color, x, y, z, w, h, d) => { const m = solid(parent, cube, color, x, y, z); m.scale.set(w, h, d); return m; };
  /* A flat sign; write(c, k) draws on it with the middle at 0, 0 and k pixels to the unit */
  const sign = (parent, x, y, z, w, h, write) => {
    const k = 14, sheet = document.createElement("canvas"), c = sheet.getContext("2d");
    sheet.width = w * k; sheet.height = h * k;
    c.translate(sheet.width / 2, sheet.height / 2);
    c.fillStyle = c.strokeStyle = INK; c.textAlign = "center"; c.textBaseline = "alphabetic"; c.lineCap = c.lineJoin = "round";
    write(c, k);
    const map = new CanvasTexture(sheet);
    map.colorSpace = SRGBColorSpace;
    map.anisotropy = renderer.capabilities.getMaxAnisotropy();
    const m = new Mesh(new PlaneGeometry(w, h), new MeshBasicMaterial({ map, transparent: true, depthWrite: false, toneMapped: false }));
    m.position.set(x, y, z);
    parent.add(m);
    return m;
  };
  /* A group that hops (pop) and comes forward under the mouse (rise); with act it can be clicked inside w, h, d */
  const movers = [], hits = [];
  const mover = (x, y, hit) => {
    const g = new Group();
    g.position.set(x, y, 0); g.pop = g.rise = 0;
    world.add(g); movers.push(g);
    if (hit) {
      const { w, h, d, act, at = [0, 0, d / 2] } = hit, m = new Mesh(new BoxGeometry(w, h, d), new MeshBasicMaterial({ visible: false }));
      m.position.set(...at); m.act = act; m.lift = g;
      g.add(m); hits.push(m);
    }
    return g;
  };

  const calm = matchMedia("(prefers-reduced-motion:reduce)");
  let yaw = yaw0, pitch = pitch0, lean = 0, leanTo = 0, frame = 0, before = 0, hot = null, seen = calm.matches;
  const draw = () => { frame ||= requestAnimationFrame(step); };
  function step(now) {
    frame = 0;
    const dt = Math.min(50, now - (before || now)) / 1000;
    before = now;
    let busy = tick(dt);
    for (const g of movers) {
      g.pop = Math.max(0, g.pop - dt / .45);
      const to = hot?.lift === g ? 2.4 : 0;
      g.rise = calm.matches || Math.abs(to - g.rise) < .02 ? to : g.rise + (to - g.rise) * Math.min(1, dt * 14);
      g.position.z = g.rise + 4 * Math.sin(Math.PI * g.pop);
      if (g.pop || g.rise !== to) busy = true;
    }
    if (Math.abs(leanTo - lean) > .001) { lean += (leanTo - lean) * Math.min(1, dt * 6); busy = true; }
    fit(camera, holder, corners, middle, yaw + lean, pitch);
    renderer.render(scene, camera);
    if (busy) draw(); else before = 0;
  }
  function size() {
    const w = holder.clientWidth;
    if (!w) return;
    camera.clearViewOffset(); camera.aspect = 1; camera.updateProjectionMatrix();
    const h = Math.round(w * fit(camera, holder, corners, middle, yaw0, pitch0) * 1.02);
    holder.style.height = h + "px";
    renderer.setSize(w, h, false);
    camera.clearViewOffset(); camera.aspect = w / h; camera.updateProjectionMatrix();
    draw();
  }

  const ray = new Raycaster(), finger = new Vector2();
  const under = e => {
    const b = canvas.getBoundingClientRect();
    finger.set((e.clientX - b.left) / b.width * 2 - 1, 1 - (e.clientY - b.top) / b.height * 2);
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
      if (!calm.matches) { leanTo = finger.x * .1; draw(); }
      return;
    }
    const dx = e.clientX - held.x, dy = e.clientY - held.y;
    held.x = e.clientX; held.y = e.clientY; held.far += Math.abs(dx) + Math.abs(dy);
    if (held.far < 6) return;
    yaw = clamp(yaw - dx * .006, -.95, .95);
    if (e.pointerType === "mouse") pitch = clamp(pitch + dy * .005, -.25, .9);
    draw();
  });
  canvas.addEventListener("pointerup", e => {
    if (held && held.far < 6 && held.on && held.on === under(e)) { held.on.act(); draw(); }
    held = null;
  });
  canvas.addEventListener("pointercancel", () => { held = null; });
  canvas.addEventListener("pointerleave", () => { point(null); leanTo = 0; draw(); });

  return {
    world, block, solid, sign, mover, paint, draw, calm,
    open() {                                                       // call it once everything is built
      new ResizeObserver(size).observe(holder);
      size();
      if (!seen) new IntersectionObserver((list, watch) => {
        if (!list.at(-1).isIntersecting) return;
        watch.disconnect(); seen = true; start(); draw();
      }, { threshold: .5 }).observe(holder);
    },
  };
}
