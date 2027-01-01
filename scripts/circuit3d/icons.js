/* The coin and the card of the results boxes in 3D: blocks made from the pixels of their drawings in index.html.
   One WebGL context draws every icon and copies it into that icon's own canvas. */
import {
  BoxGeometry, Color, DirectionalLight, Group, InstancedMesh, Matrix4, MeshStandardMaterial, PerspectiveCamera, PMREMGenerator,
  Scene, WebGLRenderer,
} from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

const INK = "#05292b", ROOM = 1.3, REST = { yaw: -.5, pitch: .16 };        // ROOM: canvas size over icon size, so a turned icon fits
const DEPTH = { [INK]: 1.9, "#02d0d5": 1.2 };                                // half the thickness of each colour, in pixels

export function mount(drawings, lost) {
  const renderer = new WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  const scene = new Scene(), camera = new PerspectiveCamera(24, 1, 1, 400);
  scene.environment = new PMREMGenerator(renderer).fromScene(new RoomEnvironment(), .04).texture;
  scene.environmentIntensity = .4;
  const sun = new DirectionalLight("#fff", 1.9);
  sun.position.set(-30, 45, 70);
  scene.add(sun);
  const calm = matchMedia("(prefers-reduced-motion:reduce)"), cube = new BoxGeometry(1, 1, 1), paint = {};

  const icons = [...drawings].map(svg => {
    const { width: w, height: h } = svg.viewBox.baseVal, body = new Group();
    for (const path of svg.querySelectorAll("path")) {
      const color = path.getAttribute("fill"), runs = [...path.getAttribute("d").matchAll(/M(\d+) (\d+)h(\d+)v/g)].map(m => m.slice(1).map(Number));
      paint[color] ??= new MeshStandardMaterial({ color: new Color(color), roughness: color === INK ? 1 : .55 });
      const mesh = new InstancedMesh(cube, paint[color], runs.length * 2), m = new Matrix4(), d = DEPTH[color] ?? 1;
      runs.forEach(([x, y, n], i) => [1, -1].forEach((side, s) => {          // the back is the front turned round, so it reads the right way too
        mesh.setMatrixAt(i * 2 + s, m.makeScale(n, 1, d).setPosition(side * (x + n / 2 - w / 2), h / 2 - y - .5, side * d / 2));
      }));
      body.add(mesh);
    }
    body.visible = false;
    scene.add(body);
    const holder = document.createElement("span"), canvas = document.createElement("canvas");
    holder.className = "icon3d";
    svg.replaceWith(holder);
    holder.append(svg, canvas);
    return { svg, w, h, body, holder, canvas, pen: canvas.getContext("2d"), yaw: calm.matches ? REST.yaw : 0, pitch: calm.matches ? REST.pitch : 0, goal: REST.yaw, lift: REST.pitch, speed: 0, held: false, seen: calm.matches };
  });

  function paintIcon(icon) {
    const size = Math.max(icon.w, icon.h) * ROOM, px = icon.canvas.width;
    if (!px) return;
    if (renderer.domElement.width !== px) renderer.setSize(px, px, false);
    for (const other of icons) other.body.visible = other === icon;
    icon.body.rotation.set(icon.pitch, icon.yaw, 0);
    camera.position.z = size / 2 / Math.tan(Math.PI * 12 / 180);
    renderer.render(scene, camera);
    icon.pen.clearRect(0, 0, px, px);
    icon.pen.drawImage(renderer.domElement, 0, 0);
  }

  let frame = 0, before = 0;
  const draw = () => { frame ||= requestAnimationFrame(tick); };
  function tick(now) {
    frame = 0;
    const dt = Math.min(40, now - (before || now)) / 1000;
    before = now;
    let busy = false;
    for (const icon of icons) {
      if (!icon.seen) continue;
      if (!icon.held) {                                                      // a soft spring towards the resting angle
        if (calm.matches) icon.speed = 0;
        else for (let i = 0; i < 4; i++) { icon.speed += ((icon.goal - icon.yaw) * 26 - icon.speed * 7.5) * dt / 4; icon.yaw += icon.speed * dt / 4; }
        icon.pitch += (icon.lift - icon.pitch) * Math.min(1, dt * 7);
        if (!calm.matches && Math.abs(icon.goal - icon.yaw) + Math.abs(icon.speed) + Math.abs(icon.lift - icon.pitch) > .004) busy = true;
      }
      paintIcon(icon);
    }
    if (busy) draw(); else before = 0;
  }
  const turns = icon => Math.round((icon.yaw - REST.yaw) / (2 * Math.PI)) * 2 * Math.PI;
  const spin = icon => { if (calm.matches) return; icon.goal = turns(icon) + 2 * Math.PI + REST.yaw; draw(); };

  for (const icon of icons) {
    const { canvas, holder } = icon;
    const size = () => {
      const side = Math.max(holder.clientWidth, holder.clientHeight) * ROOM;
      canvas.style.width = canvas.style.height = side + "px";
      canvas.width = canvas.height = Math.round(side * Math.min(devicePixelRatio || 1, 2));
      if (!icon.seen) paintIcon(icon);                                       // flat until it comes into view
      draw();
    };
    new ResizeObserver(size).observe(holder);
    let x = 0, y = 0, far = 0;
    canvas.addEventListener("pointerdown", e => {
      if (!e.isPrimary || e.button) return;
      canvas.setPointerCapture(e.pointerId);
      icon.held = true; far = 0; x = e.clientX; y = e.clientY;
    });
    canvas.addEventListener("pointermove", e => {
      if (icon.held) {
        const dx = e.clientX - x, dy = e.clientY - y;
        x = e.clientX; y = e.clientY; far += Math.abs(dx) + Math.abs(dy);
        icon.yaw += dx * .02;
        if (e.pointerType === "mouse") icon.pitch = Math.max(-.9, Math.min(.9, icon.pitch + dy * .015));
      } else if (e.pointerType === "mouse" && !calm.matches) {               // it turns to face the mouse
        const r = canvas.getBoundingClientRect();
        icon.goal = turns(icon) + ((e.clientX - r.left) / r.width - .5) * 1.5;
        icon.lift = ((e.clientY - r.top) / r.height - .5) * .9;
      }
      draw();
    });
    const rest = () => { icon.goal = turns(icon) + REST.yaw; icon.lift = REST.pitch; draw(); };
    canvas.addEventListener("pointerup", () => { if (!icon.held) return; icon.held = false; rest(); if (far < 6) spin(icon); });
    canvas.addEventListener("pointercancel", () => { icon.held = false; rest(); });
    canvas.addEventListener("pointerleave", () => { if (!icon.held) rest(); });
    if (!icon.seen) new IntersectionObserver((list, watch) => {              // one turn when it comes into view
      if (!list.at(-1).isIntersecting) return;
      watch.disconnect(); icon.seen = true; spin(icon);
    }, { threshold: 1 }).observe(holder);
  }
  renderer.domElement.addEventListener("webglcontextlost", () => {
    cancelAnimationFrame(frame);
    for (const { holder, svg } of icons) holder.replaceWith(svg);
    lost?.();
  });
}
