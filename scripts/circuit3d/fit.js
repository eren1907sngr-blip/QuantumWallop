import { Vector3 } from "three";

/* Put the camera where all corners just fit in the holder, seen from yaw and pitch. Returns their height over their width on screen. */
export function fit(camera, holder, corners, c, yaw, pitch) {
  const away = new Vector3(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch));
  camera.clearViewOffset();
  let near = 40, far = 3000, box;
  for (let i = 0; i < 20; i++) {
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
