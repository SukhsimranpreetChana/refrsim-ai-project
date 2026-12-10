import { BUMP, HALF_L, HALF_W, HUB, TRENCH } from '../../js/constants.js';
import { OBSTACLES, TRENCH_ARMS } from '../../js/nav.js';

const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
const occluders = [
  ...TRENCH_ARMS,
  ...OBSTACLES.filter(box => box.kind === 'hub' || box.kind === 'trench').map(box => {
    const halfHeight = (box.kind === 'hub' ? HUB.deckY1 : TRENCH.skirtTopH) / 2;
    return { ...box, y: halfHeight, hy: halfHeight };
  }),
].map(({ x, y, z, hx, hy, hz }) => [[x - hx, y - hy, z - hz], [x + hx, y + hy, z + hz]]);

export function seen(x, z, camera, height = .075) {
  if (!camera || Math.abs(x) > HALF_L || Math.abs(z) > HALF_W) return false;
  const v = [x - camera.center[0], height - camera.center[1], z - camera.center[2]];
  const depth = dot(v, camera.basis[2]);
  if (depth < .4) return false;
  const u = camera.optical_center[0] + camera.focal * dot(v, camera.basis[0]) / depth;
  const w = camera.optical_center[1] + camera.focal * dot(v, camera.basis[1]) / depth;
  const [left, top, right, bottom] = camera.mask;
  return u >= 6 && u < camera.size[0] - 6 && w >= 120 && w < camera.size[1] - 6
    && (u < left || u > right || w < top || w > bottom);
}

function blockedView(camera, point, [low, high]) {
  let enters = 0, exits = .99;
  for (let axis = 0; axis < 3; axis++) {
    const start = camera.center[axis], delta = point[axis] - start;
    if (Math.abs(delta) < 1e-6) {
      if (start < low[axis] || start > high[axis]) return false;
      continue;
    }
    const a = (low[axis] - start) / delta, b = (high[axis] - start) / delta;
    enters = Math.max(enters, Math.min(a, b));
    exits = Math.min(exits, Math.max(a, b));
    if (enters >= exits) return false;
  }
  return true;
}

const occluderKinds = [...TRENCH_ARMS.map(() => 'arm'),
  ...OBSTACLES.filter(box => box.kind === 'hub' || box.kind === 'trench').map(box => box.kind)];

/** What stands between the camera and a FUEL at (x, z): 'hub', 'trench' or 'arm' (a TRENCH arm), or null. */
export function viewBlocker(camera, x, z, height = .075) {
  const index = occluders.findIndex(box => blockedView(camera, [x, height, z], box));
  return index < 0 ? null : occluderKinds[index];
}

function visiblePatch(x, z, camera) {
  const hubDistance = Math.abs(Math.abs(x) - (HALF_L - HUB.fx));
  const bump = Math.abs(z) >= HUB.size / 2 && Math.abs(z) <= HUB.size / 2 + BUMP.width;
  const height = .075 + (bump ? BUMP.height * Math.max(0, 1 - 2 * hubDistance / BUMP.depth) : 0);
  return seen(x, z, camera, height) && !occluders.some(box => blockedView(camera, [x, height, z], box));
}

export class FuelMap {
  constructor() {
    this.cells = new Map();
    this.points = [];
    this.remembered = 0;
  }

  observe(input, previous) {
    const { capture_s: now, camera, fuel, position_x_m: x, position_z_m: z } = input;
    const observed = new Map();
    for (const point of fuel) {
      const [px, pz] = point;
      const key = Math.floor(px / .38) * 24 + Math.floor(pz / .38);
      const points = observed.get(key) ?? [];
      points.push(point);
      observed.set(key, points);
    }
    const hidden = [];
    for (const [key, cell] of this.cells) {
      if (observed.has(key)) continue;
      const [px, pz] = cell.points[0];
      const range = Math.hypot(px - x, pz - z);
      if (now - cell.time > 4.8 || (previous?.intake && range < .85)) {
        this.cells.delete(key);
      } else if (visiblePatch(px, pz, camera)) {
        // Two empty views clear a patch without interpreting a single missed detection as a pickup.
        if (++cell.misses >= 2) this.cells.delete(key);
      } else {
        cell.misses = 0;
        if (range > .60) hidden.push(...cell.points);
      }
    }
    for (const [key, points] of observed) this.cells.set(key, { points, time: now, misses: 0 });
    this.points = hidden.length ? [...fuel, ...hidden] : fuel;
    this.remembered = hidden.length;
  }
}
