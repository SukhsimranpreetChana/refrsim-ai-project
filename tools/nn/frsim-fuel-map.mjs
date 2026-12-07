import { HALF_L, HALF_W } from '../../js/constants.js';

const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);

export function seen(x, z, camera) {
  if (!camera || Math.abs(x) > HALF_L || Math.abs(z) > HALF_W) return false;
  const v = [x - camera.center[0], .075 - camera.center[1], z - camera.center[2]];
  const depth = dot(v, camera.basis[2]);
  if (depth < .4) return false;
  const u = camera.optical_center[0] + camera.focal * dot(v, camera.basis[0]) / depth;
  const w = camera.optical_center[1] + camera.focal * dot(v, camera.basis[1]) / depth;
  const [left, top, right, bottom] = camera.mask;
  return u >= 6 && u < camera.size[0] - 6 && w >= 120 && w < camera.size[1] - 6
    && (u < left || u > right || w < top || w > bottom);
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
      } else if (seen(px, pz, camera)) {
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
