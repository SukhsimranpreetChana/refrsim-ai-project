// A FUEL world model: how much FUEL lies on each 0.25 m square of the carpet, predicted from the game's rules and
// corrected by the camera.
//
// The camera map (frsim-fuel-map.mjs) only knows what it saw in the last 4.8 s, and the camera looks one way (+x):
// a robot in the neutral zone can't see the piles behind it, and from home it can't see past the HUB. But most of
// where FUEL goes follows from the rules:
//   start     the game stages 400 FUEL in the neutral zone and 24 in each DEPOT in fixed slots
//   intake    the robot's intake takes what it drives over, unless the hopper is full
//   HUB       every FUEL we score comes back out of our HUB, 1-4 m past it (2001 rests in two real replays)
//   passes    a pass lands near the alliance wall on the passer's side (254 landings in two real replays)
// The camera then corrects each square it can see: live vision detects a FUEL there with a known chance
// (frsim-live-flaws.mjs detectChance: by range, and never believed behind a HUB), so k detections out of an expected
// d * p say how far off the model's d is.
import { readFileSync } from 'node:fs';
import { BLUE, FUEL, HALF_L, HALF_W } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { seen } from './frsim-fuel-map.mjs';
import { detectChance } from './frsim-live-flaws.mjs';

export const WORLD_CELL = .25;
const NX = Math.ceil(2 * HALF_L / WORLD_CELL), NZ = Math.ceil(2 * HALF_W / WORLD_CELL);
const hub = Field.hubCenter(BLUE);
const line = Field.allianceLineX(BLUE);
const KERNELS = JSON.parse(readFileSync(new URL('./frsim-fuel-kernels.json', import.meta.url), 'utf8'));
// 4414's rate; a held pass trigger fires about this share of the time (the turret has to see home).
const FIRE_RATE = 14, PASS_FIRE_SHARE = .6;
// The intake box: 0.32-0.70 m ahead of the robot's centre, 0.38 m to either side (js/robotConfigs.js 4414).
const INTAKE = { from: .30, to: .72, half: .40 };
// The bumpers: 0.50 m ahead and behind, 0.48 m to the sides.
const BODY = { front: .50, back: .50, half: .48 };
// HUB returns and passes land about this long after the score or the shot.
const HUB_DELAY_S = 1.2, PASS_DELAY_S = 1.6;
// How fast a square's estimate moves toward what the camera says, per second at certain detection.
const CAMERA_GAIN = 2;

const cellOf = (x, z) => {
  const i = Math.floor((x + HALF_L) / WORLD_CELL), j = Math.floor((z + HALF_W) / WORLD_CELL);
  return i >= 0 && i < NX && j >= 0 && j < NZ ? i * NZ + j : -1;
};
export const cellCentre = index => ({
  x: -HALF_L + (Math.floor(index / NZ) + .5) * WORLD_CELL,
  z: -HALF_W + (index % NZ + .5) * WORLD_CELL,
});

/** A kernel's samples as [cell, weight] with the weights summing to 1. */
function kernel(points) {
  const weights = new Map();
  for (const [x, z] of points) {
    const index = cellOf(x, z);
    if (index >= 0) weights.set(index, (weights.get(index) ?? 0) + 1);
  }
  const total = [...weights.values()].reduce((a, b) => a + b, 0) || 1;
  return [...weights].map(([index, count]) => [index, count / total]);
}

const HUB_KERNEL = kernel(KERNELS.hub.map(([dx, z]) => [hub.x + dx, z]));
const PASS_KERNELS = {
  1: kernel(KERNELS.passes.map(([x, z]) => [x, z])),
  [-1]: kernel(KERNELS.passes.map(([x, z]) => [x, -z])),
};

/** The game's starting FUEL on the carpet: the neutral zone (less the robot's preload) and both DEPOTs. */
export function stagedFuel(preload = 8) {
  const slots = Field.prototype.neutralSlots.call(null,
    Math.min(FUEL.neutralMax, FUEL.total - 2 * FUEL.perDepot - 2 * FUEL.perChute - preload));
  for (const side of ['blue', 'red']) slots.push(...Field.prototype.depotSlots.call(null, side));
  return slots.map(slot => [slot.x, slot.z]);
}

export class FuelWorld {
  constructor({ preload = 8 } = {}) {
    this.d = new Float32Array(NX * NZ);
    for (const [x, z] of stagedFuel(preload)) this.add(x, z, 1);
    this.pending = [];
    this.lastTime = null;
    this.lastScore = null;
    this.counts = { scored: 0, passed: 0, intaken: 0, camera_frames: 0 };
  }

  /** Start from another layout: a practice field's FUEL ([x, z] each), known at the start as the game's own is. */
  restage(points) {
    this.d.fill(0);
    for (const [x, z] of points) this.add(x, z, 1);
  }

  add(x, z, amount) {
    const index = cellOf(x, z);
    if (index >= 0) this.d[index] += amount;
  }

  spread(weights, amount) {
    for (const [index, weight] of weights) this.d[index] += amount * weight;
  }

  /** Total estimated FUEL on the carpet. */
  total() {
    return this.d.reduce((a, b) => a + b, 0);
  }

  /**
   * input: an observed frame (pose, yaw, HUD score, camera and its FUEL detections, hopper reading).
   * executed: the command sent last frame ({ vx, vz, intake, shoot, pass }).
   */
  observe(input, executed = null) {
    const now = input.capture_s;
    if (!Number.isFinite(now)) return;
    const dt = this.lastTime == null ? 0 : Math.max(0, Math.min(.25, now - this.lastTime));
    this.lastTime = now;
    const x = input.position_x_m, z = input.position_z_m, yaw = input.yaw_rad;
    const located = Number.isFinite(x) && Number.isFinite(z);

    // Our HUB returns every FUEL we score.
    const score = input.scores?.blue;
    if (Number.isFinite(score)) {
      if (this.lastScore != null && score > this.lastScore) {
        const scored = score - this.lastScore;
        this.pending.push({ at: now + HUB_DELAY_S, weights: HUB_KERNEL, amount: scored });
        this.counts.scored += scored;
      }
      this.lastScore = score;
    }
    // A held pass, outside our zone in a dark shift, sends FUEL to the corner on the robot's side.
    const fill = input.bounded_fill ?? input.observed_hopper_fill ?? input.hopper_fill;
    if (located && executed?.pass && dt > 0 && x > line && !(Number.isFinite(fill) && fill < .03)) {
      const amount = FIRE_RATE * PASS_FIRE_SHARE * dt;
      this.pending.push({ at: now + PASS_DELAY_S, weights: PASS_KERNELS[z < 0 ? -1 : 1], amount });
      this.counts.passed += amount;
    }
    if (this.pending.length) {
      const due = this.pending.filter(item => item.at <= now);
      if (due.length) {
        this.pending = this.pending.filter(item => item.at > now);
        for (const item of due) this.spread(item.weights, item.amount);
      }
    }

    if (located && Number.isFinite(yaw)) this.sweep(x, z, yaw, executed, fill);
    if (input.camera && Array.isArray(input.fuel)) this.look(input.camera, input.fuel, dt);
  }

  /** What the robot drives over: the intake takes it (unless the hopper is full), the bumpers push it aside. */
  sweep(x, z, yaw, executed, fill) {
    const fx = Math.cos(yaw), fz = -Math.sin(yaw);       // forward (yaw 0 faces +x; yaw = atan2(-dz, dx))
    const sx = -fz, sz = fx;                              // to the robot's side
    const full = Number.isFinite(fill) && fill >= .97;
    const intake = executed?.intake && !full;
    const reach = Math.max(INTAKE.to, BODY.front) + .2;
    const i0 = Math.floor((x - reach + HALF_L) / WORLD_CELL), i1 = Math.floor((x + reach + HALF_L) / WORLD_CELL);
    const j0 = Math.floor((z - reach + HALF_W) / WORLD_CELL), j1 = Math.floor((z + reach + HALF_W) / WORLD_CELL);
    for (let i = Math.max(0, i0); i <= Math.min(NX - 1, i1); i++) {
      for (let j = Math.max(0, j0); j <= Math.min(NZ - 1, j1); j++) {
        const index = i * NZ + j;
        const amount = this.d[index];
        if (amount < .01) continue;
        const cx = -HALF_L + (i + .5) * WORLD_CELL - x, cz = -HALF_W + (j + .5) * WORLD_CELL - z;
        const along = cx * fx + cz * fz, side = cx * sx + cz * sz;
        if (intake && along >= INTAKE.from && along <= INTAKE.to && Math.abs(side) <= INTAKE.half) {
          this.d[index] = 0;
          this.counts.intaken += amount;
        } else if (along >= -BODY.back && along <= BODY.front && Math.abs(side) <= BODY.half) {
          // Pushed out past the nearer side bumper.
          this.d[index] = 0;
          const out = (side < 0 ? -1 : 1) * (BODY.half + .15);
          this.add(x + along * fx + out * sx, z + along * fz + out * sz, amount);
        }
      }
    }
  }

  /** The camera's correction of every square in its image: k detections where d * p were expected. */
  look(camera, detections, dt) {
    if (dt <= 0) return;
    const seenCount = new Map();
    for (const [px, pz] of detections) {
      const index = cellOf(px, pz);
      if (index >= 0) seenCount.set(index, (seenCount.get(index) ?? 0) + 1);
    }
    const cx = camera.center[0];
    // The live camera looks along +x (or -x when flipped); a square more than 14 m away is seen too rarely to count.
    const forward = camera.basis[2][0] >= 0 ? 1 : -1;
    const near = forward > 0 ? cx : cx - 14, far = forward > 0 ? cx + 14 : cx;
    const i0 = Math.max(0, Math.floor((near + HALF_L) / WORLD_CELL)), i1 = Math.min(NX - 1, Math.floor((far + HALF_L) / WORLD_CELL));
    this.counts.camera_frames++;
    for (let i = i0; i <= i1; i++) {
      const x = -HALF_L + (i + .5) * WORLD_CELL;
      for (let j = 0; j < NZ; j++) {
        const z = -HALF_W + (j + .5) * WORLD_CELL;
        if (!seen(x, z, camera)) continue;
        const p = detectChance(x, z, camera);
        if (p < .05) continue;
        const index = i * NZ + j;
        const k = seenCount.get(index) ?? 0;
        // The camera's own estimate of the square, k / p, pulled in at a rate that grows with how sure it is.
        const estimate = k / p;
        const rate = 1 - Math.exp(-CAMERA_GAIN * p * dt);
        this.d[index] += rate * (estimate - this.d[index]);
      }
    }
  }

  /** The estimate as FUEL points ([x, z], one per whole FUEL), for planners that take the camera's points. */
  points(minimum = .5) {
    const out = [];
    for (let index = 0; index < this.d.length; index++) {
      const amount = this.d[index];
      if (amount < minimum) continue;
      const { x, z } = cellCentre(index);
      for (let n = Math.max(1, Math.round(amount)); n > 0; n--) out.push([x, z]);
    }
    return out;
  }

  /** Estimated FUEL within `reach` metres of the segment from a to b. */
  alongLine(a, b, reach) {
    const dx = b.x - a.x, dz = b.z - a.z, length2 = dx * dx + dz * dz || 1e-9;
    const i0 = Math.max(0, Math.floor((Math.min(a.x, b.x) - reach + HALF_L) / WORLD_CELL));
    const i1 = Math.min(NX - 1, Math.floor((Math.max(a.x, b.x) + reach + HALF_L) / WORLD_CELL));
    const j0 = Math.max(0, Math.floor((Math.min(a.z, b.z) - reach + HALF_W) / WORLD_CELL));
    const j1 = Math.min(NZ - 1, Math.floor((Math.max(a.z, b.z) + reach + HALF_W) / WORLD_CELL));
    let sum = 0;
    for (let i = i0; i <= i1; i++) {
      const x = -HALF_L + (i + .5) * WORLD_CELL;
      for (let j = j0; j <= j1; j++) {
        const amount = this.d[i * NZ + j];
        if (amount < .01) continue;
        const z = -HALF_W + (j + .5) * WORLD_CELL;
        const s = Math.max(0, Math.min(1, ((x - a.x) * dx + (z - a.z) * dz) / length2));
        if (Math.hypot(x - a.x - s * dx, z - a.z - s * dz) <= reach) sum += amount;
      }
    }
    return sum;
  }

  /** FUEL in squares of `size` metres (a multiple of 0.25), as Map("i,j" -> amount) with i, j counted from the field's corner. */
  blocks(size = 1.5) {
    const per = Math.round(size / WORLD_CELL);
    const out = new Map();
    for (let index = 0; index < this.d.length; index++) {
      const amount = this.d[index];
      if (amount < .01) continue;
      const key = `${Math.floor(Math.floor(index / NZ) / per)},${Math.floor((index % NZ) / per)}`;
      out.set(key, (out.get(key) ?? 0) + amount);
    }
    return out;
  }
}
