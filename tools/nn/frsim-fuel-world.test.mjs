import assert from 'node:assert/strict';
import { test } from 'node:test';
import { FuelWorld, stagedFuel } from './frsim-fuel-world.mjs';

// The simulator's live camera (frsim-transfer.mjs observedState): 3.74 m behind the robot, 2.53 m up, facing +x.
function cameraBehind(x, z) {
  const c = Math.cos(.5063), s = Math.sin(.5063);
  return { center: [x - 3.7444, 2.5263, z + .0672], basis: [[0, 0, 1], [-s, -c, 0], [c, -s, 0]], focal: 553.59,
    optical_center: [639.5, 375.5], size: [1280, 692], mask: [567, 312, 713, 469] };
}
const sumNear = (world, x, z, r) => world.alongLine({ x, z }, { x, z }, r);

test('the world model starts from the game\'s staged FUEL: 400 in the neutral zone and 24 in each DEPOT', () => {
  const staged = stagedFuel(8);
  assert.equal(staged.length, 448);
  assert.equal(staged.filter(([x]) => Math.abs(x) < 1).length, 400);
  const world = new FuelWorld();
  assert.ok(Math.abs(world.total() - 448) < 1e-3);
});

test('the intake takes what it drives over, unless the hopper is full', () => {
  const world = new FuelWorld();
  const before = world.total();
  // Facing +x (yaw 0) just short of the staged block, intake down.
  world.observe({ capture_s: 1, position_x_m: -.6, position_z_m: 0, yaw_rad: 0, hopper_fill: .2 }, { intake: true });
  assert.ok(world.counts.intaken > 3, `took ${world.counts.intaken}`);
  assert.ok(world.total() < before);
  const full = new FuelWorld();
  full.observe({ capture_s: 1, position_x_m: -.6, position_z_m: 0, yaw_rad: 0, hopper_fill: 1 }, { intake: true });
  assert.equal(full.counts.intaken, 0, 'a full hopper pushes FUEL instead');
  assert.ok(Math.abs(full.total() - before) < 1e-3, 'pushed FUEL stays on the carpet');
});

test('every FUEL we score comes back out of our HUB, past it toward midfield, a moment later', () => {
  const world = new FuelWorld();
  const frame = (t, score) => ({ capture_s: t, scores: { blue: score } });
  world.observe(frame(10, 100));
  world.observe(frame(10.1, 130));
  const before = world.total();
  world.observe(frame(10.5, 130));
  assert.ok(Math.abs(world.total() - before) < 1e-3, 'not yet: the FUEL is still in the HUB');
  world.observe(frame(11.5, 130));
  assert.ok(Math.abs(world.total() - before - 30) < 1e-3);
  assert.equal(world.counts.scored, 30);
  // Most of it rests 1-4 m past the HUB's centre (x -3.65): between x -2.9 and +0.4.
  const fresh = new FuelWorld();
  const empty = fresh.total();
  fresh.observe(frame(0, 0));
  fresh.observe(frame(.1, 1000));
  fresh.observe(frame(2, 1000));
  const past = sumNear(fresh, -1.2, 0, 2.2) - sumNear(new FuelWorld(), -1.2, 0, 2.2);
  assert.ok(past > .6 * (fresh.total() - empty), `${past} of ${fresh.total() - empty} near the HUB's outflow`);
});

test('the camera clears a square it sees empty and fills one where it sees more than expected', () => {
  const world = new FuelWorld();
  const staged = sumNear(world, .3, 0, .6);
  assert.ok(staged > 10);
  // From beside the HUB the camera sees the staged block 3-4 m ahead, but detects nothing there: someone took it.
  for (let k = 0; k < 40; k++) {
    world.observe({ capture_s: k * .1, camera: cameraBehind(-3.0, 2.2), fuel: [] });
  }
  assert.ok(sumNear(world, .3, 0, .6) < .3 * staged, `left ${sumNear(world, .3, 0, .6)} of ${staged}`);
  // A pile it detects where the model had nothing.
  const pile = Array.from({ length: 12 }, (_, i) => [-1.9 + .05 * (i % 4), .9 + .05 * Math.floor(i / 4)]);
  for (let k = 40; k < 80; k++) {
    world.observe({ capture_s: k * .1, camera: cameraBehind(-3.0, 2.2), fuel: pile });
  }
  assert.ok(sumNear(world, -1.85, .95, .5) >= 10, `${sumNear(world, -1.85, .95, .5)} near the new pile`);
});
