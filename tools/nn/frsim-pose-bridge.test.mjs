import assert from 'node:assert/strict';
import { test } from 'node:test';
import { HALF_W } from '../../js/constants.js';
import { PoseBridge } from './frsim-live-policy.mjs';

const camera = { basis: [[0, 0, -1], [.48, -.87, 0], [.87, .48, 0]] };
const located = (t, x, z, velocity = [0, 3], extra = {}) => ({ capture_s: t, position_x_m: x, position_z_m: z,
  velocity_mps: velocity, camera, yaw_rad: 0, fuel: [[1, 1]], inside_blue_zone: false, position_source: 'field_tags', ...extra });
const lost = (t, extra = {}) => ({ capture_s: t, position_x_m: null, position_z_m: null, velocity_mps: null,
  camera: null, yaw_rad: 0, fuel: [], inside_blue_zone: null, position_source: 'unknown', ...extra });

test('a pose bridge moves the last position on at the last velocity, for a limited time', () => {
  const bridge = new PoseBridge(.6);
  const seen = located(10, -.4, -1.2);
  assert.equal(bridge.fill(seen), seen, 'a located frame passes through');
  const bridged = bridge.fill(lost(10.5));
  assert.equal(bridged.position_source, 'dead_reckoning');
  assert.equal(bridged.position_x_m, -.4);
  assert.ok(Math.abs(bridged.position_z_m - .3) < 1e-9);
  assert.deepEqual(bridged.velocity_mps, [0, 3]);
  assert.equal(bridged.camera, null, 'the FUEL map must not treat the old view as current');
  assert.deepEqual(bridged.camera_forward, camera.basis[2], 'steering keeps the camera direction');
  assert.equal(bridged.inside_blue_zone, false);
  assert.equal(bridge.fill(lost(10.7)), null, 'too old: the runner searches for tags');
  assert.equal(bridge.frames, 1);
});

test('a pose bridge keeps a recent velocity, stops a stale one, and stays on the carpet', () => {
  const bridge = new PoseBridge(1);
  bridge.fill(located(0, -6.0, 3.5, [0, 2]));
  bridge.fill(located(.2, -6.0, 3.7, null));
  assert.ok(Math.abs(bridge.fill(lost(.6)).position_z_m - (HALF_W - .45)) < 1e-9, 'clamped inside the side wall');
  const stale = new PoseBridge(1);
  stale.fill(located(0, -6.0, 0, [2, 0]));
  stale.fill(located(.8, -6.0, 0, null));
  assert.equal(stale.fill(lost(1.0)).position_x_m, -6.0, 'a velocity measured 0.8 s before is not carried on');
  assert.equal(stale.fill(lost(1.0)).inside_blue_zone, true);
  assert.equal(new PoseBridge(1).fill(lost(1)), null, 'nothing to carry on from');
  const blind = new PoseBridge(1);
  blind.fill(located(0, -6.0, 0, [0, 0], { camera: null }));
  assert.equal(blind.fill(lost(.2)), null, 'no camera direction to steer by');
});
