import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ROBOTS } from '../../js/robotConfigs.js';
import { keyboardCommand } from './frsim-controls.mjs';

const cfg = ROBOTS['4414'];
const robotAt = (x, z) => ({ pos: { x, z }, yaw: 0, cfg });
const idle = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
const vision = forward => ({
  camera: { basis: [null, null, forward] }, yaw_rad: 0, hopper_fill: .18,
  velocity_mps: [0, 0], hub_lights: { blue: true }, inside_blue_zone: false,
});

test('the same policy moves laterally and turns from different field starts', () => {
  for (const [x, z] of [[-6.4, -1.7], [-1.4, -.65], [3, -1.8]]) {
    const output = keyboardCommand(robotAt(x, z), {
      ...idle, vz: cfg.drive.maxSpeed / 2, omega: cfg.drive.maxOmega / 2, intake: true,
    }, vision([1, -.5, 0]));
    assert.deepEqual(output.keys, ['2', 'd', 'f']);
    assert.equal(output.turn, .5);
  }
});

test('flipping the camera changes keys while preserving field motion', () => {
  const command = { ...idle, vx: cfg.drive.maxSpeed / 2, vz: cfg.drive.maxSpeed / 2 };
  const first = keyboardCommand(robotAt(-6.9, -1.7), command, vision([1, -.5, 0]));
  const reversed = keyboardCommand(robotAt(-6.9, -1.7), command, vision([-1, -.5, 0]));
  assert.deepEqual(first.keys.slice(1), ['w', 'd']);
  assert.deepEqual(reversed.keys.slice(1), ['s', 'a']);
  assert.deepEqual(reversed.executed, first.executed);
});

test('scoring follows the policy and the observed HUB window', () => {
  const command = { ...idle, shoot: true };
  const view = { ...vision([1, 0, 0]), inside_blue_zone: true };
  assert.deepEqual(keyboardCommand(robotAt(-6, 1), command, view).keys, ['space']);
  const closed = { ...view, hub_lights: { blue: false } };
  assert.deepEqual(keyboardCommand(robotAt(-6, 1), command, closed).reasons, ['score_window']);
  const leaving = { ...view, velocity_mps: [3, 0] };
  assert.deepEqual(keyboardCommand(robotAt(-4.05, 1), command, leaving).reasons, ['score_window']);
});
