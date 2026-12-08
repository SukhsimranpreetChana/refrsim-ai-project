import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLUE } from '../../js/constants.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { AdaptiveCycles } from './frsim-adaptive-cycles.mjs';

const cfg = ROBOTS['4414'];
const movement = { vx: -.85, vz: 0, omega: 0, intake: true, shoot: true, pass: false, outtake: false };
const sparse = [[-5.73, 2.02], [-5.78, 2.10], [-5.77, 2.19], [-5.85, 2.09]];
const wide = Array.from({ length: 96 }, (_, i) => [.42 + .16 * (i % 6), -2.60 + .32 * Math.floor(i / 6)]);

function step(controller, t, x, z, extra = {}) {
  const input = { position_x_m: x, position_z_m: z, capture_s: t, position_source: 'field_tags',
    yaw_rad: 0, yaw_source: 'rear_rail', omega_rad_s: 0, velocity_mps: [0, 0],
    clock_s: 94, inside_blue_zone: x < -4.25, phase: 'shift2',
    hub_lights: { blue: true, red: false }, scores: { blue: 140, red: 0 },
    hopper_fill: 0, high_hopper_fuel: false, fuel: [...sparse, ...wide],
    camera: { center: [x - 3.74, 2.52, z], basis: [[0, 0, 1], [-.48, -.88, 0], [.88, -.48, 0]],
      focal: 553.59, optical_center: [640, 375], size: [1280, 692], mask: [553, 290, 727, 495] },
    ...extra };
  const observed = controller.observe(input);
  return controller.command({ pos: { x, z }, yaw: observed.yaw_rad ?? 0, alliance: BLUE, cfg }, movement, observed);
}

test('an active shift leaves a few home balls for a denser midfield strip', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed);
  const command = step(controller, 0, -5.50, 1.52);
  assert.equal(command.solo_plan.kind, 'depart_for_midfield_refill');
  assert.ok(command.solo_plan.expected_fuel >= 35);
  assert.ok(command.solo_plan.predicted_fuel_scored >= command.solo_plan.alternate_fuel + 15);
  assert.ok(command.gamepad.forward >= .4);
  assert.equal(command.gamepad.score, false);
});

test('the same feed stays home when the clock cannot fit the round trip', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed);
  const command = step(controller, 0, -5.12, 1.45, { phase: 'endgame', clock_s: 4 });
  assert.equal(command.solo_plan.kind, 'sweep_home_fuel');
  assert.ok(Math.hypot(command.gamepad.forward, command.gamepad.right) >= .2);
  assert.equal(command.gamepad.score, true);
  assert.equal(command.gamepad.intake, true);
});

test('a stopped intake pickup keeps its intake down while the scoring trigger is held', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed);
  const fuel = [[-5.88, 1.51], [-5.97, 1.56], [-6.03, 1.48], [-5.92, 1.62], [-6.06, 1.54]];
  const command = step(controller, 0, -5.46, 1.52,
    { phase: 'endgame', clock_s: 3, yaw_rad: Math.PI, fuel });
  assert.equal(command.solo_plan.kind, 'sweep_home_fuel');
  assert.equal(command.solo_plan.target.bite, true);
  assert.equal(command.gamepad.score, true);
  assert.equal(command.gamepad.intake, true);
  assert.ok(!command.reasons.includes('intake_released_for_volley'));
});

test('an empty endgame can start another trip after shooting its last pickup', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed);
  const endgame = { phase: 'endgame', clock_s: 30 };
  const trip = step(controller, 0, -5.50, 1.52, endgame);
  assert.equal(trip.solo_plan.kind, 'depart_for_midfield_refill');
  const exit = trip.solo_plan.exit;
  const outward = step(controller, 1.7, exit.x + .20, exit.z, { ...endgame, clock_s: 28 });
  assert.ok(['line_up_midfield_sweep', 'sweep_midfield_fuel'].includes(outward.solo_plan.kind));
  step(controller, 3.0, .31, 1.72, { ...endgame, clock_s: 27, hopper_fill: .88 });
  const carrying = step(controller, 3.16, .31, 1.72, { ...endgame, clock_s: 27, hopper_fill: .88 });
  assert.equal(carrying.solo_plan.kind, 'return_with_load');
  const home = carrying.solo_plan.home;
  const unload = step(controller, 5.5, home.x - .25, home.z,
    { ...endgame, clock_s: 25, hopper_fill: .75 });
  assert.equal(unload.solo_plan.kind, 'score_load');
  step(controller, 10.4, home.x - .25, home.z, { ...endgame, clock_s: 19 });
  const again = step(controller, 11, home.x - .25, home.z, { ...endgame, clock_s: 19 });
  assert.equal(again.solo_plan.kind, 'depart_for_midfield_refill');
});

test('the final second can still finish an active scoring load', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed);
  const command = step(controller, 0, -5.15, 1.52,
    { phase: 'endgame', clock_s: 1, clock_age_s: .82, hopper_fill: .42, fuel: [] });
  assert.equal(command.solo_plan.kind, 'score_load');
  assert.equal(command.gamepad.score, true);
});

test('a loaded crossing holds the selected bump lane through the ramp', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed);
  const late = { phase: 'endgame', clock_s: 6, hopper_fill: .90, yaw_rad: Math.PI };
  const approach = step(controller, 0, -1.30, 2.08, late);
  assert.equal(approach.solo_plan.kind, 'return_with_load');
  const lane = approach.solo_plan.home.z;
  assert.ok(Math.abs(lane) < 2);
  assert.equal(approach.gamepad.intake, false);
  const aligned = step(controller, .8, -2.11, lane + .08, late);
  const onRamp = step(controller, 1.15, -3.14, lane + .18, late);
  for (const frame of [aligned, onRamp]) {
    assert.equal(frame.solo_plan.home.z, lane);
    assert.ok(frame.executed.vx < -2.5);
    assert.ok(Math.abs(frame.executed.vz) < .70);
    assert.equal(frame.gamepad.turn, 0);
    assert.equal(frame.gamepad.score, false);
  }
});

test('the off-shift passes along a clear lane and saves the last load', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed);
  const off = { phase: 'shift3', hub_lights: { blue: false, red: true }, fuel: [], hopper_fill: .83 };
  const feeding = step(controller, 0, .82, 2.01, { ...off, clock_s: 65 });
  assert.equal(feeding.solo_plan.kind, 'feed_stockpile');
  assert.equal(feeding.executed.pass, true);
  const reserve = step(controller, 7, .82, 2.01, { ...off, clock_s: 58 });
  assert.equal(reserve.executed.pass, false);
  const returning = step(controller, 8, .82, 2.01, { ...off, clock_s: 57 });
  assert.equal(returning.solo_plan.kind, 'return_with_load');
  assert.equal(returning.gamepad.score, false);
});
