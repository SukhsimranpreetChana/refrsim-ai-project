import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLUE } from '../../js/constants.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { AdaptiveCycles, BRAIN_WEIGHTS, LEGACY_BRAIN, brainWeights } from './frsim-adaptive-cycles.mjs';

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

test('fresh AUTO clears either trench without waiting for the clock, HUB or hopper', () => {
  for (const side of [-1, 1]) {
    const controller = new AdaptiveCycles(cfg.drive.maxSpeed);
    const auto = { phase: 'auto', clock_s: null, hopper_fill: null, scores: { blue: null, red: null },
      hub_lights: { blue: null, red: null } };
    const firstFrame = step(controller, 3.2, -3.863, side * 3.3955, auto);
    const nextFrame = step(controller, 3.37, -3.74, side * 3.43, { ...auto, clock_s: 20 });
    for (const frame of [firstFrame, nextFrame]) {
      assert.equal(frame.solo_plan.kind, 'clear_starting_trench');
      assert.ok(frame.gamepad.forward > .6);
      assert.ok(!frame.gamepad.intake && !frame.gamepad.score && !frame.gamepad.turn);
      assert.ok(frame.keyboard.keys.includes('w'));
      assert.ok(!frame.reasons.includes('trench_straight_exit'));
    }
    const clear = step(controller, 4.45, -2.25, side * 3.46,
      { ...auto, clock_s: 19, hub_lights: { blue: true, red: true } });
    assert.notEqual(clear.solo_plan.kind, 'clear_starting_trench');
  }
});

test('the early trench exemption ends if a large load is observed', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed);
  const auto = { phase: 'auto', clock_s: 20, hopper_fill: null, scores: { blue: 0, red: 0 } };
  assert.equal(step(controller, 3, -3.863, -3.3955, auto).solo_plan.kind, 'clear_starting_trench');
  const full = step(controller, 3.17, -3.79, -3.41, { ...auto, hopper_fill: .80, high_hopper_fuel: true });
  assert.notEqual(full.solo_plan.kind, 'clear_starting_trench');
  assert.ok(full.gamepad.forward < 0);
});

test('the opening keeps sweeping when only the high hopper region reports a full load', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed, { teacher: true });
  const auto = { phase: 'auto', clock_s: 20, fuel: [], scores: { blue: 0, red: 0 } };
  step(controller, 0, -3.752, -3.468, auto);
  const diagonal = step(controller, 1.17, -2.23, -3.46, { ...auto, clock_s: 19 });
  assert.equal(diagonal.solo_plan.kind, 'auto_diagonal');
  const dubious = { ...auto, clock_s: 17, hopper_fill: .11, high_hopper_fuel: true };
  step(controller, 2.0, -.79, -2.20, dubious);
  const sweep = step(controller, 2.17, -.52, -1.74, dubious);
  assert.equal(sweep.solo_plan.kind, 'auto_midfield_sweep');
  assert.equal(sweep.gamepad.intake, true);
  assert.ok(sweep.executed.vz > 1.0);
});

test('an AUTO start on home carpet can move during an unreadable HUD', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed);
  const frame = step(controller, 3, -5.34, -1.60, { phase: 'auto', clock_s: null,
    hopper_fill: null, hub_lights: { blue: null, red: null } });
  assert.equal(frame.solo_plan.kind, 'find_fuel_while_reading_auto');
  assert.ok(Math.hypot(frame.gamepad.forward, frame.gamepad.right) >= .3);
  assert.ok(!frame.gamepad.score && !frame.gamepad.intake);
});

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

test('a full-looking corner cannot hold a scoreless End Game volley', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed, { teacher: true });
  const endgame = { phase: 'endgame', clock_s: 20, scores: { blue: 156, red: 0 }, score_age_s: .85,
    yaw_rad: null, yaw_source: 'unknown', chassis_visible: false, hopper_fill: .549, high_hopper_fuel: true };
  let latest = step(controller, 0, -7.58, -3.216, endgame);
  assert.equal(latest.solo_plan.kind, 'score_load');
  while (controller.lastTime < 3.60) {
    latest = step(controller, controller.lastTime + 1 / 6, -7.58, -3.216, endgame);
  }
  assert.equal(latest.solo_plan.kind, 'recover_stalled_volley');
  assert.ok(latest.gamepad.forward > .23);
  assert.ok(latest.keyboard.keys.includes('w'));
  assert.equal(latest.gamepad.score, false);
  assert.equal(controller.load.trenchOpen, false);
});

test('fresh score credits let a healthy volley finish', () => {
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed, { teacher: true });
  for (let i = 0; i <= 32; i++) {
    const output = step(controller, i / 6, -5.55, 1.40, { phase: 'endgame', clock_s: 20,
      scores: { blue: 158 + Math.floor(i / 6) * 10, red: 0 }, score_age_s: .60, hopper_fill: .64, fuel: [] });
    assert.equal(output.solo_plan.kind, 'score_load');
  }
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

test('the student can save a full load earlier when it predicts the passing window ending', () => {
  const off = { phase: 'shift3', clock_s: 60, hub_lights: { blue: false, red: true }, fuel: [], hopper_fill: .83 };
  const controller = new AdaptiveCycles(cfg.drive.maxSpeed, { teacher: true });
  step(controller, 0, .82, 2.01, off);
  const reserve = step(controller, .17, .82, 2.01, off);
  const ordinary = step(new AdaptiveCycles(cfg.drive.maxSpeed), .17, .82, 2.01, off);
  assert.equal(reserve.solo_plan.kind, 'return_with_load');
  assert.equal(reserve.executed.pass, false);
  assert.equal(ordinary.executed.pass, true);
});

test('the seeing AI starts from its hand-set weights and takes learned ones within range', () => {
  const defaults = brainWeights();
  assert.equal(Object.keys(defaults).length, Object.keys(BRAIN_WEIGHTS).length);
  assert.equal(defaults.travel_cost_field, 2.05);
  assert.equal(brainWeights({ field_pace: 3.4 }).field_pace, 3.4);
  for (const [name, [value, low, high]] of Object.entries(BRAIN_WEIGHTS)) {
    assert.ok(low <= value && value <= high, `${name}'s default lies in its range`);
  }
  assert.throws(() => brainWeights({ field_pace: 9 }), /field_pace in 1\.\.4\.3/);
  assert.throws(() => brainWeights({ fieldPace: 3 }), /Unknown brain weight fieldPace/);
});

test('the route\'s pilot can still play the 2026-12-09 planner', () => {
  const legacy = brainWeights(LEGACY_BRAIN);
  assert.equal(legacy.auto_window_s, 0);
  assert.equal(legacy.align_intake, 0);
  const current = brainWeights();
  assert.equal(current.auto_window_s, 10, 'AUTO counts the lit transition by default');
  assert.ok(current.home_dry_s < 30 && current.align_extra_s > 0);
});

test('with steady_trench, one high hopper frame no longer shuts an open TRENCH', () => {
  for (const steady of [0, 1]) {
    const controller = new AdaptiveCycles(cfg.drive.maxSpeed, { weights: { steady_trench: steady } });
    const frame = (t, fill) => controller.observe({ position_x_m: -5.2, position_z_m: 1.5, capture_s: t,
      position_source: 'field_tags', yaw_rad: 0, yaw_source: 'rear_rail', omega_rad_s: 0, velocity_mps: [0, 0],
      clock_s: 128, inside_blue_zone: true, phase: 'shift1', hub_lights: { blue: false, red: true },
      scores: { blue: 190, red: 0 }, hopper_fill: fill, high_hopper_fuel: false, fuel: [] });
    let state;
    for (let i = 0; i < 8; i++) state = frame(i / 6, 0);
    assert.equal(state.trench_open, true, 'an empty robot fits under the TRENCH');
    state = frame(8 / 6, .31);
    assert.equal(state.trench_open, steady === 1);
    for (let i = 9; i < 13; i++) state = frame(i / 6, .31);
    assert.equal(state.trench_open, false, 'a reading that stays high still shuts it');
  }
});
