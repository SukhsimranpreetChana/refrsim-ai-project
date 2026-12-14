import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLUE } from '../../js/constants.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { ExpertCycles, loadExpertRoute } from './frsim-expert-cycles.mjs';
import { PARAMS, defaultParams, loadParams, validateParams } from './frsim-params.mjs';
import { Recirculation, homeSpot } from './frsim-recirc.mjs';

const robotAt = (x, z, yaw = 0) => ({ pos: { x, z }, yaw, cfg: ROBOTS['4414'], alliance: BLUE });
const camera = { basis: [[0, 0, 1], [0, -1, 0], [1, 0, 0]] };
// HUB outflow in front of the blue HUB, as seen in the 549-point match's last seconds.
const outflow = Array.from({ length: 18 }, (_, i) => [-2.95 + .05 * (i % 6), .55 + .12 * Math.floor(i / 6)]);
const frame = (time, extra = {}) => ({
  capture_s: time, phase: 'endgame', clock_s: 9, clock_age_s: 0, hub_lights: { blue: true, red: true },
  scores: { blue: 549, red: 0 }, inside_blue_zone: true, position_x_m: -5.17, position_z_m: 1.53,
  yaw_rad: -.55, yaw_source: 'rear_rail', observed_hopper_fill: 0, hopper_fill: 0, high_hopper_fuel: false,
  velocity_mps: [0, 0], fuel: outflow, camera, ...extra,
});
const enabled = (extra = {}) => validateParams({ recirc: true, ...extra });

test('every parameter default is valid and reproduces the champion settings', () => {
  const params = defaultParams();
  assert.deepEqual(validateParams({}), params);
  assert.equal(params.adaptive_handoff, false);
  assert.equal(params.ai_auto, false);
  assert.equal(params.ai_auto_until_s, 20);
  assert.equal(params.recirc, false);
  assert.equal(params.track_gain, 3.35);
  assert.equal(params.rejoin_gap_m, 1.95);
  for (const [name, spec] of Object.entries(PARAMS)) {
    if (spec.kind !== 'bool' && spec.default !== null) {
      assert.ok(spec.default >= spec.min && spec.default <= spec.max, name);
    }
  }
});

test('parameters reject unknown names and out-of-range values', () => {
  assert.throws(() => validateParams({ turbo: true }), /Unknown controller parameter/);
  assert.throws(() => validateParams({ track_gain: 99 }), /from 2 to 5/);
  assert.throws(() => validateParams({ recirc: 'yes' }), /true or false/);
  assert.throws(() => validateParams({ recirc_min_fuel: 9.5 }), /integer/);
  assert.equal(loadParams('{"track_gain": 4.2}').track_gain, 4.2);
  assert.deepEqual(loadParams(undefined), defaultParams());
});

test('recirculation stays off unless enabled', () => {
  const recirc = new Recirculation(defaultParams(), 4.3);
  for (let t = 0; t < 5; t += .17) assert.equal(recirc.update(robotAt(-5.17, 1.53), frame(t), outflow), null);
});

test('an empty parked robot in End Game leaves for HUB outflow after the score stalls', () => {
  const recirc = new Recirculation(enabled(), 4.3);
  let plan = null, t = 0;
  for (; t < 4 && !plan; t += .17) plan = recirc.update(robotAt(-5.17, 1.53), frame(t), outflow);
  assert.ok(plan, 'expected a recirculation trip');
  assert.equal(plan.kind, 'recirc_collect');
  // It waits for both the empty-hopper and the stalled-score timers.
  assert.ok(t >= enabled().recirc_stall_s, `left after ${t.toFixed(2)} s`);
  assert.ok(plan.target.x > -4.24 && plan.target.x < -1.5, 'targets the outflow beside the HUB');
  assert.ok(plan.command.vx > 0 && plan.command.intake, 'drives toward it with the intake down');
  assert.ok(plan.expected_fuel >= 9);
});

test('recirculation does not leave while FUEL is still scoring or the hopper is loaded', () => {
  const scoring = new Recirculation(enabled(), 4.3);
  for (let i = 0; i < 25; i++) {
    const t = i * .17;
    assert.equal(scoring.update(robotAt(-5.17, 1.53), frame(t, { scores: { blue: 549 + i, red: 0 } }), outflow), null);
  }
  const loaded = new Recirculation(enabled(), 4.3);
  for (let t = 0; t < 4; t += .17) {
    assert.equal(loaded.update(robotAt(-5.17, 1.53), frame(t, { observed_hopper_fill: .6 }), outflow), null);
  }
});

test('recirculation is limited to End Game unless every lit window is allowed', () => {
  const shift = (t) => frame(t, { phase: 'shift2', clock_s: 95, hub_lights: { blue: true, red: false } });
  const endgameOnly = new Recirculation(enabled(), 4.3);
  for (let t = 0; t < 4; t += .17) assert.equal(endgameOnly.update(robotAt(-5.17, 1.53), shift(t), outflow), null);
  const everywhere = new Recirculation(enabled({ recirc_all_active: true }), 4.3);
  let plan = null;
  for (let t = 0; t < 4 && !plan; t += .17) plan = everywhere.update(robotAt(-5.17, 1.53), shift(t), outflow);
  assert.equal(plan?.kind, 'recirc_collect');
  const unlit = new Recirculation(enabled({ recirc_all_active: true }), 4.3);
  const dark = (t) => ({ ...shift(t), hub_lights: { blue: false, red: true } });
  for (let t = 0; t < 4; t += .17) assert.equal(unlit.update(robotAt(-5.17, 1.53), dark(t), outflow), null);
});

test('a trip that cannot return in time is skipped', () => {
  const recirc = new Recirculation(enabled(), 4.3);
  for (let t = 0; t < 4; t += .17) {
    assert.equal(recirc.update(robotAt(-5.17, 1.53), frame(t, { clock_s: 2 }), outflow), null);
  }
});

test('a filled hopper turns the trip home over the BUMP, and arrival hands control back', () => {
  const recirc = new Recirculation(enabled(), 4.3);
  let plan = null, t = 0;
  for (; !plan; t += .17) plan = recirc.update(robotAt(-5.17, 1.53), frame(t), outflow);
  const out = frame(t, { position_x_m: -2.8, position_z_m: .9, inside_blue_zone: false, observed_hopper_fill: .5 });
  const back = recirc.update(robotAt(-2.8, .9), out, outflow);
  assert.equal(back.kind, 'recirc_return');
  assert.deepEqual(back.target, homeSpot(robotAt(-2.8, .9)));
  assert.ok(back.command.vx < 0, 'heads back toward the alliance zone');
  const home = frame(t + .2, { position_x_m: -5.1, position_z_m: 1.5, observed_hopper_fill: .5 });
  assert.equal(recirc.update(robotAt(-5.1, 1.5), home, outflow), null);
  assert.equal(recirc.lastReason, 'full');
  assert.equal(recirc.trips, 1);
});

test('the expert route controller hands a parked, empty End Game robot to recirculation', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-live-route.json', import.meta.url));
  const idle = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
  const champion = new ExpertCycles({ route });
  const tuned = new ExpertCycles({ route, params: { recirc: true } });
  for (const pilot of [champion, tuned]) {
    // A tagged start on the route's trench, then jump to the End Game situation.
    const start = { ...frame(0), phase: 'auto', clock_s: 20, position_x_m: -3.74, position_z_m: 3.413,
      inside_blue_zone: false, observed_hopper_fill: 0, fuel: [] };
    pilot.command(robotAt(-3.74, 3.413, .28), idle, pilot.observe(start));
  }
  let reasons = [];
  for (let t = 154; t < 158; t += .17) {
    const clock = Math.max(1, Math.ceil(163 - t));
    const view = frame(t, { clock_s: clock });
    champion.command(robotAt(-5.17, 1.53, -.55), idle, champion.observe(view));
    reasons = tuned.command(robotAt(-5.17, 1.53, -.55), idle, tuned.observe(view)).reasons;
    if (reasons.includes('recirc_collect')) break;
  }
  assert.ok(reasons.includes('recirc_collect'), `tuned controller reasons: ${reasons}`);
  assert.equal(champion.recirc, null);
});

test('recirculation never interrupts a route that is already driving somewhere', () => {
  const recirc = new Recirculation(enabled(), 4.3);
  for (let t = 0; t < 4; t += .17) assert.equal(recirc.update(robotAt(-5.17, 1.53), frame(t), outflow, 2.5), null);
  // Once the route settles on a spot, the usual timers apply.
  let plan = null;
  for (let t = 4; t < 8 && !plan; t += .17) plan = recirc.update(robotAt(-5.17, 1.53), frame(t), outflow, 0);
  assert.equal(plan?.kind, 'recirc_collect');
});
