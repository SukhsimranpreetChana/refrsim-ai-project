import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLUE } from '../../js/constants.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { FuelMap } from './frsim-fuel-map.mjs';
import { LiveCycles } from './frsim-live-cycles.mjs';
import { ExpertCycles, loadExpertRoute } from './frsim-expert-cycles.mjs';

const robotAt = (x, z, yaw = 0) => ({ pos: { x, z }, yaw, cfg: ROBOTS['4414'], alliance: BLUE });
const control = (command = {}) => ({ reasons: [], keys: ['analog', 'space', 'f'], executed: {
  vx: 0, vz: 0, omega: 0, intake: false, shoot: false, outtake: false, pass: false, ...command,
} });
const observation = (time, extra = {}) => ({
  capture_s: time, scores: { blue: 117 }, score_age_s: .2, phase: 'shift2', clock_s: 91,
  hub_lights: { blue: true, red: false }, inside_blue_zone: true, yaw_rad: 0,
  yaw_source: 'rear_rail', observed_hopper_fill: .53, velocity_mps: [0, 0], fuel: [], ...extra,
});

test('a straight FRSim start turns inward after clearing the trench', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-live-route.json', import.meta.url));
  const pilot = new ExpertCycles({ route });
  const idle = control().executed;
  const auto = (time, x, z, clock) => pilot.observe(observation(time, { phase: 'auto', clock_s: clock,
    position_x_m: x, position_z_m: z, hopper_fill: 0, inside_blue_zone: false,
    camera: { basis: [[0, 0, 1], [0, -1, 0], [1, 0, 0]] }, fuel: [] }));
  const first = pilot.command(robotAt(-3.752, -3.468), idle, auto(0, -3.752, -3.468, 20));
  assert.ok(first.reasons.includes('expert_trench_exit'));
  assert.equal(first.gamepad.turn, 0);
  const next = pilot.command(robotAt(-2.22, -3.32), idle, auto(1.05, -2.22, -3.32, 19));
  assert.ok(next.reasons.includes('expert_diagonal_after_trench'));
  assert.ok(next.executed.vx > 0 && next.executed.vz > 0);
  assert.equal(next.executed.intake, true);
});

test('remembered fuel can survive a different camera view and clears after an empty view', () => {
  const map = new FuelMap();
  const patch = [[.1, .10], [.2, .14], [.3, .12]];
  const state = { position_x_m: -3, position_z_m: 0, capture_s: 0, fuel: patch, camera: null };
  map.observe(state);
  map.observe({ ...state, capture_s: 1, fuel: [] });
  assert.equal(map.remembered, 3);
  assert.deepEqual(map.points, patch);
  const camera = { center: [-3, 1.60, 0], basis: [[0, 0, 1], [0, -1, 0], [1, 0, 0]],
    focal: 550, optical_center: [640, 370], size: [1280, 692], mask: [20, 20, 40, 40] };
  map.observe({ ...state, capture_s: 2, fuel: [], camera });
  assert.deepEqual(map.points, []);
  map.observe({ ...state, capture_s: 2.2, fuel: [], camera });
  map.observe({ ...state, capture_s: 2.5, fuel: [] });
  assert.equal(map.remembered, 0);
});

test('a parked scoring volley holds heading and retracts the intake', () => {
  const planner = new LiveCycles(4.3);
  const bot = robotAt(-5.9, 1.52);
  const input = observation(0, { hopper_fill: .57 });
  const replay = control({ shoot: true, intake: true, omega: 4.5 });
  const plan = planner.choose(bot, input, replay);
  assert.equal(plan.kind, 'hold_scoring_volley');
  assert.equal(plan.command.omega, 0);
  assert.equal(plan.command.intake, false);
  const shaped = planner.shape(bot, input, replay);
  assert.equal(shaped.executed.shoot, true);
  assert.equal(shaped.executed.intake, false);
  assert.equal(shaped.turn, 0);
});

test('a stalled, loaded intake retracts briefly before resuming', () => {
  const planner = new LiveCycles(4.3);
  const bot = robotAt(-1.6, 1.53);
  const replay = control({ vx: 1.5, intake: true });
  const state = time => observation(time, { observed_hopper_fill: .58, inside_blue_zone: false });
  for (const t of [0, .24, .48, .72, .96, 1.20, 1.44]) assert.equal(planner.shape(bot, state(t), replay).executed.intake, true);
  const pulse = planner.shape(bot, state(1.68), replay);
  assert.equal(pulse.executed.intake, false);
  assert.ok(pulse.reasons.includes('intake_unjam_release'));
  assert.equal(planner.shape(bot, state(1.84), replay).executed.intake, false);
  assert.equal(planner.shape(bot, state(2.04), replay).executed.intake, true);
});

test('a clear bump lane stages behind a pile and pushes straight home', () => {
  const planner = new LiveCycles(4.3);
  const fuel = Array.from({ length: 20 }, (_, i) => [-2.82 + .16 * (i % 5), 1.27 + .16 * Math.floor(i / 5)]);
  const state = time => observation(time, { phase: 'shift1', clock_s: 122, inside_blue_zone: false, fuel,
    hub_lights: { blue: false, red: true }, yaw_rad: Math.PI });
  const replay = control({ vx: 1.8, intake: true });
  const approach = planner.choose(robotAt(-2.56, 1.52, Math.PI), state(0), replay);
  assert.equal(approach.kind, 'push_fuel_home');
  assert.ok(approach.command.vx > 0);
  const stage = approach.target;
  const push = planner.choose(robotAt(stage.x, stage.z, Math.PI), state(1), replay);
  assert.equal(push.kind, 'push_fuel_home');
  assert.ok(push.command.vx < -2);
  assert.equal(push.command.vz, 0);
  assert.equal(push.command.omega, 0);
  assert.equal(push.command.intake, false);
  assert.equal(push.command.pass, false);
});
