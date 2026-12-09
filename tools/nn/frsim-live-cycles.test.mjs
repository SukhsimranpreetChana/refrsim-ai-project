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
  assert.ok(next.reasons.includes('auto_diagonal'));
  assert.ok(next.executed.vx > 0 && next.executed.vz > 0);
  assert.equal(next.executed.intake, true);
  const sweep = pilot.command(robotAt(-.82, -2.12), idle, auto(1.88, -.82, -2.12, 19));
  assert.ok(sweep.reasons.includes('auto_midfield_sweep'));
  assert.ok(sweep.executed.vz > 1);
});

test('a hopper reading that jumps in the centre pile does not end the AUTO opening', () => {
  const at = (x, z, extra) => observation(0, { phase: 'auto', clock_s: 18, inside_blue_zone: false,
    position_x_m: x, position_z_m: z, hopper_fill: 0, ...extra });
  const replay = { ...control(), solo_plan: { reference_time_s: 1.2 } };
  const live = new LiveCycles(4.3);
  assert.equal(live.choose(robotAt(-2.2, -3.3), at(-2.2, -3.3, { bounded_fill: 0, trip_intake_s: 0 }), replay, -1).kind,
    'auto_diagonal');
  // Live, the reading read 0.85 with ~30 FUEL aboard 0.3 s after reaching the pile.
  const spike = { hopper_fill: .85, remembered_fill: .81, bounded_fill: .30, trip_intake_s: 1.2 };
  assert.equal(live.choose(robotAt(-.8, -2.1), at(-.8, -2.1, spike), replay, -1).kind, 'auto_midfield_sweep');
  assert.equal(live.choose(robotAt(-.6, -1.2), at(-.6, -1.2, { ...spike, clock_s: 15.7 }), replay, -1).kind,
    'auto_midfield_sweep');
  const filled = live.choose(robotAt(-.5, -.6), at(-.5, -.6, { ...spike, trip_intake_s: 2.8 }), replay, -1);
  assert.equal(filled.kind, 'auto_return_over_bump');
  // Without the drive planner's counts the reading decides, as before.
  const plain = new LiveCycles(4.3);
  plain.choose(robotAt(-2.2, -3.3), at(-2.2, -3.3), replay, -1);
  assert.equal(plain.choose(robotAt(-.8, -2.1), at(-.8, -2.1), replay, -1).kind, 'auto_midfield_sweep');
  assert.equal(plain.choose(robotAt(-.6, -1.2), at(-.6, -1.2, { hopper_fill: .85 }), replay, -1).kind,
    'auto_return_over_bump');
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

test('a HUB occluding a pile does not clear it from the field map', () => {
  const map = new FuelMap();
  const camera = { center: [-5.5, 2.5, 0], basis: [[0, 0, 1], [0, -1, 0], [1, 0, 0]],
    focal: 550, optical_center: [640, 300], size: [1280, 900], mask: [0, 0, 0, 0] };
  const patch = [[-2.48, 0], [-2.46, .05]];
  const state = { position_x_m: -5, position_z_m: 0, capture_s: 0, fuel: patch, camera };
  map.observe(state);
  map.observe({ ...state, capture_s: 1, fuel: [] });
  map.observe({ ...state, capture_s: 1.2, fuel: [] });
  assert.deepEqual(map.points, patch);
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

test('a clear trench stages behind a pile and pushes straight home', () => {
  const planner = new LiveCycles(4.3);
  const fuel = Array.from({ length: 20 }, (_, i) => [-2.82 + .16 * (i % 5), 3.14 + .16 * Math.floor(i / 5)]);
  const state = time => observation(time, { phase: 'shift1', clock_s: 122, inside_blue_zone: false, fuel,
    hub_lights: { blue: false, red: true }, yaw_rad: Math.PI, trench_open: true });
  const replay = control({ vx: 1.8, intake: true });
  const approach = planner.choose(robotAt(-2.56, 3.37, Math.PI), state(0), replay);
  assert.equal(approach.kind, 'push_fuel_through_trench');
  assert.ok(approach.command.vx > 0);
  const stage = approach.target;
  const push = planner.choose(robotAt(stage.x, stage.z, Math.PI), state(1), replay);
  assert.equal(push.kind, 'push_fuel_through_trench');
  assert.ok(push.command.vx < -2);
  assert.equal(push.command.vz, 0);
  assert.equal(push.command.omega, 0);
  assert.equal(push.command.intake, false);
  assert.equal(push.command.pass, false);
});

test('a dense pile on a bump never becomes a push route', () => {
  const planner = new LiveCycles(4.3);
  const fuel = Array.from({ length: 30 }, (_, i) => [-2.82 + .14 * (i % 6), 1.22 + .14 * Math.floor(i / 6)]);
  const state = observation(0, { phase: 'shift1', clock_s: 122, inside_blue_zone: false, fuel,
    hub_lights: { blue: false, red: true }, yaw_rad: Math.PI, trench_open: true });
  const plan = planner.choose(robotAt(-2.56, 1.52, Math.PI), state, control({ vx: 1.8, intake: true }));
  assert.equal(plan.kind, 'feed_stockpile');
  assert.equal(plan.command.intake, true);
});

test('an off-shift follows the pass lane, then holds a load for the opening volley', () => {
  const planner = new LiveCycles(4.3);
  const replay = control({ vx: -.9, intake: true });
  const off = { phase: 'shift1', inside_blue_zone: false, hub_lights: { blue: false, red: true }, hopper_fill: .68 };
  const feeding = planner.choose(robotAt(-.75, 1.72), observation(0, { ...off, clock_s: 123 }), replay);
  assert.equal(feeding.kind, 'feed_stockpile');
  assert.equal(feeding.command.pass, true);
  const feedingReplay = control({ vx: -.9, intake: true, pass: true });
  const packing = planner.choose(robotAt(-1.50, 1.52),
    observation(17, { ...off, clock_s: 108, clock_age_s: .1 }), feedingReplay);
  assert.equal(packing.kind, 'pack_hopper');
  assert.equal(packing.command.pass, false);
  const returning = planner.choose(robotAt(-2.36, 1.52), observation(20, { ...off, clock_s: 106 }), replay);
  assert.equal(returning.kind, 'return_with_reserve');
  assert.ok(returning.command.vx < 0);
  assert.equal(returning.command.pass, false);
  const home = robotAt(-5.55, 1.52);
  const hold = planner.choose(home, observation(20.8, { ...off, clock_s: 106, inside_blue_zone: true,
    hub_lights: { blue: false, red: null } }), replay);
  assert.equal(hold.kind, 'hold_reserve');
  assert.equal(hold.command.shoot, false);
  const scoring = planner.choose(home, observation(21, { clock_s: 105, hopper_fill: .68 }), replay);
  assert.equal(scoring.kind, 'score_reserved_load');
  assert.equal(scoring.command.shoot, true);
  assert.equal(scoring.command.intake, false);
});

test('a dense intake-width run wins over a smaller pile closer to the robot', () => {
  const planner = new LiveCycles(4.3);
  const large = Array.from({ length: 30 }, (_, i) => [-5.68 + .12 * (i % 5), -.64 + .15 * Math.floor(i / 5)]);
  const small = Array.from({ length: 8 }, (_, i) => [-6.95 + .13 * (i % 4), -2.12 + .14 * Math.floor(i / 4)]);
  const fuel = [...large, ...small];
  const bot = robotAt(-5.5, -2.32);
  const input = observation(0, { position_x_m: bot.pos.x, position_z_m: bot.pos.z, hopper_fill: .1, fuel });
  planner.fuel.observe(input);
  const replay = { ...control({ vx: -1.0, intake: true }), solo_plan: { route_error_m: 1.2 } };
  const plan = planner.choose(bot, input, replay);
  assert.equal(plan.kind, 'sweep_visible_fuel');
  assert.ok(plan.expected_fuel >= 26);
  assert.ok(plan.target.z > 0);
});

test('the expert route drops its final waypoint after the hopper empties', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-live-route.json', import.meta.url));
  const pilot = new ExpertCycles({ route });
  pilot.adaptiveRefill.mode = 'second';
  pilot.adaptiveRefill.arrival = 153.68;
  const robot = robotAt(-5.166, 1.531);
  const fuel = [[-5.10, .54], [-5.18, .51], [-5.26, .42], [-5.33, .34], [-5.44, .29]];
  const state = t => observation(t, { phase: 'endgame', clock_s: 8, observed_hopper_fill: 0,
    position_x_m: robot.pos.x, position_z_m: robot.pos.z, drive_frame: 'robot', fuel });
  const routeCommand = control({ vx: -.38, shoot: true });
  pilot.live.fuel.observe(state(155.17));
  assert.equal(pilot.pickupOverride(robot, routeCommand.executed, state(155.17), routeCommand), null);
  const pickup = pilot.pickupOverride(robot, routeCommand.executed, state(155.91), routeCommand);
  assert.equal(pickup.solo_plan.kind, 'sweep_home_fuel');
  assert.ok(Math.abs(pickup.gamepad.right) > .18);
  assert.equal(pickup.gamepad.intake, true);
});
