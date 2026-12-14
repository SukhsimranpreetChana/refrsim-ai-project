import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLUE, BUMP, HUB } from '../../js/constants.js';
import { startPose } from '../../js/auto.js';
import { Field } from '../../js/field.js';
import { towerRect } from '../../js/nav.js';
import { BUMPER_T, ROBOTS } from '../../js/robotConfigs.js';
import { fieldNavigation, keyboardCommand, ShotTrigger } from './frsim-controls.mjs';
import { DrivePlanner, HopperSpikes } from './frsim-drive-planner.mjs';
import { delayedTrip, ExpertCycles, expertPose, loadExpertRoute } from './frsim-expert-cycles.mjs';

test('a hopper reading far above the last seconds is held until it lasts 0.3 s', () => {
  const spikes = new HopperSpikes();
  const at = (time, fill) => spikes.filter({ hopper_fill: fill }, time);
  assert.equal(at(0, .05).hopper_fill, .05);
  assert.equal(at(1 / 6, .06).hopper_fill, .06);
  // One false 0.7 among low readings: the last believable reading stands in.
  const spike = at(2 / 6, .7);
  assert.equal(spike.hopper_fill, .06);
  assert.equal(spike.hopper_spike, .7);
  assert.equal(at(3 / 6, .04).hopper_fill, .04);
  // A real load rises a little each frame and is never held.
  let time = 3 / 6;
  for (let fill = .1; fill <= .6; fill += .09) assert.equal(at(time += 1 / 6, fill).hopper_fill, fill);
  // A loaded hopper that read 0 for a while is believed when its load shows again.
  at(time += 1 / 6, 0);
  at(time += 1 / 6, 0);
  assert.equal(at(time += 1 / 6, .6).hopper_fill, .6);
  // A high reading that lasts is a load after all.
  const lasting = new HopperSpikes();
  lasting.filter({ hopper_fill: .05 }, 0);
  assert.equal(lasting.filter({ hopper_fill: .8 }, .17).hopper_fill, .05);
  assert.equal(lasting.filter({ hopper_fill: .8 }, .33).hopper_fill, .05);
  assert.equal(lasting.filter({ hopper_fill: .8 }, .50).hopper_fill, .8);
  assert.equal(lasting.held, 2);
  assert.equal(lasting.filter({ hopper_fill: null }, .67).hopper_fill, null);
  assert.ok(new ExpertCycles({ params: { hopper_spikes: true } }).guard.spikes instanceof HopperSpikes);
  assert.equal(new ExpertCycles().guard.spikes, null);
});
import { SoloPlanner, scoringWindow } from './frsim-solo-planner.mjs';

const cfg = ROBOTS['4414'];
const robotAt = (x, z) => ({ pos: { x, z }, yaw: 0, cfg, alliance: BLUE });
const idle = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
const vision = forward => ({
  camera: { basis: [null, null, forward] }, yaw_rad: 0, hopper_fill: .18,
  velocity_mps: [0, 0], hub_lights: { blue: true }, inside_blue_zone: false,
});

const triggerInput = overrides => ({ phase: 'shift1', clock_s: 120, clock_age_s: 0, capture_s: 10,
  hub_lights: { blue: false, red: true }, inside_blue_zone: false, yaw_rad: Math.PI, omega_rad_s: 0,
  velocity_mps: [0, 0], trip_intake_s: 9, ...overrides });
const triggerControl = (executed = {}, plan = 'expert_cycle') => ({ keys: ['analog'], reasons: [],
  executed: { ...idle, intake: true, ...executed }, gamepad: { forward: 0, right: 0, turn: 0, score: false },
  solo_plan: { kind: plan } });

test('always_shoot passes a dark-shift load home and keeps the last one for the lit window', () => {
  const trigger = new ShotTrigger();
  // A light hopper keeps collecting: passing it now would leave nothing to bring home.
  const light = trigger.apply(robotAt(-1.2, 1.8), triggerInput({ trip_intake_s: 2 }), triggerControl());
  assert.equal(light.gamepad.score, false);
  // 9 s of intake (~60 FUEL), 15 s before the HUB lights, out in the neutral zone: the load flies home.
  const loaded = trigger.apply(robotAt(-1.2, 1.8), triggerInput({}), triggerControl());
  assert.equal(loaded.executed.pass, true);
  assert.equal(loaded.gamepad.score, true);
  assert.ok(loaded.reasons.includes('trigger_pass'));
  // It keeps passing as the load drains, and stops once it is nearly gone.
  assert.equal(trigger.apply(robotAt(-1.2, 1.8), triggerInput({ trip_intake_s: 4 }), triggerControl()).executed.pass, true);
  assert.equal(trigger.apply(robotAt(-1.2, 1.8), triggerInput({ trip_intake_s: 1 }), triggerControl()).gamepad.score, false);
  // 4 s before the HUB lights, or on a plan bringing a reserve home, the load stays aboard.
  const late = new ShotTrigger().apply(robotAt(-1.2, 1.8), triggerInput({ clock_s: 109 }), triggerControl());
  assert.equal(late.gamepad.score, false);
  const reserve = new ShotTrigger().apply(robotAt(-1.2, 1.8), triggerInput({}), triggerControl({}, 'return_with_reserve'));
  assert.equal(reserve.gamepad.score, false);
});

test('always_shoot holds the trigger inside a lit zone, and pre-spins only when asked', () => {
  const lit = triggerInput({ phase: 'shift2', clock_s: 95, hub_lights: { blue: true, red: false }, inside_blue_zone: true });
  const held = new ShotTrigger().apply(robotAt(-6.2, 1.5), { ...lit, velocity_mps: [0, 2.5] }, triggerControl({ vz: 2.5 }));
  assert.equal(held.executed.shoot, true, 'held while driving through the zone too');
  assert.ok(held.reasons.includes('trigger_hold'));
  // Dark, home, 2 s before the HUB lights.
  const soon = triggerInput({ clock_s: 107, inside_blue_zone: true });
  assert.equal(new ShotTrigger().apply(robotAt(-6.2, 1.5), soon, triggerControl()).gamepad.score, false);
  const prespun = new ShotTrigger({ prespin: 2.2 }).apply(robotAt(-6.2, 1.5), soon, triggerControl());
  assert.ok(prespun.reasons.includes('trigger_prespin'));
  // Dark, home, 10 s before: a shot would only drop through the dark HUB.
  const early = new ShotTrigger({ prespin: 2.2 }).apply(robotAt(-6.2, 1.5), triggerInput({ clock_s: 115,
    inside_blue_zone: true }), triggerControl());
  assert.equal(early.gamepad.score, false);
});

test('always_shoot releases under a TRENCH arm, when leaving the zone, far out and in AUTO', () => {
  const trigger = new ShotTrigger();
  const trench = trigger.apply(robotAt(Field.hubCenter(BLUE).x, 3.4), triggerInput({}), triggerControl());
  assert.equal(trench.gamepad.score, false);
  const leaving = trigger.apply(robotAt(-4.6, 1.5), triggerInput({ phase: 'shift2', clock_s: 95,
    hub_lights: { blue: true, red: false }, inside_blue_zone: true, velocity_mps: [3, 0] }),
  triggerControl({ vx: 3 }));
  assert.equal(leaving.gamepad.score, false);
  const far = trigger.apply(robotAt(3.0, 1.5), triggerInput({}), triggerControl());
  assert.equal(far.gamepad.score, false);
  const auto = trigger.apply(robotAt(-6.2, 1.5), triggerInput({ phase: 'auto', clock_s: 10,
    hub_lights: { blue: true, red: true }, inside_blue_zone: true }), triggerControl());
  assert.equal(auto.gamepad.score, false);
});

test('always_shoot never drops a shot or pass a plan asked for', () => {
  const asked = new ShotTrigger().apply(robotAt(3.0, 1.5), triggerInput({}), triggerControl({ pass: true }));
  assert.equal(asked.executed.pass, true, 'the plan\'s own pass stands, even where the trigger would not add one');
  assert.deepEqual(asked.reasons, []);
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

test('stockpiling uses Space only from a clear, inactive feed lane', () => {
  const shot = { ...idle, pass: true };
  const from = robotAt(-1.9, 1.7);
  const view = { ...vision([1, -.5, 0]), phase: 'shift1', hub_lights: { blue: false, red: true } };
  assert.equal(keyboardCommand(from, shot, view).executed.pass, false);
  const feed = keyboardCommand(from, shot, view, { feed: true });
  assert.deepEqual(feed.keys, ['space']);
  assert.equal(feed.executed.pass, true);
  assert.equal(feed.executed.shoot, false);
  const closedLane = [
    { ...view, hub_lights: { blue: null, red: true } },
    { ...view, hub_lights: { blue: true, red: false } },
    { ...view, inside_blue_zone: true },
    { ...view, phase: 'transition' },
  ];
  for (const state of closedLane) {
    assert.equal(keyboardCommand(from, shot, state, { feed: true }).executed.pass, false);
  }
  assert.equal(keyboardCommand(robotAt(-2.1, 0), shot, view, { feed: true }).executed.pass, false);
  assert.equal(keyboardCommand(robotAt(.66, .27), shot, view, { feed: true }).executed.pass, false);
  const towardCenter = { ...view, velocity_mps: [0, -2.4] };
  assert.equal(keyboardCommand(from, shot, towardCenter, { feed: true }).executed.pass, false);
  const crossing = { ...view, velocity_mps: [-3.9, 0] };
  assert.equal(keyboardCommand(robotAt(-2.65, 1.52), shot, crossing, { feed: true }).executed.pass, false);
  const turning = { ...shot, omega: -4.52 };
  assert.equal(keyboardCommand(robotAt(.97, -2.57), turning, view, { feed: true }).executed.pass, false);
});

const gate = Field.hubCenter(BLUE).x;
const trenchZ = 3.38;
const observation = (time, fill, x, z, extra) => ({
  ...vision([1, -.5, 0]), capture_s: time, hopper_fill: fill, position_x_m: x, position_z_m: z,
  phase: 'shift2', clock_s: 90, scores: { blue: 10 }, score_age_s: 0, fuel: [], ...extra,
});

test('the expert route commands continuous progress from its supported start', () => {
  const planner = new ExpertCycles();
  const position = expertPose(0);
  const robot = { ...robotAt(position.x, position.z), yaw: position.yaw };
  const decideAt = time => planner.command(robot, idle, planner.observe(observation(time, .07,
    position.x, position.z, { phase: 'auto', clock_s: 20, yaw_rad: position.yaw, inside_blue_zone: true })));
  assert.equal(decideAt(0).solo_plan.target.z, position.z);
  const second = decideAt(.20);
  assert.equal(second.solo_plan.kind, 'expert_cycle');
  assert.equal(second.solo_plan.reference_time_s, .20);
  assert.ok(second.gamepad.forward > 0);
  assert.ok(Math.abs(second.gamepad.turn) <= 1);
});

test('a custom expert route selects its own path and settled End Game volley', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-700-route.json', import.meta.url));
  const planner = new ExpertCycles({ route });
  const start = expertPose(0, route);
  const opening = observation(0, .08, start.x, start.z, { phase: 'auto', clock_s: 20, inside_blue_zone: true });
  planner.command(robotAt(start.x, start.z), idle, planner.observe(opening));

  const pose = expertPose(142, route);
  assert.notDeepEqual(pose, expertPose(142));
  const late = observation(142, .48, pose.x, pose.z, { phase: 'endgame', clock_s: 21, inside_blue_zone: true });
  const volley = planner.command(robotAt(pose.x, pose.z), idle, planner.observe(late));
  assert.equal(volley.solo_plan.kind, 'settled_refill_volley');
  assert.deepEqual(volley.gamepad, { right: 0, forward: 0, turn: 0, intake: false, score: true, outtake: false });
});

test('the refill route moves its pickup toward visible FUEL and rejoins after the sweep', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-refill-route.json', import.meta.url));
  const planner = new ExpertCycles({ route });
  const scan = route.refill_scans[0];
  const center = expertPose(scan.center, route);
  const fuel = Array.from({ length: 24 }, (_, index) => [center.x + scan.range, -.9 + .08 * index]);
  const pose = planner.refillPose({ phase: 'endgame', fuel }, scan.at);
  assert.equal(pose(scan.center).x, center.x + scan.range);
  assert.deepEqual(pose(scan.from - .1), expertPose(scan.from - .1, route));
  assert.deepEqual(pose(scan.to + .1), expertPose(scan.to + .1, route));
  assert.equal(planner.refillPose({ phase: 'endgame', fuel: [] }, scan.from)(scan.center).x, pose(scan.center).x);
});

test('the adaptive refill follows a visible FUEL strip before settling inside the zone', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-747-route.json', import.meta.url));
  const { adaptiveRefill } = new ExpertCycles({ route });
  const reference = time => expertPose(time, route);
  const input = { phase: 'endgame', position_x_m: -2.4, position_z_m: 2.6,
    yaw_rad: 0, observed_hopper_fill: .08, fuel: [], inside_blue_zone: false };
  assert.equal(adaptiveRefill.pose(input, 136.65, reference), reference);

  input.fuel = Array.from({ length: 56 }, (_, index) => [1.32 + .1 * (index % 4), 1.68 - .24 * (index >> 2)]);
  const pickup = adaptiveRefill.pose(input, 136.65, reference);
  assert.ok(pickup(138.3).x > .55);
  assert.ok(pickup(141.9).x <= -5.05);
  assert.equal(adaptiveRefill.settled(139, false), false);
  assert.equal(adaptiveRefill.settled(142, false), true);
});

test('a route scoring pause preserves drive and intake and releases the score trigger', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-755-route.json', import.meta.url));
  const start = expertPose(0, route);
  const position = expertPose(121, route);
  const late = observation(121, .52, position.x, position.z, { phase: 'shift4', clock_s: 42,
    yaw_rad: position.yaw, inside_blue_zone: true });
  const run = candidate => {
    const planner = new ExpertCycles({ route: candidate });
    planner.command(robotAt(start.x, start.z), idle, planner.observe(observation(0, .08, start.x, start.z,
      { phase: 'auto', clock_s: 20, inside_blue_zone: true })));
    return planner.command({ ...robotAt(position.x, position.z), yaw: position.yaw }, idle, planner.observe(late));
  };
  const normal = run({ ...route, scoring_pauses_s: [] });
  const paused = run(route);
  assert.equal(normal.executed.shoot, true);
  assert.deepEqual(paused.executed, { ...normal.executed, shoot: false });
  assert.equal(paused.gamepad.score, false);
  assert.equal(paused.gamepad.intake, true);
});

test('a guarded expert pass accounts for motion toward the center of the field', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-frontier-route.json', import.meta.url));
  const planner = new ExpertCycles({ route });
  const start = expertPose(0, route);
  planner.command(robotAt(start.x, start.z), idle, planner.observe(observation(0, .08, start.x, start.z,
    { phase: 'auto', clock_s: 20, inside_blue_zone: true })));
  const pose = expertPose(42, route);
  const robot = { ...robotAt(pose.x, pose.z), yaw: pose.yaw };
  const passing = { phase: 'shift1', clock_s: 121, yaw_rad: pose.yaw,
    hub_lights: { blue: false, red: true }, inside_blue_zone: false };
  const clear = planner.observe(observation(42, .45, pose.x, pose.z, passing));
  assert.equal(planner.command(robot, idle, clear).executed.pass, true);
  const turningIn = planner.observe(observation(42, .45, pose.x, pose.z, { ...passing, velocity_mps: [0, 3.4] }));
  assert.equal(planner.command(robot, idle, turningIn).executed.pass, false);
});

test('a timed route guard releases the pass trigger during the midfield crossing', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-staged-route.json', import.meta.url));
  const plan = (candidate, time) => {
    const planner = new ExpertCycles({ route: candidate });
    const start = expertPose(0, candidate);
    planner.command(robotAt(start.x, start.z), idle, planner.observe(observation(0, .08, start.x, start.z,
      { phase: 'auto', clock_s: 20, inside_blue_zone: true })));
    const pose = expertPose(time, candidate);
    const robot = { ...robotAt(pose.x, pose.z), yaw: pose.yaw };
    const passing = observation(time, .46, pose.x, pose.z, { phase: 'shift1', clock_s: 163 - time,
      yaw_rad: pose.yaw, hub_lights: { blue: false, red: true }, inside_blue_zone: false });
    return planner.command(robot, idle, planner.observe(passing));
  };
  const crossing = plan(route, 39);
  assert.equal(plan({ ...route, guarded_feed_windows_s: undefined }, 39).gamepad.score, true);
  assert.equal(crossing.gamepad.score, false);
  assert.equal(crossing.gamepad.intake, true);
  assert.equal(plan(route, 42).gamepad.score, true);
  assert.equal(plan(route, 52).gamepad.score, true);
});

test('a missing hopper reading at the expert start holds position until clearance is confirmed', () => {
  const planner = new ExpertCycles();
  const start = expertPose(0);
  const robot = { ...robotAt(start.x, start.z), yaw: start.yaw };
  const decideAt = (time, fill) => planner.command(robot, idle, planner.observe(observation(time, fill,
    start.x, start.z, { phase: 'auto', clock_s: 20, yaw_rad: start.yaw, inside_blue_zone: true })));
  for (const time of [0, .17]) {
    const hold = decideAt(time, null);
    assert.ok(hold.reasons.includes('expert_wait_preload_read'));
    assert.deepEqual(hold.gamepad, { right: 0, forward: 0, turn: 0, intake: false, score: false, outtake: false });
  }
  const clear = decideAt(.34, .08);
  assert.equal(clear.solo_plan.kind, 'expert_cycle');
  assert.ok(clear.gamepad.forward > 0);
});

test('the expert start hold expires and yields immediately to the loaded trench response', () => {
  const start = expertPose(0);
  const robot = robotAt(start.x, start.z);
  for (const [time, fill] of [[.67, null], [.17, .52]]) {
    const planner = new ExpertCycles();
    const state = (at, load) => planner.observe(observation(at, load, start.x, start.z,
      { phase: 'auto', clock_s: 20, inside_blue_zone: true }));
    planner.command(robot, idle, state(0, null));
    const blocked = planner.command(robot, idle, state(time, fill));
    assert.ok(blocked.reasons.includes('expert_loaded_trench'));
    assert.ok(!blocked.reasons.includes('expert_wait_preload_read'));
  }
});

test('the expert controller releases the score trigger before the late AUTO exit', () => {
  const planner = new ExpertCycles();
  const start = expertPose(0);
  const initial = { phase: 'auto', clock_s: 20, yaw_rad: start.yaw, inside_blue_zone: true };
  planner.command({ ...robotAt(start.x, start.z), yaw: start.yaw }, idle,
    planner.observe(observation(0, .08, start.x, start.z, initial)));

  const pose = expertPose(19);
  const live = planner.observe(observation(19, .08, pose.x, pose.z,
    { ...initial, clock_s: 1, yaw_rad: pose.yaw }));
  const control = planner.command({ ...robotAt(pose.x, pose.z), yaw: pose.yaw }, idle, live);

  assert.equal(control.solo_plan.kind, 'expert_cycle');
  assert.equal(control.gamepad.score, false);
});

test('the expert route falls back at the opposite trench start', () => {
  const planner = new ExpertCycles();
  const start = expertPose(0);
  const robot = robotAt(start.x, -start.z);
  const state = planner.observe(observation(0, .08, robot.pos.x, robot.pos.z, { phase: 'auto', clock_s: 20 }));
  const result = planner.command(robot, idle, state);
  assert.ok(result.reasons.includes('expert_start_mismatch'));
  assert.notEqual(result.solo_plan?.kind, 'expert_cycle');
});

test('the 800 route engages from the menu’s stock Right Trench spawn', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-800-route.json', import.meta.url));
  const planner = new ExpertCycles({ route });
  const { x, z, yaw } = startPose('rightTrench', { halfL: cfg.frame.length / 2 + BUMPER_T }, BLUE);
  const robot = { ...robotAt(x, z), yaw };
  const state = planner.observe(observation(0, .08, x, z, {
    phase: 'auto', clock_s: 20, yaw_rad: yaw, inside_blue_zone: true,
  }));
  const result = planner.command(robot, idle, state);
  assert.equal(result.solo_plan?.kind, 'expert_cycle');
  assert.ok(result.gamepad.forward > 0);
});

test('the expert route accepts Right Trench position variation and early diagonal motion', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-800-route.json', import.meta.url));
  for (const [x, z, clock] of [[-5.26, 3.15, 20], [-2.18, 2.55, 19], [-1.03, 1.90, 18]]) {
    const planner = new ExpertCycles({ route });
    const yaw = .27;
    const robot = { ...robotAt(x, z), yaw };
    const state = planner.observe(observation(0, .08, x, z, { phase: 'auto', clock_s: clock, yaw_rad: yaw }));
    const result = planner.command(robot, idle, state);
    assert.ok(['expert_cycle', 'expert_rejoin'].includes(result.solo_plan?.kind));
  }
});

test('FRSim’s diagonal route takes either trench from the observed start pose', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-diagonal-route.json', import.meta.url));
  for (const [x, z] of [[-3.512, -3.50], [-4.29, -3.26], [-4.62, 3.43], [-3.82, 3.32]]) {
    const planner = new ExpertCycles({ route });
    const side = Math.sign(z);
    const launch = planner.observe(observation(0, 0, x, z, { phase: 'auto', clock_s: 20, yaw_rad: null }));
    const result = planner.command(robotAt(x, z), idle, launch);
    assert.equal(result.solo_plan?.kind, 'expert_cycle');
    assert.ok(result.reasons.includes('expert_trench_exit'));
    assert.ok(result.executed.vx > 1.5);
    assert.equal(result.gamepad.turn, 0);
    assert.equal(result.gamepad.intake, false);
    assert.equal(result.gamepad.score, false);
    assert.equal(Math.sign(result.solo_plan.target.z), side);

    const mid = robotAt(-1.23, side * 2.52);
    const observed = planner.observe(observation(1.3, 0, mid.pos.x, mid.pos.z,
      { phase: 'auto', clock_s: 19, clock_age_s: .30, yaw_rad: side * .27 }));
    const sweep = planner.command({ ...mid, yaw: side * .27 }, idle, observed);
    assert.equal(sweep.solo_plan?.kind, 'expert_cycle');
    assert.ok(sweep.executed.vz * side < 0);
    assert.deepEqual(planner.poseAt(60), expertPose(60, route));
  }
});

test('FRSim’s diagonal launch preserves trench clearance for a loaded robot', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-diagonal-route.json', import.meta.url));
  const planner = new ExpertCycles({ route });
  const robot = robotAt(-3.51, -3.50);
  const input = planner.observe(observation(0, .62, robot.pos.x, robot.pos.z,
    { phase: 'auto', clock_s: 20, high_hopper_fuel: true }));
  const control = planner.command(robot, idle, input);
  assert.ok(control.reasons.includes('expert_loaded_trench'));
  assert.ok(!control.reasons.includes('expert_trench_exit'));
});

test('the diagonal route waits until it has cleared the trench before feeding', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-diagonal-route.json', import.meta.url));
  const planner = new ExpertCycles({ route });
  const start = expertPose(0, route);
  planner.command(robotAt(start.x, start.z), idle, planner.observe(observation(0, .08, start.x, start.z,
    { phase: 'auto', clock_s: 20 })));
  const decideAt = (time, x, z) => planner.command(robotAt(x, z), idle, planner.observe(observation(time, .38, x, z,
    { phase: 'shift1', clock_s: 163 - time, inside_blue_zone: false, hub_lights: { blue: false, red: true } })));
  assert.equal(decideAt(36.25, -2.47, 3.41).gamepad.score, false);
  const beyond = expertPose(37.08, route);
  assert.equal(decideAt(37.08, beyond.x, beyond.z).gamepad.score, true);
});

test('an expert feed corridor uses the right trigger only in the observed inactive window', () => {
  const planner = new ExpertCycles();
  const start = expertPose(0);
  const initial = planner.observe(observation(-38, .08, start.x, start.z, { phase: 'auto', clock_s: 20 }));
  planner.command(robotAt(start.x, start.z), idle, initial);
  const position = expertPose(38);
  const robot = { ...robotAt(position.x, position.z), yaw: position.yaw };
  const feed = observation(0, .5, position.x, position.z, {
    phase: 'shift1', clock_s: 125, yaw_rad: position.yaw, inside_blue_zone: false,
    hub_lights: { blue: false, red: true },
  });
  const sending = planner.command(robot, idle, planner.observe(feed));
  assert.equal(sending.gamepad.score, true);
  assert.equal(sending.executed.pass, true);
  const active = { ...feed, hub_lights: { blue: true, red: false } };
  const waiting = planner.command(robot, idle, planner.observe(active));
  assert.equal(waiting.gamepad.score, false);
  assert.equal(waiting.executed.pass, false);
});

test('a false low hopper read cannot send a carrying robot into the trench', () => {
  const planner = new DrivePlanner();
  const x = gate + 1.65;
  let state = planner.observe(observation(0, .06, x, trenchZ, { high_hopper_fuel: true }));
  assert.equal(state.carrying_fuel, true);
  for (let i = 1; i <= 8; i++) state = planner.observe(observation(i / 6, .06, x, trenchZ));
  assert.equal(state.trench_open, false);
  assert.ok(state.hopper_fill > .4);
  const result = planner.command(robotAt(x, trenchZ), { ...idle, vx: -2.5, intake: true }, state);
  assert.equal(result.route.type, 'bump');
  assert.ok(result.route.lane_z_m < 2);
  assert.ok(result.executed.vz < -.4);
  const occluded = planner.observe(observation(3, .06, x, trenchZ));
  assert.equal(occluded.hopper_fill, .06);
  assert.equal(occluded.trench_open, false);
});

test('when the net is too tall inside the trench, drive straight back to the entry side', () => {
  const planner = new DrivePlanner();
  const command = { ...idle, vx: -2.5, omega: 2, intake: true };
  const approach = observation(0, .10, gate + 1.42, trenchZ);
  for (let i = 0; i <= 3; i++) {
    const state = planner.observe({ ...approach, capture_s: i / 6 });
    planner.command(robotAt(approach.position_x_m, trenchZ), command, state);
  }
  const state = planner.observe(observation(.67, .70, gate - .15, trenchZ));
  const result = planner.command(robotAt(gate - .15, trenchZ), command, state);
  assert.ok(result.reasons.includes('trench_straight_exit'));
  assert.ok(result.executed.vx > 1);
  assert.equal(result.executed.vz, 0);
  assert.equal(result.executed.omega, 0);
  assert.equal(result.executed.intake, false);
});

test('only a confirmed unload or a known light load reopens the trench', () => {
  const planner = new DrivePlanner();
  const robot = robotAt(-6, 1.5);
  const view = (t, fill, blue, scoreAge = 0) => observation(t, fill, -6, 1.5, {
    inside_blue_zone: true, scores: { blue }, score_age_s: scoreAge,
  });
  for (let i = 0; i <= 38; i++) {
    const state = planner.observe(view(i / 6, i < 3 ? .80 : .03, 10 + Math.min(i, 20), i > 20 ? 3 : 0));
    assert.equal(state.trench_open, false);
    assert.equal(planner.command(robot, { ...idle, shoot: true }, state).executed.shoot, true);
  }
  assert.equal(planner.observe(view(39 / 6, .03, 30)).trench_open, true);
  const opening = new DrivePlanner();
  const start = opening.observe(observation(0, .05, gate + 1.6, trenchZ, { phase: 'auto', clock_s: 20 }));
  assert.equal(start.trench_open, true);
  const clear = opening.command(robotAt(start.position_x_m, trenchZ), { ...idle, vx: -2.5 }, start);
  assert.equal(clear.route, null);
  assert.ok(clear.executed.vx < -1);
  assert.equal(opening.observe({ ...start, capture_s: 1 / 6 }).trench_open, true);
});

test('the bounded hopper reading rises no faster than the intake can fill', () => {
  const planner = new DrivePlanner();
  const reads = [0, 0, 0, .55, .81, .85, .85, .85];
  let state;
  reads.forEach((fill, i) => { state = planner.observe(observation(i / 6, fill, -.5, -2)); });
  assert.ok(state.bounded_fill <= .6 * 1.2 + 1e-9);
  assert.ok(state.hopper_fill > .8);
  for (let i = reads.length; i < reads.length + 12; i++) state = planner.observe(observation(i / 6, .85, -.5, -2));
  assert.equal(state.bounded_fill, .85);
  state = planner.observe(observation(4, .10, -.5, -2));
  state = planner.observe(observation(4 + 1 / 6, .10, -.5, -2));
  assert.equal(state.bounded_fill, .10);
});

test('a trip that intaked for seconds keeps the TRENCH shut until a volley works its load off', () => {
  const planner = new DrivePlanner();
  let state;
  // Three seconds intaking past the alliance line while the hopper reads empty, as it often does when full.
  for (let i = 0; i <= 18; i++) {
    state = planner.observe(observation(i / 6, 0, -1, trenchZ));
    planner.command(robotAt(-1, trenchZ), { ...idle, vx: 1, intake: true }, state);
  }
  assert.equal(state.trip_loaded, true);
  assert.ok(state.trip_intake_s >= 2.9);
  assert.equal(state.trench_open, false);
  // Intake inside the zone doesn't add to the trip.
  const inside = planner.observe(observation(3.3, 0, -6, 1.5));
  assert.equal(inside.trip_intake_s, state.trip_intake_s);
  // Home in a lit window: the score climbs while it shoots, then stops climbing.
  let t = 3.5;
  for (let i = 0; i < 30; i++, t += 1 / 6) {
    state = planner.observe(observation(t, 0, -6, 1.5, { inside_blue_zone: true, scores: { blue: 10 + Math.min(i, 12) } }));
    assert.equal(planner.command(robotAt(-6, 1.5), { ...idle, shoot: true }, state).executed.shoot, true);
  }
  assert.equal(state.trip_loaded, false);
  assert.equal(state.trip_intake_s, 0);
});

test('a stalled drive into the side wall can resume along the field', () => {
  const planner = new DrivePlanner();
  const robot = robotAt(-7.45, -3.46);
  const command = { ...idle, vx: -.10, vz: -1.94, intake: true };
  let control;
  for (let i = 0; i <= 5; i++) {
    const state = planner.observe(observation(i / 6, .09, robot.pos.x, robot.pos.z));
    control = planner.command(robot, command, state);
  }
  assert.ok(control.reasons.includes('stalled_drive_escape'));
  assert.ok(control.executed.vx > 1);
  assert.equal(control.executed.vz, 0);
  assert.equal(control.executed.intake, true);
});

test('planning uses the observed HUB and the next scoring window', () => {
  const state = observation(52, .4, -2, 1.5, { phase: 'shift3', clock_s: 75, hub_lights: { blue: false } });
  assert.deepEqual(scoringWindow(state), { open: 20, close: 75 });
  assert.deepEqual(scoringWindow({ ...state, phase: 'shift4', clock_s: 55, hub_lights: { blue: true } }),
    { open: 0, close: 55 });
  assert.equal(scoringWindow({ ...state, hub_lights: { blue: null } }), null);
});

test('the opening uses a clear trench and keeps the intake off under the arm', () => {
  const planner = new DrivePlanner({ solo: true });
  const robot = robotAt(gate - .9, trenchZ);
  const state = planner.observe(observation(0, .10, robot.pos.x, robot.pos.z, { phase: 'auto', clock_s: 20 }));
  const control = planner.command(robot, { ...idle, vx: -.25, omega: 2, intake: true }, state);
  assert.equal(control.solo_plan.kind, 'opening_sweep');
  assert.ok(control.executed.vx > 2.5);
  assert.equal(control.executed.intake, false);
  assert.equal(control.turn, 0);
});

test('a partial AUTO load heads for a bump before the window closes', () => {
  const planner = new SoloPlanner();
  const robot = robotAt(-1.7, trenchZ);
  const state = observation(17, .49, robot.pos.x, robot.pos.z, { phase: 'auto', clock_s: 5 });
  const plan = planner.choose(robot, { ...idle, vx: 2, intake: true }, state);
  assert.equal(plan.kind, 'return_with_load');
  assert.ok(plan.predicted_shots > 0);
  assert.ok(Math.abs(plan.target.z) < 2.0);
  assert.equal(plan.command.shoot, false);
});

test('visible fuel in the alliance zone can be swept while shooting', () => {
  const robot = robotAt(-5.5, -2.0);
  const fuel = Array.from({ length: 10 }, (_, i) => [-6.60 + .022 * i, -2.16 + .024 * i]);
  const state = observation(64, .52, robot.pos.x, robot.pos.z, { inside_blue_zone: true, fuel });
  const plan = new SoloPlanner().choose(robot, idle, state);
  assert.equal(plan.kind, 'sweep_alliance_zone');
  assert.ok(plan.target.x < robot.pos.x);
  assert.equal(plan.command.intake, true);
  assert.equal(plan.command.shoot, true);
});

test('clearing the trench approach starts the AUTO sweep', () => {
  const planner = new DrivePlanner({ feed: true });
  const extra = { phase: 'auto', clock_s: 20 };
  const first = robotAt(gate - .03, -3.5);
  const start = planner.observe(observation(0, 0, first.pos.x, first.pos.z, extra));
  assert.equal(planner.command(first, idle, start).solo_plan.stage, 'cross');
  const clear = robotAt(gate + 1.178, -3.5);
  const next = planner.observe(observation(.83, 0, clear.pos.x, clear.pos.z, extra));
  const control = planner.command(clear, idle, next);
  assert.equal(control.solo_plan.stage, 'line_up');
  assert.ok(control.solo_plan.target.x > clear.pos.x);
  assert.equal(control.executed.intake, true);
});

test('a home scoring sweep cannot commit an outbound crossing', () => {
  const planner = new DrivePlanner({ feed: true });
  const robot = robotAt(-5.65, -3.14);
  const fuel = Array.from({ length: 24 }, (_, i) => [-5.15 + .013 * i, -3.25 + .01 * i]);
  const state = planner.observe(observation(70, .4, robot.pos.x, robot.pos.z, { inside_blue_zone: true, fuel }));
  const control = planner.command(robot, idle, state);
  assert.equal(control.solo_plan.kind, 'sweep_alliance_zone');
  assert.equal(control.route, null);
  assert.equal(control.executed.shoot, true);
  const edge = robotAt(-4.1, -3.1);
  const keep = keyboardCommand(edge, { ...idle, vx: 2.8, shoot: true }, state, { keepHome: true });
  assert.ok(keep.executed.vx <= 0);
});

test('a loaded collector at midfield heads to a clear feed lane', () => {
  const planner = new DrivePlanner({ feed: true });
  const robot = robotAt(-.70, .28);
  const fuel = Array.from({ length: 36 }, (_, i) => [.3 + .04 * i, .19 - .025 * i]);
  const state = planner.observe(observation(42, .78, robot.pos.x, robot.pos.z, {
    fuel, phase: 'shift1', clock_s: 122, hub_lights: { blue: false, red: true },
  }));
  const control = planner.command(robot, { ...idle, vx: -2.8 }, state);
  assert.equal(control.solo_plan.kind, 'feed_stockpile');
  assert.ok(Math.abs(control.solo_plan.target.z) > 1.5);
  assert.ok(control.executed.vz > .65);
  assert.equal(control.executed.pass, false);
  assert.equal(control.route, null);
});

test('a stalled BUMP crossing backs off along the lane', () => {
  const planner = new DrivePlanner({ feed: true });
  const robot = robotAt(gate + .92, (HUB.size + BUMP.width) / 2);
  let control;
  for (let i = 0; i <= 7; i++) {
    const state = planner.observe(observation(i / 6, .90, robot.pos.x, robot.pos.z, { clock_s: 84 }));
    control = planner.command(robot, { ...idle, vx: -2.5, omega: 3 }, state);
    if (i === 0) assert.ok(control.executed.vx < -3);
  }
  assert.ok(control.reasons.includes('bump_backout'));
  assert.ok(control.executed.vx > 1);
  assert.equal(control.executed.vz, 0);
  assert.equal(control.executed.omega, 0);
});

test('a jammed home sweep steers away from the rail while scoring', () => {
  const planner = new DrivePlanner({ feed: true });
  const robot = robotAt(-7.35, -3.18);
  const fuel = Array.from({ length: 18 }, (_, i) => [-7.10 + .064 * i, -3.76 + .002 * i]);
  let control;
  for (let i = 0; i <= 6; i++) {
    const state = planner.observe(observation(60 + i / 6, .28, robot.pos.x, robot.pos.z, {
      inside_blue_zone: true, fuel, velocity_mps: [0, 0],
    }));
    control = planner.command(robot, idle, state);
  }
  assert.ok(control.reasons.includes('stalled_drive_escape'));
  assert.ok(control.executed.vz > .5);
  assert.equal(control.executed.shoot, true);
  assert.equal(control.route, null);
});

test('FUEL under the tower gets an intake pose outside the tower footprint', () => {
  const planner = new SoloPlanner({ feed: true });
  const robot = robotAt(-5.6, .9);
  const tower = towerRect(BLUE);
  const fuel = Array.from({ length: 14 }, (_, i) => [tower.x + .49 + .004 * i, tower.z + .013 * i]);
  const state = observation(75, .07, robot.pos.x, robot.pos.z, {
    phase: 'transition', clock_s: 138, inside_blue_zone: true, fuel,
  });
  const plan = planner.collectHomeSupply(robot, state, fieldNavigation(false), scoringWindow(state));
  assert.equal(plan.kind, 'collect_home_supply');
  assert.ok(plan.target.x > tower.x + tower.hx + .40);
  assert.ok(plan.expected_fuel >= 10);
  assert.equal(plan.command.intake, true);
  assert.equal(plan.command.shoot, true);
});

test('the solo shooter covers launch lead and closing grace from home', () => {
  const planner = new DrivePlanner({ feed: true });
  const robot = robotAt(-5.95, 1.4);
  const view = (time, phase, clock, blue, red, inside = true) => planner.observe(observation(
    time, .69, robot.pos.x, robot.pos.z, { phase, clock_s: clock,
      hub_lights: { blue, red }, inside_blue_zone: inside, clock_age_s: .22 },
  ));

  planner.command(robot, idle, view(80, 'shift2', 81, true, false));
  const after = planner.command(robot, idle, view(80.4, 'shift3', 80, false, true));
  assert.equal(after.executed.shoot, true);
  assert.ok(after.reasons.includes('shot_after_close'));
  const expired = planner.command(robot, idle, view(82.25, 'shift3', 78, false, true));
  assert.equal(expired.executed.shoot, false);

  planner.command(robot, idle, view(104, 'shift3', 57, false, true));
  const lead = planner.command(robot, idle, view(104.8, 'shift3', 56, false, null));
  assert.equal(lead.executed.shoot, true);
  assert.ok(lead.reasons.includes('shot_before_open'));
  const outside = planner.command(robot, { ...idle, shoot: true }, view(104.9, 'shift3', 56, false, null, false));
  assert.equal(outside.executed.shoot, false);
});

test('a false full reading cannot keep an empty scoring volley parked', () => {
  const planner = new DrivePlanner({ feed: true });
  const robot = robotAt(-6.116, -1.187);
  let control;
  for (let i = 0; i <= 28; i++) {
    const state = planner.observe(observation(120 + i / 6, .833, robot.pos.x, robot.pos.z, {
      phase: 'shift4', clock_s: 41, inside_blue_zone: true, high_hopper_fuel: true, scores: { blue: 262, red: 0 },
      velocity_mps: [0, 0],
    }));
    control = planner.command(robot, idle, state);
    if (i === 0) assert.equal(control.solo_plan.kind, 'finish_load');
  }
  assert.equal(control.solo_plan.kind, 'look_for_home_fuel');
  assert.equal(control.executed.shoot, true);
  assert.equal(control.executed.intake, true);
  assert.ok(Math.hypot(control.executed.vx, control.executed.vz) > 1);
  assert.equal(control.route, null);
});

test('the last off-shift pickup goes in the hopper instead of into a pass', () => {
  const planner = new DrivePlanner({ feed: true });
  const robot = robotAt(-.65, 1.73);
  const view = (time, clock) => planner.observe(observation(time, .62, robot.pos.x, robot.pos.z, {
    phase: 'shift3', clock_s: clock, hub_lights: { blue: false, red: true },
  }));
  const early = planner.command(robot, idle, view(95, 68));
  assert.equal(early.executed.pass, true);
  const reserve = planner.command(robot, idle, view(103, 60));
  assert.equal(reserve.solo_plan.kind, 'collect_return_load');
  assert.equal(reserve.executed.pass, false);
  assert.equal(reserve.executed.intake, true);
  const back = planner.command(robot, idle, view(105, 58));
  assert.equal(back.solo_plan.kind, 'return_with_load');
  assert.equal(back.executed.pass, false);
});

test('a second AUTO trip reaches midfield before acting on a large hopper reading', () => {
  const planner = new DrivePlanner({ feed: true });
  const start = robotAt(-7.13, 1.595);
  const before = planner.observe(observation(15.8, .01, start.pos.x, start.pos.z, {
    phase: 'auto', clock_s: 5, inside_blue_zone: true,
  }));
  assert.equal(planner.command(start, idle, before).solo_plan.kind, 'depart_for_transition');
  const ramp = robotAt(-2.887, 1.595);
  const rising = planner.observe(observation(17.82, .815, ramp.pos.x, ramp.pos.z, {
    phase: 'auto', clock_s: 3, high_hopper_fuel: true,
  }));
  const progress = planner.command(ramp, idle, rising);
  assert.equal(progress.solo_plan.kind, 'depart_for_transition');
  assert.ok(progress.executed.vx > 0);
  const field = robotAt(-1.95, 1.65);
  const clear = planner.observe(observation(18.4, .05, field.pos.x, field.pos.z, {
    phase: 'auto', clock_s: 2,
  }));
  assert.equal(planner.command(field, idle, clear).solo_plan.kind, 'pickup_for_transition');
});

test('Shift 4 collects a reachable pile on the way home, then ends the detour', () => {
  const planner = new DrivePlanner({ feed: true });
  const robot = { ...robotAt(1.79, 1.52), yaw: -1.47 };
  const fuel = Array.from({ length: 16 }, (_, i) =>
    [-1.67 - (i % 4) * .16, 2.19 + Math.floor(i / 4) * .16]);
  const observe = (time, fill) => planner.observe(observation(time, fill, robot.pos.x, robot.pos.z, {
    phase: 'shift4', clock_s: 55 - Math.floor(time), fuel,
    camera: { basis: [null, null, [-1, 0, 0]] }, yaw_rad: robot.yaw,
  }));
  const pickup = planner.command(robot, idle, observe(0, .10));
  assert.equal(pickup.solo_plan.kind, 'sweep_on_scoring_return');
  assert.ok(pickup.solo_plan.expected_fuel >= 10);
  assert.ok(pickup.executed.vx < 0);
  assert.equal(pickup.executed.intake, true);
  assert.equal(pickup.executed.shoot, false);

  const returning = planner.command(robot, idle, observe(2.3, .25));
  assert.equal(returning.solo_plan.kind, 'return_with_load');
  assert.ok(returning.solo_plan.target.x < gate);
  assert.equal(returning.executed.shoot, false);
});

test('a depleted hopper can make repeated BUMP refills across Shift 4 and End Game', () => {
  const planner = new DrivePlanner({ feed: true });
  const home = robotAt(-5.15, -1.524);
  const fuel = Array.from({ length: 30 }, (_, i) =>
    [-1.39 + (i % 6) * .12, -1.85 + Math.floor(i / 6) * .13]);
  const decideAt = (time, robot, fill, inside, clock, score = 10) => {
    const state = planner.observe(observation(time, fill, robot.pos.x, robot.pos.z, {
      phase: clock > 30 ? 'shift4' : 'endgame', clock_s: clock, fuel, inside_blue_zone: inside,
      scores: { blue: score },
    }));
    return planner.command(robot, idle, state);
  };
  let departing;
  for (let i = 0; i < 23; i++) {
    departing = decideAt(i / 6, home, .04, true, 37);
    if (departing.solo_plan?.kind === 'depart_for_midfield_refill') break;
  }
  assert.equal(departing.solo_plan.kind, 'depart_for_midfield_refill');
  assert.equal(departing.route.type, 'bump');
  assert.equal(departing.executed.intake, true);
  assert.equal(departing.executed.shoot, false);
  const exit = departing.solo_plan.target;
  const collecting = decideAt(4.5, robotAt(exit.x, exit.z), .04, false, 33);
  assert.equal(collecting.solo_plan.kind, 'collect_midfield_refill');
  assert.ok(collecting.executed.vx > 0);
  const bite = collecting.solo_plan.target;
  const besidePile = { ...robotAt(bite.pickup.x - .75, bite.pickup.z), yaw: Math.PI };
  const turning = decideAt(4.67, besidePile, .04, false, 33);
  assert.equal(turning.solo_plan.kind, 'collect_midfield_refill');
  assert.equal(Math.hypot(turning.executed.vx, turning.executed.vz), 0);
  assert.ok(Math.abs(turning.turn) > .5);
  assert.equal(turning.executed.intake, true);
  const returning = decideAt(5.5, robotAt(bite.x, bite.z), .46, false, 32);
  assert.equal(returning.solo_plan.kind, 'return_midfield_refill');
  assert.equal(returning.executed.shoot, false);
  const scored = decideAt(7, home, .46, true, 30);
  assert.equal(scored.executed.shoot, true);
  let repeat;
  for (let i = 0; i < 30; i++) {
    repeat = decideAt(10 + i / 6, home, .04, true, 27 - Math.floor(i / 6), 38);
    if (repeat.solo_plan?.kind === 'depart_for_midfield_refill') break;
  }
  assert.equal(repeat.solo_plan.kind, 'depart_for_midfield_refill');
  assert.equal(repeat.executed.shoot, false);
});

test('a depleted robot scouts midfield before settling for a sparse home zone', () => {
  const planner = new DrivePlanner({ feed: true });
  const home = robotAt(-5.15, -1.524);
  const clock_s = 24;
  const base = { phase: 'endgame', clock_s, inside_blue_zone: true };
  const decideAt = (time, view) => planner.command(home, idle,
    planner.observe(observation(time, .04, home.pos.x, home.pos.z, { ...base, ...view })));
  const lookingHome = { camera: { basis: [null, null, [-1, -.5, 0]] } };
  let scan;
  for (let i = 0; i <= 12; i++) {
    scan = decideAt(i / 6, lookingHome);
    if (scan.solo_plan?.flip_camera) break;
  }
  assert.equal(scan.solo_plan.kind, 'look_at_midfield');
  assert.equal(scan.executed.shoot, true);
  const fuel = Array.from({ length: 30 }, (_, i) =>
    [-1.39 + (i % 6) * .12, -1.85 + Math.floor(i / 6) * .13]);
  const departure = decideAt(2.0, { fuel });
  assert.equal(departure.solo_plan.kind, 'depart_for_midfield_refill');
  assert.ok(departure.solo_plan.predicted_fuel_scored >= 8);
});

test('an End Game refill requires time to return and a recent HUD score', () => {
  const robot = robotAt(-5.15, -1.524);
  const fuel = Array.from({ length: 28 }, (_, i) =>
    [-1.28 + (i % 7) * .12, -1.82 + Math.floor(i / 7) * .13]);
  for (const [clock_s, score_age_s] of [[5, 0], [20, 5]]) {
    const planner = new DrivePlanner({ feed: true });
    for (let i = 0; i < 24; i++) {
      const state = planner.observe(observation(i / 6, .04, robot.pos.x, robot.pos.z, {
        phase: 'endgame', clock_s, score_age_s, fuel, inside_blue_zone: true,
      }));
      const result = planner.command(robot, idle, state);
      assert.notEqual(result.solo_plan?.kind, 'depart_for_midfield_refill');
    }
  }
});

test('measured turn holds preserve an anchored heading during End Game collection', () => {
  const planner = new DrivePlanner({ feed: true });
  const robot = robotAt(-6, .8);
  const track = {
    phase: 'endgame', clock_s: 19, inside_blue_zone: true, position_source: 'field_tags',
    fuel: Array.from({ length: 16 }, (_, i) => [-6.64 + (i % 4) * .12, 1.95 + Math.floor(i / 4) * .12]),
  };
  planner.observe(observation(0, .08, robot.pos.x, robot.pos.z, {
    ...track, yaw_rad: 0, yaw_source: 'rear_rail', turn_key_s: { j: 1, l: 2 },
  }));
  const hidden = observation(5, .08, robot.pos.x, robot.pos.z, {
    ...track, yaw_rad: null, yaw_source: 'unknown', turn_key_s: { j: 1.25, l: 2.1 },
  });
  const recovered = planner.observe(hidden);
  assert.equal(recovered.yaw_rad, null);
  assert.equal(recovered.pickup_heading.source, 'turn_key_estimate');
  assert.ok(Math.abs(recovered.pickup_heading.yaw_rad - .27) < 1e-9);
  const output = planner.command(robot, idle, recovered);
  assert.ok(Math.abs(output.turn) > .15);
  assert.equal(output.executed.intake, true);
  assert.ok(output.reasons.includes('turn_at_visible_pickup'));

  const exhausted = planner.observe({ ...hidden, capture_s: 6, turn_key_s: { j: 3.1, l: 2.1 } });
  assert.equal(exhausted.pickup_heading, undefined);
  planner.observe({ ...hidden, capture_s: 7, inside_blue_zone: false });
  assert.equal(planner.observe({ ...hidden, capture_s: 8 }).pickup_heading, undefined);
});

test('a plan stuck against a BUMP backs off, squares up and tries again, the other way round second time', () => {
  const planner = new DrivePlanner({ feed: true, analog: true });
  const speed = cfg.drive.maxSpeed;
  const push = () => ({ vx: .9 * speed, vz: 0, omega: 0, intake: true, shoot: false });
  const x = Field.hubCenter(BLUE).x - .75, z = 1.52;
  assert.equal(planner.recoverStall(x, z, 0, 0, push(), false, speed), null, 'moving: nothing to recover');
  assert.equal(planner.recoverStall(-6.0, z, 0, 0, push(), true, speed), null, 'stalled in the open: not a crossing');
  const back = planner.recoverStall(x, z, .3, 1, push(), true, speed);
  assert.equal(back.reason, 'stall_backoff_1');
  assert.ok(back.goal.vx < 0 && back.goal.intake === false, 'backs away from the BUMP');
  assert.ok(back.goal.omega < 0, 'squares up to the BUMP');
  const again = planner.recoverStall(x - .3, z, 0, 1.6, push(), false, speed);
  assert.equal(again.reason, 'stall_reapproach');
  assert.ok(again.goal.vx >= .85 * speed);
  assert.equal(planner.recoverStall(x, z, 0, 3.0, push(), false, speed), null, 'hands back after the run-up');
  const second = planner.recoverStall(x, z, 0, 3.2, push(), true, speed);
  assert.equal(second.reason, 'stall_backoff_2');
  assert.ok(Math.abs(second.goal.omega) > 2, 'turns round to cross the other way');
});

test('a TRENCH entry lines up on the lane and squares up before the opening', () => {
  const planner = new DrivePlanner({ feed: true, analog: true });
  const speed = cfg.drive.maxSpeed;
  const goal = { vx: .8 * speed, vz: 0, omega: 0 };
  const early = planner.funnelIntoTrench(-5.0, 3.1, .2, goal, speed);
  assert.equal(early.reason, 'trench_funnel');
  assert.ok(early.goal.vz > .5, 'slides over to the lane centre');
  assert.ok(early.goal.omega < 0, 'turns square to the TRENCH');
  assert.ok(early.goal.vx < .5 * goal.vx, 'slows while off the lane');
  const lined = planner.funnelIntoTrench(-5.0, 3.38, 0, goal, speed);
  assert.equal(lined.goal.vx, undefined, 'lined up: full speed');
  const entering = planner.funnelIntoTrench(-4.3, 3.2, 0, goal, speed);
  assert.equal(entering.goal.vx, undefined, 'already entering: no braking in the mouth');
  assert.equal(planner.funnelIntoTrench(-5.0, 3.1, 0, { ...goal, vx: -goal.vx }, speed), null, 'driving away');
  assert.equal(planner.funnelIntoTrench(-6.5, 1.0, 0, goal, speed), null, 'nowhere near a TRENCH');
});

test('a delayed second AUTO trip holds home longer and keeps the opening the same length', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-live-route.json', import.meta.url));
  const alternate = route.opposite_trench_opening;
  const hz = route.samples_per_second;
  assert.equal(delayedTrip(alternate, hz, 0), alternate);
  const start = alternate.findIndex((pose, i) => i >= 8 * hz && pose[0] > alternate[i - 1][0] + .10);
  assert.ok(start > 8 * hz && start < 20 * hz);
  const late = delayedTrip(alternate, hz, 2);
  assert.equal(late.length, alternate.length);
  assert.deepEqual(late.slice(0, start), alternate.slice(0, start));
  for (let i = start; i < start + 2 * hz; i++) assert.deepEqual(late[i], alternate[start - 1]);
  assert.deepEqual(late[start + 2 * hz], alternate[start]);
  // From the opposite TRENCH the planner plays the delayed opening.
  const planner = new ExpertCycles({ route, params: { alt_trip_delay_s: 2 } });
  const [x, z] = alternate[0];
  planner.detectStart({ pos: { x, z } }, { phase: 'auto' }, .3);
  assert.equal(planner.startedOnRoute, true);
  assert.deepEqual(planner.route.pose_x_z_yaw[start + hz], alternate[start - 1]);
  assert.deepEqual(planner.route.pose_x_z_yaw[alternate.length], route.pose_x_z_yaw[alternate.length]);
});

test('a re-timed route follows on from the point the robot reaches soonest, within its period', () => {
  const route = loadExpertRoute(new URL('./frsim-4414-live-route.json', import.meta.url));
  const input = { phase: 'shift2', trench_open: true };
  assert.equal(new ExpertCycles({ route }).routeTime(input, 70), 70);
  const planner = new ExpertCycles({ route, params: { route_retime: true } });
  assert.equal(planner.routeTime(input, 70), 70);
  // The robot stands where the route will be a few seconds on: the route's clock moves there.
  const from = expertPose(70, route);
  const later = [71.5, 72, 72.5, 73, 73.5, 74, 74.5].map(at => ({ at, pose: expertPose(at, route) }))
    .sort((a, b) => Math.hypot(b.pose.x - from.x, b.pose.z - from.z) - Math.hypot(a.pose.x - from.x, a.pose.z - from.z))[0];
  const best = planner.retime({ pos: { x: later.pose.x, z: later.pose.z } }, input, 70);
  assert.ok(Math.hypot(best.pose.x - later.pose.x, best.pose.z - later.pose.z) < .35);
  assert.ok(planner.retimeShift > 1);
  assert.equal(planner.routeTime(input, 71), 71 + planner.retimeShift);
  // The shift never carries the route past its period, and ends with it.
  assert.equal(planner.routeTime(input, 82.9), 83);
  assert.equal(planner.routeTime({ phase: 'shift3' }, 84), 84);
  assert.equal(planner.retimeShift, 0);
});
