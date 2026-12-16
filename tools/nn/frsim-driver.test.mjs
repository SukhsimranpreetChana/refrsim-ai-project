import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLUE } from '../../js/constants.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { DRIVER_OBS_DIM, DemoRecorder, DriverPolicy, HEADINGS, HEADS, RouteThroughDriver, SPEEDS, actionFor, clearAhead, driverCommand, driverObservation, fuelViews, passClear, Unstick } from './frsim-driver.mjs';
import { ExpertCycles } from './frsim-expert-cycles.mjs';
import { FuelWorld } from './frsim-fuel-world.mjs';
import { PARAMS } from './frsim-params.mjs';

const cfg = ROBOTS['4414'];
const top = cfg.drive.maxSpeed;
const robotAt = (x, z, yaw = 0) => ({ pos: { x, z }, yaw, cfg, alliance: BLUE });
const total = HEADS.reduce((a, b) => a + b, 0);
const randoms = seed => () => ((seed = (seed * 16807) % 2147483647) / 2147483647);

/** A network of the right shape whose choices are set by the policy biases alone. */
function fixedNet(action = null) {
  const zeros = (rows, cols) => Array.from({ length: rows }, () => new Array(cols).fill(0));
  const b = new Array(total).fill(0);
  let at = 0;
  if (action) HEADS.forEach((size, head) => { b[at + action[head]] = 9; at += size; });
  return { obs_dim: DRIVER_OBS_DIM, heads: [...HEADS], hidden: [{ w: zeros(4, DRIVER_OBS_DIM), b: new Array(4).fill(0) }],
    policy: { w: zeros(total, 4), b }, value: { w: zeros(1, 4), b: [0] } };
}

const frame = extra => ({ camera: null, camera_forward: [1, -.5, 0], yaw_rad: 0, hopper_fill: .1, velocity_mps: [0, 0],
  hub_lights: { blue: true, red: true }, inside_blue_zone: true, capture_s: 30, position_x_m: -6, position_z_m: 1.5,
  phase: 'transition', clock_s: 3, scores: { blue: 50 }, score_age_s: 0, fuel: [], ...extra });

test('the driver sees the world model field-wide and close up, and only what the live robot has', () => {
  const world = new FuelWorld();
  const { far, near } = fuelViews(world, 0, 0);
  const sum = list => list.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum(far) - world.total()) < 1, 'the field view keeps every FUEL');
  assert.ok(sum(near) > 20, 'the staged rows lie around the middle of the field');
  const obs = driverObservation({ phase: 'shift2', t: 70, lights: { blue: true, red: false }, x: -6, z: 1.5, yaw: 0,
    vx: 1, vz: 0, inside: true, trenchOpen: false, fill: .4, high: false, intakeRecent: 5, scoreRecent: 12, world });
  assert.equal(obs.length, DRIVER_OBS_DIM);
  assert.ok(obs.every(Number.isFinite));
  assert.equal(obs[3], 1, 'shift 2 is the fourth period');
  assert.ok(driverObservation({ phase: 'auto', t: null, x: 0, z: 0 }).every(Number.isFinite), 'a frame with gaps still reads');
});

test('a command survives the trip through the driver choices', () => {
  const sent = { vx: .58 * top, vz: -.25 * top, omega: .5, shoot: true };
  const action = actionFor({ executed: sent, solo_plan: { kind: 'expert_cycle', command: { omega: 2.75 } } }, 0, top);
  assert.deepEqual(action, [SPEEDS.indexOf(.58), SPEEDS.indexOf(-.25), 2, 1],
    'the heading is the one the route is turning to, not the ramped-up turn it has sent so far');
  const back = driverCommand(robotAt(-6, 1.5), { yaw_rad: 0 }, action, top);
  assert.ok(Math.abs(back.vx - sent.vx) < .01 && Math.abs(back.vz - sent.vz) < .01);
  assert.ok(back.omega > 2, 'it turns at once');
  assert.equal(back.shoot, true);
  const full = driverCommand(robotAt(-6, 1.5), { yaw_rad: 0 }, [12, 12, 0, 0], top);
  assert.ok(Math.hypot(full.vx, full.vz) <= top + 1e-9, 'a full diagonal stays within the robot\'s top speed');
  assert.equal(actionFor({ executed: { vx: 0, vz: 0, omega: 0 } }, -.2, top)[2], HEADINGS - 1, 'headings wrap round');
});

test('the driver may slide along a wall but not into one, and passes only where a pass gets home', () => {
  const still = { vx: 0, vz: 0, omega: 0 };
  assert.equal(clearAhead(robotAt(-6, 3.5), {}, { vx: 2, vz: 0 }), true, 'half a metre from the wall');
  assert.equal(clearAhead(robotAt(-6, 3.5), {}, { vx: 0, vz: 2 }), false);
  const dark = { phase: 'shift1', inside_blue_zone: false, hub_lights: { blue: false, red: true }, yaw_rad: 0 };
  assert.equal(passClear(robotAt(-1, -2), dark, still), true);
  assert.equal(passClear(robotAt(-1, -2), { ...dark, hub_lights: { blue: true, red: true } }, still), false, 'our HUB is lit');
  assert.equal(passClear(robotAt(-2.2, -2), dark, { ...still, vx: -4 }), false, 'about to cross into our zone');
  assert.equal(passClear(robotAt(-1, 0), dark, still), false, 'the lob would hit the HUB');
});

test('the driver policy picks one choice per head, greedily or by sampling', () => {
  assert.throws(() => new DriverPolicy({ ...fixedNet(), heads: [4, 3, 2, 2] }));
  const zeros = new Array(DRIVER_OBS_DIM).fill(0);
  const greedy = new DriverPolicy(fixedNet([7, 2, 30, 1])).choose(zeros);
  assert.deepEqual(greedy.action, [7, 2, 30, 1]);
  assert.ok(greedy.logp > -.1);
  const explore = new DriverPolicy(fixedNet(), { explore: true, random: randoms(1) });
  assert.ok(new Set(Array.from({ length: 60 }, () => explore.choose(zeros).action[2])).size > 15, 'sampling spreads out');
});

test('with a driver policy the controller plays its choices in place of the route', () => {
  const driver = new DriverPolicy(fixedNet([12, 6, 0, 0]));
  const planner = new ExpertCycles({ driver });
  const control = planner.command(robotAt(-6, 1.5), {}, planner.observe(frame()));
  assert.equal(control.solo_plan.kind, 'driver');
  assert.ok(control.gamepad.forward > .5, 'it drives as chosen');
  assert.equal(driver.steps.length, 1);
  assert.equal(driver.steps[0].obs.length, DRIVER_OBS_DIM);
});

test('recording leaves the route as it was and stores its answer, whoever drives', () => {
  const model = { vx: 0, vz: 0, omega: 0 };
  const play = options => {
    const planner = new ExpertCycles(options), sent = [];
    for (let k = 0; k < 12; k++) {
      const input = frame({ phase: 'auto', clock_s: 20 - Math.floor(k / 6), capture_s: k / 6, position_x_m: -3.74, position_z_m: -3.41 });
      sent.push(planner.command(robotAt(-3.74, -3.41, -.28), model, planner.observe(input)).gamepad);
    }
    return sent;
  };
  const demo = new DemoRecorder();
  assert.deepEqual(play({ demo }), play({}), 'the recorded route sends the same sticks');
  assert.ok(demo.decisions.length >= 10);
  assert.ok(demo.decisions.every(d => d.by === 'route' && d.action.length === HEADS.length));
  const through = new RouteThroughDriver();
  play({ driver: through });
  assert.deepEqual(through.steps[0].action, demo.decisions[0].action, 'the route through the driver plays those answers');
});

test('knocks and shared turns start after the opening, about as often as asked', () => {
  assert.equal(new DemoRecorder().knockAt(30, 30), null);
  assert.equal(new DemoRecorder().driverDrives(30, 30), false);
  const random = randoms(7);
  let driven = 0, frames = 0, knocks = 0;
  for (let match = 0; match < 20; match++) {
    const shared = new DemoRecorder({ mix: .6, random }), knocked = new DemoRecorder({ perturb: .15, random });
    for (let k = 0; k < 163 * 6; k++) {
      const driving = shared.driverDrives(k / 6, k / 6), knock = knocked.knockAt(k / 6, k / 6);
      if (k < 24) assert.ok(!driving && !knock, 'the route plays the first 4 s');
      else { frames++; driven += driving; }
    }
    knocks += knocked.turns;
  }
  assert.ok(Math.abs(driven / frames - .6) < .08, `the driver drives ${(100 * driven / frames).toFixed(0)}%`);
  assert.ok(knocks / 20 > 12 && knocks / 20 < 30, `${knocks / 20} knocks a match`);
});

test('a driver pushing at something that gives no way backs off, another way each time', () => {
  const stick = new Unstick(), push = [6, 2], moves = [];
  for (let k = 0; k < 60; k++) moves.push(stick.update({ x: -5.5, z: 2 }, k / 6, push));
  assert.equal(moves.findIndex(Boolean), 8, 'after 1.2 s of getting nowhere');
  const first = moves[8];
  assert.ok(SPEEDS[first[1]] > .3, 'away from where it pushed');
  assert.ok(first[2] === 4 || first[2] === 28, 'turning 45 degrees, to come loose');
  assert.ok(new Set(moves.slice(8, 30).filter(Boolean).map(m => m.slice(0, 2).join())).size >= 7, 'then every other way, still stuck');
  const loose = new Unstick();
  for (let k = 0; k <= 8; k++) loose.update({ x: -5.5, z: 2 }, k / 6, push);
  const away = [9, 10, 11, 12].map(k => loose.update({ x: -5.5, z: 2 + .2 * (k - 8) }, k / 6, push));
  assert.ok(away.every(m => m?.join() === first.join()), 'a way that gives is kept for 0.8 s');
  assert.equal(loose.update({ x: -5.5, z: 3.2 }, 14 / 6, push), null, 'and then the driver drives again');
  const driving = new Unstick(), standing = new Unstick(), dry = new Unstick(), scoring = new Unstick(), here = { x: -6, z: 1 };
  const times = Array.from({ length: 60 }, (_, k) => k / 6);
  assert.equal(times.findIndex(t => dry.update(here, t, [6, 6, 0, 1], { lit: true, score: 40 })), 24, 'lit and scoring nothing for 4 s');
  assert.ok(times.every(t => scoring.update(here, t, [6, 6, 0, 1], { lit: true, score: 40 + Math.floor(t) }) === null), 'a volley goes on');
  for (let k = 0; k < 60; k++) {
    assert.equal(driving.update({ x: -7 + .1 * k, z: 1 }, k / 6, [12, 6]), null, 'one that moves is left alone');
    assert.equal(standing.update({ x: -6, z: 1 }, k / 6, [6, 6]), null, 'and so is one standing to shoot');
  }
});

test('the live runner plays the saved driver only when learned_driver is on', () => {
  assert.equal(PARAMS.learned_driver.default, false);
  assert.equal(new ExpertCycles().driver, null);
  const planner = new ExpertCycles({ params: { learned_driver: true } });
  assert.ok(planner.driver instanceof DriverPolicy, 'the saved driver fits the current observations and choices');
  const control = planner.command(robotAt(-6, 1.5), {}, planner.observe(frame()));
  assert.equal(control.solo_plan.kind, 'driver');
});
