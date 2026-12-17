import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLUE } from '../../js/constants.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { DRIVER_OBS_DIM, DemoRecorder, DriverPolicy, HEADINGS, HEADS, RouteThroughDriver, SPEEDS, actionFor, alongTower, alongTrench, clearAhead, driverCommand, driverObservation, fuelViews, passClear, Unstick } from './frsim-driver.mjs';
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
  assert.equal(passClear(robotAt(-1, 0), dark, { ...still, omega: 4.4 }), true, 'from the middle and while turning: FRSim\'s passes get home from anywhere');
  assert.equal(passClear(robotAt(-3.7, -3.5), dark, still), false, 'not under a TRENCH');
});

test('from its start against the wall the robot drives off along the TRENCH, not round an obstacle', () => {
  const start = robotAt(-3.757, -3.637), open = { trench_open: true }, ahead = { vx: 4.3, vz: 0 };
  assert.equal(clearAhead(start, open, ahead), true, 'a few cm past the last free square of the grid');
  assert.equal(clearAhead(start, open, { vx: 4.3, vz: -1 }), false, 'but not into the wall');
  assert.deepEqual(alongTrench(start, open, { vx: 3.4, vz: 2.7 }), { vx: Math.hypot(3.4, 2.7), vz: 0 }, 'the corner would be cut');
  assert.deepEqual(alongTrench(robotAt(-6, 0), open, { vx: 2, vz: 2 }), { vx: 2, vz: 2 });
});

test('between our wall and the TOWER the robot stays square to the wall', () => {
  const seen = { yaw_rad: 0 }, command = { vx: -.4, vz: 2, omega: 3 };
  for (const [yaw, square] of [[-1.2, -Math.PI / 2], [-1.9, -Math.PI / 2], [1.3, Math.PI / 2]]) {
    const { omega, vz } = alongTower(robotAt(-7.7, .1, yaw), seen, command);
    assert.ok(omega * (square - yaw) > 0, 'turns back toward the wall\'s line');
    assert.equal(vz, 2, 'and goes on along it');
  }
  assert.ok(Math.abs(alongTower(robotAt(-7.7, .1, -Math.PI / 2), seen, command).omega) < 1e-9);
  assert.equal(alongTower(robotAt(-7.7, .1, 3), seen, command), command, 'in from the front, between the uprights');
  assert.equal(alongTower(robotAt(-6.9, .1, -1.2), seen, command), command);
  assert.equal(alongTower(robotAt(-7.7, 1.6, -1.2), seen, command), command);
  assert.equal(alongTower(robotAt(-7.7, .1, -1.2), { yaw_rad: null }, command), command);
});

test('only a driver shooting at home has its sticks glide', () => {
  const drive = (glide, fire, home) => {
    const planner = new ExpertCycles({ speed: top, params: { glide_s: glide }, driver: new DriverPolicy(fixedNet([9, 6, 16, fire])) });
    return planner.chooseControl(robotAt(home ? -6 : 0, 1.5, Math.PI), null, frame({ phase: 'shift2', clock_s: 70, inside_blue_zone: home,
      position_x_m: home ? -6 : 0, yaw_rad: Math.PI }));
  };
  const volley = drive(.15, 1, true);
  assert.equal(volley.executed.glide_s, .15);
  assert.equal(volley.gamepad.glide_s, .15);
  for (const other of [drive(0, 1, true), drive(.15, 0, true), drive(.15, 1, false)]) {
    if (other.executed.shoot && other.executed.glide_s) assert.fail('glides');
    assert.ok(!('glide_s' in other.gamepad) || other.gamepad.score, 'the pad says only what it does');
  }
  assert.ok(!('glide_s' in drive(0, 1, true).gamepad));
  assert.ok(!('glide_s' in drive(.15, 1, false).gamepad));
});

test('the driver policy picks one choice per head, greedily or by sampling', () => {
  assert.throws(() => new DriverPolicy({ ...fixedNet(), heads: [4, 3, 2, 2] }));
  const zeros = new Array(DRIVER_OBS_DIM).fill(0);
  const greedy = new DriverPolicy(fixedNet([7, 2, 30, 1])).choose(zeros);
  assert.deepEqual(greedy.action, [7, 2, 30, 1]);
  assert.ok(greedy.logp > -.1);
  assert.ok(Math.abs(greedy.fine[0] - SPEEDS[7]) < .02 && Math.abs(greedy.fine[2] - 30) < .02, 'a sure choice is played as it is');
  const torn = new DriverPolicy(fixedNet([7, 2, 31, 1]));
  torn.net.policy.b[8] = torn.net.policy.b[7];
  torn.net.policy.b[26] = torn.net.policy.b[26 + 31];
  const { fine } = torn.choose(zeros);
  assert.ok(Math.abs(fine[0] - (SPEEDS[7] + SPEEDS[8]) / 2) < .02, 'torn between two steps: halfway');
  assert.ok(Math.abs((fine[2] + HEADINGS) % HEADINGS - 31.5) < .02, 'round the circle too');
  const explore = new DriverPolicy(fixedNet(), { explore: true, random: randoms(1) });
  assert.equal(explore.choose(zeros).fine, null, 'sampled choices are played as whole steps, as they are learned');
  assert.ok(new Set(Array.from({ length: 60 }, () => explore.choose(zeros).action[2])).size > 15, 'sampling spreads out');
});

test('with a memory exploring leans one way for a while, and each choice stays as likely', () => {
  const tally = memory => {
    const net = fixedNet();
    net.policy.b.splice(0, 13, ...[0, 1, 2, 3, 2, 1, 0, -1, -2, -3, -4, -5, -6]);
    const policy = new DriverPolicy(net, { explore: true, random: randoms(3), memory }), zeros = new Array(DRIVER_OBS_DIM).fill(0);
    const [odds] = policy.evaluate(zeros).heads, seen = new Array(13).fill(0);
    let same = 0, last = null;
    for (let k = 0; k < 20000; k++) {
      const [choice] = policy.choose(zeros).action;
      seen[choice]++;
      same += choice === last;
      last = choice;
    }
    return { off: Math.max(...odds.map((p, k) => Math.abs(p - seen[k] / 20000))), same: same / 20000 };
  };
  const fresh = tally(0), leaning = tally(.7);
  assert.ok(fresh.off < .015 && leaning.off < .02, `${fresh.off} ${leaning.off}`);
  assert.ok(leaning.same > fresh.same + .08, `${fresh.same} ${leaning.same}`);
});

test('the first move of AUTO is ready before it begins, and leaves no trace', () => {
  const driver = new DriverPolicy(fixedNet([12, 6, 0, 1]), { explore: true, random: randoms(1) });
  const planner = new ExpertCycles({ driver });
  const waiting = { ...frame(), phase: 'auto', clock_s: 20, position_x_m: -3.757, position_z_m: -3.637, inside_blue_zone: false };
  const held = planner.holdStart(robotAt(-3.757, -3.637), waiting);
  assert.ok(held.gamepad.forward > .95 && Math.abs(held.gamepad.right) < .05 && held.gamepad.turn === 0);
  assert.equal(held.gamepad.score, false, 'nothing is fired yet');
  assert.ok(held.reasons.includes('held_start') && !held.reasons.includes('get_clear_of_obstacle'));
  assert.equal(driver.steps.length, 0, 'nothing to learn from');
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
  assert.equal(times.findIndex(t => dry.update(here, t, [6, 6, 0, 1], { lit: true, score: 40 })), 42, 'lit and scoring nothing for 7 s: the first point of a volley shows after 4.7');
  assert.ok(times.every(t => scoring.update(here, t, [6, 6, 0, 1], { lit: true, score: 40 + Math.floor(t) }) === null), 'a volley goes on');
  for (let k = 0; k < 60; k++) {
    assert.equal(driving.update({ x: -7 + .1 * k, z: 1 }, k / 6, [12, 6]), null, 'one that moves is left alone');
    assert.equal(standing.update({ x: -6, z: 1 }, k / 6, [6, 6]), null, 'and so is one standing to shoot');
  }
  const unread = new Unstick();
  assert.ok(times.every(t => unread.update(here, t, [6, 6, 0, 1], { lit: true, score: null }) === null), 'and one whose score is not read');
});

test('the pause after AUTO is not time spent pushing', () => {
  const home = [1, 6], at = { x: -3.6, z: 2 };
  const pushing = new Unstick(), backing = new Unstick();
  for (let k = 0; k < 5; k++) pushing.update(at, 19.2 + k / 6, home);
  for (let k = 0; k < 10; k++) backing.update(at, 18.2 + k / 6, home);
  assert.ok(backing.move, 'one that was stuck as AUTO ended');
  for (const stick of [pushing, backing]) {
    assert.equal(stick.update({ x: -3.65, z: 2 }, 23.1, home), null, 'TELEOP begins with the driver driving');
    assert.equal(stick.update({ x: -3.9, z: 2 }, 23.27, home), null);
  }
});

test('a driver that stands still gets no creep from its blended sticks', () => {
  const robot = robotAt(-6, 1), input = frame();
  const still = driverCommand(robot, input, [6, 6, 0, 1], 4.3, 0, [.06, -.05, .4]);
  assert.deepEqual([Math.abs(still.vx), Math.abs(still.vz)], [0, 0]);
  assert.ok(driverCommand(robot, input, [7, 6, 0, 1], 4.3, 0, [.1, -.05, .4]).vz < 0, 'one that moves keeps both');
});

test('the live runner plays the saved driver only when learned_driver is on', () => {
  assert.equal(PARAMS.learned_driver.default, false);
  assert.equal(new ExpertCycles().driver, null);
  const planner = new ExpertCycles({ params: { learned_driver: true } });
  assert.ok(planner.driver instanceof DriverPolicy, 'the saved driver fits the current observations and choices');
  const control = planner.command(robotAt(-6, 1.5), {}, planner.observe(frame()));
  assert.equal(control.solo_plan.kind, 'driver');
});
