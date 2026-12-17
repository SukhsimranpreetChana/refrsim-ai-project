import assert from 'node:assert/strict';
import { test } from 'node:test';
import { driveStick, turnStick } from './frsim-controls.mjs';
import { detectChance, LIVE_FLAWS, LiveFlaws, liveFlawSettings, liveVision } from './frsim-live-flaws.mjs';

test('live vision finds packed piles, and the world model ignores what it finds behind a HUB', () => {
  // FRSim's chase camera behind a robot at (-7, 0), as the simulator places it.
  const c = Math.cos(.5063), s = Math.sin(.5063);
  const camera = { center: [-7 - 3.640, 2.5263, 0], basis: [[0, 0, 1], [-s, -c, 0], [c, -s, 0]], focal: 553.59,
    optical_center: [639.5, 375.5], size: [1280, 692], mask: [567, 312, 713, 469] };
  assert.equal(detectChance(-5.5, .5, camera), .86, '5.2 m from the camera');
  assert.equal(detectChance(1.0, 2.0, camera), .90, '11.8 m away, clear of the HUB');
  assert.equal(detectChance(-2.6, 0, camera), 0, 'behind the blue HUB');
  // A packed square 5 m away: the detector that looked for round shapes found a sixth of it.
  const pile = Array.from({ length: 10 }, (_, k) => [-5.45 + .09 * (k % 5), .05 + .2 * Math.floor(k / 5)]);
  assert.equal(liveVision(pile)(-5.4, .1, camera), .77);
  assert.equal(liveVision(pile, true)(-5.4, .1, camera), .17);
  assert.equal(liveVision([[-5.4, .1]], true)(-5.4, .1, camera), .85, 'FUEL by itself was found');
  assert.equal(LIVE_FLAWS.live_vision, 1);
  assert.equal(liveFlawSettings('{"live_vision":0}').live_vision, 0);
});

const frame = (t, phase, clock, extra = {}) => ({ capture_s: t, phase, clock_s: clock, hopper_fill: .5, position_x_m: -5.5, ...extra });

test('live flaw settings: the measured set, or overrides of it', () => {
  assert.equal(liveFlawSettings(null), null);
  assert.deepEqual(liveFlawSettings(''), { ...LIVE_FLAWS });
  assert.deepEqual(liveFlawSettings('on'), { ...LIVE_FLAWS });
  assert.equal(liveFlawSettings('{"hud_lag_s":0}').hud_lag_s, 0);
  assert.equal(liveFlawSettings('{"hud_lag_s":0}').start_delay_s, LIVE_FLAWS.start_delay_s);
  assert.throws(() => liveFlawSettings('{"lag":1}'), /Unknown live flaw/);
  assert.throws(() => liveFlawSettings('{"hud_lag_s":-1}'), /non-negative/);
});

test('the clock says how long it has shown its second, as live', () => {
  const flaws = new LiveFlaws({ ...LIVE_FLAWS, pose_gap_rate: 0, pose_gap_net: 0 }, 1), ages = [];
  for (let k = 0; k < 14; k++) {
    const t = 60 + k / 6, now = frame(t, 'shift2', 103 - Math.floor(t - 60)), shown = { ...now };
    flaws.frame({ isAuto: false, phaseTime: t - 23, t }, shown, now, .5);
    ages.push([shown.clock_s, +shown.clock_age_s.toFixed(2)]);
  }
  assert.deepEqual(ages[0], [103, 0]);
  const turn = ages.findIndex(([clock]) => clock === 102);
  assert.deepEqual(ages.slice(turn - 1, turn + 3), [[103, .99], [102, 0], [102, .17], [102, .33]]);
});

test('a command acts after FRSim\'s input lag, and only the newest one that arrived', () => {
  const flaws = new LiveFlaws({ ...LIVE_FLAWS, act_delay_s: .2 }, 1);
  flaws.send(10, { vx: 1 });
  flaws.send(10.1, { vx: 2 });
  assert.equal(flaws.due(10.15), null);
  assert.deepEqual(flaws.due(10.2), { vx: 1 });
  assert.equal(flaws.due(10.25), null);
  assert.deepEqual(flaws.due(10.4), { vx: 2 });
});

test('the trainer is blind at the start of AUTO and while the HUD still shows AUTO', () => {
  const flaws = new LiveFlaws({ ...LIVE_FLAWS, pose_gap_rate: 0, hopper_false_high_neutral: 0, hopper_false_high_zone: 0, hopper_false_high_lines: 0, act_delay_s: 0 }, 1);
  const auto = t => ({ isAuto: true, phaseTime: t, t });
  assert.equal(flaws.frame(auto(.3), frame(.3, 'auto', 20), frame(.3, 'auto', 20), .5), 'late_start_frames');
  assert.deepEqual(flaws.due(.3), { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, outtake: false, pass: false });
  assert.equal(flaws.frame(auto(1.0), frame(1.0, 'auto', 19), frame(1.0, 'auto', 19), .5), false);
  for (let t = 1.2; t < 20; t += .5) flaws.frame(auto(t), frame(t, 'auto', 20 - Math.floor(t)), frame(t, 'auto', 20 - Math.floor(t)), .5);
  const teleop = t => ({ isAuto: false, phaseTime: t - 23, t });
  // The transition began at 23 s; the trainer knows it 0.8 s later, and until then it waits, or holds the driver's first move.
  const early = frame(23.2, 'transition', 140);
  assert.equal(flaws.frame(teleop(23.2), { ...early }, early, .5), 'hud_wait_frames');
  assert.equal(flaws.counts.hud_wait_frames, 1);
  const later = frame(23.4, 'transition', 140), coming = [];
  flaws.frame(teleop(23.4), { ...later }, later, .5, { held: (phase) => { coming.push(phase); return { vx: -4 }; } });
  assert.deepEqual([coming, flaws.due(23.4)], [['transition'], { vx: -4 }]);
  const seen = frame(24.0, 'transition', 139), shown = { ...seen };
  assert.equal(flaws.frame(teleop(24.0), shown, seen, .5), false);
  assert.equal(shown.phase, 'transition');
  assert.equal(+shown.clock_age_s.toFixed(2), .6, 'this second has shown since 23.4');
});

test('a shift change reaches the controller late, and the true state is never changed', () => {
  const flaws = new LiveFlaws({ ...LIVE_FLAWS, start_delay_s: 0, pose_gap_rate: 0, hopper_false_high_neutral: 0, hopper_false_high_zone: 0, hopper_false_high_lines: 0 }, 1);
  const match = t => ({ isAuto: false, phaseTime: t - 23, t });
  for (let t = 55; t < 58; t += 1 / 6) flaws.frame(match(t), frame(t, 'shift1', 105 - Math.floor(t - 53)), frame(t, 'shift1', 0), .5);
  const truth = frame(58.3, 'shift2', 105), shown = { ...truth };
  assert.equal(flaws.frame(match(58.3), shown, truth, .5), false);
  assert.equal(shown.phase, 'shift1');
  assert.equal(truth.phase, 'shift2');
  assert.throws(() => flaws.frame(match(58.5), truth, truth, .5), /copy/);
});

test('pose gaps release every input, and a nearly empty hopper can read loaded', () => {
  const flaws = new LiveFlaws({ ...LIVE_FLAWS, start_delay_s: 0, hud_lag_s: 0, pose_gap_rate: 1, pose_gap_continue: 0,
    live_hopper: 0, hopper_false_high_neutral: 1, hopper_false_high_zone: 1, hopper_false_high_lines: 1 }, 1);
  const match = { isAuto: false, phaseTime: 40, t: 63 };
  const truth = frame(63, 'shift2', 100), shown = { ...truth, hopper_fill: .02 };
  assert.equal(flaws.frame(match, shown, truth, .02), 'pose_gap_frames');
  assert.equal(flaws.counts.pose_gap_frames, 1);
  assert.ok(shown.hopper_fill >= .30 && shown.hopper_fill <= .80);
  assert.equal(flaws.counts.false_high_frames, 1);
});

test('with a pose bridge, a pose gap hides the position and leaves the decision to the controller', () => {
  const flaws = new LiveFlaws({ ...LIVE_FLAWS, start_delay_s: 0, hud_lag_s: 0, pose_gap_rate: 1, pose_gap_continue: 0,
    hopper_false_high_neutral: 0, hopper_false_high_zone: 0, hopper_false_high_lines: 0, act_delay_s: 0 }, 1);
  const match = { isAuto: false, phaseTime: 40, t: 63 };
  const truth = { ...frame(63, 'shift2', 100), position_x_m: -.4, position_z_m: 1.0, velocity_mps: [0, 2],
    inside_blue_zone: false, fuel: [[0, 0]], camera: { basis: [[0, 0, -1], [0, -1, 0], [1, 0, 0]] } };
  const shown = { ...truth };
  assert.equal(flaws.frame(match, shown, truth, .5, { bridge: true }), false, 'the controller still decides');
  assert.equal(flaws.counts.pose_gap_frames, 1);
  assert.equal(shown.position_x_m, null);
  assert.equal(shown.camera, null);
  assert.deepEqual(shown.fuel, []);
  assert.equal(truth.position_x_m, -.4, 'the true state is untouched');
  assert.equal(flaws.due(63), null, 'nothing was released yet');
  flaws.idle(63);
  assert.equal(flaws.due(63).vx, 0);
});

test('the position drops out between the HUBs, where the follow camera is inside our HUB\'s net', () => {
  const missing = (x, z) => {
    const flaws = new LiveFlaws({ ...LIVE_FLAWS, start_delay_s: 0 }, 5);
    let gaps = 0;
    for (let k = 0; k < 3000; k++) {
      const current = { ...frame(60 + k / 6, 'shift2', 90), position_x_m: x, position_z_m: z, fuel: [] };
      const state = { ...current };
      flaws.frame({ t: 60, isAuto: false, phaseTime: 40 }, state, current, .5, { bridge: true });
      gaps += state.position_x_m == null;
    }
    return gaps / 3000;
  };
  assert.ok(missing(.3, .1) > .2 && missing(.3, .1) < .42);
  assert.ok(missing(.3, .6) > .1 && missing(.3, .6) < missing(.3, .1));
  for (const [x, z] of [[.3, 2], [3, .1], [-6, .1]]) assert.ok(missing(x, z) < .02);
});

test('the hopper reads as live vision reads it: near the load, sometimes well off', () => {
  const read = (fill, live_hopper) => {
    const flaws = new LiveFlaws({ ...LIVE_FLAWS, live_hopper }, 7);
    return Array.from({ length: 3000 }, () => flaws.hopper(fill, live_hopper));
  };
  const mean = values => values.reduce((a, b) => a + b, 0) / values.length;
  const off = (fill, live_hopper) => mean(read(fill, live_hopper).map(v => Math.abs(v - fill)));
  assert.ok(mean(read(0, 1)) < .12, 'empty');
  assert.ok(mean(read(.98, 1)) > .55, 'full');
  assert.ok(off(.98, 1) < .7 * off(.98, 2), 'the reader before lost sight of a full hopper');
  assert.ok([...read(.5, 1), ...read(0, 1), ...read(1, 1)].every(v => v >= 0 && v <= 1));
});

test('no heading at first where the light bar can\'t be read, when asked for', () => {
  const flaws = new LiveFlaws({ ...LIVE_FLAWS, start_delay_s: .45, heading_start_s: 1.2 }, 3);
  const at = t => {
    const current = { ...frame(t, 'auto', 20), position_z_m: -3.6, yaw_rad: 1, true_yaw: 1 }, state = { ...current };
    flaws.frame({ t, isAuto: true, phaseTime: t }, state, current, 0);
    return state;
  };
  assert.equal(at(1.5).yaw_rad, null);
  assert.equal(at(1.5).yaw_source, 'unknown');
  assert.ok(Number.isFinite(at(1.8).yaw_rad));
});

test('the live heading is read from the light bar: off by a few degrees, now and then by a lot', () => {
  const match = { t: 60, isAuto: false, phaseTime: 40 };
  const errors = (settings, phase, forward = 0) => {
    const off = [];
    for (let seed = 1; seed <= 12; seed++) {
      const flaws = new LiveFlaws(liveFlawSettings(JSON.stringify(settings)), seed);
      for (let k = 0; k < 600; k++) {
        flaws.follow(k / 6, forward * k / 6, 0);
        const current = { capture_s: k / 6, phase, clock_s: 90, position_x_m: -6, position_z_m: 2, hopper_fill: .5, yaw_rad: 0, true_yaw: 0 };
        const state = { ...current };
        flaws.frame(match, state, current, .5);
        assert.ok(['turn_estimate', 'rear_rail', 'violet_rear_rail', 'unknown'].includes(state.yaw_source));
        if (state.yaw_rad != null && k > 6) off.push(Math.abs(state.yaw_rad));
      }
    }
    return off.sort((x, y) => x - y);
  };
  const median = v => v[Math.floor(v.length / 2)], share = v => v.filter(x => x > .35).length / v.length;
  const now = errors({}, 'shift3');
  assert.ok(median(now) < .06, 'within 4 degrees half the time');
  assert.ok(share(now) < .06, `${(100 * share(now)).toFixed(0)}% over 20 degrees`);
  // As it was until 2026-12-17: adrift in the dark shifts, and turned round when driving at a pile.
  assert.ok(median(errors({ live_heading: 2, follow_lag_s: .15 }, 'shift3')) > .6);
  assert.ok(median(errors({ live_heading: 2, follow_lag_s: .15 }, 'endgame', 3)) > 2.5);
  assert.ok(median(errors({ live_heading: 2, follow_lag_s: .15 }, 'endgame', -3)) < .4, 'but not driving away from it');
});

test('the score is seen late, and once not at all while our HUB was dark', () => {
  const see = (settings, dark) => {
    const flaws = new LiveFlaws({ ...LIVE_FLAWS, start_delay_s: 0, pose_gap_rate: 0, pose_gap_net: 0, ...settings }, 1), seen = [];
    for (let k = 0; k <= 60; k++) {
      const t = 60 + k / 6, current = { ...frame(t, 'shift1', 90), position_z_m: 2, scores: { blue: k }, hub_lights: { blue: !(dark && k > 12) } };
      const state = { ...current };
      flaws.frame({ t, isAuto: false, phaseTime: 40 }, state, current, .5);
      seen.push(state.scores.blue);
    }
    return seen.at(-1);
  };
  assert.equal(see({ score_lag_s: 2 }, false), 48);
  assert.equal(see({ score_lag_s: 2 }, true), 48, 'dim digits are read now');
  assert.equal(see({ score_lag_s: 2, score_dark: 1 }, true), 0);
});

test('a command with a glide is approached, any other acts at once', () => {
  const flaws = new LiveFlaws({ ...LIVE_FLAWS, act_delay_s: .2 }, 1), cmd = { vx: 1, vz: 0, omega: 0, shoot: false };
  flaws.send(0, { vx: -1, vz: 0, omega: 2, shoot: true, glide_s: .15 });
  flaws.drive(cmd, .1, .01);
  assert.deepEqual([cmd.vx, cmd.omega], [1, 0], 'not there yet');
  for (let k = 0; k < 15; k++) flaws.drive(cmd, .2 + k * .01, .01);
  assert.ok(Math.abs(cmd.vx - (-1 + 2 * Math.exp(-1))) < 1e-6, 'two thirds of the way after its time constant');
  assert.deepEqual([cmd.omega, cmd.shoot], [2, true], 'turning and the trigger act at once');
  flaws.send(.4, { vx: 2, vz: 1, omega: 0, shoot: false });
  flaws.drive(cmd, .6, .01);
  assert.deepEqual([cmd.vx, cmd.vz], [2, 1]);
  flaws.drive(cmd, .7, .01);
  assert.deepEqual([cmd.vx, cmd.vz], [2, 1], 'and stays');
});

test('the sticks\' dead zone cuts slow commands, unless they allow for it', () => {
  const through = command => {
    const flaws = new LiveFlaws({ ...LIVE_FLAWS, stick_dead: 1, act_delay_s: 0 }, 1);
    flaws.send(1, command);
    return flaws.due(1);
  };
  assert.ok(Math.abs(through({ vx: .12 * 4.3, vz: 0, omega: 0 }).vx) < 1e-9, 'a stick of 0.12 does nothing');
  assert.ok(Math.abs(through({ vx: 0, vz: -.4 * 4.3, omega: 0 }).vz / 4.3 + .318) < .002);
  assert.ok(Math.abs(through({ vx: 4.3, vz: 0, omega: 0 }).vx - 4.3) < 1e-9);
  for (const share of [.12, .25, .58, 1]) assert.ok(Math.abs((driveStick(share) - .12) / .88 - share) < 1e-9, 'the sent stick gives the speed asked for');
  assert.ok(Math.abs(5.3 * (turnStick(-2) + .12) + 2) < 1e-9);
  assert.equal(turnStick(0), 0);
  assert.equal(driveStick(0), 0);
});
