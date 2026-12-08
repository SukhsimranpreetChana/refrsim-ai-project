// Export screen-equivalent demonstrations and stockpiling timing from official FRSim replays.
import { readFile, writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { BLUE, RED, TIMING } from '../../js/constants.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { cmdToAction } from '../../js/nn/obs.js';
import { mulberry32 } from '../headless.mjs';
import { liveObservation, loadLivePolicy, seen } from './frsim-live-policy.mjs';
import { readReplay, snapshots } from './frsim-policy.mjs';

const feedPhases = ['shift1', 'shift3'];
const replayFps = 30;
const step = 5;
const median = values => {
  const sorted = [...values].sort((a, b) => a - b);
  const i = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[i] : (sorted[i - 1] + sorted[i]) / 2;
};
const round = x => Math.round(x * 100) / 100;

function feedWindows(header) {
  return feedPhases.map((phase, index) => {
    const start = header.metas.findIndex(([, state]) => state.phase === phase);
    const next = header.metas.findIndex(([, state]) => state.phase === (index ? 'shift4' : 'shift2'));
    if (start < 0 || next <= start) throw new Error(`Missing scoring windows around ${phase}`);
    const startFed = header.metas[start][1].drivers[0].fed;
    let fed = startFed, last = null;
    for (const [frame, state] of header.metas.slice(start + 1, next)) {
      if (state.drivers[0].fed > fed) {
        last = frame;
        fed = state.drivers[0].fed;
      }
    }
    if (last === null || fed <= startFed) throw new Error(`No stockpiling FUEL recorded in ${phase}`);
    return { phase, fed: fed - startFed, return_lead_s: round((header.metas[next][0] - last) / 30) };
  });
}

function fitFeedProfile(data, frames) {
  const { header } = data;
  const windows = feedWindows(header);
  const speeds = [];
  for (let i = 1; i < frames.length; i++) {
    const snap = frames[i], last = frames[i - 1];
    if (snap.meta.drivers[0].fed > last.meta.drivers[0].fed && feedPhases.includes(snap.meta.phase)) {
      const { x, z } = snap.robots[0].vel;
      speeds.push(Math.hypot(x, z));
    }
  }
  if (speeds.length < 8) throw new Error('Too few moving feed samples');
  const score = header.metas.at(-1)[1].score.blue;
  const opening = frames.filter(s => s.meta.phase === 'auto' && s.phaseTime <= 4.2);
  const openingZ = opening.map(s => s.robots[0].pos.z);
  const strip = opening.filter(s => s.phaseTime >= .8 && s.phaseTime <= 3.2 && Math.abs(s.robots[0].pos.x) < 1.4);
  if (opening.length < 3 || strip.length < 2) throw new Error('No comparable neutral-zone opening sweep');
  return {
    format: 'frsim-4414-solo-feed',
    source_score: score.total,
    source_auto_fuel: score.autoFuel,
    windows,
    retreat_s: round(median(windows.map(w => w.return_lead_s))),
    sweep_mps: round(median(speeds)),
    opening_width_m: round(Math.max(...openingZ) - Math.min(...openingZ)),
    opening_x_m: round(median(strip.map(s => s.robots[0].pos.x))),
  };
}

function observation(snap, mirror, direction, rnd, yawOffset, omega, liveNoise) {
  const robot = snap.robots[0];
  const x = robot.pos.x, z = mirror * robot.pos.z;
  const c = Math.cos(.5063), s = Math.sin(.5063);
  const camera = {
    center: [x - direction * 3.7444, 2.5263, z + direction * .0672],
    basis: [[0, 0, direction], [-s * direction, -c, 0], [c * direction, -s, 0]],
    focal: 553.59, optical_center: [639.5, 375.5], size: [1280, 692], mask: [567, 312, 713, 469],
  };
  const noise = max => (rnd() * 2 - 1) * max;
  const fuel = [];
  for (const { pos } of snap.fuel.balls) {
    if (pos.y < .25 && seen(pos.x, mirror * pos.z, camera) && rnd() < .79) {
      fuel.push([pos.x + noise(.08), mirror * pos.z + noise(.08)]);
    }
  }
  const phase = snap.meta.phase;
  const fill = robot.stored.length / Math.max(1, robot.capacity());
  // The live camera can lose the chassis rail and see yellow field FUEL behind it.
  // Include that sustained observation error while retaining the replay's true action labels.
  const railOccluded = liveNoise && direction === 1 && x < -6.85 && Math.abs(z) > 1.85;
  const falseFull = railOccluded && fill < .15;
  return {
    capture_s: snap.time,
    position_x_m: x + noise(.08), position_z_m: z + noise(.08),
    yaw_rad: yawOffset == null || railOccluded || rnd() < .08 ? null : mirror * yawDelta(0, robot.yaw + yawOffset) + noise(.16),
    velocity_mps: rnd() < .12 ? null : [robot.vel.x + noise(.15), mirror * robot.vel.z + noise(.15)],
    omega_rad_s: railOccluded || rnd() < .28 ? null : mirror * omega + noise(.20),
    hopper_fill: falseFull ? .58 + noise(.07) : rnd() < .16 ? null : Math.max(0, Math.min(1, fill + noise(.055))),
    phase, clock_s: Math.ceil((phase === 'auto' ? TIMING.auto : TIMING.teleop) - snap.phaseTime),
    hub_lights: { [BLUE]: snap.meta.hubs.blue.active, [RED]: snap.meta.hubs.red.active },
    scores: { [BLUE]: snap.meta.score.blue.total, [RED]: snap.meta.score.red.total },
    inside_blue_zone: robot.inAllianceZone(), fuel, camera,
  };
}

function yawDelta(a, b) {
  return Math.atan2(Math.sin(b - a), Math.cos(b - a));
}

function intakeHeading(frames) {
  // The position of a ball as it enters the hopper reveals which chassis axis faces the intake.
  const forward = frames.reduce((sum, s) => sum + s.evidence.forward, 0);
  const reverse = frames.reduce((sum, s) => sum + s.evidence.reverse, 0);
  const enough = forward + reverse >= 12 && Math.max(forward, reverse) >= 3 * Math.min(forward, reverse);
  return { yaw_offset_rad: enough ? (reverse > forward ? Math.PI : 0) : null, forward, reverse };
}

function appendTargets(frames, policy, seed, yawOffset, liveNoise) {
  const rnd = mulberry32(seed);
  const rows = [];
  const counts = { samples: 0, intake: 0, shoot: 0, pass: 0 };
  const cfg = ROBOTS['4414'];
  const speedRatio = cfg.drive.maxSpeed / (14.1 * .3048);
  for (let i = 1; i < frames.length - 1; i++) {
    const snap = frames[i], last = frames[i - 1], next = frames[i + 1];
    if (snap.meta.phase !== last.meta.phase || snap.meta.phase !== next.meta.phase) continue;
    const robot = snap.robots[0];
    const later = next.robots[0];
    const dt = next.time - snap.time;
    const previousTurn = yawDelta(last.robots[0].yaw, robot.yaw) / (snap.time - last.time);
    const loaded = robot.stored.length;
    const inside = robot.inAllianceZone();
    const active = snap.meta.hubs.blue.active;
    const launches = snap.evidence.launches + next.evidence.launches;
    const passes = next.meta.drivers[0].fed - last.meta.drivers[0].fed;
    const shoot = inside && active && loaded > 0 && launches > 0;
    const pass = !inside && !active && loaded > 0 && passes > 0;
    const intake = next.evidence.pickups > 0 || (snap.evidence.pickups > 0 && !shoot);
    const turn = yawDelta(robot.yaw, later.yaw) / dt;
    for (const mirror of [-1, 1]) {
      for (const direction of [-1, 1]) {
        const view = observation(snap, mirror, direction, rnd, yawOffset, previousTurn, liveNoise);
        const { obs } = liveObservation(view, policy);
        const action = cmdToAction({ cfg, alliance: BLUE }, {
          vx: speedRatio * later.vel.x, vz: speedRatio * later.vel.z * mirror, omega: turn * mirror,
          intake, shoot, pass, outtake: false,
        });
        rows.push(Buffer.from(obs.buffer, 0, 4 * policy.inDim), Buffer.from(action.buffer));
        counts.samples++;
        if (intake) counts.intake++;
        if (shoot) counts.shoot++;
        if (pass) counts.pass++;
      }
    }
  }
  return { rows, counts };
}

async function main() {
  const { values: args } = parseArgs({ options: {
    replay: { type: 'string' }, profile: { type: 'string' }, out: { type: 'string' },
    'live-noise': { type: 'boolean' },
    policy: { type: 'string', default: 'js/nn/shared/all-robot-model.json' },
  } });
  if (!args.replay || (!args.profile && !args.out)) throw new Error('Use --replay FILE and --profile or --out FILE');
  const data = readReplay(await readFile(args.replay));
  if (data.roster.length !== 1 || data.roster[0].alliance !== BLUE || Number(data.roster[0].team) !== 4414) {
    throw new Error('Use an official Blue 4414 solo replay');
  }
  const frames = [...snapshots(data, { step })];
  const alignment = intakeHeading(frames);
  const final = data.header.metas.at(-1)[1];
  const sourceScore = final.score.blue.total;
  const profile = args.profile ? fitFeedProfile(data, frames) : null;
  if (args.profile) await writeFile(args.profile, JSON.stringify(profile, null, 2) + '\n');
  let samples = null;
  if (args.out) {
    const { policy } = await loadLivePolicy(args.policy);
    const targets = appendTargets(frames, policy, sourceScore, alignment.yaw_offset_rad, args['live-noise']);
    if (!targets.counts.samples) throw new Error('Replay has no consecutive playable frames');
    await writeFile(args.out, Buffer.concat(targets.rows));
    samples = targets.counts;
  }
  console.log(JSON.stringify({ source_score: sourceScore, personal_fuel: final.drivers[0].fuel, passes: final.drivers[0].fed,
    ...profile, sampled_frames: frames.length, sample_hz: replayFps / step, live_noise: Boolean(args['live-noise']),
    intake_heading: alignment, targets: samples }));
}

await main();
