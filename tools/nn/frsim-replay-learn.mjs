// Learn solo stockpiling timing and optional motion targets from official FRSim replays.
import { readFile, writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { BLUE, RED, TIMING } from '../../js/constants.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { cmdToAction } from '../../js/nn/obs.js';
import { mulberry32 } from '../headless.mjs';
import { liveObservation, loadLivePolicy, seen } from './frsim-live-policy.mjs';
import { readReplay, snapshots } from './frsim-policy.mjs';

const shifts = ['transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame'];
const feedPhases = ['shift1', 'shift3'];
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

function observation(snap, mirror, direction, rnd, yawOffset) {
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
  return {
    capture_s: snap.time,
    position_x_m: x + noise(.08), position_z_m: z + noise(.08),
    yaw_rad: rnd() < .08 ? null : mirror * yawDelta(0, robot.yaw + yawOffset) + noise(.16),
    velocity_mps: rnd() < .12 ? null : [robot.vel.x + noise(.15), mirror * robot.vel.z + noise(.15)],
    omega_rad_s: null,
    hopper_fill: rnd() < .16 ? null : Math.max(0, Math.min(1, fill + noise(.055))),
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
  // Replay builds can record chassis yaw with the intake on either local X axis.
  // On closed shifts, increased hopper and pass counts identify intake intervals.
  let samples = 0, reversed = 0;
  for (let i = 1; i < frames.length; i++) {
    const snap = frames[i], prior = frames[i - 1], robot = snap.robots[0], last = prior.robots[0];
    if (snap.meta.phase !== prior.meta.phase || !feedPhases.includes(snap.meta.phase)
        || snap.meta.hubs.blue.active || Math.abs(yawDelta(last.yaw, robot.yaw)) > .85) continue;
    const before = prior.meta.drivers[0], after = snap.meta.drivers[0];
    const added = robot.stored.length - last.stored.length + after.fed - before.fed + after.fuel - before.fuel;
    const speed = Math.hypot(robot.vel.x, robot.vel.z);
    if (added < 4 || speed <= 1) continue;
    samples++;
    if ((robot.vel.x * Math.cos(robot.yaw) - robot.vel.z * Math.sin(robot.yaw)) / speed <= -.55) reversed++;
  }
  return { yaw_offset_rad: samples >= 6 && reversed / samples >= .70 ? Math.PI : 0,
    pickup_intervals: samples, opposite_axis_intervals: reversed };
}

function appendTargets(frames, timeline, policy, seed, yawOffset) {
  const rnd = mulberry32(seed);
  const rows = [];
  const counts = { samples: 0, shoot: 0, pass: 0 };
  // The driver FUEL counter changes at the HUB, about a second after a shot leaves.
  // Shift the credit window forward when inferring held score input.
  const credited = time => timeline.findLast(([i]) => i <= Math.floor((time + 1.3) * 30))?.[1].drivers[0].fuel ?? 0;
  for (let i = 1; i < frames.length - 1; i++) {
    const snap = frames[i], last = frames[i - 1], next = frames[i + 1];
    if (snap.meta.phase !== last.meta.phase || snap.meta.phase !== next.meta.phase) continue;
    const robot = snap.robots[0];
    const velocity = robot.vel;
    const loaded = robot.stored.length;
    const inside = robot.inAllianceZone();
    const active = snap.meta.hubs.blue.active;
    const prior = last.meta.drivers[0], after = next.meta.drivers[0];
    const shots = credited(next.time) - credited(last.time), passes = after.fed - prior.fed;
    const shoot = inside && active && loaded > 1 && shots >= 3;
    const pass = !inside && !active && loaded > 1 && passes >= 3;
    // Scored FUEL is a lower bound on shots. Cargo change also supplies evidence of collection.
    const added = next.robots[0].stored.length - last.robots[0].stored.length + shots + passes;
    const intake = added >= 2 || (loaded < robot.capacity() - 4 && Math.hypot(velocity.x, velocity.z) > .75
      && snap.fuel.balls.some(({ pos }) => Math.hypot(pos.x - robot.pos.x, pos.z - robot.pos.z) < 1.22));
    const turn = yawDelta(last.robots[0].yaw, next.robots[0].yaw) / (next.time - last.time);
    for (const mirror of [-1, 1]) {
      for (const direction of [-1, 1]) {
        const view = observation(snap, mirror, direction, rnd, yawOffset);
        const { obs } = liveObservation(view, policy);
        const cfg = ROBOTS['4414'];
        const inSim = cfg.drive.maxSpeed / (14.1 * .3048);
        const action = cmdToAction({ cfg, alliance: BLUE }, {
          vx: inSim * velocity.x, vz: inSim * velocity.z * mirror, omega: turn * mirror,
          intake, shoot, pass, outtake: false,
        });
        rows.push(Buffer.from(obs.buffer, 0, 4 * policy.inDim), Buffer.from(action.buffer));
        counts.samples++;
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
    policy: { type: 'string', default: 'js/nn/shared/all-robot-model.json' },
  } });
  if (!args.replay || (!args.profile && !args.out)) throw new Error('Use --replay FILE and --profile or --out FILE');
  const data = readReplay(await readFile(args.replay));
  if (data.roster.length !== 1 || data.roster[0].alliance !== BLUE || Number(data.roster[0].team) !== 4414) {
    throw new Error('Use an official Blue 4414 solo replay');
  }
  const frames = [...snapshots(data)];
  const alignment = intakeHeading(frames);
  const sourceScore = data.header.metas.at(-1)[1].score.blue.total;
  const profile = args.profile ? fitFeedProfile(data, frames) : null;
  if (args.profile) await writeFile(args.profile, JSON.stringify(profile, null, 2) + '\n');
  let samples = null;
  if (args.out) {
    const { policy } = await loadLivePolicy(args.policy);
    const targets = appendTargets(frames, data.header.metas, policy, sourceScore, alignment.yaw_offset_rad);
    if (!targets.counts.samples) throw new Error('Replay has no consecutive playable keyframes');
    await writeFile(args.out, Buffer.concat(targets.rows));
    samples = targets.counts;
  }
  console.log(JSON.stringify({ source_score: sourceScore, ...profile, replay_keyframes: frames.length,
    intake_heading: alignment, targets: samples }));
}

await main();
