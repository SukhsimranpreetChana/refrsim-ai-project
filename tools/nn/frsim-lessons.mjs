// Lessons for the learned driver from other players' matches: what our robot would have known at each moment of a solo
// 4414 replay, what the player did there, and what came of it. Written in the shape of the driver's own rollouts, so
// frsim-driver.py can judge each moment with the driver's own critic and learn only where the player did better than
// the driver expects to (ppo, LESSONS). No path is kept, and nothing here runs in a match.
//
//   node --import ./tools/node-env.mjs tools/nn/frsim-lessons.mjs REPLAY.frcreplay OUT.json
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { BLUE, TIMING } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { actionFor, driverObservation } from './frsim-driver.mjs';
import { FuelWorld } from './frsim-fuel-world.mjs';
import { readReplay, snapshots } from './frsim-policy.mjs';

const HOPPER = 115;             // FRSim's 4414, full
const STEP = 5;                 // of the replay's 30 frames a second: six decisions a second, as the driver's
const line = Field.allianceLineX(BLUE);
const angleError = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));

/**
 * The steps of one replay: { seed, final, cut, steps: [{ match_t, obs, action, sim }] }. A match played as red is
 * turned half round, so it reads as blue's. mirror: left and right swapped, for the opening from the other TRENCH (the
 * neutral zone is the same either way; our own zone, with the DEPOT on one side, is not, so only AUTO is mirrored).
 */
export function lessons(buffer, { mirror = false } = {}) {
  const replay = readReplay(buffer), [entry] = replay.roster;
  if (replay.roster.length !== 1 || String(entry.team) !== '4414') throw new Error('not a solo 4414 match');
  const side = entry.alliance === BLUE ? 1 : -1, other = { blue: 'red', red: 'blue' };
  const own = entry.alliance, foe = other[own], flip = mirror ? -1 : 1;
  const frames = [];
  let intaked = 0, passes = 0;
  for (const s of snapshots(replay, { step: STEP })) {
    const robot = s.robots[0];
    const dark = s.meta.hubs[own].active === false;
    intaked += s.evidence.pickups;
    if (dark) passes += s.evidence.launches;
    // FRSim's replays count 4414's shooter end as its front: in 18 replays every one of 26,000 pickups was behind it.
    // This game counts its intake end.
    const yaw = angleError(flip * (robot.yaw + (side < 0 ? 0 : Math.PI)), 0);
    frames.push({ phase: s.meta.phase, t: s.meta.phase === 'auto' ? s.phaseTime : s.phaseTime + TIMING.auto + TIMING.autoGap,
      x: side * robot.pos.x, z: flip * side * robot.pos.z, vx: side * robot.vel.x, vz: flip * side * robot.vel.z, yaw,
      inside: robot.inAllianceZone(), hopper: robot.stored.length, score: s.meta.score[own].total, launched: s.evidence.launches,
      lights: { blue: !dark, red: s.meta.hubs[foe].active !== false }, intaked, passes,
      fuel: s.fuel.balls.filter(b => b.pos.y < .12).map(b => [side * b.pos.x, flip * side * b.pos.z]) });
  }
  const world = new FuelWorld(), speed = ROBOTS['4414'].drive.maxSpeed, steps = [];
  for (let k = 0; k < frames.length; k++) {
    const f = frames[k], next = frames[Math.min(k + 1, frames.length - 1)], after = frames[Math.min(k + 2, frames.length - 1)];
    world.restage(f.fuel);
    const back = (seconds, key) => f[key] - frames[Math.max(0, k - Math.round(6 * seconds))][key];
    const fill = Math.min(1, f.hopper / HOPPER);
    const obs = driverObservation({ phase: f.phase, t: f.t, lights: f.lights, x: f.x, z: f.z, yaw: f.yaw, vx: f.vx, vz: f.vz,
      inside: f.inside, trenchOpen: fill < .27, fill, high: fill > .85, intakeRecent: back(2, 'intaked'), scoreRecent: back(3, 'score'), world });
    // The command shows in the motion a frame later, so it is read from the next frame to the one after.
    const dt = Math.max(1 / 6, after.t - next.t);
    const moving = after !== next && after.phase === f.phase;
    const executed = { vx: moving ? (after.x - next.x) / dt : 0, vz: moving ? (after.z - next.z) / dt : 0,
      omega: angleError(after.yaw, f.yaw) * 3.8, shoot: next.launched + after.launched > 0 };
    steps.push({ match_t: +f.t.toFixed(3), obs: obs.map(v => +v.toFixed(4)), action: actionFor({ executed, solo_plan: { kind: 'player', command: executed } }, f.yaw, speed),
      sim: { fuel: f.score, intaked: f.intaked, passes: f.passes, hopper: f.hopper, home: f.fuel.filter(([x]) => x < line).length,
        x: +f.x.toFixed(3), z: +f.z.toFixed(3) } });
  }
  const final = replay.header.metas.at(-1)[1].score[own].total;
  if (!mirror) return { final, cut: false, steps };
  const opening = steps.filter(s => s.match_t < TIMING.auto);
  return { final: opening.at(-1)?.sim.fuel ?? 0, cut: true, steps: opening };
}

/**
 * --driver-policy player:LESSONS.json: our robot drives a player's recorded path in the simulator, always free to fire.
 * From one of that player's moments (--moment) it has their FUEL and their driving, so what it picks up and scores
 * against what they did shows how far the simulator's robot matches FRSim's, whatever the driver has learned.
 */
export class PlayerPath {
  constructor([{ steps }]) {
    this.path = steps;
    this.steps = [];
  }

  at(t) {
    let k = this.path.findIndex(s => s.match_t >= t);
    if (k < 0) k = this.path.length - 1;
    return this.path[k];
  }

  choose(obs) {
    const t = obs[8] * 163, x = obs[17] * 8.3, z = obs[18] * 4.1, yaw = Math.atan2(obs[19], obs[20]);
    const goal = this.at(t + .40).sim, facing = this.at(t + .30).action[2];
    const executed = { vx: (goal.x - x) / .40, vz: (goal.z - z) / .40, omega: 0, shoot: true };
    const action = actionFor({ executed }, yaw, ROBOTS['4414'].drive.maxSpeed);
    return { action: [action[0], action[1], facing, 1], logp: 0, value: 0 };
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [file, out] = process.argv.slice(2);
  const buffer = await readFile(file);
  await writeFile(out, JSON.stringify([lessons(buffer), lessons(buffer, { mirror: true })]));
}
