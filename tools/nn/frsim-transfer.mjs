// Collect partial-observation demonstrations or play a transfer benchmark in the project simulator.
import { writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { mulberry32, runGame } from '../headless.mjs';
import { BLUE, RED, PHYSICS_DT, TIMING } from '../../js/constants.js';
import { DECISION_DT, cmdToAction } from '../../js/nn/obs.js';
import { OpponentAI } from '../../js/opponent.js';
import { decide, liveObservation, loadLivePolicy, seen } from './frsim-live-policy.mjs';

const shiftNames = ['transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame'];
const defaultPolicy = 'js/nn/shared/all-robot-model.json';
const tick = Math.round(DECISION_DT / PHYSICS_DT);

function observedState(game, rnd) {
  const { robot, match, fuel } = game;
  const noise = scale => (rnd() - .5) * 2 * scale;
  const x = robot.pos.x, z = robot.pos.z;
  const f = rnd() < .90 ? 1 : -1;
  const c = Math.cos(.5063), s = Math.sin(.5063);
  const camera = { center: [x - f * 3.7444, 2.5263, z + f * .0672],
    basis: [[0, 0, f], [-s * f, -c, 0], [c * f, -s, 0]], focal: 553.59,
    optical_center: [639.5, 375.5], size: [1280, 692], mask: [567, 312, 713, 469] };
  const balls = [];
  for (const ball of fuel.balls) {
    const p = ball.pos;
    if (ball.state === 'field' && !ball.held && p.y < .25 && seen(p.x, p.z, camera) && rnd() < .74) {
      balls.push([p.x + noise(.10), p.z + noise(.10)]);
    }
  }
  const fill = robot.stored.length / robot.cfg.storage.capacity;
  return {
    position_x_m: x + noise(.10), position_z_m: z + noise(.10),
    yaw_rad: rnd() < .06 ? null : robot.yaw + noise(.25),
    omega_rad_s: rnd() < .12 ? null : robot.omega + noise(.20),
    velocity_mps: rnd() < .10 ? null : [robot.vel.x + noise(.22), robot.vel.z + noise(.22)],
    hopper_fill: rnd() < .20 ? null : Math.max(0, Math.min(1, fill * (1 + noise(.18)) + noise(.04))),
    phase: match.isAuto ? 'auto' : shiftNames[match.shiftIndex()],
    clock_s: Math.ceil((match.isAuto ? TIMING.auto : TIMING.teleop) - match.phaseTime),
    hub_lights: { [BLUE]: match.hubActive(BLUE), [RED]: match.hubActive(RED) },
    scores: { [BLUE]: match.total(BLUE), [RED]: match.total(RED) },
    inside_blue_zone: robot.inAllianceZone(), fuel: balls, camera,
  };
}

function teacherAuto(coach, match) {
  // Use the tactical driver's navigation from the actual pose during AUTO as well.
  coach.drivesAuto = true;
  coach.match = new Proxy(match, {
    get(target, key) {
      if (target.isAuto) {
        if (key === 'isTeleop') return true;
        if (key === 'shiftIndex') return () => 0;
        if (key === 'hubNextChange') return () => Math.max(0, TIMING.auto - target.phaseTime);
      }
      const value = Reflect.get(target, key);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
}

async function main() {
  const { values: args } = parseArgs({ options: {
    seed: { type: 'string', default: '61001' }, start: { type: 'string', default: 'leftBump' },
    pose: { type: 'string' }, teacher: { type: 'string', default: 'tactical' },
    out: { type: 'string' }, policy: { type: 'string', default: defaultPolicy },
    adapter: { type: 'string' }, benchmark: { type: 'boolean' }, relabel: { type: 'boolean' },
  } });
  const seed = Number(args.seed), pose = args.pose?.split(',').map(Number);
  if (!Number.isInteger(seed) || (pose && (pose.length !== 3 || !pose.every(Number.isFinite)))) {
    throw new Error('Expected integer --seed and optional --pose X,Z,YAW');
  }
  if ((!args.benchmark || args.relabel) && !args.out) throw new Error('Pass --out FILE to save one demonstration');
  if (args.relabel && !args.benchmark) throw new Error('--relabel needs --benchmark to collect learner states');
  const { policy } = await loadLivePolicy(args.policy, args.adapter);
  const rnd = mulberry32(seed ^ 0x7ab32f4c);
  const rows = [];
  const interval = args.benchmark ? Math.round((1 / 6) / PHYSICS_DT) : tick;
  const counts = { lateral: 0, turns: 0, shoot: 0, frames: 0 };
  let coach;
  const result = await runGame({ alliance: BLUE, robot: '4414', matchMode: 'practice',
    driver: args.benchmark ? 'external' : args.teacher, driverSkill: 'champs', auto: 'none', start: args.start },
  {
    seed,
    configure(game) {
      if (pose) game.robot.spawn(...pose);
      if (!args.benchmark) teacherAuto(game.you.ai, game.match);
      if (args.relabel) {
        coach = new OpponentAI({ robot: game.robot, match: game.match, fuel: game.fuel, rules: game.rules,
          strategy: args.teacher, skill: 'champs', shadow: true });
        teacherAuto(coach, game.match);
      }
    },
    trace(game, step) {
      if (step % interval || !(game.match.isAuto || game.match.isTeleop)) return;
      const state = observedState(game, rnd);
      if (args.benchmark) {
        const { controls } = decide(state, policy);
        if (coach) {
          const robot = game.robot, command = robot.cmd, passTarget = robot.passTarget;
          robot.cmd = {};
          coach.update(interval * PHYSICS_DT);
          const { obs } = liveObservation(state, policy);
          const action = cmdToAction(robot, robot.cmd);
          rows.push(Buffer.from(obs.buffer, 0, 4 * policy.inDim), Buffer.from(action.buffer));
          robot.cmd = command;
          robot.passTarget = passTarget;
        }
        Object.assign(game.robot.cmd, controls.executed);
        counts.frames++;
        if (controls.keys.includes('a') || controls.keys.includes('d')) counts.lateral++;
        if (controls.turn) counts.turns++;
        if (controls.keys.includes('space')) counts.shoot++;
        return;
      }
      const { obs } = liveObservation(state, policy);
      const action = cmdToAction(game.robot, game.robot.cmd);
      rows.push(Buffer.from(obs.buffer, 0, 4 * policy.inDim), Buffer.from(action.buffer));
    },
  });
  if (args.out) await writeFile(args.out, Buffer.concat(rows));
  if (args.benchmark) {
    console.log(JSON.stringify({ seed, start: args.start, pose, controls: counts, blue: result.blue, robot: result.robots[0] }));
    return;
  }
  console.log(JSON.stringify({ seed, start: args.start, pose, samples: rows.length / 2,
    teacher: args.teacher, blue: result.blue, robot: result.robots[0] }));
}

await main();
