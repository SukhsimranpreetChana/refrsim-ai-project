// Collect partial-observation demonstrations or play a transfer benchmark in the project simulator.
import { writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { mulberry32, runGame } from '../headless.mjs';
import { BLUE, RED, PHYSICS_DT, TIMING } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { DECISION_DT, cmdToAction } from '../../js/nn/obs.js';
import { OpponentAI } from '../../js/opponent.js';
import { underTrench } from '../../js/nav.js';
import { decide, liveObservation, loadLivePolicy, seen } from './frsim-live-policy.mjs';
import { DEFAULT_HEADING_BUDGET, DrivePlanner, FRSIM_HEADING_TURN_RATE } from './frsim-drive-planner.mjs';
import { ExpertCycles, expertPose, loadExpertRoute } from './frsim-expert-cycles.mjs';

const shiftNames = ['transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame'];
const defaultPolicy = 'js/nn/shared/all-robot-model.json';
const tick = Math.round(DECISION_DT / PHYSICS_DT);
const blueHubX = +Field.hubCenter(BLUE).x.toFixed(3);

function observedState(game, rnd, occlusion) {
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
  const state = {
    capture_s: match.t,
    score_age_s: 0,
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
  if (occlusion && fill > .37 && Math.floor(match.t / 1.9) % 3 === 1) state.hopper_fill = 0;
  return state;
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
    drive: { type: 'string', default: 'pace' },
    'hopper-occlusion': { type: 'boolean' },
    'hopper-false-full': { type: 'boolean' },
    'endgame-heading-dropout': { type: 'boolean' },
    'heading-budget': { type: 'string' },
    'active-idle-cost': { type: 'string', default: '.6' },
    'solo-plan': { type: 'boolean' },
    'solo-feed': { type: 'boolean' },
    'expert-cycles': { type: 'boolean' },
    'expert-route': { type: 'string' },
    'menu-auto': { type: 'string' },
    fps: { type: 'string', default: '6' },
  } });
  const seed = Number(args.seed), pose = args.pose?.split(',').map(Number);
  const menuAuto = args['menu-auto'];
  const headingBudget = Number(args['heading-budget'] ?? DEFAULT_HEADING_BUDGET);
  const idleCost = Number(args['active-idle-cost']);
  const fps = Number(args.fps);
  if (!Number.isInteger(seed) || (pose && (pose.length !== 3 || !pose.every(Number.isFinite)))) {
    throw new Error('Expected integer --seed and optional --pose X,Z,YAW');
  }
  if ((!args.benchmark || args.relabel) && !args.out) throw new Error('Pass --out FILE to save one demonstration');
  if (menuAuto !== undefined && (!args.benchmark || pose || !['best', 'diagonal4414'].includes(menuAuto))) {
    throw new Error('--menu-auto accepts best or diagonal4414 with --benchmark and uses the menu spawn');
  }
  if (!Number.isFinite(fps) || fps <= 0 || fps > 1 / PHYSICS_DT) throw new Error('Expected valid capture FPS');
  if (args.relabel && !args.benchmark) throw new Error('--relabel needs --benchmark to collect learner states');
  if (args['hopper-false-full'] && !args.benchmark) throw new Error('--hopper-false-full needs --benchmark');
  if (!Number.isFinite(headingBudget) || headingBudget < 0 || headingBudget > 2
      || !Number.isFinite(idleCost) || idleCost < 0) {
    throw new Error('Expected a heading budget from 0 to 2 seconds and a non-negative active idle cost');
  }
  if (!['legacy', 'pace', 'analog'].includes(args.drive)) throw new Error('--drive must be legacy, pace or analog');
  const feed = Boolean(args['solo-feed']);
  const expert = Boolean(args['expert-cycles']);
  const solo = feed || Boolean(args['solo-plan']);
  if (expert && (!args.benchmark || !feed || args.drive !== 'analog')) {
    throw new Error('Expert cycles use --benchmark --solo-feed --drive analog');
  }
  if (args['expert-route'] && !expert) throw new Error('--expert-route needs --expert-cycles');
  const route = args['expert-route'] ? loadExpertRoute(args['expert-route']) : undefined;
  if (solo && (!args.benchmark || args.drive === 'legacy')) {
    throw new Error('Solo planning needs --benchmark with the pace or analog controller');
  }
  const headingDropout = Boolean(args['endgame-heading-dropout']);
  if ((headingDropout || args['heading-budget'] != null) && (!args.benchmark || !feed || args.drive !== 'pace')) {
    throw new Error('Heading dropout tests use the --benchmark --solo-feed keyboard controller');
  }
  const { policy } = await loadLivePolicy(args.policy, args.adapter);
  const rnd = mulberry32(seed ^ 0x7ab32f4c);
  const rows = [];
  const interval = args.benchmark ? Math.round(1 / (fps * PHYSICS_DT)) : tick;
  const sampleSeconds = interval * PHYSICS_DT;
  const turnKeys = { j: 0, l: 0 };
  const counts = { lateral: 0, turns: 0, shoot: 0, feed: 0, frames: 0 };
  const planner = expert ? new ExpertCycles({ speed: ROBOTS['4414'].drive.maxSpeed, route }) : args.drive === 'legacy' ? null : new DrivePlanner({
    analog: args.drive === 'analog', solo, feed, headingBudget,
  });
  const fuelByPhase = Object.fromEntries(['auto', ...shiftNames].map(shift => [shift, 0]));
  const phaseStart = {};
  let teleopFuel = 0;
  const robotFuel = Object.fromEntries(['auto', ...shiftNames].map(phase => [phase, 0]));
  let personalFuel = 0, priorFuel = 0, priorIntake = 0;
  let noProgress = 0, activeDrought = 0;
  let emptyVolley = 0, longestEmptyVolley = 0;
  const guards = {};
  let distance = 0, stopped = 0, loadedTrench = 0;
  let priorPose = null;
  let midfieldArrival = null;
  let coach;
  let playerPose = expert && !menuAuto ? expertPose(0, route) : null;
  if (pose) {
    const [x, z, yaw] = pose;
    playerPose = { x, z, yaw };
  }
  // Place the robot before it is loaded so physical preload FUEL stays in its hopper.
  const result = await runGame({ alliance: BLUE, robot: '4414', matchMode: 'practice',
    driver: menuAuto ? 'human' : args.benchmark ? 'external' : args.teacher, driverSkill: 'champs', auto: menuAuto ?? 'none',
    start: args.start, playerPose },
  {
    seed,
    configure(game) {
      if (args.benchmark) {
        const match = game.match;
        const entered = match.fuelEnteredHub.bind(match);
        match.fuelEnteredHub = (alliance, ball, time) => {
          const before = match.fuelPoints(BLUE);
          const ownShot = alliance === BLUE && ball.launch?.by === 'robot'
            && ball.launch.alliance === BLUE && ball.launch.legal;
          entered(alliance, ball, time);
          if (ownShot) {
            const gain = match.fuelPoints(BLUE) - before;
            personalFuel += gain;
            robotFuel[match.isAuto || match.phase === 'autoGap' ? 'auto' : shiftNames[match.shiftIndex()] ?? 'endgame'] += gain;
          }
        };
      }
      if (!args.benchmark) teacherAuto(game.you.ai, game.match);
      if (args.relabel) {
        coach = new OpponentAI({ robot: game.robot, match: game.match, fuel: game.fuel, rules: game.rules,
          strategy: args.teacher, skill: 'champs', shadow: true });
        teacherAuto(coach, game.match);
      }
    },
    trace(game, step) {
      if (args.benchmark) {
        const score = game.match.score[BLUE];
        fuelByPhase.auto = score.autoFuel;
        if (score.teleFuel > teleopFuel) {
          const shift = shiftNames[game.match.shiftIndex()] ?? 'endgame';
          fuelByPhase[shift] += score.teleFuel - teleopFuel;
          teleopFuel = score.teleFuel;
        }
      }
      if (step % interval || !(game.match.isAuto || game.match.isTeleop)) return;
      const state = observedState(game, rnd, args['hopper-occlusion']);
      if (args.benchmark) {
        const robot = game.robot, match = game.match;
        const inZone = robot.inAllianceZone();
        if (menuAuto && match.isAuto && midfieldArrival === null && robot.pos.x >= -1 && Math.abs(robot.pos.z) <= 2) {
          midfieldArrival = +match.phaseTime.toFixed(3);
        }
        const onShift = match.isTeleop && state.hub_lights.blue;
        const progress = personalFuel > priorFuel || robot.stats.intaked > priorIntake;
        noProgress = onShift && !progress ? noProgress + sampleSeconds : 0;
        if (noProgress >= 2.5) activeDrought += sampleSeconds;
        priorFuel = personalFuel;
        priorIntake = robot.stats.intaked;
        if (headingDropout) {
          const endgameTime = match.phaseTime - (TIMING.teleop - TIMING.endgame);
          if (state.phase === 'endgame' && ((endgameTime >= 3.5 && endgameTime < 7.4) || endgameTime >= 9.4)) {
            state.yaw_rad = state.omega_rad_s = null;
          }
          state.position_source = 'field_tags';
          state.yaw_source = state.yaw_rad == null ? 'unknown' : 'rear_rail';
          state.turn_key_s = { ...turnKeys };
        }
        if (args['hopper-false-full'] && robot.stored.length < 11 && (
            (match.isAuto && match.phaseTime > 11 && Math.abs(robot.pos.x - blueHubX) < 1.05)
            || (match.isTeleop && match.phaseTime >= 94 && inZone))) {
          // Reproduce the bright carpet reading near the BUMP and in the late scoring zone.
          state.hopper_fill = .833;
          state.high_hopper_fuel = true;
        }
        phaseStart[state.phase] ??= { cargo: robot.stored.length, home: inZone, x: +robot.pos.x.toFixed(2) };
        const { controls, heading } = decide(state, policy, planner);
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
        const { pass, ...command } = controls.executed;
        if (headingDropout && state.phase === 'endgame') {
          const turn = controls.turn;
          command.omega = turn * FRSIM_HEADING_TURN_RATE;
          if (heading.source === 'turn_key_estimate') counts.recovered_heading = (counts.recovered_heading ?? 0) + 1;
        }
        if (headingDropout && controls.turn) {
          turnKeys[controls.turn > 0 ? 'j' : 'l'] += Math.abs(controls.turn) * sampleSeconds;
        }
        if (command.shoot && Math.hypot(command.vx, command.vz) < .20 && robot.stored.length <= 3) {
          emptyVolley++;
          longestEmptyVolley = Math.max(longestEmptyVolley, emptyVolley);
        } else emptyVolley = 0;
        // The live key is Space in both cases. The game selects its target from the zone.
        const output = { ...command, shoot: command.shoot || pass, pass: false };
        if (menuAuto) game.driver = output;
        else Object.assign(game.robot.cmd, output);
        for (const reason of controls.reasons) guards[reason] = (guards[reason] ?? 0) + 1;
        const { x, z } = game.robot.pos;
        if (game.robot.stored.length >= .65 * game.robot.cfg.storage.capacity && underTrench(x, z, .12)) loadedTrench++;
        if (priorPose !== null) distance += Math.hypot(x - priorPose[0], z - priorPose[1]);
        priorPose = [x, z];
        if (Math.hypot(controls.executed.vx, controls.executed.vz) > .65 && Math.hypot(game.robot.vel.x, game.robot.vel.z) < .25) stopped++;
        counts.frames++;
        if (controls.keys.includes('a') || controls.keys.includes('d')
            || (controls.keys.includes('analog') && Math.abs(controls.executed.vz) > .25)) counts.lateral++;
        if (controls.turn) counts.turns++;
        if (controls.executed.shoot) counts.shoot++;
        if (controls.executed.pass) counts.feed++;
        return;
      }
      const { obs } = liveObservation(state, policy);
      const action = cmdToAction(game.robot, game.robot.cmd);
      rows.push(Buffer.from(obs.buffer, 0, 4 * policy.inDim), Buffer.from(action.buffer));
    },
  });
  if (args.out) await writeFile(args.out, Buffer.concat(rows));
  if (args.benchmark) {
    console.log(JSON.stringify({ seed, start: args.start, pose, drive: args.drive, hopper_occlusion: Boolean(args['hopper-occlusion']),
      solo_plan: solo, solo_feed: feed, expert_cycles: expert, expert_route: args['expert-route'],
      menu_auto: menuAuto, auto_midfield_s: menuAuto ? midfieldArrival : undefined,
      hopper_false_full: Boolean(args['hopper-false-full']),
      endgame_heading_dropout: headingDropout, heading_budget_s: headingBudget,
      reward: { robot_fuel: personalFuel, fuel_by_phase: robotFuel, active_drought_s: +activeDrought.toFixed(2),
        idle_cost_per_second: idleCost, foul_points_given: result.blue.foulPtsGiven,
        total: +(personalFuel - idleCost * activeDrought - result.blue.foulPtsGiven).toFixed(3) },
      phase_start: phaseStart, sample_hz: 1 / sampleSeconds,
      longest_empty_volley_s: +(longestEmptyVolley * sampleSeconds).toFixed(2),
      fuel_by_phase: fuelByPhase, controls: counts, guards,
      traveled_m: +distance.toFixed(1), commanded_still_s: +(stopped * sampleSeconds).toFixed(1),
      loaded_trench_s: +(loadedTrench * sampleSeconds).toFixed(1), blue: result.blue, robot: result.robots[0] }));
    return;
  }
  console.log(JSON.stringify({ seed, start: args.start, pose, samples: rows.length / 2,
    teacher: args.teacher, blue: result.blue, robot: result.robots[0] }));
}

await main();
