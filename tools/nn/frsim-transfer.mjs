// Collect partial-observation demonstrations or play a transfer benchmark in the project simulator.
import { appendFileSync, readFileSync } from 'node:fs';
import { writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { mulberry32, runGame } from '../headless.mjs';
import { BLUE, FUEL, HUB, RED, PHYSICS_DT, TIMING } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { DECISION_DT, cmdToAction } from '../../js/nn/obs.js';
import { OpponentAI } from '../../js/opponent.js';
import { underTrench } from '../../js/nav.js';
import { PoseBridge, decide, liveObservation, loadLivePolicy, seen } from './frsim-live-policy.mjs';
import { DEFAULT_HEADING_BUDGET, DrivePlanner, FRSIM_HEADING_TURN_RATE } from './frsim-drive-planner.mjs';
import { ExpertCycles, expertPose, loadExpertRoute } from './frsim-expert-cycles.mjs';
import { AdaptiveCycles } from './frsim-adaptive-cycles.mjs';
import { OptionPolicy, ROUTE_OBS_DIM, ROUTE_OPTIONS } from './frsim-option-policy.mjs';
import { DemoRecorder, DriverPolicy, RouteThroughDriver } from './frsim-driver.mjs';
import { GuidedStart, PlayerPath } from './frsim-lessons.mjs';
import { LateShift, practiceField, SeekTurns, startMoment, takeMoment } from './frsim-practice.mjs';
import { stagedFuel } from './frsim-fuel-world.mjs';
import { loadParams } from './frsim-params.mjs';
import { FRSIM_4414, FRSIM_FUEL, FRSIM_HUB, frsim4414, FrsimAim, FrsimHub } from './frsim-4414-model.mjs';
import { liveVision, LiveFlaws, liveFlawSettings } from './frsim-live-flaws.mjs';

const shiftNames = ['transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame'];
const defaultPolicy = 'js/nn/shared/all-robot-model.json';
const tick = Math.round(DECISION_DT / PHYSICS_DT);
const blueHubX = +Field.hubCenter(BLUE).x.toFixed(3);

// eyes: 0 the simulator's own camera, which detects 74% of the FUEL in its image; 1 live vision; 2 as it was until 2026-12-16.
// live: the live flaws' settings (frsim-live-flaws.mjs) when they are on; trailing: the follow camera's view of the pose.
function observedState(game, rnd, occlusion, live = null, trailing = null) {
  const { robot, match, fuel } = game;
  const noise = scale => (rnd() - .5) * 2 * scale;
  const eyes = live?.live_vision ?? 0, off = live?.pose_noise_m ?? .10, offSpeed = live?.speed_noise_mps ?? .22;
  const x = trailing?.x ?? robot.pos.x, z = trailing?.z ?? robot.pos.z;
  const f = rnd() < .90 ? 1 : -1;
  const c = Math.cos(.5063), s = Math.sin(.5063);
  const camera = { center: [x - f * 3.640, 2.5263, z],
    basis: [[0, 0, f], [-s * f, -c, 0], [c * f, -s, 0]], focal: 553.59,
    optical_center: [639.5, 375.5], size: [1280, 692], mask: [567, 312, 713, 469] };
  const balls = [];
  const vision = eyes ? liveVision(fuel.balls.filter(b => b.state === 'field' && !b.held && b.pos.y < .25).map(b => [b.pos.x, b.pos.z]), eyes === 2) : null;
  for (const ball of fuel.balls) {
    const p = ball.pos;
    if (ball.state === 'field' && !ball.held && p.y < .25 && seen(p.x, p.z, camera)
        && rnd() < (vision ? vision(p.x, p.z, camera) : .74)) {
      balls.push([p.x + noise(.10), p.z + noise(.10)]);
    }
  }
  const fill = robot.stored.length / robot.cfg.storage.capacity;
  const state = {
    capture_s: match.t,
    score_age_s: 0,
    position_x_m: x + noise(off), position_z_m: z + noise(off),
    yaw_rad: rnd() < .06 ? null : robot.yaw + noise(.25),
    true_yaw: robot.yaw, // for the live flaws; taken out before the controller sees the frame
    omega_rad_s: rnd() < .12 ? null : robot.omega + noise(.20),
    velocity_mps: rnd() < .10 ? null : [(trailing?.vx ?? robot.vel.x) + noise(offSpeed), (trailing?.vz ?? robot.vel.z) + noise(offSpeed)],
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

/** The simulator's own state, as a reader of the game's memory would get it. */
function trueState(game) {
  const { robot, fuel } = game;
  return { x: robot.pos.x, z: robot.pos.z, yaw: robot.yaw, omega: robot.omega, velocity: [robot.vel.x, robot.vel.z],
    fill: robot.stored.length / robot.cfg.storage.capacity, home: robot.inAllianceZone(),
    floor: fuel.balls.filter(b => b.state === 'field' && !b.held && b.pos.y < .25).map(b => [b.pos.x, b.pos.z]) };
}

function trueReadings(s, names) {
  const out = {};
  if (names.has('hopper')) Object.assign(out, { hopper_fill: Math.min(1, s.fill), high_hopper_fuel: s.fill >= .85 });
  if (names.has('pose')) {
    Object.assign(out, { position_x_m: s.x, position_z_m: s.z, velocity_mps: s.velocity, inside_blue_zone: s.home, position_source: 'field_tags' });
  }
  if (names.has('heading')) Object.assign(out, { yaw_rad: s.yaw, omega_rad_s: s.omega, yaw_source: 'rear_rail' });
  if (names.has('map')) out.fuel = s.floor;
  return out;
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
    'keyboard-controls': { type: 'boolean' }, 'delay-frame': { type: 'boolean' },
    'hopper-occlusion': { type: 'boolean' },
    'hopper-false-full': { type: 'boolean' },
    'endgame-heading-dropout': { type: 'boolean' },
    'heading-budget': { type: 'string' },
    'active-idle-cost': { type: 'string', default: '.6' },
    'solo-plan': { type: 'boolean' },
    'solo-feed': { type: 'boolean' },
    'adaptive-cycles': { type: 'boolean' },
    'expert-cycles': { type: 'boolean' },
    // The seeing AI's decision weights (frsim-adaptive-cycles.mjs BRAIN_WEIGHTS): JSON, or a file holding it.
    'brain-weights': { type: 'string' },
    // --opponent scorer|defense|hybrid: a red AI robot (js/opponent.js) on the field, for competitive tests
    opponent: { type: 'string' }, 'opp-robot': { type: 'string', default: '1678' },
    // A PPO-trained policy over the seeing AI's behaviours (frsim-ppo.py); --explore samples its choices and
    // --rollout writes them, with the score at each, for the learner.
    'option-policy': { type: 'string' },
    // The learned driver (frsim-driver.py) plays in place of the route; --record-demo records the route for it to copy.
    'driver-policy': { type: 'string' },
    'record-demo': { type: 'string' },
    'demo-perturb': { type: 'string' },
    'demo-mix': { type: 'string' },
    // A practice field (frsim-practice.mjs): --vary SEED moves the FUEL, the start and the HUB's roll-out;
    // --vary-fuel keeps our usual start. --seek S: while exploring, a turn at a pile about every S seconds.
    vary: { type: 'string' },
    'vary-fuel': { type: 'boolean' },
    seek: { type: 'string' },
    // --guide LESSONS.json --guide-until T: while exploring, that player's path drives until T (frsim-lessons.mjs GuidedStart)
    guide: { type: 'string' },
    'guide-until': { type: 'string', default: '10' },
    // --late-auto T: while exploring, AUTO is played at home as late in shift 2 until T (frsim-practice.mjs LateShift)
    'late-auto': { type: 'string' },
    // how much like the last one each exploring draw is (frsim-driver.mjs draw)
    'explore-memory': { type: 'string', default: '0' },
    // --moments OUT writes a moment every 4 s from the transition on; --moment FILE#N starts from the Nth moment of
    // one, and --until T ends the match at match time T (the rollout says it was cut, so the trainer looks past it).
    moments: { type: 'string' },
    moment: { type: 'string' },
    until: { type: 'string' },
    explore: { type: 'boolean' },
    rollout: { type: 'string' },
    'expert-route': { type: 'string' },
    params: { type: 'string' },
    fps: { type: 'string', default: '6' },
    // FUEL's speed across the carpet as it leaves the HUB (js/fuel.js hubExitScale), and the largest turn of
    // its direction. FRSim REBUILT's HUB, as this driver plays it, rests them a median 2.9 m past its centre
    // and 1.2 m to either side (9 replays of the 2026-12-09 batch; tools/nn/frsim_replay_fuel.py). This
    // game's own HUB (1, no turn) rolls them to 4.2 m in a strip 0.5 m to either side. 0.75 with no turn
    // (until 2026-12-09) got the distance but not the spread, so the dark-shift routes found a pile behind
    // the HUB half as big again as live's. 0.85 with turns of up to 80 degrees rests them 2.8 m past and
    // 1.1 m out. The expert's dense pile stopped them at 2.4 m.
    'hub-exit-scale': { type: 'string', default: String(FRSIM_FUEL.exit) },
    // FUEL's rolling resistance on the carpet, m/s2 (frsim-4414-model.mjs FRSIM_FUEL). 0.35 with --hub-exit-scale 0.85 is
    // as the benchmark played until 2026-12-17
    'fuel-roll': { type: 'string', default: String(FRSIM_FUEL.roll) },
    // The largest turn, in degrees either way, of a FUEL's direction as it leaves the HUB (js/fuel.js hubExitSpread).
    'hub-exit-spread': { type: 'string', default: '80' },
    // The 4414: 'frsim' plays as FRSim's (14 FUEL a second, 115 aboard: frsim-4414-model.mjs); 'physical'
    // is this game's own, whose Dye Rotor feeds 9 a second over a full load and holds 88
    shooter: { type: 'string', default: 'frsim' },
    // How the robot aims: 'truth' from its true pose and velocity, as FRSim's robot does (its replays score
    // all but about 1% of what it fires in the lit periods, on the move too); 'estimate' from this game's
    // localization model (js/localize.js), whose pose noise made 10-12% of the shots in shifts 2 and 4
    // miss (shots on the move at 2-2.5 m/s: 86.5% in). Live-mode forecasts were about 40 points low with it.
    aim: { type: 'string', default: 'truth' },
    // Intake overrides for the FRSim 4414, as JSON: '{"squeeze":1.5}' (inches the roller grabs FUEL within).
    'frsim-intake': { type: 'string' },
    // changes to when FRSim's HUB counts a FUEL (frsim-4414-model.mjs FRSIM_HUB), as JSON.
    // {"count_s":0,"grace_s":3,"miss":0} is this game's own HUB, as the benchmark played until 2026-12-17
    'frsim-hub': { type: 'string' },
    // changes to how a change of velocity slows its shooter (frsim-4414-model.mjs FRSIM_AIM), as JSON. {"share":[[0,1]]}
    // switches it off (its turret and flywheel still don't wait, as they did until 2026-12-17)
    'frsim-aim': { type: 'string' },
    // changes to the FRSim 4414's drivetrain (frsim-4414-model.mjs FRSIM_DRIVE), as JSON
    'frsim-drive': { type: 'string' },
    // Play with the live system's measured flaws (frsim-live-flaws.mjs): a late AUTO start, FRSim's input
    // lag, a late HUD, lost poses and false hopper readings. --live-flaws '{"hud_lag_s":0}' changes one.
    live: { type: 'boolean' },
    'live-flaws': { type: 'string' },
    // --truth hopper,pose,heading,map: give the controller the simulator's own value of these in place of what live
    // vision would read (after the live flaws, so every random draw stays the same), to see what a better reading of
    // each is worth. map: the world model's map set to the true FUEL each frame. pose also needs the position gaps off:
    // --live-flaws '{"pose_gap_net":0,"pose_gap_rate":0}'.
    truth: { type: 'string' },
  } });
  const seed = Number(args.seed), pose = args.pose?.split(',').map(Number);
  const headingBudget = Number(args['heading-budget'] ?? DEFAULT_HEADING_BUDGET);
  const idleCost = Number(args['active-idle-cost']);
  const fps = Number(args.fps);
  const hubExitScale = Number(args['hub-exit-scale']);
  if (!(hubExitScale > 0 && hubExitScale <= 1.5)) throw new Error('Expected --hub-exit-scale from 0 to 1.5');
  const hubExitSpread = Number(args['hub-exit-spread']);
  if (!(hubExitSpread >= 0 && hubExitSpread <= 90)) throw new Error('Expected --hub-exit-spread from 0 to 90 degrees');
  if (!['frsim', 'physical'].includes(args.shooter)) throw new Error('--shooter must be frsim or physical');
  if (!['truth', 'estimate'].includes(args.aim)) throw new Error('--aim must be truth or estimate');
  // (js/localize.js reads AIMTRUTH when each robot is built)
  if (args.aim === 'truth') process.env.AIMTRUTH = '1';
  else delete process.env.AIMTRUTH;
  // The game looks the robot up when the match starts (js/game.js cfgOf). Planners that read robot.cfg then
  // see 115 FUEL where the live controller assumes 88.
  if (args.shooter === 'frsim') {
    const intake = args['frsim-intake'] ? JSON.parse(args['frsim-intake']) : FRSIM_4414.intake;
    ROBOTS['4414'] = frsim4414(ROBOTS['4414'], { ...FRSIM_4414, intake,
      drive: { ...FRSIM_4414.drive, ...(args['frsim-drive'] ? JSON.parse(args['frsim-drive']) : {}) } });
  }
  const hubRule = { ...FRSIM_HUB, ...(args['frsim-hub'] ? JSON.parse(args['frsim-hub']) : {}) };
  if (args.benchmark) HUB.scoreGrace = hubRule.grace_s;
  if (args.benchmark) FUEL.rollDecel = Number(args['fuel-roll']);
  let frsimHub = null;
  const frsimAim = args.benchmark && args.shooter === 'frsim' ? new FrsimAim(PHYSICS_DT, args['frsim-aim'] ? JSON.parse(args['frsim-aim']) : {}) : null;
  if (!Number.isInteger(seed) || (pose && (pose.length !== 3 || !pose.every(Number.isFinite)))) {
    throw new Error('Expected integer --seed and optional --pose X,Z,YAW');
  }
  if ((!args.benchmark || args.relabel) && !args.out) throw new Error('Pass --out FILE to save one demonstration');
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
  const adaptive = Boolean(args['adaptive-cycles']);
  const solo = feed || Boolean(args['solo-plan']);
  const keyboard = Boolean(args['keyboard-controls']);
  const delayedFrame = Boolean(args['delay-frame']);
  if (keyboard && !adaptive) throw new Error('--keyboard-controls needs --adaptive-cycles');
  if (delayedFrame && !args.benchmark) throw new Error('--delay-frame needs --benchmark');
  const truth = new Set((args.truth ?? '').split(',').filter(Boolean));
  for (const name of truth) {
    if (!['hopper', 'pose', 'heading', 'map'].includes(name)) throw new Error(`--truth knows hopper, pose, heading and map, not ${name}`);
  }
  if (truth.size && (!args.benchmark || args['hopper-false-full'])) throw new Error('--truth needs --benchmark without forced hopper errors');
  const liveFlaws = liveFlawSettings(args['live-flaws'] ?? (args.live ? '' : null));
  if (liveFlaws && (!args.benchmark || !delayedFrame)) throw new Error('--live needs --benchmark and --delay-frame');
  if (adaptive && (expert || !args.benchmark || !feed || args.drive !== 'analog')) {
    throw new Error('Adaptive cycles use --benchmark --solo-feed --drive analog without --expert-cycles');
  }
  if (expert && (!args.benchmark || !feed || args.drive !== 'analog')) {
    throw new Error('Expert cycles use --benchmark --solo-feed --drive analog');
  }
  if (args['expert-route'] && !expert) throw new Error('--expert-route needs --expert-cycles');
  const route = args['expert-route'] ? loadExpertRoute(args['expert-route']) : undefined;
  if (args.params !== undefined && !expert) throw new Error('--params tunes the --expert-cycles controller');
  if (args['brain-weights'] !== undefined && !adaptive) throw new Error('--brain-weights tunes the --adaptive-cycles controller');
  const brain = args['brain-weights'] === undefined ? {} : JSON.parse(args['brain-weights'].trim().startsWith('{')
    ? args['brain-weights'] : readFileSync(args['brain-weights'], 'utf8'));
  const params = loadParams(args.params);
  if (solo && (!args.benchmark || args.drive === 'legacy')) {
    throw new Error('Solo planning needs --benchmark with the pace or analog controller');
  }
  const headingDropout = Boolean(args['endgame-heading-dropout']);
  if ((headingDropout || args['heading-budget'] != null) && (!args.benchmark || !feed || args.drive !== 'pace')) {
    throw new Error('Heading dropout tests use the --benchmark --solo-feed keyboard controller');
  }
  const { policy, metadata } = await loadLivePolicy(args.policy, args.adapter);
  const rnd = mulberry32(seed ^ 0x7ab32f4c);
  const flaws = liveFlaws ? new LiveFlaws(liveFlaws, seed) : null;
  const rows = [];
  const interval = args.benchmark ? Math.round(1 / (fps * PHYSICS_DT)) : tick;
  const sampleSeconds = interval * PHYSICS_DT;
  const turnKeys = { j: 0, l: 0 };
  const counts = { lateral: 0, turns: 0, shoot: 0, feed: 0, frames: 0 };
  if (args['option-policy'] !== undefined && !adaptive && !expert) {
    throw new Error('--option-policy drives the --adaptive-cycles or --expert-cycles controller');
  }
  // With --expert-cycles the policy chooses between the route and the seeing AI (frsim-ppo.py --base route).
  const optionPolicy = args['option-policy'] === undefined ? null : new OptionPolicy(
    JSON.parse(readFileSync(args['option-policy'], 'utf8')), { explore: Boolean(args.explore), random: mulberry32(seed * 7919 + 17),
      ...(expert ? { options: ROUTE_OPTIONS, obsDim: ROUTE_OBS_DIM } : {}) });
  if ((args['driver-policy'] !== undefined || args['record-demo'] !== undefined) && !expert) {
    throw new Error('--driver-policy and --record-demo run inside the --expert-cycles controller');
  }
  const driverPolicy = args['driver-policy'] === undefined ? null
    : args['driver-policy'] === 'route' ? new RouteThroughDriver()
    : args['driver-policy'].startsWith('player:') ? new PlayerPath(JSON.parse(readFileSync(args['driver-policy'].slice(7), 'utf8'))) : new DriverPolicy(
    JSON.parse(readFileSync(args['driver-policy'], 'utf8')), { explore: Boolean(args.explore), random: mulberry32(seed * 7919 + 29),
      memory: Number(args['explore-memory']) });
  const demo = args['record-demo'] === undefined ? null : new DemoRecorder(
    { perturb: Number(args['demo-perturb'] ?? 0), mix: Number(args['demo-mix'] ?? 0), random: mulberry32(seed * 6151 + 3) });
  if (driverPolicy && args.guide) driverPolicy.seek = new GuidedStart(JSON.parse(readFileSync(args.guide, 'utf8')), Number(args['guide-until']));
  else if (driverPolicy && args['late-auto'] !== undefined) driverPolicy.seek = new LateShift(driverPolicy, Number(args['late-auto']));
  else if (driverPolicy && args.seek !== undefined) driverPolicy.seek = new SeekTurns(mulberry32(seed * 4073 + 11), Number(args.seek));
  let driverSeen = 0, demoSeen = 0;
  const planner = adaptive ? new AdaptiveCycles(ROBOTS['4414'].drive.maxSpeed,
      { teacher: metadata.transfer?.replay_teacher, weights: brain.weights ?? brain, policy: optionPolicy })
    : expert ? new ExpertCycles({ speed: ROBOTS['4414'].drive.maxSpeed, route, params, policy: optionPolicy, driver: driverPolicy, demo }) : args.drive === 'legacy' ? null : new DrivePlanner({
    analog: args.drive === 'analog', solo, feed, headingBudget,
  });
  // pose_bridge_s: the live controller's dead reckoning through position dropouts (frsim-live-policy.mjs).
  const bridge = expert && params.pose_bridge_s > 0 ? new PoseBridge(params.pose_bridge_s) : null;
  const fuelByPhase = Object.fromEntries(['auto', ...shiftNames].map(shift => [shift, 0]));
  const phaseStart = {};
  // Seconds of each period spent firing with a load, carrying a load without firing, empty, and away from home.
  const timeUse = {};
  const blueLineX = Field.allianceLineX(BLUE);
  let teleopFuel = 0;
  const robotFuel = Object.fromEntries(['auto', ...shiftNames].map(phase => [phase, 0]));
  let personalFuel = 0, priorFuel = 0, priorIntake = 0;
  // (FRSIM_SHOTS=path: one line per shot at the HUB, where the robot was and whether it scored, for calibration)
  const shotLog = [];
  let noProgress = 0, activeDrought = 0;
  let emptyVolley = 0, longestEmptyVolley = 0;
  const guards = {};
  let distance = 0, stopped = 0, loadedTrench = 0;
  let priorPose = null;
  let priorObservation = null, priorTruth = null;
  let pushed = false;
  let tracedPhase = null, tracedHalf = null;
  let coach;
  let playerPose = expert ? expertPose(0, route) : null;
  if (pose) {
    const [x, z, yaw] = pose;
    playerPose = { x, z, yaw };
  }
  // Drawn before the match so the start pose is known; the FUEL is moved once the game has staged it.
  const practice = args.vary === undefined ? null : practiceField(mulberry32(Number(args.vary) * 9176 + 5), 400, stagedFuel().slice(0, -48));
  if (practice && !args['vary-fuel']) {
    const [x, z, yaw] = practice.start;
    playerPose = { x, z, yaw };
  }
  const [momentFile, momentIndex] = (args.moment ?? '').split('#');
  const moment = momentFile ? JSON.parse(readFileSync(momentFile, 'utf8')).moments[Number(momentIndex)] : null;
  if (moment) playerPose = { x: moment.x, z: moment.z, yaw: moment.yaw };
  const until = args.until === undefined ? Infinity : Number(args.until);
  const moments = [];
  let cut = false;
  // Place the robot before it is loaded so physical preload FUEL stays in its hopper.
  const opponent = args.opponent ?? null;
  if (opponent && !['scorer', 'defense', 'hybrid'].includes(opponent)) throw new Error('--opponent is scorer, defense or hybrid');
  const result = await runGame({ alliance: BLUE, robot: '4414', matchMode: opponent ? '1v1' : 'practice',
    driver: args.benchmark ? 'external' : args.teacher, driverSkill: 'champs', auto: 'none',
    start: args.start, playerPose, ...(moment ? { preload: Math.min(8, moment.hopper) } : {}),
    ...(opponent ? { opponent, oppRobot: args['opp-robot'], oppSkill: 'champs' } : {}) },
  {
    seed,
    configure(game) {
      game.fuel.hubExitScale = hubExitScale;
      game.fuel.hubExitSpread = hubExitSpread * Math.PI / 180;
      if (practice) {
        game.fuel.hubExitScale *= practice.exitScale;
        game.fuel.hubExitSpread = Math.max(0, Math.min(90, hubExitSpread + practice.exitSpread)) * Math.PI / 180;
        const neutral = game.fuel.balls.filter(b => b.state === 'field' && Math.abs(b.pos.x) < 2);
        practice.points.forEach(([x, z], k) => { if (neutral[k]) game.fuel._place(neutral[k], x, neutral[k].pos.y, z); });
        planner?.world?.restage(game.fuel.balls.filter(b => b.state === 'field').map(b => [b.pos.x, b.pos.z]));
      }
      if (moment) {
        startMoment(game, moment);
        planner?.world?.restage(game.fuel.balls.filter(b => b.state === 'field').map(b => [b.pos.x, b.pos.z]));
      }
      if (args.benchmark && process.env.FRSIM_SHOTS) {
        const launch = game.fuel.launch.bind(game.fuel);
        game.fuel.launch = (b, pos, vel, info = {}) => {
          launch(b, pos, vel, info);
          if (info.by !== 'robot' || info.mode === 'pass') return;
          const r = game.robot, m = game.match;
          b._shot = { t: +m.t.toFixed(2), phase: m.phase, x: +r.pos.x.toFixed(2), z: +r.pos.z.toFixed(2),
            speed: +Math.hypot(r.vel.x, r.vel.z).toFixed(2), legal: info.legal, height: +pos.y.toFixed(2),
            fly: r.shot?.v ? +(r.flywheel / r.shot.v).toFixed(3) : null, entered: null, counted: null };
          shotLog.push(b._shot);
        };
      }
      if (args.benchmark) {
        const match = game.match;
        const entered = match.fuelEnteredHub.bind(match);
        match.fuelEnteredHub = (alliance, ball, time) => {
          const before = match.fuelPoints(BLUE);
          const ownShot = alliance === BLUE && ball.launch?.by === 'robot'
            && ball.launch.alliance === BLUE && ball.launch.legal;
          entered(alliance, ball, time);
          if (ball._shot && alliance === BLUE) {
            ball._shot.entered = +time.toFixed(2);
            ball._shot.counted = match.fuelPoints(BLUE) > before;
            ball._shot = null;
          }
          if (ownShot) {
            const gain = match.fuelPoints(BLUE) - before;
            personalFuel += gain;
            robotFuel[match.isAuto || match.phase === 'autoGap' ? 'auto' : shiftNames[match.shiftIndex()] ?? 'endgame'] += gain;
          }
        };
        frsimHub = new FrsimHub(match.fuelEnteredHub, mulberry32(seed * 4423 + 41), hubRule);
        match.fuelEnteredHub = (alliance, ball, time) => {
          frsimHub.enter(alliance, ball, time, ball._speed ?? 0);
          ball._shot = ball._speed = null;
        };
        // How fast the robot that fired it was going, for the misses. A physical robot's FUEL leaves by release().
        for (const name of ['launch', 'release']) {
          const fire = game.fuel[name].bind(game.fuel);
          game.fuel[name] = (b, ...rest) => {
            fire(b, ...rest);
            const { by, robot } = rest.at(-1) ?? {};
            b._speed = by === 'robot' && robot ? Math.hypot(robot.vel.x, robot.vel.z) : null;
          };
        }
      }
      if (!args.benchmark) teacherAuto(game.you.ai, game.match);
      if (args.relabel) {
        coach = new OpponentAI({ robot: game.robot, match: game.match, fuel: game.fuel, rules: game.rules,
          strategy: args.teacher, skill: 'champs', shadow: true });
        teacherAuto(coach, game.match);
      }
    },
    trace(game, step) {
      frsimHub?.step(game.match.t);
      frsimAim?.step(game.robot);
      if (args.benchmark) {
        const score = game.match.score[BLUE];
        fuelByPhase.auto = score.autoFuel;
        if (score.teleFuel > teleopFuel) {
          const shift = shiftNames[game.match.shiftIndex()] ?? 'endgame';
          fuelByPhase[shift] += score.teleFuel - teleopFuel;
          teleopFuel = score.teleFuel;
        }
      }
      flaws?.drive(game.robot.cmd, game.match.t, PHYSICS_DT);
      // A player's path drives for a while (--guide): exactly where they were, pushing what they pushed.
      if (args.guide && (game.match.isAuto || game.match.isTeleop)) {
        driverPolicy.seek.carry(game.robot, game.match.isAuto ? game.match.phaseTime : game.match.phaseTime + TIMING.auto + TIMING.autoGap, PHYSICS_DT);
      }
      if (args.moments && game.match.isTeleop && step % Math.round(4 / PHYSICS_DT) === 0 && game.match.phaseTime < TIMING.teleop - 4) moments.push(takeMoment(game));
      if (game.match.isTeleop && game.match.phaseTime + TIMING.auto + TIMING.autoGap >= until) {
        cut = true;
        game.match._go('done');
        return;
      }
      // The driver's first move, held while FRSim counts down to a period (hold_starts).
      const held = flaws && planner?.driver?.evaluate && planner.params.hold_starts ? (phase) => {
        const decision = decide({ ...observedState(game, rnd, false, liveFlaws), phase, clock_s: phase === 'auto' ? TIMING.auto : TIMING.teleop,
          clock_age_s: 0, hub_lights: { [BLUE]: true, [RED]: true }, fuel: [], hold_start: true }, policy, planner);
        const { pass, ...command } = decision.controls.executed;
        return { ...command, shoot: command.shoot || pass, pass: false };
      } : null;
      const waiting = !held || step % interval ? null : game.match.phase === 'pre' ? 'auto' : game.match.phase === 'autoGap' ? 'transition' : null;
      if (waiting && game.match.phaseTime > 1) {
        flaws.send(game.match.t, held(waiting));
        return;
      }
      if (step % interval || !(game.match.isAuto || game.match.isTeleop)) return;
      const seenTruth = truth.size ? (delayedFrame && priorTruth) || trueState(game) : null;
      if (truth.size) priorTruth = trueState(game);
      const current = observedState(game, rnd, args['hopper-occlusion'], liveFlaws, flaws?.follow(game.match.t, game.robot.pos.x, game.robot.pos.z) ?? null);
      let state = delayedFrame && priorObservation?.phase === current.phase ? priorObservation : current;
      if (delayedFrame) state.frame_age_ms = Math.round(1_000 * (current.capture_s - state.capture_s));
      priorObservation = current;
      // The live flaws change what the controller sees, not the true state the next frame is delayed from.
      if (flaws) state = { ...state };
      if (args.benchmark) {
        const robot = game.robot, match = game.match;
        const inZone = robot.inAllianceZone();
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
        const truePhase = state.phase;
        phaseStart[truePhase] ??= { cargo: robot.stored.length, home: inZone, x: +robot.pos.x.toFixed(2),
          zone_fuel: game.fuel.balls.filter(b => b.state === 'field' && b.pos.x < blueLineX).length };
        // As measured live: of the frames whose stick asked for over 0.6 of full speed, how many found the
        // robot (one frame later) still under 0.25 m/s. Live: 9.2%.
        if (pushed) {
          counts.pushes = (counts.pushes ?? 0) + 1;
          if (Math.hypot(robot.vel.x, robot.vel.z) < .25) counts.stalls = (counts.stalls ?? 0) + 1;
        }
        pushed = false;
        if (flaws?.frame(match, state, current, robot.stored.length / robot.cfg.storage.capacity,
          { bridge: Boolean(bridge), held })) return;
        // What the frame would have shown read perfectly: one frame old, as everything else the controller gets.
        if (truth.size) Object.assign(state, trueReadings(seenTruth, truth));
        if (truth.has('map')) planner?.world?.restage(seenTruth.floor);
        delete state.true_yaw;
        const decision = decide(state, policy, planner, bridge);
        // What the simulator knows at each learned decision, for the trainer's reward (never shown to the driver).
        const sim = () => ({ fuel: personalFuel, intaked: robot.stats.intaked, passes: robot.stats.passes,
          hopper: robot.stored.length, home: game.fuel.balls.filter(b => b.state === 'field' && b.pos.x < blueLineX).length,
          x: +robot.pos.x.toFixed(3), z: +robot.pos.z.toFixed(3) });
        if (driverPolicy && driverPolicy.steps.length > driverSeen) {
          driverPolicy.steps.at(-1).sim = sim();
          driverSeen = driverPolicy.steps.length;
        }
        if (demo && demo.decisions.length > demoSeen) {
          demo.decisions.at(-1).sim = sim();
          demoSeen = demo.decisions.length;
        }
        if (decision.no_pose) {
          flaws.idle(match.t);
          return;
        }
        const { controls, heading } = decision;
        if (process.env.FRSIM_TRACE) {
          // Opt-in per-step trace for debugging a controller: FRSIM_TRACE=path/to/trace.jsonl
          const plan = controls.solo_plan;
          appendFileSync(process.env.FRSIM_TRACE, JSON.stringify({ t: +state.capture_s.toFixed(2), now: +match.t.toFixed(3), cmd: ['vx', 'vz', 'omega'].map(k => +(controls?.executed?.[k] ?? 0).toFixed(2)), phase: state.phase,
            clock: state.clock_s, lit: state.hub_lights.blue, x: +robot.pos.x.toFixed(2), z: +robot.pos.z.toFixed(2),
            cargo: robot.stored.length, fill: state.hopper_fill, fuel: personalFuel, reasons: controls.reasons.slice(0, process.env.FRSIM_TRACE_ALL ? 99 : 3),
            // (FRSIM_TRACE_ALL=1: every reason; and the heading the controller was given, beside the true one below)
            intake: Boolean(controls.executed?.intake), seenyaw: state.yaw_rad == null ? null : +state.yaw_rad.toFixed(2), ysrc: state.yaw_source,
            plan: plan && { kind: plan.kind, x: plan.target?.x && +plan.target.x.toFixed(2),
              z: plan.target?.z && +plan.target.z.toFixed(2), fuel: plan.expected_fuel ?? null, reason: plan.reason ?? null },
            near: plan?.target ? state.fuel.filter(([fx, fz]) => Math.hypot(fx - plan.target.x, fz - plan.target.z) < 1.2)
              .map(([fx, fz]) => [+fx.toFixed(2), +fz.toFixed(2)]).slice(0, 12) : undefined,
            // (what the camera saw, and the FUEL really on the carpet, for comparing with live logs)
            seen: state.fuel.length, near1: state.fuel.filter(([fx, fz]) => Math.hypot(fx - robot.pos.x, fz - robot.pos.z) < 1).length,
            true1: game.fuel.balls.filter(b => b.state === 'field' && b.pos.y < .25 && Math.hypot(b.pos.x - robot.pos.x, b.pos.z - robot.pos.z) < 1).length,
            carpet: game.fuel.balls.filter(b => b.state === 'field' && b.pos.y < .25 && Math.abs(b.pos.x) < 4.2).length,
            intaked: robot.stats.intaked, shots: robot.stats.shots, speed: +Math.hypot(robot.vel.x, robot.vel.z).toFixed(2),
            shoot: Boolean(controls.executed?.shoot || controls.executed?.pass), yaw: +robot.yaw.toFixed(2),
            // (at each phase's first step, every FUEL on the carpet, and what the camera saw)
            balls: state.phase === tracedPhase ? undefined : game.fuel.balls.filter(b => b.state === 'field' && b.pos.y < .25)
              .map(b => [+b.pos.x.toFixed(2), +b.pos.z.toFixed(2)]),
            seen_balls: state.phase === tracedPhase ? undefined : state.fuel.map(([fx, fz]) => [+fx.toFixed(2), +fz.toFixed(2)]),
            // (FRSIM_TRACE_BALLS=1: every FUEL each half second, in ball order, null when off the FIELD or held,
            // to follow single FUEL out of the HUB as tools/nn/frsim_replay_fuel.py does for FRSim replays)
            all: process.env.FRSIM_TRACE_BALLS && Math.floor(state.capture_s * 2) !== tracedHalf
              ? game.fuel.balls.map(b => b.state === 'field' ? [+b.pos.x.toFixed(2), +b.pos.y.toFixed(2), +b.pos.z.toFixed(2)] : null)
              : undefined,
            // (and the FUEL world model's estimate in 0.5 m squares, when the controller keeps one: fuel_world)
            world: process.env.FRSIM_TRACE_BALLS && planner?.world && Math.floor(state.capture_s * 2) !== tracedHalf
              ? [...planner.world.blocks(.5)].map(([key, amount]) => [key, +amount.toFixed(2)]) : undefined }) + '\n');
          tracedPhase = state.phase;
          tracedHalf = Math.floor(state.capture_s * 2);
        }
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
        let { pass, ...command } = controls.executed;
        if (keyboard) {
          const { keys, turn } = controls.keyboard;
          const forward = Number(keys.includes('w')) - Number(keys.includes('s'));
          const right = Number(keys.includes('d')) - Number(keys.includes('a'));
          const gear = Number(keys.find(key => /^[1-3]$/.test(key)) ?? 4);
          const sign = Math.sign((state.camera?.basis?.[2] ?? state.camera_forward ?? [1])[0]);
          const scale = sign * gear * robot.cfg.drive.maxSpeed / (4 * Math.max(1, Math.hypot(forward, right)));
          pass = pass && keys.includes('space');
          Object.assign(command, { vx: forward * scale, vz: right * scale, omega: turn * 4.8,
            shoot: keys.includes('space') && command.shoot, intake: keys.includes('f'), outtake: keys.includes('o') });
        }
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
        const sent = { ...command, shoot: command.shoot || pass, pass: false };
        if (flaws) flaws.send(match.t, sent);
        else Object.assign(game.robot.cmd, sent);
        pushed = Math.hypot(command.vx, command.vz) > .6 * robot.cfg.drive.maxSpeed;
        const use = timeUse[truePhase] ??= { firing: 0, carrying: 0, empty: 0, away: 0 };
        const loaded = robot.stored.length > 3;
        use[loaded ? (command.shoot && inZone ? 'firing' : 'carrying') : 'empty'] += sampleSeconds;
        if (!inZone) use.away += sampleSeconds;
        for (const reason of controls.reasons) guards[reason] = (guards[reason] ?? 0) + 1;
        const { x, z } = game.robot.pos;
        if (game.robot.stored.length >= .65 * game.robot.cfg.storage.capacity && underTrench(x, z, .12)) loadedTrench++;
        if (priorPose !== null) distance += Math.hypot(x - priorPose[0], z - priorPose[1]);
        priorPose = [x, z];
        if (Math.hypot(command.vx, command.vz) > .65 && Math.hypot(game.robot.vel.x, game.robot.vel.z) < .25) stopped++;
        counts.frames++;
        const keys = keyboard ? controls.keyboard.keys : controls.keys;
        if (keys.includes('a') || keys.includes('d') || (keys.includes('analog') && Math.abs(command.vz) > .25)) counts.lateral++;
        if (command.omega) counts.turns++;
        if (command.shoot) counts.shoot++;
        if (pass) counts.feed++;
        return;
      }
      const { obs } = liveObservation(state, policy);
      const action = cmdToAction(game.robot, game.robot.cmd);
      rows.push(Buffer.from(obs.buffer, 0, 4 * policy.inDim), Buffer.from(action.buffer));
    },
  });
  if (process.env.FRSIM_SHOTS && shotLog.length) appendFileSync(process.env.FRSIM_SHOTS, shotLog.map(s => JSON.stringify({ seed, ...s })).join('\n') + '\n');
  if (args.out) await writeFile(args.out, Buffer.concat(rows));
  if (args.moments) await writeFile(args.moments, JSON.stringify({ seed, final: personalFuel, moments }));
  if (demo) {
    await writeFile(args['record-demo'], JSON.stringify({ seed, final: personalFuel, by_phase: robotFuel,
      turns: demo.turns, decisions: demo.decisions }));
  }
  if (args.rollout) {
    await writeFile(args.rollout, JSON.stringify({ seed, final: personalFuel, cut, by_phase: robotFuel,
      steps: driverPolicy?.steps ?? optionPolicy?.steps ?? [] }));
  }
  if (args.benchmark) {
    console.log(JSON.stringify({ seed, start: args.start, pose, drive: args.drive, hopper_occlusion: Boolean(args['hopper-occlusion']), shooter: args.shooter,
      solo_plan: solo, solo_feed: feed, adaptive_cycles: adaptive, expert_cycles: expert, expert_route: args['expert-route'],
      params: expert ? params : null, recirc_trips: planner?.recirc?.trips ?? 0,
      hopper_false_full: Boolean(args['hopper-false-full']), keyboard_controls: keyboard, delay_frame: delayedFrame,
      live_flaws: liveFlaws, live_flaw_frames: flaws?.counts ?? null, pose_bridge_frames: bridge?.frames ?? null,
      endgame_heading_dropout: headingDropout, heading_budget_s: headingBudget,
      reward: { robot_fuel: personalFuel, fuel_by_phase: robotFuel, active_drought_s: +activeDrought.toFixed(2),
        idle_cost_per_second: idleCost, foul_points_given: result.blue.foulPtsGiven,
        total: +(personalFuel - idleCost * activeDrought - result.blue.foulPtsGiven).toFixed(3) },
      phase_start: phaseStart, sample_hz: 1 / sampleSeconds,
      time_use: Object.fromEntries(Object.entries(timeUse).map(([phase, use]) => [phase,
        Object.fromEntries(Object.entries(use).map(([k, v]) => [k, +v.toFixed(1)]))])),
      longest_empty_volley_s: +(longestEmptyVolley * sampleSeconds).toFixed(2),
      fuel_by_phase: fuelByPhase, controls: counts, guards,
      traveled_m: +distance.toFixed(1), commanded_still_s: +(stopped * sampleSeconds).toFixed(1),
      loaded_trench_s: +(loadedTrench * sampleSeconds).toFixed(1), blue: result.blue, robot: result.robots[0],
      ...(opponent ? { opponent: { strategy: opponent, robot: args['opp-robot'] }, red: result.red,
        margin: result.blue.total - result.red.total } : {}) }));
    return;
  }
  console.log(JSON.stringify({ seed, start: args.start, pose, samples: rows.length / 2,
    teacher: args.teacher, blue: result.blue, robot: result.robots[0] }));
}

await main();
