// Evaluate the simulator's actual policy on each live vision observation.
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { createInterface } from 'node:readline';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { BLUE, HALF_L, HALF_W, TIMING } from '../../js/constants.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { ACT_BIN, FUEL_OBS_GRID, OBS_LAYOUT, actionToCmd, buildObs } from '../../js/nn/obs.js';
import { Policy } from '../../js/nn/policy.js';
import { blueBumperEdge, keyboardCommand } from './frsim-controls.mjs';
import { DrivePlanner } from './frsim-drive-planner.mjs';
import { AdaptiveCycles } from './frsim-adaptive-cycles.mjs';
import { ExpertCycles, expertPose, expertRouteSource, loadExpertRoute } from './frsim-expert-cycles.mjs';
import { seen } from './frsim-fuel-map.mjs';
import { loadParams } from './frsim-params.mjs';

export { seen };

const phases = ['transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame'];
const ends = [130, 105, 80, 55, 30, 0];
const robotCfg = ROBOTS['4414'];
let offset = 0;
const blocks = Object.fromEntries(OBS_LAYOUT.map(([name, size]) => {
  const start = offset;
  offset += size;
  return [name, { start, size }];
}));

export function liveObservation(input, policy) {
  const { position_x_m: x, position_z_m: z, velocity_mps: velocity, hopper_fill: fill,
    yaw_rad: yaw, omega_rad_s: omega,
    inside_blue_zone: inside, phase, clock_s: clock, hub_lights: lights, scores, fuel, camera } = input;
  if (!Number.isFinite(x) || !Number.isFinite(z) || !lights || !scores
    || !Array.isArray(fuel) || (phase !== 'auto' && !phases.includes(phase))) {
    throw new Error('Live inference requires a playing phase, pose and HUD observation');
  }
  const cap = robotCfg.storage.capacity;
  const robot = { cfg: robotCfg, alliance: BLUE, pos: { x, z }, yaw: yaw ?? 0, omega: omega ?? 0,
    vel: { x: velocity?.[0] ?? 0, z: velocity?.[1] ?? 0 },
    stored: { length: (fill ?? 0) * cap }, maxCapacity: () => cap, capacity: () => cap,
    inAllianceZone: () => inside === true };
  const auto = phase === 'auto', shift = phases.indexOf(phase);
  const duration = auto ? TIMING.auto : TIMING.teleop;
  const phaseTime = Number.isFinite(clock) ? duration - Math.min(duration, clock) : 0;
  const match = {
    phase: auto ? 'auto' : 'teleop', phaseTime, shiftIndex: () => shift,
    hubActive: side => lights[side] === true, total: side => scores[side] ?? 0,
    hubNextChange: (side) => {
      if (auto || shift === 0 || clock == null) return null;
      // The last active HUB stays lit when the match moves into End Game.
      const end = shift === 4 && lights[side] === true ? 0 : ends[shift];
      return Math.max(0, clock - end);
    },
  };
  const field = { balls: fuel.map(([x, z]) => ({ state: 'field', pos: { x, y: .075, z } })) };
  const obs = buildObs(robot, null, match, field);

  // Mechanism internals and effective/retracted capacity are unavailable to a screen reader.
  const missing = new Set([9, 10, 11, 12, 13, 14, 16, 17]);
  if (!Number.isFinite(yaw)) [2, 3].forEach(i => missing.add(i));
  if (!Number.isFinite(omega)) missing.add(6);
  if (!velocity) [4, 5].forEach(i => missing.add(i));
  if (fill == null) [7, 8].forEach(i => missing.add(i));
  if (inside == null) missing.add(15);
  const m = blocks.match.start;
  if (clock == null) [2, 3].forEach(i => missing.add(m + i));
  if (lights.blue == null) missing.add(m + 10);
  if (lights.red == null) missing.add(m + 11);
  if (clock == null || shift === 0 || lights.blue == null) missing.add(m + 12);
  if (clock == null || shift === 0 || lights.red == null) missing.add(m + 13);
  if (scores.blue == null || scores.red == null) missing.add(m + 14);
  if (scores.blue == null) missing.add(m + 15);

  // Never encode the unseen half of the field as empty FUEL bins.
  const { egoWidth, egoCell, fieldX, fieldZ } = FUEL_OBS_GRID;
  const c = Math.cos(robot.yaw), s = Math.sin(robot.yaw);
  for (let i = 0; i < egoWidth; i++) for (let j = 0; j < egoWidth; j++) {
    const u = (i + .5 - egoWidth / 2) * egoCell, v = (j + .5 - egoWidth / 2) * egoCell;
    if (!seen(x + c * u + s * v, z - s * u + c * v, camera)) {
      missing.add(blocks.fuelEgo.start + i * egoWidth + j);
    }
  }
  for (let i = 0; i < fieldX; i++) for (let j = 0; j < fieldZ; j++) {
    if (!seen(((i + .5) / fieldX * 2 - 1) * HALF_L, ((j + .5) / fieldZ * 2 - 1) * HALF_W, camera)) {
      missing.add(blocks.fuelField.start + i * fieldZ + j);
    }
  }
  for (let i = Math.min(blocks.fuelNear.size, fuel.length * 2); i < blocks.fuelNear.size; i++) {
    missing.add(blocks.fuelNear.start + i);
  }
  for (let i = 0; i < blocks.fuelZones.size; i++) missing.add(blocks.fuelZones.start + i);
  for (const i of missing) if (i < policy.inDim) obs[i] = policy.mean[i];
  return { obs, robot, missing, imputed: Object.fromEntries(Object.entries(blocks)
    .filter(([, b]) => b.start < policy.inDim)
    .map(([name, b]) => [name, Array.from(missing).filter(i =>
      i >= b.start && i < Math.min(policy.inDim, b.start + b.size)).length])) };
}

/**
 * Bridges short live position dropouts. Live, the pose drops out about 10 times a match, mostly for a
 * frame, longest at midfield where the follow camera sees only the far wall's tags; without a pose the
 * runner releases every key. Here the last pose moves on at the last measured velocity, for at most
 * `seconds`, and the controller keeps driving. The camera stays unknown, so the FUEL map erases nothing
 * it can't see; steering uses the last camera direction (the follow camera always faces the same way).
 */
export class PoseBridge {
  constructor(seconds) {
    this.seconds = seconds;
    this.last = null;
    this.frames = 0;
  }

  fill(input) {
    const { position_x_m: x, position_z_m: z, capture_s: now } = input;
    if (Number.isFinite(x) && Number.isFinite(z)) {
      const velocity = Array.isArray(input.velocity_mps) && input.velocity_mps.every(Number.isFinite)
        ? input.velocity_mps : null;
      const previous = this.last;
      this.last = { t: now, x, z,
        velocity: velocity ?? (previous && now - previous.measured <= .5 ? previous.velocity : [0, 0]),
        measured: velocity ? now : previous?.measured ?? -Infinity,
        forward: input.camera?.basis?.[2] ?? previous?.forward ?? null };
      return input;
    }
    const last = this.last;
    const age = last ? now - last.t : Infinity;
    if (!(age >= 0 && age <= this.seconds) || !last.forward) return null;
    const [vx, vz] = last.velocity;
    const bx = clamp(last.x + vx * age, -HALF_L + .45, HALF_L - .45);
    const bz = clamp(last.z + vz * age, -HALF_W + .45, HALF_W - .45);
    const relative = bx - blueBumperEdge(input.yaw_rad);
    this.frames++;
    return { ...input, position_x_m: bx, position_z_m: bz, position_source: 'dead_reckoning',
      velocity_mps: last.velocity, inside_blue_zone: Math.abs(relative) >= .14 ? relative < 0 : null,
      fuel: Array.isArray(input.fuel) ? input.fuel : [], camera: null, camera_forward: last.forward,
      bridge_age_s: Math.round(age * 1000) / 1000 };
  }
}

const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

/**
 * The controller's command for one observation; `{ no_pose: true }` when it has no position to act on.
 * hold_start: the period named by the observation's phase hasn't begun; the answer is the move to hold until it does.
 */
export function decide(input, policy, planner = null, bridge = null) {
  if (input.hold_start) {
    if (!planner?.driver || !Number.isFinite(input.position_x_m) || !Number.isFinite(input.position_z_m)) return { no_pose: true };
    return { controls: planner.holdStart(liveObservation(input, policy).robot, input), hold_start: true };
  }
  if (bridge) {
    const bridged = bridge.fill(input);
    if (!bridged) return { no_pose: true };
    input = bridged;
  }
  const state = planner ? planner.observe(input) : input;
  const { obs, robot, imputed } = liveObservation(state, policy);
  const { mu, logits } = policy.forward(obs);
  if (![...mu, ...logits].every(Number.isFinite)) throw new Error('Checkpoint produced a non-finite action');
  const probabilities = Object.fromEntries(ACT_BIN.map((key, i) => [key, 1 / (1 + Math.exp(-logits[i]))]));
  const action = [...mu, ...Array.from(logits, v => Number(v > 0))];
  const cmd = actionToCmd(robot, action);
  const controls = planner ? planner.command(robot, cmd, state) : keyboardCommand(robot, cmd, state);
  const load = planner ? { estimate: state.remembered_fill, policyFill: state.hopper_fill,
    carrying: state.carrying_fuel, trenchOpen: state.trench_open, tripIntake: state.trip_intake_s } : null;
  const heading = state.pickup_heading ?? { yaw_rad: state.yaw_rad, source: state.yaw_source };
  const bridged = input.position_source === 'dead_reckoning'
    ? { x: input.position_x_m, z: input.position_z_m, age_s: input.bridge_age_s } : undefined;
  return { action, probabilities, cmd, imputed, load, heading, controls, bridged };
}

export async function loadLivePolicy(path, adapter) {
  const file = resolve(path);
  const raw = await readFile(file);
  const json = JSON.parse(raw.toString('utf8').replace(/^\uFEFF/, ''));
  if (json.format !== 'rebuilt-nn-policy' || !Number.isInteger(json.obsDim)
    || json.obsDim < blocks.fuelZones.start + blocks.fuelZones.size
    || json.obsMean?.length !== json.obsDim || json.obsStd?.length !== json.obsDim) {
    throw new Error('Pass an exported REBUILT policy with the FUEL observation blocks');
  }
  const sha256 = createHash('sha256').update(raw).digest('hex');
  let transfer = null;
  if (adapter) {
    const heads = JSON.parse(await readFile(adapter, 'utf8'));
    const tail = Buffer.from(heads.weights, 'base64');
    if (heads.format !== 'frsim-mlp-heads' || heads.base_sha256 !== sha256
        || (json.arch || 'mlp') !== 'mlp' || tail.length !== 4 * 7 * (json.hidden.at(-1) + 1)) {
      throw new Error('The transfer heads need their original MLP checkpoint');
    }
    const weights = Buffer.from(json.weights, 'base64');
    tail.copy(weights, weights.length - tail.length);
    json.weights = weights.toString('base64');
    transfer = { path: resolve(adapter), sha256: createHash('sha256').update(tail).digest('hex'),
      samples: heads.training.samples, replay_teacher: heads.training.replay_teacher === true };
  }
  const policy = new Policy(json);
  if (policy.recurrent) throw new Error('The live vision adapter currently supports exported MLP policies');
  return { policy, metadata: { checkpoint: file, sha256, transfer,
    version: policy.version, obs_version: json.obsVersion, obs_dim: policy.inDim,
    info: policy.info, architecture: policy.arch } };
}

async function main() {
  const { values, positionals: files } = parseArgs({ allowPositionals: true, options: {
    'solo-feed': { type: 'boolean' },
    'solo-plan': { type: 'boolean' },
    'expert-cycles': { type: 'boolean' },
    'adaptive-cycles': { type: 'boolean' },
    'expert-route': { type: 'string' },
    params: { type: 'string' },
    'brain-weights': { type: 'string' },
  } });
  if (files.length < 1 || files.length > 2) throw new Error('Pass a policy and optional transfer heads');
  const expert = Boolean(values['expert-cycles']);
  const adaptive = Boolean(values['adaptive-cycles']);
  const feed = Boolean(values['solo-feed']);
  const solo = feed || Boolean(values['solo-plan']);
  const routePath = values['expert-route'];
  if (adaptive && (expert || !feed)) throw new Error('--adaptive-cycles requires --solo-feed and its own controller mode');
  if (routePath !== undefined && !expert) throw new Error('--expert-route requires --expert-cycles');
  if (values.params !== undefined && !expert) throw new Error('--params tunes the --expert-cycles controller');
  if (values['brain-weights'] !== undefined && !adaptive) throw new Error('--brain-weights tunes the --adaptive-cycles controller');
  const brain = values['brain-weights'] === undefined ? {} : JSON.parse(values['brain-weights']);
  const params = loadParams(values.params);
  const route = routePath === undefined ? undefined : loadExpertRoute(routePath);
  const { policy, metadata } = await loadLivePolicy(files[0], files[1]);
  const planner = adaptive ? new AdaptiveCycles(robotCfg.drive.maxSpeed,
      { teacher: metadata.transfer?.replay_teacher, weights: brain.weights ?? brain })
    : expert ? new ExpertCycles({ route, params }) : new DrivePlanner({ solo, feed });
  const routeMetadata = route ? { path: resolve(routePath) } : expertRouteSource;
  const bridge = expert && params.pose_bridge_s > 0 ? new PoseBridge(params.pose_bridge_s) : null;
  console.log(JSON.stringify({ ...metadata, solo_plan: solo, solo_feed: feed, adaptive_cycles: adaptive,
    expert_route: expert ? routeMetadata : null,
    expert_route_either_trench: expert && !!route?.opposite_trench_opening,
    expert_route_start: expert ? expertPose(0, route) : null, params: expert ? params : null,
    brain_weights: adaptive ? planner.weights : null }));
  const lines = createInterface({ input: process.stdin });
  for await (const line of lines) {
    if (line.trim()) console.log(JSON.stringify(decide(JSON.parse(line), policy, planner, bridge)));
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  main().catch(error => { console.error(error.message); process.exitCode = 1; });
}
