// Evaluate an existing checkpoint on state recorded by FRSim REBUILT.
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { BLUE, RED, TIMING } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { Match } from '../../js/match.js';
import { tacticalMode } from '../../js/opponent.js';
import { BUMPER_T, ROBOTS } from '../../js/robotConfigs.js';
import { ACT_BIN, OBS_LAYOUT, buildObs, actionToCmd } from '../../js/nn/obs.js';
import { Policy } from '../../js/nn/policy.js';
import { canAskCollectionExit, collectionExit } from './collection-exit.mjs';

const KEYFRAME = 3;
const DELTA = 4;
const FRAME_VERSION = 3;
const STATE_WORDS = 15;
const FUEL_RECORD_BYTES = 12;
const TICKS_PER_SECOND = 60;
const FRAME_TICKS = 2;
const POSITION_SCALE = 2000;
const VELOCITY_SCALE = 1000;
const QUATERNION_SCALE = 32767;
const TELEOP = new Set(['transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame']);
const SIDES = [BLUE, RED];

function requireLayout(condition, message) {
  if (!condition) throw new Error(message);
}

export function readReplay(buffer) {
  requireLayout(buffer.length >= 13 && buffer.toString('ascii', 0, 4) === 'RBRP' && buffer[4] === 2,
                'Expected an RBRP v2 replay');
  const headerEnd = 9 + buffer.readUInt32LE(5);
  requireLayout(headerEnd + 4 <= buffer.length, 'Truncated replay header');
  const header = JSON.parse(buffer.toString('utf8', 9, headerEnd));
  requireLayout(['solo', 'room'].includes(header.meta?.kind) && !header.overflow
                && header.metas?.at(-1)?.[1]?.phase === 'done', 'Expected a completed solo or room replay');
  const roster = header.start?.robots;
  requireLayout(Array.isArray(roster) && roster.length >= 1 && roster.length <= 6
                && new Set(roster.map(r => r.id)).size === roster.length, 'Unsupported replay roster');
  requireLayout(roster.every(r => SIDES.includes(r.alliance) && Number.isSafeInteger(r.id)
    && Number.isSafeInteger(r.partsLen) && r.partsLen >= 0
    && Number.isSafeInteger(r.netLen) && r.netLen >= 0), 'Unsupported robot state layout');
  const fuelCount = header.start.fuelCount;
  requireLayout(Number.isInteger(fuelCount) && fuelCount > 0 && fuelCount <= 4096, 'Unsupported FUEL count');
  const count = buffer.readUInt32LE(headerEnd);
  const endTick = Math.round(header.durationMs * TICKS_PER_SECOND / 1000);
  requireLayout(count > 0 && Math.abs((count - 1) * FRAME_TICKS - endTick) < FRAME_TICKS,
                'Unexpected replay frame count');
  return { buffer, header, roster, fuelCount, count, offset: headerEnd + 4 };
}

function robotState(frame, offset, entry) {
  const i16 = (word) => frame.readInt16LE(offset + 2 * word);
  const pos = { x: i16(0) / POSITION_SCALE, z: i16(2) / POSITION_SCALE };
  const [qx, qy, qz, qw] = [3, 4, 5, 6].map(word => i16(word) / QUATERNION_SCALE);
  const load = i16(13), cap = i16(14);
  requireLayout(Math.abs(Math.hypot(qx, qy, qz, qw) - 1) < .02 && load >= 0 && cap >= 0,
                'Invalid replay robot pose or hopper count');
  const yaw = Math.atan2(2 * (qw * qy + qx * qz), 1 - 2 * (qy * qy + qz * qz));
  const key = String(entry.team), cfg = ROBOTS[key];
  // Match the local observation's bumper clearance test for known robots.
  const xExtent = cfg
    ? (cfg.frame.length / 2 + BUMPER_T) * Math.abs(Math.cos(yaw))
      + (cfg.frame.width / 2 + BUMPER_T) * Math.abs(Math.sin(yaw))
    : 0;
  return {
    id: entry.id, alliance: entry.alliance, cfg: cfg || { key }, pos, yaw,
    vel: { x: i16(7) / VELOCITY_SCALE, z: i16(9) / VELOCITY_SCALE },
    stored: { length: load }, maxCapacity: () => cap, capacity: () => cap,
    inAllianceZone: (side = entry.alliance) => Field.inAllianceZone(side, pos.x + (side === BLUE ? -xExtent : xExtent)),
  };
}

function keyframeState(frame, roster, fuelCount) {
  // V3 keyframes pack every robot's state into a single robot block.
  requireLayout(frame.readUInt16LE(20) === 1 && frame.readUInt16LE(22) === 0, 'Unsupported replay keyframe layout');
  const fuelOffset = 26 + 2 * frame.readUInt16LE(24);
  const stateWords = roster.reduce((sum, r) => sum + STATE_WORDS + r.partsLen + r.netLen, 0);
  requireLayout(26 + 2 * stateWords <= fuelOffset && fuelOffset + 2 + FUEL_RECORD_BYTES * fuelCount <= frame.length
    && frame.readUInt16LE(fuelOffset) === fuelCount, 'Invalid replay FUEL block');
  const fuel = [];
  for (let i = 0; i < fuelCount; i++) {
    const ball = fuelOffset + 2 + i * FUEL_RECORD_BYTES;
    const flags = frame.readUInt16LE(ball);
    requireLayout((flags & 0xfff) === i, 'Unexpected replay FUEL order');
    fuel.push([flags, frame.readInt16LE(ball + 2), frame.readInt16LE(ball + 4), frame.readInt16LE(ball + 6)]);
  }
  return { pose: Buffer.from(frame.subarray(26, fuelOffset)), fuel };
}

function scene(state, roster) {
  let offset = 0;
  const robots = roster.map(entry => {
    const robot = robotState(state.pose, offset, entry);
    offset += 2 * (STATE_WORDS + entry.partsLen + entry.netLen);
    return robot;
  });
  const balls = [];
  for (const [flags, x, y, z] of state.fuel) {
    // The high bits are zero for free field FUEL. Skip held, in-flight and staged FUEL.
    if ((flags >> 12) !== 0 || y > .5 * POSITION_SCALE) continue;
    balls.push({ state: 'field', pos: {
      x: x / POSITION_SCALE, y: y / POSITION_SCALE, z: z / POSITION_SCALE,
    } });
  }
  return { robots, fuel: { balls } };
}

function fuelAction(before, after, robot, evidence) {
  const state = before[0] >> 12, next = after[0] >> 12;
  if (state === 2 && next === 1) evidence.launches++;
  if (state !== 0 || next !== 2) return;
  evidence.pickups++;
  const dx = before[1] / POSITION_SCALE - robot.pos.x, dz = before[3] / POSITION_SCALE - robot.pos.z;
  evidence.spots?.push([dx, dz, before[2] / POSITION_SCALE, robot.yaw]);
  const distance = Math.hypot(dx, dz);
  if (distance < .24 || distance > 1.01 || before[2] > .35 * POSITION_SCALE) return;
  const direction = (dx * Math.cos(robot.yaw) - dz * Math.sin(robot.yaw)) / distance;
  if (direction > .55) evidence.forward++;
  if (direction < -.55) evidence.reverse++;
}

function applyDelta(frame, state, entry, evidence) {
  // Each run uses two bytes for skip and length. A length of zero can skip unchanged words.
  let offset = 22, cursor = 0;
  for (let i = 0; i < frame.readUInt16LE(20); i++) {
    requireLayout(offset + 2 <= frame.length, 'Truncated replay pose run');
    cursor += 2 * frame[offset];
    const bytes = 2 * frame[offset + 1];
    offset += 2;
    requireLayout(cursor + bytes <= state.pose.length && offset + bytes <= frame.length, 'Invalid replay pose run');
    frame.copy(state.pose, cursor, offset, offset + bytes);
    cursor += bytes;
    offset += bytes;
  }
  const robot = robotState(state.pose, 0, entry);
  // Absolute and relative position records, first with rotation data and then without it.
  const changed = new Set();
  for (const recordSize of [12, 9, 10, 7]) {
    requireLayout(offset + 2 <= frame.length, 'Missing replay FUEL delta count');
    const length = frame.readUInt16LE(offset);
    offset += 2;
    requireLayout(length <= state.fuel.length && offset + length * recordSize <= frame.length, 'Invalid replay FUEL delta block');
    const relative = recordSize === 9 || recordSize === 7;
    for (let i = 0; i < length; i++, offset += recordSize) {
      const flags = frame.readUInt16LE(offset);
      const id = flags & 0xfff;
      requireLayout(id < state.fuel.length && !changed.has(id), 'Invalid replay FUEL delta ID');
      changed.add(id);
      const before = state.fuel[id];
      const updated = [flags];
      for (let axis = 0; axis < 3; axis++) {
        updated.push(relative ? before[axis + 1] + frame.readInt8(offset + 2 + axis)
          : frame.readInt16LE(offset + 2 + 2 * axis));
      }
      fuelAction(before, updated, robot, evidence);
      state.fuel[id] = updated;
    }
  }
  requireLayout(offset === frame.length, 'Unexpected bytes after replay FUEL deltas');
}

const NO_ACTIONS = { pickups: 0, launches: 0, forward: 0, reverse: 0 };

/** spots: also list where each FUEL lay, from the robot, when it was picked up ([dx, dz, height, yaw]). */
export function* snapshots({ buffer, header, roster, fuelCount, count, offset }, { step = null, spots = false } = {}) {
  const noActions = () => ({ ...NO_ACTIONS, ...(spots ? { spots: [] } : {}) });
  const dense = step != null;
  requireLayout(!dense || (roster.length === 1 && Number.isSafeInteger(step) && step > 0),
    'Replay delta sampling requires a solo replay and a positive frame step');
  const timeline = header.metas;
  const autoStart = timeline.find(([, meta]) => meta.phase === 'auto')?.[0];
  const teleopStart = timeline.find(([, meta]) => meta.phase === 'transition')?.[0];
  requireLayout(Number.isInteger(autoStart) && teleopStart - autoStart ===
    (TIMING.auto + TIMING.autoGap) * TICKS_PER_SECOND / FRAME_TICKS, 'Unsupported replay match clock');
  let metaIndex = 0;
  let state = null, evidence = noActions(), nextFrame = 0;
  for (let index = 0; index < count; index++) {
    const bytes = buffer.readUInt32LE(offset);
    offset += 4;
    requireLayout(bytes >= 22 && offset + bytes <= buffer.length, 'Truncated replay frame');
    const frame = buffer.subarray(offset, offset + bytes);
    offset += bytes;
    const kind = frame.readUInt16LE(0);
    const tick = frame.readUInt32LE(4);
    // Recorded rooms can timestamp a frame one tick earlier than solo recordings.
    requireLayout(frame.readUInt16LE(2) === FRAME_VERSION && Math.abs(tick - FRAME_TICKS * index) <= 1
      && (kind === KEYFRAME || kind === DELTA), 'Unsupported replay frame type or timing');
    if (kind !== KEYFRAME && !dense) continue;
    while (timeline[metaIndex + 1]?.[0] <= index) metaIndex++;
    const meta = timeline[metaIndex][1];
    const playable = meta.phase === 'auto' || TELEOP.has(meta.phase);
    if (kind === KEYFRAME && (playable || dense)) {
      const next = keyframeState(frame, roster, fuelCount);
      if (dense && state && playable) {
        const robot = robotState(next.pose, 0, roster[0]);
        for (let id = 0; id < fuelCount; id++) fuelAction(state.fuel[id], next.fuel[id], robot, evidence);
      }
      state = next;
    } else if (dense) {
      requireLayout(state != null, 'Replay delta before the first keyframe');
      applyDelta(frame, state, roster[0], evidence);
    }
    if (!playable) {
      evidence = noActions();
      continue;
    }
    if (dense && index < nextFrame) continue;
    nextFrame = index + step;
    const start = meta.phase === 'auto' ? autoStart : teleopStart;
    yield {
      ...scene(state, roster), meta, time: tick / TICKS_PER_SECOND,
      ...(dense ? { evidence } : {}),
      phaseTime: (index - start) * FRAME_TICKS / TICKS_PER_SECOND,
    };
    evidence = noActions();
  }
  requireLayout(offset === buffer.length, 'Unexpected data after replay frames');
}

function selectRobot(roster, slot) {
  if (slot === undefined && roster.length === 1) return roster[0];
  const index = Number(slot) - 1;
  requireLayout(Number.isInteger(index) && index >= 0 && index < roster.length,
    'Use --slot to select the replay robot: ' + roster.map((r, i) => `${i + 1} ${r.alliance} ${r.team}`).join(', '));
  return roster[index];
}

function matchState(snapshot, alliance) {
  const { meta } = snapshot;
  const match = new Match({ playerAlliance: alliance });
  match.phase = meta.phase === 'auto' ? 'auto' : 'teleop';
  match.phaseTime = snapshot.phaseTime;
  match.firstInactive = meta.firstInactive;
  requireLayout(SIDES.every(side => match.hubActive(side) === meta.hubs[side].active),
    `Replay HUB schedule diverges at ${snapshot.time.toFixed(2)}s`);
  // The policy reads total score, whose source is the FRSim replay.
  match.total = side => meta.score[side].total;
  return match;
}

function practiceControl(rows, time, robot) {
  let closest, error = 0.23;
  for (const row of rows) {
    const delta = Math.abs(row.time_s - time);
    if (!Number.isFinite(row.time_s) || delta >= error || row.alliance !== robot.alliance || !row.focus_ok
        || !Array.isArray(row.keys_held_at_capture) || !Array.isArray(row.keys_requested_at_capture)
        || !Number.isFinite(row.position_x_m) || !Number.isFinite(row.position_z_m)
        || Math.hypot(row.position_x_m - robot.pos.x, row.position_z_m - robot.pos.z) > 0.55) continue;
    closest = row;
    error = delta;
  }
  if (!closest) return null;
  const keys = closest.keys_held_at_capture;
  const requested = closest.keys_requested_at_capture;
  const action = requested.includes('s') && keys.includes('s') ? 'return'
    : ['w', 'f'].every(key => requested.includes(key) && keys.includes(key)) ? 'collect' : null;
  return { action, keys, requested, log_s: closest.time_s, match_error_s: +error.toFixed(3) };
}

async function main() {
  const { values: { replay, policy: file, slot, 'practice-log': log, 'log-offset-s': offset, help } } = parseArgs({
    options: { replay: { type: 'string' }, policy: { type: 'string', default: 'js/nn/driver.json' },
      slot: { type: 'string' }, 'practice-log': { type: 'string' }, 'log-offset-s': { type: 'string' },
      help: { type: 'boolean' } },
  });
  if (help || !replay) {
    console.error('Usage: node --import ./tools/node-env.mjs tools/nn/frsim-policy.mjs --replay MATCH.frcreplay [--policy POLICY.json] [--slot N] [--practice-log RUN.jsonl --log-offset-s SECONDS]');
    if (!help) process.exitCode = 2;
    return;
  }
  requireLayout((log === undefined) === (offset === undefined)
    && (offset === undefined || (offset.trim() && Number.isFinite(Number(offset)))),
  '--practice-log needs a known --log-offset-s (capture clock minus replay clock)');
  const captures = log ? (await readFile(log, 'utf8')).replace(/^\uFEFF/, '').split(/\r?\n/)
    .filter(line => line.trim()).map(line => JSON.parse(line)) : [];
  const [buffer, checkpoint] = await Promise.all([readFile(replay), readFile(file, 'utf8')]);
  const serialized = JSON.parse(checkpoint.replace(/^\uFEFF/, ''));
  requireLayout(serialized.format === 'rebuilt-nn-policy' && Number.isInteger(serialized.obsDim)
    && serialized.obsDim >= OBS_LAYOUT[0][1], 'Expected an exported REBUILT policy JSON');
  const policy = new Policy(serialized);
  requireLayout(!policy.recurrent, 'Replay keyframe analysis needs an MLP checkpoint. Use Neural net (watch) for a recurrent checkpoint.');
  const replayData = readReplay(buffer);
  const entry = selectRobot(replayData.roster, slot);
  requireLayout(Boolean(ROBOTS[String(entry.team)]), `Robot ${entry.team} has no local driver configuration`);
  if (log) requireLayout(replayData.header.meta.kind === 'solo' && String(entry.team) === '4414',
                         'A 4414 practice log must be matched to its solo 4414 replay');
  const rollout = { frames: 0, intake: 0, shoot: 0, pass: 0, outtake: 0 };
  // Keyframes omit the network's exact mechanism state and angular velocity.
  // Use the checkpoint's training mean for those channels (zero after normalization).
  const unobserved = [6, 10, 11, 12, 13, 14, 16, 17];
  for (const snap of snapshots(replayData)) {
    const robot = snap.robots.find(r => r.id === entry.id);
    const match = matchState(snap, robot.alliance);
    const mates = snap.robots.filter(r => r.alliance === robot.alliance && r !== robot);
    const foes = snap.robots.filter(r => r.alliance !== robot.alliance);
    const obs = buildObs(robot, { mates, foes }, match, snap.fuel);
    for (const i of unobserved) obs[i] = policy.mean[i];
    const { mu, logits } = policy.forward(obs);
    const buttons = Array.from(logits, logit => Number(logit > 0));
    const cmd = actionToCmd(robot, [...mu, ...buttons]);
    requireLayout([...mu, ...logits].every(Number.isFinite), 'Checkpoint produced a non-finite action');
    const practice = log ? practiceControl(captures, snap.time + Number(offset), robot) : null;
    console.log(JSON.stringify({
      replay_s: snap.time, robot: entry.team, alliance: robot.alliance, phase: snap.meta.phase,
      tactical_role: match.isAuto ? 'auto' : tacticalMode(match, robot, foes[0]),
      position_m: robot.pos, yaw_rad: robot.yaw, velocity_mps: robot.vel,
      hopper_fuel: robot.stored.length, hopper_capacity: robot.maxCapacity(), field_fuel: snap.fuel.balls.length,
      own_hub_active: match.hubActive(robot.alliance), in_alliance_zone: robot.inAllianceZone(),
      score: Object.fromEntries(SIDES.map(side => [side, match.total(side)])),
      collection_exit: { proposed: canAskCollectionExit(robot, match) ? collectionExit(mu) : null,
        executed: practice?.action ?? null, practice },
      cmd, button_probability: Object.fromEntries(ACT_BIN.map((key, i) => [key, 1 / (1 + Math.exp(-logits[i]))])),
    }));
    rollout.frames++;
    ACT_BIN.forEach(key => { rollout[key] += Number(cmd[key]); });
  }
  requireLayout(rollout.frames > 0, 'Replay contains no playable keyframes');
  const missing = [...new Set(replayData.roster.filter(r => !ROBOTS[String(r.team)]).map(r => r.team))];
  if (missing.length) console.error(`Unmapped robots use recorded pose and load with center-only zone checks: ${missing.join(', ')}`);
  console.error(`${policy.info.run || file} v${policy.version}, ${entry.alliance} ${entry.team}: ${rollout.frames} replay decisions`);
  console.error(ACT_BIN.map(key => `${key} ${rollout[key]}`).join(', '));
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
