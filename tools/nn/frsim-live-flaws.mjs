// What live play adds to the simulator: the flaws of playing FRSim through a screen capture.
//
// Measured from 9 replay-log pairs of the 2026-12-09 focus batch (f8411a144f), with each log's frame
// times refit to its replay every 10 s by matching the live pose to the true one (FRSim's clock slips
// up to ~1 s against the capture clock within a match). `frsim-transfer.mjs --live` plays with them,
// so the simulator's score can be held against FRSim's before anything is tried live.
import { readFileSync } from 'node:fs';
import { mulberry32 } from '../headless.mjs';
import { GAMEPAD_TURN_RATE, STICK_DEADBAND, STICK_TURN_GAIN } from './frsim-controls.mjs';
import { viewBlocker } from './frsim-fuel-map.mjs';

// The share of the FUEL in clear view that live vision finds, over a recorded live match against its replay's true
// positions (2026-12-14, 330 frames): by distance from the camera (under 4 m, 7, 10, farther) and by how packed it is
// (1-3, 4-7 or 8+ FUEL in its 0.5 m square).
//   separate  until 2026-12-16 the detector looked for single round FUEL, and a packed pile is one big yellow patch.
//             In the opening's first 2 s it found 1% of the staged FUEL, so the world model erased the pile the
//             driver was heading for, and the driver turned round (frsim_live_vision.py visible_fuel)
//   packed    the detector that also fills yellow patches wider than one FUEL: 92% of the staged pile
const VISION = {
  separate: { clear: [[1, .97, .52], [.85, .58, .17], [.62, .29, .03], [.38, .16, .10]], hub: .03, trench: .27, arm: .07 },
  packed: { clear: [[1, .98, .66], [.88, .72, .77], [.83, .86, .92], [.83, .81, .89]], hub: .19, trench: .50, arm: .19 },
};
// What the world model takes each distance's share to be, however packed the FUEL is. Behind a HUB or a TRENCH's arm it
// takes the camera's word for nothing: what it finds there is mostly the edge of what it sees beside it, and believing
// it put 76 of the 79 FUEL there in the wrong 1 m square, not 46.
const DETECT_BY_RANGE = [.98, .86, .92, .90];
const DETECT_BEHIND = { hub: 0, trench: .50, arm: 0 };
const band = (x, z, camera) => {
  const range = Math.hypot(x - camera.center[0], z - camera.center[2]);
  return range < 4 ? 0 : range < 7 ? 1 : range < 10 ? 2 : 3;
};

/** The chance the world model takes live vision to have of finding a FUEL at (x, z) that is in the camera's image. */
export function detectChance(x, z, camera) {
  const blocker = viewBlocker(camera, x, z);
  return blocker ? DETECT_BEHIND[blocker] : DETECT_BY_RANGE[band(x, z, camera)];
}

/** What live vision finds of FUEL at points ([x, z] each), as a chance per FUEL. separate: the detector as it was. */
export function liveVision(points, separate = false) {
  const square = (x, z) => Math.floor(x / .5) * 64 + Math.floor(z / .5), crowd = new Map(), eyes = VISION[separate ? 'separate' : 'packed'];
  for (const [x, z] of points) crowd.set(square(x, z), (crowd.get(square(x, z)) ?? 0) + 1);
  return (x, z, camera) => {
    const blocker = viewBlocker(camera, x, z);
    if (blocker) return eyes[blocker];
    const n = crowd.get(square(x, z)) ?? 1;
    return eyes.clear[band(x, z, camera)][n >= 8 ? 2 : n >= 4 ? 1 : 0];
  };
}

export const LIVE_FLAWS = Object.freeze({
  // The trainer's first frame came 0.33-1.17 s into AUTO (mean 0.93): it acted once the HUD read AUTO
  // and the robot had a pose. The robot first moved 1.39 s in; the expert's moves 0.1 s in. Since
  // 2026-12-10 the HUD reader starts AUTO 3 s after its first countdown read, at most one read interval
  // (about 0.7-0.9 s) late, so about 0.45 s on average; re-measure after the next batch.
  // {"start_delay_s":0.93} plays the reader as it was.
  start_delay_s: .45,
  // TELEOP was first acted on about this late (two matches of 2026-12-17: 0.8-0.9 s), as AUTO's end was only known from its
  // last clock read. hold_starts has the driver's first move held meanwhile.
  transition_delay_s: .8,
  // 1: the sticks' dead zone cuts every drive and turn command, as it did live until 2026-12-17 (frsim-controls.mjs
  // STICK_DEADBAND). The learned driver's sticks allow for it now.
  stick_dead: 0,
  // FRSim's own input lag. The frame's age when the controller sees it (0.14 s) is --delay-frame.
  act_delay_s: .17,
  // The HUD's label was read a median 0.70 s late (shift 1 1.25 s), its clock about 0.2 s late (the reader
  // reported a 0.70 s old reading as 0.50 s old). Since late 2026-12-09 the reader takes the period from its
  // clock, so both come 0.2 s late here; re-measure after the next batch. {"hud_lag_s":0.7,"clock_age_s":0.5}
  // plays the reader as it was. The light badge is on time.
  hud_lag_s: .20,
  // How old the HUD reports a new second to be; the controller makes that up.
  clock_age_s: 0,
  // No position where the follow camera, 3.7 m behind the robot, is inside our HUB's net and can't read a field tag:
  // 13-41% of frames within 0.8 m of the middle line and 2.7 m our side of the centre to 0.8 m past it, 1-9% out to
  // 1.2 m, and under 1% everywhere else (40 matches of the learned driver, 2026-12-16). The chance a gap starts there,
  // and elsewhere; most are one frame long.
  pose_gap_net: .24,
  pose_gap_rate: .003,
  pose_gap_continue: .45,
  // A nearly empty hopper reads above 0.3 in 40% of frames in the neutral zone, 6% in the alliance zone and
  // 4% on the BUMPs and under the TRENCHES (1.4% at the start), mostly 1 frame at a time. In the neutral
  // zone the reading is high (median 0.65, a quarter at 0.9 or more); elsewhere it's 0.31-0.57 (median
  // 0.37). A loaded hopper reads 0 in 22% of frames: --hopper-occlusion.
  hopper_false_high_neutral: .40,
  hopper_false_high_zone: .06,
  hopper_false_high_lines: .04,
  // 1: the hopper reading as far off as live vision's was over a recorded match (frsim-live-hopper.json), in place of the
  // false-high readings above, the missing ones below and --hopper-occlusion; 2: the reading as it was until 2026-12-16,
  // which lost sight of the load from most sides; 0: those made-up errors.
  live_hopper: 1,
  // The live hopper reading is missing in 1% of frames. The simulator's own observation drops it in 20%
  // (frsim-transfer.mjs observedState), so live mode fills most of those back in.
  hopper_missing: .01,
  // 1: FUEL detections as live vision makes them (liveVision); 2: as it did until 2026-12-16; 0: the simulator's camera.
  live_vision: 1,
  // 1: the heading as far off as live vision's is over a recorded match (HEADINGS below); 2: as it was until 2026-12-17,
  // when the light bar went unread in shifts 1 and 3 and the heading drifted through them; 0: the simulator's small noise.
  live_heading: 1,
  // How far the position is off, either way on each axis (m), and the speed (m/s). Live: 0.04 m and 0.3 m/s at the median.
  pose_noise_m: .05,
  speed_noise_mps: .35,
  // The follow camera trails the robot with this time constant. Live vision makes up for it since 2026-12-17; before,
  // the position was 0.36 m behind the robot at 3 m/s, and so was the speed: {"follow_lag_s":0.15}.
  follow_lag_s: 0,
  // The score is seen this late (two HUD reads have to agree): 2.10-2.25 s in three matches of 2026-12-17 against their
  // replays. 1 in score_dark: it isn't read at all while our HUB is
  // dark and its digits are dim, as until 2026-12-17.
  score_lag_s: 2.15,
  score_dark: 0,
  // No heading for this long after the first frame: the rear rail can't be read where the robot starts. 1.17 s in 40
  // matches on 2026-12-16; live vision now knows the heading it starts with (frsim_live_vision.py START).
  heading_start_s: 0,
});

// The heading errors of real matches, frame by frame. Until 2026-12-17 half the headings were estimated from the turns
// sent: off by a median 5.5 degrees, but by over 20 in 15-22% of frames while the route drove, and by a median 50-105 at
// the end of shifts 1 and 3 with the learned driver. Now the light bar is read in 88-100% of frames, to 1-3 degrees.
const HEADINGS = JSON.parse(readFileSync(new URL('./frsim-live-heading.json', import.meta.url), 'utf8'));
// How fast the unread heading wandered, so that it ends a 25 s shift about as far off as it did live (rad per root s).
const DARK_DRIFT = .30;
const HOPPER = JSON.parse(readFileSync(new URL('./frsim-live-hopper.json', import.meta.url), 'utf8')).frames;
const HIGH_FILL = .85;      // frsim_live_vision.py HIGH_FILL
const HEADING_SOURCES = { t: 'turn_estimate', r: 'rear_rail', v: 'violet_rear_rail' };

const IDLE = Object.freeze({ vx: 0, vz: 0, omega: 0, intake: false, shoot: false, outtake: false, pass: false });

/** Parse --live-flaws: '' or 'on' for the measured set, or JSON overrides such as {"hud_lag_s":0}. */
export function liveFlawSettings(text) {
  if (text == null) return null;
  const overrides = text === '' || text === 'on' ? {} : JSON.parse(text);
  for (const [name, value] of Object.entries(overrides)) {
    if (!Object.hasOwn(LIVE_FLAWS, name)) throw new Error(`Unknown live flaw ${name}`);
    if (!Number.isFinite(value) || value < 0) throw new Error(`Expected a non-negative number for ${name}`);
  }
  return { ...LIVE_FLAWS, ...overrides };
}

/** What the robot does when a command is sent as sticks that don't allow for their dead zone. */
function throughDeadZone(command, top = 4.3) {
  const speed = Math.hypot(command.vx, command.vz), share = Math.min(1, speed / top);
  const scale = speed > 0 ? Math.max(0, share - STICK_DEADBAND) / (1 - STICK_DEADBAND) / (speed / top) : 0;
  const turn = Math.min(1, Math.abs(command.omega ?? 0) / GAMEPAD_TURN_RATE);
  return { ...command, vx: command.vx * scale, vz: command.vz * scale,
    omega: Math.sign(command.omega ?? 0) * STICK_TURN_GAIN * Math.max(0, turn - STICK_DEADBAND) };
}

export class LiveFlaws {
  constructor(flaws, seed) {
    this.flaws = flaws;
    this.rnd = mulberry32(seed ^ 0x51f1e5);
    this.pending = [];
    this.goal = null;         // the command the sticks are gliding to
    this.hud = [];
    this.gap = 0;
    // In step with the match, give or take 5 s: how far off it is depends on what the robot is doing.
    const recorded = flaws.live_heading === 2 ? HEADINGS.before : HEADINGS.matches;
    this.headings = recorded[Math.floor(this.rnd() * recorded.length)];
    this.headingSign = this.rnd() < .5 ? -1 : 1;
    this.second = null;       // the clock's reading, and since when it has shown
    this.drift = null;
    this.camera = null;
    this.scores = [];
    this.headingShift = 10 * (this.rnd() - .5);
    this.hopperAt = HOPPER.length;
    this.counts = { late_start_frames: 0, pose_gap_frames: 0, hud_wait_frames: 0, false_high_frames: 0 };
  }

  /** A command sent at match time t acts act_delay_s later. */
  send(t, command) {
    if (this.flaws.stick_dead) command = throughDeadZone(command);
    this.pending.push({ at: t + this.flaws.act_delay_s, command });
  }

  /**
   * Moves the robot's command on by dt to time t. One with a glide_s is approached by that time constant, as the live
   * sticks do between frames (frsim_match_drive.py glided); any other acts at once.
   */
  drive(cmd, t, dt) {
    const arrived = this.due(t);
    if (arrived) {
      const { vx, vz } = cmd;
      Object.assign(cmd, arrived);
      this.goal = arrived.glide_s ? arrived : null;
      if (this.goal) Object.assign(cmd, { vx, vz });
    }
    if (!this.goal) return;
    const share = 1 - Math.exp(-dt / this.goal.glide_s);
    cmd.vx += share * (this.goal.vx - cmd.vx);
    cmd.vz += share * (this.goal.vz - cmd.vz);
  }

  /** The newest command that has reached the robot by time t, if any arrived since the last call. */
  due(t) {
    let command = null;
    while (this.pending.length && this.pending[0].at <= t + 1e-9) command = this.pending.shift().command;
    return command;
  }

  /**
   * One capture frame. Shows the HUD as it was hud_lag_s ago, adds the hopper's false-high readings, and
   * says whether the trainer can act on this frame at all: false, or why not. Then the robot gets `held` (what it holds
   * while it waits for a period to begin), or the release.
   * state is what the controller will see; current is the true state at this moment.
   */
  frame(match, state, current, fill, { bridge = false, held = null } = {}) {
    if (state === current) throw new Error('Pass a copy of the observation: the true state must stay true');
    const f = this.flaws, now = current.capture_s;
    this.hud.push({ t: now, phase: current.phase, clock_s: current.clock_s });
    while (this.hud.length > 1 && this.hud[1].t <= now - f.hud_lag_s) this.hud.shift();
    const shown = this.hud[0];
    state.phase = shown.phase;
    state.clock_s = shown.clock_s;
    // Like LiveHud, which counts from the first frame that showed this second. It was 0 until 2026-12-17, so here the
    // trigger opened up to a second later before a light than it did live.
    if (this.second?.clock !== shown.clock_s || this.second.phase !== shown.phase) {
      this.second = { clock: shown.clock_s, phase: shown.phase, since: state.capture_s };
    }
    state.clock_age_s = Math.min(f.clock_age_s, f.hud_lag_s) + Math.max(0, Math.min(.99, state.capture_s - this.second.since));
    if (f.live_hopper) {
      state.hopper_fill = this.hopper(fill, f.live_hopper === 2 ? 2 : 1);
      state.high_hopper_fuel = state.hopper_fill >= HIGH_FILL;
    } else if (state.hopper_fill == null && this.rnd() >= f.hopper_missing / .20) {
      state.hopper_fill = Math.max(0, Math.min(1, fill * (1 + .36 * (this.rnd() - .5)) + .08 * (this.rnd() - .5)));
    }
    if (f.live_heading && Number.isFinite(state.true_yaw)) {
      const [off, source] = match.isAuto && match.phaseTime < f.start_delay_s + f.heading_start_s ? [null, null]
        : this.headings[Math.max(0, Math.min(this.headings.length - 1, Math.round((now + this.headingShift) / 163 * this.headings.length)))];
      const error = off == null ? null : this.wander(shown.phase, this.headingSign * off, now, state.true_yaw);
      state.yaw_rad = error == null ? null : Math.atan2(Math.sin(state.true_yaw + error), Math.cos(state.true_yaw + error));
      state.yaw_source = off == null ? 'unknown' : HEADING_SOURCES[source];
    }
    if (current.scores) {
      this.scores.push({ t: now, scores: current.scores });
      while (this.scores.length > 1 && this.scores[1].t <= now - f.score_lag_s) this.scores.shift();
      if (!(f.score_dark && current.hub_lights?.blue === false) || !this.seenScores) this.seenScores = this.scores[0].scores;
      state.scores = this.seenScores;
    }
    const x = current.position_x_m;
    const neutral = Math.abs(x) < 3.0;
    const falseHigh = neutral ? f.hopper_false_high_neutral
      : Math.abs(x) > 4.3 ? f.hopper_false_high_zone : f.hopper_false_high_lines;
    if (!f.live_hopper && fill < .10 && state.hopper_fill != null && this.rnd() < falseHigh) {
      const r = this.rnd();
      state.hopper_fill = neutral ? .35 + .65 * r : .30 + .30 * r * r;
      this.counts.false_high_frames++;
    }
    let blind = null;
    if (match.isAuto && match.phaseTime < f.start_delay_s) blind = 'late_start_frames';
    else if (current.phase === 'transition' && (shown.phase === 'auto' || match.phaseTime < f.transition_delay_s)) blind = 'hud_wait_frames';
    else if (this.gap > 0 || this.rnd() < this.gapChance(x, Math.abs(current.position_z_m))) {
      this.gap = this.gap > 0 ? this.gap - 1 : this.length();
      blind = 'pose_gap_frames';
    }
    if (!blind) return false;
    this.counts[blind]++;
    if (blind === 'pose_gap_frames' && bridge) {
      // What live vision reports without a pose; the controller's PoseBridge decides what to do.
      Object.assign(state, { position_x_m: null, position_z_m: null, position_source: 'unknown', tags: 0,
        inside_blue_zone: null, velocity_mps: null, fuel: [], camera: null, high_hopper_fuel: null });
      return false;
    }
    this.send(match.t, blind === 'pose_gap_frames' ? IDLE : held?.(blind === 'late_start_frames' ? 'auto' : 'transition') ?? IDLE);
    return blind;
  }

  /** Release every input, as the live runner does when it has no position to act on. */
  idle(t) {
    this.send(t, IDLE);
  }

  /**
   * The heading's error as it was until 2026-12-17 (live_heading 2); otherwise `error`. Through shifts 1 and 3 the light
   * bar went unread and the heading drifted. In the rest it turned round by half a turn whenever the robot drove intake
   * first faster than about 2 m/s: the bar is 0.28 m behind the robot's centre, and the camera's lag put the centre
   * farther back than that. Live it jumped by a median 149 degrees, 15 times each End Game.
   */
  wander(phase, error, now, yaw) {
    if (this.flaws.live_heading !== 2) return error;
    if (phase !== 'shift1' && phase !== 'shift3') {
      this.drift = null;
      const ahead = this.camera ? this.camera.vx * Math.cos(yaw) - this.camera.vz * Math.sin(yaw) : 0;
      // Two readings in a row turn it round, and back.
      const wrong = ahead > (this.turned ? 1.3 : 2.4);
      this.turning = wrong === Boolean(this.turned) ? 0 : (this.turning ?? 0) + 1;
      if (this.turning >= 2) {
        this.turned = wrong;
        this.turning = 0;
      }
      return this.turned ? error + Math.PI : error;
    }
    const last = this.drift ?? { t: now, off: error };
    const gauss = Math.sqrt(-2 * Math.log(1 - this.rnd())) * Math.cos(2 * Math.PI * this.rnd());
    this.drift = { t: now, off: last.off + DARK_DRIFT * Math.sqrt(Math.max(0, now - last.t)) * gauss };
    return this.drift.off;
  }

  /** Where the follow camera's lag puts the robot, and how fast, at each frame: { x, z, vx, vz }. */
  follow(t, x, z) {
    const lag = this.flaws.follow_lag_s, last = this.camera;
    if (!lag) return null;
    if (!last || t <= last.t) this.camera = { t, x, z, vx: 0, vz: 0 };
    else {
      const gain = 1 - Math.exp(-(t - last.t) / lag);
      const nx = last.x + gain * (x - last.x), nz = last.z + gain * (z - last.z);
      this.camera = { t, x: nx, z: nz, vx: (nx - last.x) / (t - last.t), vz: (nz - last.z) / (t - last.t) };
    }
    return this.camera;
  }

  /** What the live reader (column of frsim-live-hopper.json) shows for this load, following the recorded match while its
   * load is close to ours: from one side the reading stays wrong the same way for a while. */
  hopper(fill, column) {
    const near = (k, within) => k < HOPPER.length && Math.abs(HOPPER[k][0] - fill) <= within;
    let k = this.hopperAt + 1;
    if (!near(k, .12)) {
      for (let tries = 0, within = .04; tries < 400; tries++) {
        k = Math.floor(this.rnd() * HOPPER.length);
        if (near(k, within)) break;
        if (tries % 80 === 79) within *= 2;
      }
    }
    this.hopperAt = k;
    return Math.max(0, Math.min(1, HOPPER[k][column] + fill - HOPPER[k][0]));
  }

  gapChance(x, side) {
    const f = this.flaws;
    if (!(x > -2.7 && x < .8 && side < 1.2)) return f.pose_gap_rate;
    return Math.max(f.pose_gap_rate, f.pose_gap_net * (side < .4 ? 1 : side < .8 ? .5 : .15));
  }

  length() {
    let extra = 0;
    while (this.rnd() < this.flaws.pose_gap_continue && extra < 15) extra++;
    return extra;
  }
}
