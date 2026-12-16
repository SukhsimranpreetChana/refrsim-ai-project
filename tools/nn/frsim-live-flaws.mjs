// What live play adds to the simulator: the flaws of playing FRSim through a screen capture.
//
// Measured from 9 replay-log pairs of the 2026-12-09 focus batch (f8411a144f), with each log's frame
// times refit to its replay every 10 s by matching the live pose to the true one (FRSim's clock slips
// up to ~1 s against the capture clock within a match). `frsim-transfer.mjs --live` plays with them,
// so the simulator's score can be held against FRSim's before anything is tried live.
import { readFileSync } from 'node:fs';
import { mulberry32 } from '../headless.mjs';
import { viewBlocker } from './frsim-fuel-map.mjs';

// Live vision against the replays' keyframes (every FUEL's true position; 1013 keyframes in the 9 matches):
// of FUEL in the image with a clear line of sight, the share detected by distance from the camera, in 2 m
// bands. Behind a HUB it was 1%, a TRENCH 21%, a TRENCH arm 4%. The simulator's own camera detects 74% of
// everything in the image, blocked or not, so it knew of piles live never saw: in 64% of the keyframes with
// a pile in our corner, live detected none of it (65% of corner FUEL is out of the image).
const DETECT_BY_RANGE = [.99, .91, .71, .53, .40, .32, .25, .13, .06, .04];
const DETECT_BEHIND = { hub: .01, trench: .21, arm: .04 };

/** The chance live vision detects a FUEL at (x, z) that is in the camera's image. */
export function detectChance(x, z, camera) {
  const blocker = viewBlocker(camera, x, z);
  if (blocker) return DETECT_BEHIND[blocker];
  const range = Math.hypot(x - camera.center[0], z - camera.center[2]);
  return DETECT_BY_RANGE[Math.min(DETECT_BY_RANGE.length - 1, Math.floor(range / 2))];
}

export const LIVE_FLAWS = Object.freeze({
  // The trainer's first frame came 0.33-1.17 s into AUTO (mean 0.93): it acted once the HUD read AUTO
  // and the robot had a pose. The robot first moved 1.39 s in; the expert's moves 0.1 s in. Since
  // 2026-12-10 the HUD reader starts AUTO 3 s after its first countdown read, at most one read interval
  // (about 0.7-0.9 s) late, so about 0.45 s on average; re-measure after the next batch.
  // {"start_delay_s":0.93} plays the reader as it was.
  start_delay_s: .45,
  // FRSim's own input lag. The frame's age when the controller sees it (0.14 s) is --delay-frame.
  act_delay_s: .17,
  // The HUD's label was read a median 0.70 s late (shift 1 1.25 s), its clock about 0.2 s late (the reader
  // reported a 0.70 s old reading as 0.50 s old). Since late 2026-12-09 the reader takes the period from its
  // clock, so both come 0.2 s late here; re-measure after the next batch. {"hud_lag_s":0.7,"clock_age_s":0.5}
  // plays the reader as it was. The light badge is on time.
  hud_lag_s: .20,
  // How old the HUD reports its clock reading; the controller makes that up.
  clock_age_s: 0,
  // No position in 2.1% of frames: 11.7 gaps a match, a median 1 frame, up to 2.5 s, three times as often
  // in AUTO (6.5% of frames). The trainer then releases every input until the pose is back.
  pose_gap_rate: .0116,
  pose_gap_auto: 3,
  pose_gap_continue: .45,
  // A nearly empty hopper reads above 0.3 in 40% of frames in the neutral zone, 6% in the alliance zone and
  // 4% on the BUMPs and under the TRENCHES (1.4% at the start), mostly 1 frame at a time. In the neutral
  // zone the reading is high (median 0.65, a quarter at 0.9 or more); elsewhere it's 0.31-0.57 (median
  // 0.37). A loaded hopper reads 0 in 22% of frames: --hopper-occlusion.
  hopper_false_high_neutral: .40,
  hopper_false_high_zone: .06,
  hopper_false_high_lines: .04,
  // The live hopper reading is missing in 1% of frames. The simulator's own observation drops it in 20%
  // (frsim-transfer.mjs observedState), so live mode fills most of those back in.
  hopper_missing: .01,
  // 1: FUEL detections as live vision makes them (detectChance); 0: the simulator's camera.
  live_vision: 1,
  // 1: the heading as far off as it was in real live matches (HEADINGS below); 0: the simulator's small noise.
  live_heading: 1,
});

// 1: the heading errors of real live matches, frame by frame. Live, half the headings are estimated from the turns sent.
// The heading was off by a median 5.5 degrees but by over 20 in 15-22% of frames, for about a second at a time and up
// to 8 s, so the robot drove through piles with its intake pointed aside. The simulator's own error is new every frame
// and small, and the route scored 896 with it and FRSim's intake (frsim-4414-model.mjs), about 150 more than live.
const HEADINGS = JSON.parse(readFileSync(new URL('./frsim-live-heading.json', import.meta.url), 'utf8')).matches;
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

export class LiveFlaws {
  constructor(flaws, seed) {
    this.flaws = flaws;
    this.rnd = mulberry32(seed ^ 0x51f1e5);
    this.pending = [];
    this.hud = [];
    this.gap = 0;
    this.headings = HEADINGS[Math.floor(this.rnd() * HEADINGS.length)];
    this.headingAt = Math.floor(this.rnd() * this.headings.length);
    this.counts = { late_start_frames: 0, pose_gap_frames: 0, hud_wait_frames: 0, false_high_frames: 0 };
  }

  /** A command sent at match time t acts act_delay_s later. */
  send(t, command) {
    this.pending.push({ at: t + this.flaws.act_delay_s, command });
  }

  /** The newest command that has reached the robot by time t, if any arrived since the last call. */
  due(t) {
    let command = null;
    while (this.pending.length && this.pending[0].at <= t + 1e-9) command = this.pending.shift().command;
    return command;
  }

  /**
   * One capture frame. Shows the HUD as it was hud_lag_s ago, adds the hopper's false-high readings, and
   * says whether the trainer can act on this frame at all. When it can't, it has already sent the release.
   * state is what the controller will see; current is the true state at this moment.
   */
  frame(match, state, current, fill, { bridge = false } = {}) {
    if (state === current) throw new Error('Pass a copy of the observation: the true state must stay true');
    const f = this.flaws, now = current.capture_s;
    this.hud.push({ t: now, phase: current.phase, clock_s: current.clock_s });
    while (this.hud.length > 1 && this.hud[1].t <= now - f.hud_lag_s) this.hud.shift();
    const shown = this.hud[0];
    state.phase = shown.phase;
    state.clock_s = shown.clock_s;
    state.clock_age_s = Math.min(f.clock_age_s, f.hud_lag_s);
    if (state.hopper_fill == null && this.rnd() >= f.hopper_missing / .20) {
      state.hopper_fill = Math.max(0, Math.min(1, fill * (1 + .36 * (this.rnd() - .5)) + .08 * (this.rnd() - .5)));
    }
    if (f.live_heading && Number.isFinite(state.true_yaw)) {
      const [off, source] = this.headings[this.headingAt++ % this.headings.length];
      state.yaw_rad = off == null ? null : Math.atan2(Math.sin(state.true_yaw + off), Math.cos(state.true_yaw + off));
      state.yaw_source = off == null ? 'unknown' : HEADING_SOURCES[source];
    }
    const x = current.position_x_m;
    const neutral = Math.abs(x) < 3.0;
    const falseHigh = neutral ? f.hopper_false_high_neutral
      : Math.abs(x) > 4.3 ? f.hopper_false_high_zone : f.hopper_false_high_lines;
    if (fill < .10 && state.hopper_fill != null && this.rnd() < falseHigh) {
      const r = this.rnd();
      state.hopper_fill = neutral ? .35 + .65 * r : .30 + .30 * r * r;
      this.counts.false_high_frames++;
    }
    let blind = null;
    if (match.isAuto && match.phaseTime < f.start_delay_s) blind = 'late_start_frames';
    else if (shown.phase === 'auto' && current.phase !== 'auto') blind = 'hud_wait_frames';
    else if (this.gap > 0 || this.rnd() < f.pose_gap_rate * (match.isAuto ? f.pose_gap_auto : 1)) {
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
    this.send(match.t, IDLE);
    return true;
  }

  /** Release every input, as the live runner does when it has no position to act on. */
  idle(t) {
    this.send(t, IDLE);
  }

  length() {
    let extra = 0;
    while (this.rnd() < this.flaws.pose_gap_continue && extra < 15) extra++;
    return extra;
  }
}
