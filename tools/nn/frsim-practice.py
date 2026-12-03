"""Observe FRSim or run a staged 4414 practice pilot."""

import argparse
import json
import math
import subprocess
import sys
import time
from contextlib import closing, nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

from frsim_braking import load_model
from frsim_camera import FIELD_SIZE, ZoneTracker, rail_pixel
from frsim_hud import (
    HEIGHT as HUD_HEIGHT,
    HUB_BADGE_X,
    TESSERACT_MISSING,
    WIDTH as HUD_WIDTH,
    badge_light,
    phase_from_teleop_clock,
    read_clock,
    read_phase,
    read_score,
    tesseract_executable,
)
from frsim_space_test import PLAYING_PHASES, PULSE_SECONDS, SCORE_KEYS, SpaceTest, WindowsKeyboard
from frsim_video import crop_arg, video_frames


# Calibration for the 2560 x 1384 4414 third-person recording. The game
# viewport starts below the browser toolbar, so its center is below frame center.
CAPTURE_SIZE = (2560, 1384)
HUD_CROP = (1074, 118, 1484, 200)
SCORE_READBACK_SECONDS = 5.0
SCORE_BASELINE_WAIT_SECONDS = 1.25
CYCLE_ROUTE_RESERVE_SECONDS = 10.0
PREPARE_SHIFT_LEFT = (8, 10)
SHIFT_END_CLOCK = {'shift1': 105, 'shift2': 80, 'shift3': 55, 'shift4': 30}


def shift_seconds_left(phase, clock):
    end = SHIFT_END_CLOCK.get(phase)
    if end is None or clock is None or not end <= clock <= end + 25:
        return None
    return clock - end


def cycle_start_block(phase, hub_lit, shift_left, hold_seconds, *, prepare=False):
    if phase not in SHIFT_END_CLOCK:
        return 'waiting_for_alliance_shift'
    if prepare and hub_lit is False:
        if shift_left is None:
            return 'clock_unreadable'
        low, high = PREPARE_SHIFT_LEFT
        return None if low <= shift_left <= high else 'waiting_to_prepare'
    if hub_lit is not True:
        return 'hub_inactive_or_unreadable'
    if shift_left is None:
        return 'clock_unreadable'
    if shift_left < CYCLE_ROUTE_RESERVE_SECONDS + min(hold_seconds, 10.0):
        return 'short_scoring_window'
    return None


class CycleAudit:
    """Confirm a score change with repeat readings from the same game window."""

    def __init__(self, build, cycle=1):
        self.build = build
        self.cycle = cycle
        self.readback_finished = False
        self.previous = None
        self.before = None
        self.after = None
        self.holds = {'collect': False, 'return': False, 'score': False}
        self.departure_phase = None
        self.departure_shift_left = None
        self.departure_hub_lit = None
        self.departure_time = None
        self.parked_time = None
        self.shot_time = None

    def record_inputs(self, test):
        held = set(test.capture_keys or ())
        requested = set(test.capture_requested)
        for action, keys in (('collect', {'w', 'f'}), ('return', {'s'}), ('score', {test.keyboard.score_key})):
            self.holds[action] |= keys <= requested and keys <= held

    def record(self, timestamp, score, after):
        recent = (self.previous is not None and after == self.previous[2]
                  and timestamp - self.previous[0] <= 1.25)
        if not after and (not recent or (score is not None and score != self.before)):
            self.before = None
        if score is None:
            return
        if recent and self.previous[1] == score:
            if after:
                self.after = score if self.after is None else max(score, self.after)
            else:
                self.before = score
        self.previous = (timestamp, score, after)

    def report(self, test, error=None):
        route = test.route if test is not None else None
        release = test.release_result if test is not None else None
        delta = None if self.before is None or self.after is None else self.after - self.before
        if error:
            outcome, reason = 'aborted', error
        elif not release:
            outcome = 'aborted'
            reason = (route and route.reason) or (test and test.abort_reason) or 'never_armed'
        elif release[1] not in ('duration', 'scoring_window_closed'):
            outcome, reason = 'aborted', release[1]
        elif not all(self.holds.values()):
            outcome, reason = 'unverified', 'key_hold_unconfirmed'
        elif self.before is None:
            outcome, reason = 'unverified', 'score_baseline_unconfirmed'
        elif delta is None or delta < 0:
            outcome, reason = 'unverified', 'score_readback_unconfirmed'
        else:
            outcome = 'scored' if delta > 0 else 'no_score'
            reason = release[1]
        return {'type': 'cycle_result', 'cycle': self.cycle, 'robot': '4414', 'game_build': self.build,
                'alliance': test.alliance if test is not None else None,
                'outcome': outcome, 'reason': reason, 'route_state': route.state if route else None,
                'departure_phase': self.departure_phase,
                'departure_shift_left_s': self.departure_shift_left,
                'departure_hub_lit': self.departure_hub_lit,
                'departure_time_s': self.departure_time,
                'parked_time_s': self.parked_time,
                'shot_time_s': self.shot_time,
                'controller': 'braking_pilot' if test and test.pilot is not None else 'scripted',
                'return_release': route.return_release if route else None,
                'parked_x_home_m': route.park_anchor[0] if route and route.park_anchor else None,
                'collection_pose_gap': route.collection_pose_gap if route else False,
                'score_before': self.before, 'score_after': self.after, 'score_delta': delta,
                'confirmed_key_holds': self.holds,
                'score_release_reason': release[1] if release else None,
                'score_hold_s': round(release[0], 3) if release else None}


def video_images(path, fps, seconds):
    for index, pixels in enumerate(video_frames(path, fps, CAPTURE_SIZE, seconds=seconds)):
        yield index / fps, Image.frombytes('RGB', CAPTURE_SIZE, pixels)


def announce_armed(timestamp, space_test):
    side = space_test.alliance.title()
    if space_test.audit_inputs:
        action = 'Leave FRSim focused. Waiting for an early active alliance shift.'
    elif space_test.auto_cycle:
        action = 'Stage on your side of a BUMP with the intake facing midfield.'
    elif space_test.require_return:
        action = 'Stop on the neutral side, in line with a BUMP, while your HUB is active.'
    elif space_test.auto_return:
        action = 'Stage before a BUMP or park inside your alliance zone.'
    else:
        action = 'Drive out and return while your HUB is active.'
    print(f'Armed for {side} at {timestamp:.2f}s. {action}', file=sys.stderr, flush=True)
    try:
        import winsound
        winsound.MessageBeep()
    except (ImportError, RuntimeError):
        pass  # The terminal announcement still reports arming if audio is unavailable.


def screen_images(rect, fps, seconds, *, space_test=None):
    from PIL import ImageGrab

    left, top, width, height = rect
    start = time.monotonic()
    next_frame = start
    while True:
        delay = next_frame - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        captured = time.monotonic()
        timestamp = captured - start
        if seconds is not None and timestamp >= seconds:
            return
        if space_test is not None and space_test.before_capture(captured):
            announce_armed(timestamp, space_test)
        image = ImageGrab.grab(bbox=(left, top, left + width, top + height))
        yield timestamp, image.convert('RGB').resize(CAPTURE_SIZE, Image.Resampling.BICUBIC)
        next_frame = captured + 1 / fps


def observe_frames(frames, fps, *, alliance='red', space_test=None, diagnostic_frame=None,
                   audit=None, hud_crop=HUD_CROP, capture_seconds=None):
    tracker = ZoneTracker(1 if alliance == 'red' else -1)
    previous_phase, previous_candidate = None, -math.inf
    release_time = None
    score_window_started = None
    reported_route = None
    lost_since = None
    reported_loss = False
    window_gap = max(2 / fps, .50) if audit is not None else 2 / fps
    for timestamp, frame in frames:
        field = frame.resize(FIELD_SIZE, Image.Resampling.BICUBIC)
        rgb = np.asarray(field)
        inside, x, z, source, tags = tracker.observe(np.asarray(field.convert('L')), timestamp, rgb=rgb)
        hud = frame.crop(hud_crop).resize((HUD_WIDTH, HUD_HEIGHT), Image.Resampling.BICUBIC).tobytes()
        hub_lit = badge_light(hud, HUB_BADGE_X[alliance], 101, alliance)
        route = space_test.route if space_test is not None else None
        armed_return = route is not None and space_test.armed_window is not None
        on_route = route is not None and route.state in ('collecting', 'turnaround', 'returning', 'settling')
        audited_start = audit is not None and armed_return and route.state == 'staging'
        prepare = audited_start and audit.cycle > 1
        phase = clock = None
        # Drive confirmation depends on pose. OCR can outlast its watchdog.
        if not on_route and hub_lit is not None and (armed_return or inside is True):
            phase = read_phase(hud, retry=not audited_start)
            if phase is None or (audited_start and phase in SHIFT_END_CLOCK and (hub_lit is True or prepare)):
                clock = read_clock(hud)
            if phase is None:
                phase = phase_from_teleop_clock(clock)
        candidate = inside is True and hub_lit is True and phase in PLAYING_PHASES
        window = candidate and phase == previous_phase and timestamp - previous_candidate <= window_gap
        previous_phase = phase if candidate else None
        previous_candidate = timestamp if candidate else -math.inf
        row = {
            'time_s': round(timestamp, 3),
            'alliance': alliance,
            f'{alliance}_hub_lit': hub_lit,
            'phase': phase,
            f'inside_{alliance}_zone': inside,
            'position_x_m': round(x, 3) if x is not None else None,
            'position_z_m': round(z, 3) if z is not None else None,
            'position_source': source,
            'tags': tags,
            'shoot_window': window,
        }
        if space_test is not None:
            if audited_start:
                shift_left = shift_seconds_left(phase, clock)
                row['clock_s'] = clock
                row['shift_seconds_left'] = shift_left
                row['cycle_start_block'] = cycle_start_block(phase, hub_lit, shift_left, space_test.hold_seconds,
                                                             prepare=prepare)
            if audit is not None and armed_return and route.state in ('staging', 'parked') and capture_seconds is not None:
                reserve = CYCLE_ROUTE_RESERVE_SECONDS if audited_start else 0
                needed = reserve + space_test.hold_seconds + SCORE_READBACK_SECONDS + .75
                if capture_seconds - timestamp < needed:
                    space_test.disarm('insufficient_capture_time')
                    armed_return = False
            if armed_return and route.state == 'staging':
                row['chassis_visible'] = rail_pixel(rgb) is not None
            row['score_key'] = space_test.keyboard.score_key
            score_key = f'{alliance}_score'
            row[score_key] = None
            score_ready = audit is None
            if audit is not None:
                row['cycle'] = audit.cycle
                audit.record_inputs(space_test)
                row['focus_ok'] = space_test.focus_ok
                row['keys_held_at_capture'] = space_test.capture_keys
                row['keys_requested_at_capture'] = space_test.capture_requested
                reading_before = armed_return and route.state == 'parked' and window and not space_test.sent
                reading_after = (space_test.release_result is not None
                                 and (release_time is None or timestamp - release_time <= SCORE_READBACK_SECONDS))
                if not reading_before:
                    score_window_started = None
                elif score_window_started is None:
                    score_window_started = timestamp
                if space_test.focus_ok and (reading_before or reading_after) and hub_lit is not None:
                    try:
                        row[score_key] = read_score(hud, alliance, retry=reading_after)
                    except (OSError, subprocess.SubprocessError):
                        pass
                    audit.record(timestamp, row[score_key], reading_after)
                # Score verification can fail independently of the cycle.
                # Keep the shoot decision bounded by the current pose and HUB.
                score_ready = (audit.before is not None or
                               (score_window_started is not None
                                and timestamp - score_window_started >= SCORE_BASELINE_WAIT_SECONDS))
            if space_test.armed_window is not None or space_test.holding:
                row['frame_age_ms'] = round(1000 * (time.monotonic() - space_test.captured))
            row['space_pulse'] = space_test.observe(row, score_ready=score_ready)
            if audit is not None and route is not None:
                if audited_start and route.state == 'collecting':
                    audit.departure_phase = phase
                    audit.departure_shift_left = shift_left
                    audit.departure_hub_lit = hub_lit
                    audit.departure_time = row['time_s']
                if route.state == 'parked' and audit.parked_time is None:
                    audit.parked_time = row['time_s']
                if row['space_pulse']:
                    audit.shot_time = row['time_s']
            row['space_test_armed'] = space_test.armed_window is not None
            row['space_held'] = space_test.holding
            release = space_test.release_result
            if release is not None and release_time is None:
                release_time = timestamp
                duration, reason = release
                row['space_hold_s'] = round(duration, 3)
                row['space_release_reason'] = reason
                if audit is not None:
                    print('Score key released. Reading the scoreboard.', file=sys.stderr, flush=True)
            reading_after = release_time is not None and timestamp - release_time <= SCORE_READBACK_SECONDS
            if audit is None and hub_lit is True and (row['space_pulse'] or reading_after):
                # The pulse frame was captured before the input was sent. Skip
                # score OCR during the hold so pose and HUB checks stay fresh.
                try:
                    row[score_key] = read_score(hud, alliance)
                except (OSError, subprocess.CalledProcessError):
                    pass  # Preserve the pulse in the log if score OCR fails.
            if route is not None:
                row['return_state'] = route.state
                row['return_stop_reason'] = route.reason
                if audit is not None:
                    row['pose_guard'] = route.pose_guard
                    row['abort_reason'] = space_test.abort_reason
                    row['keys_requested_after_frame'] = space_test.requested_keys()
                    if route.return_decision is not None and route.state in ('returning', 'settling', 'stopped'):
                        row['return_policy'] = route.return_decision
                if route.state != reported_route:
                    if route.state == 'collecting':
                        print('Driving to midfield with the intake on.', file=sys.stderr, flush=True)
                    elif route.state == 'turnaround':
                        message = ('Released drive near midfield. Waiting for a fresh pose.'
                                   if route.collection_pose_gap else 'Reached midfield. Waiting to reverse.')
                        print(message, file=sys.stderr, flush=True)
                    elif route.state == 'returning':
                        print('Returning over the BUMP.', file=sys.stderr, flush=True)
                    elif route.state == 'settling':
                        print('Released the drive keys. Checking the parked position.', file=sys.stderr, flush=True)
                    elif route.state == 'parked':
                        print(f'Parked in {alliance.title()}. Waiting for a scoring window.', file=sys.stderr, flush=True)
                    elif route.reason:
                        print(f'Return stopped ({route.reason}).', file=sys.stderr, flush=True)
                    reported_route = route.state
        tracking_expected = audit is None or (armed_return and space_test.focus_ok)
        if tracking_expected and source == 'unknown' and hub_lit is not None:
            if lost_since is None:
                lost_since = timestamp
            if not reported_loss and timestamp - lost_since >= 2.0:
                print('No usable field position for two seconds.', file=sys.stderr, flush=True)
                if diagnostic_frame is not None:
                    frame.crop((0, hud_crop[1], *CAPTURE_SIZE)).save(diagnostic_frame)
                    print(f'Camera diagnostic saved to {diagnostic_frame}', file=sys.stderr, flush=True)
                reported_loss = True
        else:
            lost_since = None
        if (audit is not None and diagnostic_frame is not None and space_test.focus_ok
                and route is not None and route.reason in (
                    'stale_tracking', 'collection_not_advancing', 'return_not_advancing',
                    'drive_direction_mismatch', 'left_bump_lane', 'return_stopped_short', 'return_pose_unconfirmed',
                    'collection_depth_unconfirmed')):
            frame.crop((0, hud_crop[1], *CAPTURE_SIZE)).save(diagnostic_frame)
            print(f'Route diagnostic saved to {diagnostic_frame}', file=sys.stderr, flush=True)
        yield row
        if audit is not None:
            if space_test.route_aborted:
                return
            if release_time is not None and timestamp - release_time > SCORE_READBACK_SECONDS:
                if (audit.before is None or audit.after is None) and diagnostic_frame is not None and space_test.focus_ok:
                    frame.crop((0, hud_crop[1], *CAPTURE_SIZE)).save(diagnostic_frame)
                    print(f'Scoreboard diagnostic saved to {diagnostic_frame}', file=sys.stderr, flush=True)
                audit.readback_finished = True
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--video', type=Path, help='recording of the calibrated view')
    source.add_argument('--screen', type=crop_arg, metavar='LEFT,TOP,WIDTH,HEIGHT',
                        help='screen rectangle containing the browser and match')
    parser.add_argument('--fps', type=float, help='samples per second (default: 3, or 6 for an automatic route)')
    parser.add_argument('--seconds', type=float, help='maximum capture or playback duration')
    parser.add_argument('--space-test', nargs='?', const='Rebuilt Sim', metavar='WINDOW_TITLE',
                        help='arm one Score press with F8 during a Windows screen capture')
    parser.add_argument('--hold-seconds', type=float, help='maximum time to hold the Score key')
    parser.add_argument('--score-key', choices=SCORE_KEYS, type=str.lower, help='Score key (default: Space)')
    parser.add_argument('--alliance', choices=HUB_BADGE_X, default='red', help='4414 alliance in the match')
    route = parser.add_mutually_exclusive_group()
    route.add_argument('--auto-return', action='store_true', help='drive and score one staged BUMP return')
    route.add_argument('--auto-cycle', action='store_true', help='drive to midfield, collect, return and score once')
    route.add_argument('--pilot', action='store_true', help='run verified cycles with learned return braking')
    parser.add_argument('--cycles', type=int, default=1, help='number of pilot cycles to attempt after one F8 arm')
    parser.add_argument('--require-return', action='store_true', help='only score after an automatic BUMP return')
    parser.add_argument('--verify-cycle', action='store_true', help='log held keys and a confirmed scoreboard result')
    parser.add_argument('--game-build', help='FRSim build shown in the game menu')
    parser.add_argument('--hud-crop', type=crop_arg, metavar='LEFT,TOP,WIDTH,HEIGHT',
                        help='scoreboard crop in the normalized 2560 by 1384 capture')
    parser.add_argument('--diagnostic-frame', type=Path, help='save a game frame for a tracking or score verification failure')
    args = parser.parse_args()
    if args.cycles < 1 or (args.cycles > 1 and not args.pilot):
        parser.error('--cycles must be positive and values above one require --pilot')
    if args.pilot:
        if (args.game_build or '').lower() != 'v52' or args.alliance != 'blue':
            parser.error('the current pilot checkpoint is calibrated for blue 4414 on --game-build v52')
        args.auto_cycle = args.verify_cycle = True
    automatic_route = args.auto_return or args.auto_cycle
    if args.require_return and not args.auto_return:
        parser.error('--require-return requires --auto-return')
    if args.verify_cycle and not args.auto_cycle:
        parser.error('--verify-cycle requires --auto-cycle')
    if automatic_route and args.space_test is None:
        args.space_test = 'Rebuilt Sim'
    if args.fps is None:
        args.fps = 6 if automatic_route else 3
    timing = (args.fps, args.seconds, args.hold_seconds)
    if any(not math.isfinite(value) or value <= 0 for value in timing if value is not None):
        parser.error('--fps, --seconds, and --hold-seconds must be positive and finite')
    if args.space_test is None and (args.hold_seconds is not None or args.score_key is not None):
        parser.error('--hold-seconds and --score-key require --space-test')
    if args.space_test is not None:
        if sys.platform != 'win32' or args.screen is None:
            parser.error('practice input requires a Windows --screen capture')
        if not args.space_test.strip():
            parser.error('provide a game window title for --space-test')
    if tesseract_executable() is None:
        parser.error(TESSERACT_MISSING)
    hud_crop = HUD_CROP
    if args.hud_crop is not None:
        left, top, width, height = args.hud_crop
        hud_crop = (left, top, left + width, top + height)
        if left < 0 or top < 0 or hud_crop[2] > CAPTURE_SIZE[0] or hud_crop[3] > CAPTURE_SIZE[1]:
            parser.error('--hud-crop must be inside the normalized capture')
    space_test = None
    audit = CycleAudit(args.game_build) if args.verify_cycle else None
    error = None
    total = windows = shots = 0
    try:
        if args.space_test is not None:
            hold_seconds = args.hold_seconds
            if hold_seconds is None:
                hold_seconds = 10.0 if automatic_route else PULSE_SECONDS
            keyboard = WindowsKeyboard(args.score_key or 'space')
            pilot = load_model() if args.pilot else None
            space_test = SpaceTest(keyboard, args.space_test, hold_seconds, auto_return=args.auto_return,
                                   alliance=args.alliance, require_return=args.require_return,
                                   auto_cycle=args.auto_cycle, audit_inputs=args.verify_cycle, pilot=pilot,
                                   repeat=args.cycles > 1)
            if args.pilot:
                label = '4414 pilot'
            elif args.auto_cycle:
                label = 'BUMP cycle'
            elif args.auto_return:
                label = 'BUMP return'
            else:
                label = f'{keyboard.score_key.title()} test'
            print(f'Focus FRSim and hold F8 for about one second to arm the {label}.',
                  file=sys.stderr)
        frames = (video_images(args.video, args.fps, args.seconds) if args.video is not None
                  else screen_images(args.screen, args.fps, args.seconds, space_test=space_test))
        for cycle in range(1, args.cycles + 1):
            with (closing(space_test) if space_test is not None else nullcontext()):
                observations = observe_frames(frames, args.fps, alliance=args.alliance, space_test=space_test,
                                              diagnostic_frame=args.diagnostic_frame, audit=audit, hud_crop=hud_crop,
                                              capture_seconds=args.seconds)
                for row in observations:
                    print(json.dumps(row), flush=True)
                    total += 1
                    windows += row['shoot_window']
                    shots += row.get('space_pulse', False)
            if audit is None:
                break
            result = audit.report(space_test)
            next_block = None
            if cycle < args.cycles:
                if audit.readback_finished:
                    next_block = space_test.stage_next()
                else:
                    next_block = space_test.abort_reason or (
                        result['reason'] if result['outcome'] == 'aborted' else 'capture_ended')
                if next_block:
                    result['next_cycle_block'] = next_block
            print(json.dumps(result), flush=True)
            audit = None
            if next_block:
                print(f'Next cycle stopped ({next_block}).', file=sys.stderr, flush=True)
                break
            if cycle < args.cycles:
                audit = CycleAudit(args.game_build, cycle + 1)
                print(f'Cycle {cycle + 1} armed. Waiting to collect for the next scoring window.',
                      file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        if audit is not None:
            print(json.dumps(audit.report(space_test, 'interrupted')), flush=True)
        return
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        error = exc
    if audit is not None:
        print(json.dumps(audit.report(space_test, 'capture_error' if error else None)), flush=True)
    if error is not None:
        parser.error(str(error))
    summary = f'{total} samples, {windows} scoring window samples'
    if space_test is not None:
        key = space_test.keyboard.score_key
        count = shots
        action = 'pulse' if key == 'space' else 'hold'
        summary += f', {count} {key.title()} {action}{"" if count == 1 else "s"}'
        if space_test.release_result is not None:
            duration, reason = space_test.release_result
            label = 'last hold' if count > 1 else 'held for'
            summary += f', {label} {duration:.2f}s ({reason})'
    print(summary, file=sys.stderr)


if __name__ == '__main__':
    main()
