"""Log scoring windows or drive a staged 4414 BUMP route in FRSim."""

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
SCORE_READBACK_SECONDS = 3.0


def video_images(path, fps, seconds):
    for index, pixels in enumerate(video_frames(path, fps, CAPTURE_SIZE, seconds=seconds)):
        yield index / fps, Image.frombytes('RGB', CAPTURE_SIZE, pixels)


def announce_armed(timestamp, space_test):
    side = space_test.alliance.title()
    if space_test.auto_cycle:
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


def observe_frames(frames, fps, *, alliance='red', space_test=None, diagnostic_frame=None):
    tracker = ZoneTracker(1 if alliance == 'red' else -1)
    previous_phase, previous_candidate = None, -math.inf
    release_time = None
    reported_route = None
    lost_since = None
    reported_loss = False
    for timestamp, frame in frames:
        field = frame.resize(FIELD_SIZE, Image.Resampling.BICUBIC)
        rgb = np.asarray(field)
        inside, x, z, source, tags = tracker.observe(np.asarray(field.convert('L')), timestamp, rgb=rgb)
        hud = frame.crop(HUD_CROP).resize((HUD_WIDTH, HUD_HEIGHT), Image.Resampling.BICUBIC).tobytes()
        hub_lit = badge_light(hud, HUB_BADGE_X[alliance], 101, alliance)
        route = space_test.route if space_test is not None else None
        armed_return = route is not None and space_test.armed_window is not None
        on_route = route is not None and route.state in ('collecting', 'turnaround', 'returning')
        phase = None
        # Drive confirmation depends on pose. OCR can outlast its watchdog.
        if not on_route and hub_lit is not None and (armed_return or inside is True):
            phase = read_phase(hud, retry=True)
            if phase is None:
                phase = phase_from_teleop_clock(read_clock(hud))
        candidate = inside is True and hub_lit is True and phase in PLAYING_PHASES
        window = candidate and phase == previous_phase and timestamp - previous_candidate <= 2 / fps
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
            if armed_return and route.state == 'staging':
                row['chassis_visible'] = rail_pixel(rgb) is not None
            if space_test.armed_window is not None or space_test.holding:
                row['frame_age_ms'] = round(1000 * (time.monotonic() - space_test.captured))
            row['score_key'] = space_test.keyboard.score_key
            row['space_pulse'] = space_test.observe(row)
            row['space_test_armed'] = space_test.armed_window is not None
            row['space_held'] = space_test.holding
            score_key = f'{alliance}_score'
            row[score_key] = None
            release = space_test.release_result
            if release is not None and release_time is None:
                release_time = timestamp
                duration, reason = release
                row['space_hold_s'] = round(duration, 3)
                row['space_release_reason'] = reason
            reading_after = release_time is not None and timestamp - release_time <= SCORE_READBACK_SECONDS
            if hub_lit is True and (row['space_pulse'] or reading_after):
                # The pulse frame was captured before the input was sent. Skip
                # score OCR during the hold so pose and HUB checks stay fresh.
                try:
                    row[score_key] = read_score(hud, alliance)
                except (OSError, subprocess.CalledProcessError):
                    pass  # Preserve the pulse in the log if score OCR fails.
            if route is not None:
                row['return_state'] = route.state
                row['return_stop_reason'] = route.reason
                if route.state != reported_route:
                    if route.state == 'collecting':
                        print('Driving to midfield with the intake on.', file=sys.stderr, flush=True)
                    elif route.state == 'turnaround':
                        print('Reached midfield. Waiting to reverse.', file=sys.stderr, flush=True)
                    elif route.state == 'returning':
                        print('Returning over the BUMP.', file=sys.stderr, flush=True)
                    elif route.state == 'parked':
                        print(f'Parked in {alliance.title()}. Waiting for a scoring window.', file=sys.stderr, flush=True)
                    elif route.reason:
                        print(f'Return stopped ({route.reason}).', file=sys.stderr, flush=True)
                    reported_route = route.state
        if source == 'unknown' and hub_lit is not None:
            if lost_since is None:
                lost_since = timestamp
            if not reported_loss and timestamp - lost_since >= 2.0:
                print('No usable field position for two seconds.', file=sys.stderr, flush=True)
                if diagnostic_frame is not None:
                    frame.crop((0, HUD_CROP[1], *CAPTURE_SIZE)).save(diagnostic_frame)
                    print(f'Camera diagnostic saved to {diagnostic_frame}', file=sys.stderr, flush=True)
                reported_loss = True
        else:
            lost_since = None
        yield row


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
    parser.add_argument('--require-return', action='store_true', help='only score after an automatic BUMP return')
    parser.add_argument('--diagnostic-frame', type=Path, help='save a game frame on persistent camera-fit failure')
    args = parser.parse_args()
    automatic_route = args.auto_return or args.auto_cycle
    if args.require_return and not args.auto_return:
        parser.error('--require-return requires --auto-return')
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
    space_test = None
    total = windows = 0
    try:
        if args.space_test is not None:
            hold_seconds = args.hold_seconds
            if hold_seconds is None:
                hold_seconds = 10.0 if automatic_route else PULSE_SECONDS
            keyboard = WindowsKeyboard(args.score_key or 'space')
            space_test = SpaceTest(keyboard, args.space_test, hold_seconds, auto_return=args.auto_return,
                                   alliance=args.alliance, require_return=args.require_return, auto_cycle=args.auto_cycle)
            if args.auto_cycle:
                label = 'BUMP cycle'
            elif args.auto_return:
                label = 'BUMP return'
            else:
                label = f'{keyboard.score_key.title()} test'
            print(f'Focus FRSim and hold F8 for about one second to arm the {label}.',
                  file=sys.stderr)
        frames = (video_images(args.video, args.fps, args.seconds) if args.video is not None
                  else screen_images(args.screen, args.fps, args.seconds, space_test=space_test))
        with (closing(space_test) if space_test is not None else nullcontext()):
            observations = observe_frames(frames, args.fps, alliance=args.alliance, space_test=space_test,
                                          diagnostic_frame=args.diagnostic_frame)
            for row in observations:
                print(json.dumps(row), flush=True)
                total += 1
                windows += row['shoot_window']
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    summary = f'{total} samples, {windows} scoring window samples'
    if space_test is not None:
        key = space_test.keyboard.score_key
        count = int(space_test.sent)
        action = 'pulse' if key == 'space' else 'hold'
        summary += f', {count} {key.title()} {action}{"" if count == 1 else "s"}'
        if space_test.release_result is not None:
            duration, reason = space_test.release_result
            summary += f', held for {duration:.2f}s ({reason})'
    print(summary, file=sys.stderr)


if __name__ == '__main__':
    main()
