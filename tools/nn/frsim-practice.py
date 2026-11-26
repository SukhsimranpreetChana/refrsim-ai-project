"""Log the available scoring windows in Red 4414's third-person FRSim view."""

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

from frsim_field_tags import WORLD_CORNERS, detect_tags
from frsim_hud import (
    HEIGHT as HUD_HEIGHT,
    TESSERACT_MISSING,
    WIDTH as HUD_WIDTH,
    badge_light,
    read_phase,
    read_score,
    tesseract_executable,
)
from frsim_space_test import PULSE_SECONDS, SCORE_KEYS, SpaceTest, WindowsKeyboard
from frsim_video import crop_arg, video_frames


# Calibration for the 2560 x 1384 Red 4414 third-person recording. The game
# viewport starts below the browser toolbar, so its center is below frame center.
CAPTURE_SIZE = (2560, 1384)
FIELD_SIZE = (1280, 692)
HUD_CROP = (1074, 118, 1484, 200)
OPTICAL_CENTER = np.array([639.5, 375.5])
FOCAL_LENGTH_PX = 553.59
YAW, PITCH = np.deg2rad([180.062, -29.009])
FOLLOW_X_M = 3.7444
RED_CLEAR_X_M = 4.742  # red alliance line plus 0.5 m for the bumper footprint
PLAYING_PHASES = {'auto', 'transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame'}
SCORE_READBACK_SECONDS = 3.0


def camera_basis():
    forward = np.array([np.cos(PITCH) * np.cos(YAW), np.sin(PITCH), np.cos(PITCH) * np.sin(YAW)])
    right = np.array([-np.sin(YAW), 0., np.cos(YAW)])
    return np.stack((right, -np.cross(right, forward), forward))


CAMERA_BASIS = camera_basis()


def fit_camera(landmarks):
    world = np.concatenate([WORLD_CORNERS[tag] for tag in landmarks])
    pixels = np.array(list(landmarks.values()), dtype=float)
    pixels += .4 * np.sign(pixels - pixels.mean(axis=1, keepdims=True))
    pixels = pixels.reshape(-1, 2)
    directions = np.column_stack(((pixels - OPTICAL_CENTER) / FOCAL_LENGTH_PX, np.ones(len(pixels))))
    rays = directions @ CAMERA_BASIS
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    # Each known corner must be on a ray from the camera center. Solve for the
    # camera translation by minimizing distances perpendicular to those rays.
    rays_cross = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    rhs = np.einsum('ijk,ik->ij', rays_cross, world)
    center = np.linalg.lstsq(rays_cross.reshape(-1, 3), rhs.ravel(), rcond=None)[0]
    camera_corners = (world - center) @ CAMERA_BASIS.T
    if np.any(camera_corners[:, 2] <= 0):
        return center, np.full(len(landmarks), np.inf)
    projected = OPTICAL_CENTER + FOCAL_LENGTH_PX * camera_corners[:, :2] / camera_corners[:, 2:3]
    errors = np.linalg.norm(projected - pixels, axis=1).reshape(-1, 4).mean(axis=1)
    return center, errors


def measured_position(landmarks):
    if not landmarks:
        return None, 0
    if len(landmarks) == 1:
        points = next(iter(landmarks.values()))
        if np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).min() < 10:
            return None, 1
        camera, errors = fit_camera(landmarks)
        if 1.9 <= camera[1] <= 3.2 and errors[0] <= 1.2:
            return camera[0] - FOLLOW_X_M, 1
        return None, 1

    working = landmarks.copy()
    camera, errors = fit_camera(working)
    while len(working) > 2 and errors.max() > 2.5:
        del working[list(working)[int(np.argmax(errors))]]
        camera, errors = fit_camera(working)
    if 1.6 <= camera[1] <= 3.5 and errors.max() <= 2.5:
        return camera[0] - FOLLOW_X_M, len(working)
    return None, len(working)


def classify_zone(x, margin):
    if x >= RED_CLEAR_X_M + margin:
        return True
    if x <= RED_CLEAR_X_M - margin:
        return False
    return None


class ZoneTracker:
    def __init__(self):
        self.last_multi_tag = None

    def observe(self, gray, timestamp):
        x, count = measured_position(detect_tags(gray))
        if x is not None:
            if count >= 2:
                self.last_multi_tag = (timestamp, x)
                return classify_zone(x, .30), x, 'multiple_tags', count
            return classify_zone(x, .50), x, 'one_tag', count

        if self.last_multi_tag is not None:
            old_time, old_x = self.last_multi_tag
            elapsed = timestamp - old_time
            # Only keep the verdict while there is more clearance than the
            # estimated position error plus the distance 4414 could travel.
            if 0 < elapsed <= .36:
                zone = classify_zone(old_x, .65 + 5.5 * elapsed)
                if zone is not None:
                    return zone, None, 'recent_tags', count
        return None, None, 'unknown', count


def video_images(path, fps, seconds):
    for index, pixels in enumerate(video_frames(path, fps, CAPTURE_SIZE, seconds=seconds)):
        yield index / fps, Image.frombytes('RGB', CAPTURE_SIZE, pixels)


def announce_armed(timestamp):
    print(f'Armed at {timestamp:.2f}s. Drive out of Red and return while the HUB is active.',
          file=sys.stderr, flush=True)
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
            announce_armed(timestamp)
        image = ImageGrab.grab(bbox=(left, top, left + width, top + height))
        yield timestamp, image.convert('RGB').resize(CAPTURE_SIZE, Image.Resampling.BICUBIC)
        next_frame = captured + 1 / fps


def observe_frames(frames, fps, *, space_test=None):
    tracker = ZoneTracker()
    previous_phase, previous_candidate = None, -math.inf
    release_time = None
    for timestamp, frame in frames:
        field = frame.convert('L').resize(FIELD_SIZE, Image.Resampling.BICUBIC)
        inside, x, source, tags = tracker.observe(np.asarray(field), timestamp)
        hud = frame.crop(HUD_CROP).resize((HUD_WIDTH, HUD_HEIGHT), Image.Resampling.BICUBIC).tobytes()
        red_lit = badge_light(hud, 132, 101, 'red')
        phase = read_phase(hud, retry=True) if inside is True and red_lit is True else None
        candidate = phase in PLAYING_PHASES
        window = candidate and phase == previous_phase and timestamp - previous_candidate <= 2 / fps
        previous_phase = phase if candidate else None
        previous_candidate = timestamp if candidate else -math.inf
        row = {
            'time_s': round(timestamp, 3),
            'red_hub_lit': red_lit,
            'phase': phase,
            'inside_red_zone': inside,
            'position_x_m': round(x, 3) if x is not None else None,
            'position_source': source,
            'tags': tags,
            'shoot_window': window,
        }
        if space_test is not None:
            row['score_key'] = space_test.keyboard.score_key
            row['space_pulse'] = space_test.observe(row)
            row['space_test_armed'] = space_test.armed_window is not None
            row['space_held'] = space_test.holding
            row['red_score'] = None
            release = space_test.release_result
            if release is not None and release_time is None:
                release_time = timestamp
                duration, reason = release
                row['space_hold_s'] = round(duration, 3)
                row['space_release_reason'] = reason
            reading_after = release_time is not None and timestamp - release_time <= SCORE_READBACK_SECONDS
            if red_lit is True and (row['space_pulse'] or reading_after):
                # The pulse frame was captured before the input was sent. Skip
                # score OCR during the hold so pose and HUB checks stay fresh.
                try:
                    row['red_score'] = read_score(hud, 'red')
                except (OSError, subprocess.CalledProcessError):
                    pass  # Preserve the pulse in the log if score OCR fails.
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--video', type=Path, help='recording of the calibrated view')
    source.add_argument('--screen', type=crop_arg, metavar='LEFT,TOP,WIDTH,HEIGHT',
                        help='screen rectangle containing the browser and match')
    parser.add_argument('--fps', type=float, default=3, help='target samples per second')
    parser.add_argument('--seconds', type=float, help='maximum capture or playback duration')
    parser.add_argument('--space-test', nargs='?', const='Rebuilt Sim', metavar='WINDOW_TITLE',
                        help='arm one Score press with F8 during a Windows screen capture')
    parser.add_argument('--hold-seconds', type=float, help='maximum time to hold the Score key')
    parser.add_argument('--score-key', choices=SCORE_KEYS, type=str.lower, help='Score key (default: Space)')
    args = parser.parse_args()
    timing = (args.fps, args.seconds, args.hold_seconds)
    if any(not math.isfinite(value) or value <= 0 for value in timing if value is not None):
        parser.error('--fps, --seconds, and --hold-seconds must be positive and finite')
    if args.space_test is None and (args.hold_seconds is not None or args.score_key is not None):
        parser.error('--hold-seconds and --score-key require --space-test')
    if args.space_test is not None:
        if sys.platform != 'win32' or args.screen is None:
            parser.error('--space-test requires a Windows --screen capture')
        if not args.space_test.strip():
            parser.error('provide a game window title for --space-test')
    if tesseract_executable() is None:
        parser.error(TESSERACT_MISSING)
    space_test = None
    total = windows = 0
    try:
        if args.space_test is not None:
            hold_seconds = args.hold_seconds if args.hold_seconds is not None else PULSE_SECONDS
            keyboard = WindowsKeyboard(args.score_key or 'space')
            space_test = SpaceTest(keyboard, args.space_test, hold_seconds)
            print(f'Focus FRSim and hold F8 for about one second to arm the {keyboard.score_key.title()} test.',
                  file=sys.stderr)
        frames = (video_images(args.video, args.fps, args.seconds) if args.video is not None
                  else screen_images(args.screen, args.fps, args.seconds, space_test=space_test))
        with (closing(space_test) if space_test is not None else nullcontext()):
            for row in observe_frames(frames, args.fps, space_test=space_test):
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
