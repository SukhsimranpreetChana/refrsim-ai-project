"""Read visible match state from a cropped FRSim REBUILT recording."""
import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from frsim_video import crop_arg, video_frames


# The REBUILT scoreboard crop is normalized to twice these dimensions for OCR.
WIDTH, HEIGHT = 820, 166
OCR_ENV = {**os.environ, 'OMP_THREAD_LIMIT': '1'}
CONSOLE_FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
PHASE_BOX = (295, 89, 532, 127)
HUB_BADGE_X = {'red': 132, 'blue': 664}
SCORE_BOXES = {'red': (130, 40, 279, 117), 'blue': (553, 40, 711, 117)}
TESSERACT_MISSING = 'Tesseract was not found. Install it or add its installation folder to PATH.'


@lru_cache(maxsize=1)
def tesseract_executable():
    on_path = shutil.which('tesseract')
    if on_path or sys.platform != 'win32':
        return on_path

    for variable, folder in (
        ('ProgramW6432', 'Tesseract-OCR'),
        ('ProgramFiles', 'Tesseract-OCR'),
        ('ProgramFiles(x86)', 'Tesseract-OCR'),
        ('LOCALAPPDATA', 'Programs/Tesseract-OCR'),
    ):
        if root := os.environ.get(variable):
            executable = Path(root) / folder / 'tesseract.exe'
            if executable.is_file():
                return str(executable)
    return None


def badge_light(frame, x, y, side):
    pixels = [frame[(row * WIDTH + col) * 3:(row * WIDTH + col) * 3 + 3]
              for row in range(y - 3, y + 4) for col in range(x - 3, x + 4)]
    red, green, blue = map(statistics.median, zip(*pixels))
    if side == 'red':
        if red - green >= 80 and red - blue >= 55 and red >= 160:
            return True
        if red - green >= 15 and red - blue >= 10 and red <= 130:
            return False
    else:
        if blue - red >= 90 and blue - green >= 45 and blue >= 160:
            return True
        if blue - red >= 12 and blue - green >= 9 and blue <= 145:
            return False
    return None


def read_text(frame, box, whitelist=None, *, threshold=145, psm=7):
    executable = tesseract_executable()
    if executable is None:
        raise FileNotFoundError(TESSERACT_MISSING)
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    mask = bytearray()
    for row in range(top, bottom):
        pixels = frame[(row * WIDTH + left) * 3:(row * WIDTH + right) * 3]
        # The clock and phase text turn gold in End game.
        mask.extend(0 if min(r, g) >= threshold else 255
                    for r, g in zip(pixels[::3], pixels[1::3]))
    cmd = [executable, 'stdin', 'stdout', '--psm', str(psm)]
    if whitelist:
        cmd += ['-c', f'tessedit_char_whitelist={whitelist}']
    result = subprocess.run(cmd, check=True, capture_output=True, env=OCR_ENV, creationflags=CONSOLE_FLAGS,
                            input=f'P5\n{width} {height}\n255\n'.encode() + mask, timeout=1.5)
    return result.stdout.decode('utf-8').strip()


def phase_from_label(label):
    label = label.lower().strip()
    if shift := re.match(r'shift\s*([1-4])\b', label):
        return f'shift{shift[1]}'
    if label == 'auto':
        return 'auto'
    if label.startswith('auto scoring'):
        return 'auto_scoring'
    if label.startswith('transition'):
        return 'transition'
    if label.startswith('end game') or label.startswith('endgame'):
        return 'endgame'
    if label.startswith('final scoring'):
        return 'final_scoring'
    if label == 'starting':
        return 'starting'
    return None


def read_phase(frame, *, retry=False):
    phase = phase_from_label(read_text(frame, PHASE_BOX))
    if phase is None and retry:
        # A lower threshold can restore separators in small shift labels.
        phase = phase_from_label(read_text(frame, PHASE_BOX, threshold=118))
    return phase


def score_threshold(frame, box):
    """How bright a score's digits have to be. While a side's HUB is dark its panel turns nearly see-through and its
    digits drop from about 230 to 75-80, over 30-50 behind them: with a fixed 165 no score was read in shifts 1 and 3
    (a median 16 s old on 2026-12-16), and what the transition scored at its end wasn't seen until shift 2."""
    left, top, right, bottom = box
    values = sorted(min(frame[at], frame[at + 1]) for row in range(top, bottom, 2)
                    for at in range((row * WIDTH + left) * 3, (row * WIDTH + right) * 3, 6))
    bright, behind = values[int(.95 * (len(values) - 1))], values[len(values) // 2]
    return 165 if bright >= 165 else max(55, round(behind + .6 * (bright - behind)))


def read_score(frame, side, *, retry=False):
    box = SCORE_BOXES[side]
    threshold = score_threshold(frame, box)
    text = read_text(frame, box, whitelist='0123456789', threshold=threshold)
    if retry and not re.fullmatch(r'\d+', text):
        text = read_text(frame, box, whitelist='0123456789', threshold=threshold, psm=8)
    return int(text) if re.fullmatch(r'\d+', text) else None


def read_clock(frame):
    clock = read_text(frame, (316, 38, 508, 89), whitelist='0123456789:')
    clock_match = re.fullmatch(r'(\d{1,2}):([0-5]\d)', clock)
    return int(clock_match[1]) * 60 + int(clock_match[2]) if clock_match else None


def phase_from_teleop_clock(clock):
    # Below 0:31, the main clock could be displaying AUTO or End game.
    # Leave the boundary seconds to the phase label.
    if clock is not None:
        for high, low, phase in ((140, 132, 'transition'), (129, 107, 'shift1'),
                                 (104, 82, 'shift2'), (79, 57, 'shift3'), (54, 32, 'shift4')):
            if low <= clock <= high:
                return phase
    return None


def read_hud(frame, time, *, include_scores=False):
    clock = read_clock(frame)
    observation = {
        'time_s': round(time, 3),
        'phase': read_phase(frame, retry=clock is not None),
        'clock_s': clock,
        'hub_lights': {side: badge_light(frame, x, 101, side) for side, x in HUB_BADGE_X.items()},
    }
    if include_scores:
        observation['scores'] = {
            side: read_score(frame, side) if lit is True else None
            for side, lit in observation['hub_lights'].items()
        }
    return observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--crop', type=crop_arg, required=True,
                        help='scoreboard crop as left,top,width,height in source pixels')
    parser.add_argument('--fps', type=float, default=1, help='video samples per second')
    parser.add_argument('--scores', action='store_true', help='also read points from lit score badges')
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error('--fps must be positive and finite')
    if tesseract_executable() is None:
        parser.error(TESSERACT_MISSING)
    try:
        frames = video_frames(args.video, args.fps, (WIDTH, HEIGHT), crop=args.crop)
        for index, frame in enumerate(frames):
            print(json.dumps(read_hud(frame, index / args.fps, include_scores=args.scores)))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
