"""Read visible match state from a cropped FRSim REBUILT recording."""
import argparse
import json
import math
import os
import re
import statistics
import subprocess
from pathlib import Path


# The REBUILT scoreboard crop is normalized to twice these dimensions for OCR.
WIDTH, HEIGHT = 820, 166
FRAME_BYTES = WIDTH * HEIGHT * 3
OCR_ENV = {**os.environ, 'OMP_THREAD_LIMIT': '1'}


def crop_arg(value):
    try:
        x, y, width, height = map(int, value.split(','))
    except ValueError as error:
        raise argparse.ArgumentTypeError('provide left,top,width,height as four integers') from error
    if min(x, y) < 0 or min(width, height) < 1:
        raise argparse.ArgumentTypeError('the crop needs a nonnegative origin and positive size')
    return x, y, width, height


def video_frames(video, crop, fps):
    x, y, width, height = crop
    filters = f'fps={fps}:start_time=0:round=up,crop={width}:{height}:{x}:{y},scale={WIDTH}:{HEIGHT}'
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(video), '-map', '0:v:0',
           '-vf', filters, '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        while frame := process.stdout.read(FRAME_BYTES):
            if len(frame) != FRAME_BYTES:
                raise ValueError('FFmpeg returned an incomplete video frame')
            yield frame
        if process.wait():
            raise ValueError('FFmpeg could not decode the recording with this crop')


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


def read_text(frame, box, whitelist=None):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    mask = bytearray()
    for row in range(top, bottom):
        pixels = frame[(row * WIDTH + left) * 3:(row * WIDTH + right) * 3]
        mask.extend(0 if min(r, g, b) >= 145 else 255
                    for r, g, b in zip(pixels[::3], pixels[1::3], pixels[2::3]))
    cmd = ['tesseract', 'stdin', 'stdout', '--psm', '7']
    if whitelist:
        cmd += ['-c', f'tessedit_char_whitelist={whitelist}']
    result = subprocess.run(cmd, check=True, capture_output=True, env=OCR_ENV,
                            input=f'P5\n{width} {height}\n255\n'.encode() + mask)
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
    if label == 'starting':
        return 'starting'
    return None


def read_hud(frame, time):
    clock = read_text(frame, (316, 38, 508, 89), whitelist='0123456789:')
    label = read_text(frame, (295, 89, 532, 127))
    clock_match = re.fullmatch(r'(\d{1,2}):([0-5]\d)', clock)
    return {
        'time_s': round(time, 3),
        'phase': phase_from_label(label),
        'clock_s': int(clock_match[1]) * 60 + int(clock_match[2]) if clock_match else None,
        'hub_lights': {'red': badge_light(frame, 132, 101, 'red'),
                       'blue': badge_light(frame, 664, 101, 'blue')},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--crop', type=crop_arg, required=True,
                        help='scoreboard crop as left,top,width,height in source pixels')
    parser.add_argument('--fps', type=float, default=1, help='video samples per second')
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error('--fps must be positive and finite')
    try:
        for index, frame in enumerate(video_frames(args.video, args.crop, args.fps)):
            print(json.dumps(read_hud(frame, index / args.fps)))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
