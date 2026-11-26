"""Track blue 4414 in fixed-camera FRSim gameplay footage."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from frsim_video import crop_arg, video_frames


WIDTH, HEIGHT = 960, 520
KERNEL = np.ones((3, 3), dtype=bool)


def line_arg(value):
    try:
        x0, y0, x1, y1 = map(float, value.split(','))
    except ValueError as error:
        raise argparse.ArgumentTypeError('provide two points as x0,y0,x1,y1') from error
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or (x0, y0) == (x1, y1):
        raise argparse.ArgumentTypeError('the blue line needs two distinct finite points')
    return x0, y0, x1, y1


def blue_mask(frame):
    red, green, blue = frame.transpose(2, 0, 1)
    return (blue >= 112) & (blue - red >= 43) & (blue - green >= 24)


def green_mask(frame):
    red, green, blue = frame.transpose(2, 0, 1)
    return (green >= 95) & (green - red >= 25) & (green - blue >= 25)


def components(mask, *, minimum, maximum):
    y, x = np.nonzero(mask)
    if len(x) < minimum:
        return []
    left, right, top, bottom = min(x), max(x) + 1, min(y), max(y) + 1
    area = mask[top:bottom, left:right]
    # Join small breaks in a stripe or bumper, then keep the original pixels.
    labels, _ = ndimage.label(ndimage.binary_dilation(area, KERNEL), KERNEL)
    labels *= area
    counts = np.bincount(labels.ravel())[1:]
    candidates = []
    for label in np.flatnonzero(counts >= minimum) + 1:
        y, x = np.nonzero(labels == label)
        if max(np.ptp(x), np.ptp(y)) <= maximum:
            candidates.append(np.column_stack((x + left, y + top)))
    return sorted(candidates, key=len, reverse=True)


def chassis_points(frame, background, previous):
    stripes = components(green_mask(frame), minimum=8, maximum=70)
    blue = blue_mask(frame) & ~background
    bumpers = []
    anchor = None
    if stripes:
        anchor = stripes[0].mean(axis=0)
        x, y = np.rint(anchor).astype(int)
        height, width = blue.shape
        left, right = max(0, x - 57), min(width, x + 58)
        top, bottom = max(0, y - 57), min(height, y + 58)
        for group in components(blue[top:bottom, left:right], minimum=15, maximum=82):
            group = group + [left, top]
            if np.linalg.norm(group.mean(axis=0) - anchor) < 44:
                bumpers.append(group)
    elif previous is not None:
        near = [(np.linalg.norm(group.mean(axis=0) - previous), group)
                for group in components(blue, minimum=34, maximum=80)]
        if near:
            distance, group = min(near, key=lambda item: item[0])
            if distance < 55:
                bumpers.append(group)
    if not bumpers or sum(map(len, bumpers)) < 30:
        return None, anchor
    points = np.vstack(bumpers + stripes[:1])
    return points, (points.min(axis=0) + points.max(axis=0)) / 2


def blue_zone(bounds, line):
    (left, top), (right, bottom) = bounds
    x0, y0, x1, y1 = line
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    distances = [(dx * (y - y0) - dy * (x - x0)) / length
                 for x in (left, right) for y in (top, bottom)]
    # Leave a margin when the colored footprint overlaps the calibrated line.
    if min(distances) >= 3:
        return True
    if max(distances) <= -3:
        return False
    return None


def field_frames(video, fps, field, seconds):
    x, y, width, height = field
    for pixels in video_frames(video, fps, (WIDTH, HEIGHT), seconds=seconds):
        frame = np.frombuffer(pixels, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
        yield frame[y:y + height, x:x + width].astype(np.int16)


def track(video, field, line, fps, seconds):
    # Blue BUMPs and guardrails persist at the same pixels in a fixed view.
    masks = [blue_mask(frame) for frame in field_frames(video, '1/5', field, seconds)]
    if not masks:
        raise ValueError('the recording has no frames in the requested interval')
    background = ndimage.binary_dilation(np.mean(masks, axis=0) > 0.5, KERNEL)
    origin = np.array(field[:2])
    anchor, last_seen = None, -math.inf
    for index, frame in enumerate(field_frames(video, fps, field, seconds)):
        time = index / fps
        points, current = chassis_points(frame, background, anchor if time - last_seen <= 0.6 else None)
        bounds = center = zone = None
        if points is not None:
            bounds = [points.min(axis=0) + origin, points.max(axis=0) + origin]
            center = (current + origin).tolist()
            zone = blue_zone(bounds, line)
            bounds = [corner.tolist() for corner in bounds]
        if current is not None:
            anchor, last_seen = current, time
        yield {'time_s': round(time, 3), 'center_px': center, 'bounds_px': bounds, 'in_blue_zone': zone}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--field', type=crop_arg, default=(0, 61, WIDTH, 444),
                        help='visible field rectangle as left,top,width,height at 960x520')
    parser.add_argument('--blue-line', type=line_arg, required=True,
                        help='two ordered points on the blue alliance line at 960x520')
    parser.add_argument('--fps', type=float, default=10, help='video samples per second')
    parser.add_argument('--seconds', type=float, help='stop at this time in the clip')
    args = parser.parse_args()
    if any(not math.isfinite(n) or n <= 0 for n in (args.fps, args.seconds) if n is not None):
        parser.error('--fps and --seconds must be positive and finite')
    x, y, width, height = args.field
    if x + width > WIDTH or y + height > HEIGHT:
        parser.error('--field must fit inside the normalized 960x520 frame')
    try:
        for row in track(args.video, args.field, args.blue_line, args.fps, args.seconds):
            print(json.dumps(row))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
