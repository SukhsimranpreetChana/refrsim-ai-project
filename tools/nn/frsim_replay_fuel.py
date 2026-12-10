"""Calibrate the project simulator's FUEL against an FRSim REBUILT replay.

An RBRP v2 replay stores every FUEL's position in its keyframes (about every 1.3 s; the delta frames
between them carry only the robot). This reads those keyframes and reports what the simulator has to
match:

* where FUEL comes to rest after leaving the blue HUB, past the HUB's centre and to its side (the
  simulator's ``--hub-exit-scale`` and ``--hub-exit-spread`` set these: tools/nn/frsim-transfer.mjs,
  js/fuel.js hubExitScale and hubExitSpread);
* how much FUEL lies on the carpet in each band of the field at every phase's start;
* the robot's hopper count and capacity.

Pass simulator traces too (``FRSIM_TRACE=... FRSIM_TRACE_BALLS=1`` on frsim-transfer.mjs) to print
the same numbers for them, sampled as sparsely as the replay's keyframes.

    python tools/nn/frsim_replay_fuel.py expert-replays/rebuilt-2026-11-05-0908-4414.frcreplay [trace.jsonl ...]
"""

import argparse
import json
import math
import statistics
import struct
from pathlib import Path

UNITS_PER_METER = 2000
TICKS_PER_SECOND = 60
KEYFRAME, DELTA = 3, 4
HUB_X = -3.645                # blue HUB centre (js/field.js hubCenter)
HUB_HALF = 47 * .0254 / 2     # half the HUB's 47in box
ON_CARPET_Y = .12             # a FUEL's centre is 0.075 m up when it lies on the carpet
BANDS = ((-9, -4.2), (-4.2, -2), (-2, 0), (0, 2), (2, 4.2), (4.2, 9))
PHASES = ('auto', 'transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame')


def read_keyframes(path):
    """Yield (seconds, phase, blue score, robot words, [(x, y, z) per FUEL]) for each keyframe."""
    data = Path(path).read_bytes()
    if data[:5] != b'RBRP\x02':
        raise ValueError('expected an RBRP version 2 replay')
    size = struct.unpack_from('<I', data, 5)[0]
    header = json.loads(data[9:9 + size])
    pos = 9 + size
    count = struct.unpack_from('<I', data, pos)[0]
    pos += 4
    metas = iter(header['metas'])
    upcoming, meta = next(metas, None), None
    for index in range(count):
        length = struct.unpack_from('<I', data, pos)[0]
        frame = data[pos + 4:pos + 4 + length]
        if len(frame) != length:
            raise ValueError('truncated replay frame')
        pos += 4 + length
        while upcoming is not None and upcoming[0] <= index:
            meta = upcoming[1]
            upcoming = next(metas, None)
        kind, _, tick = struct.unpack_from('<HHI', frame)
        if kind != KEYFRAME:
            continue
        robots, _, words = struct.unpack_from('<HHH', frame, 20)
        if robots != 1:
            raise ValueError('only solo replays are supported')
        state = struct.unpack_from(f'<{(length - 26) // 2}h', frame, 26)
        balls = state[words]
        base = words + 1
        if base + 6 * balls > len(state):
            raise ValueError('unexpected FUEL block layout')
        fuel = [tuple(state[base + 6 * b + k] / UNITS_PER_METER for k in (1, 2, 3)) for b in range(balls)]
        yield (tick / TICKS_PER_SECOND, meta and meta.get('phase'), meta and meta['score']['blue']['total'],
               state[:words], fuel)


def read_trace(path):
    """Simulator trace rows with every FUEL (FRSIM_TRACE_BALLS), thinned to the replay's keyframe spacing."""
    rows = []
    for line in Path(path).open(encoding='utf-8'):
        row = json.loads(line)
        if row.get('all') is not None and (not rows or row['t'] - rows[-1][0] >= 1.25):
            fuel = [tuple(b) if b is not None else None for b in row['all']]
            rows.append((row['t'], row['phase'], row.get('fuel'), None, fuel))
    return rows


def hub_rests(frames):
    """Each FUEL's rest spot after it leaves the blue HUB: (metres past the HUB centre, z, seconds)."""
    rests = []
    for i in range(len(frames[0][4])):
        inside = None
        for k, (t, _, _, _, fuel) in enumerate(frames):
            ball = fuel[i]
            if ball is None:
                continue
            x, y, z = ball
            if abs(x - HUB_X) < HUB_HALF and abs(z) < HUB_HALF and y > .5:
                inside = t
            elif inside is not None and y < ON_CARPET_Y:
                prior = frames[k - 1][4][i] if k else None
                if (prior is not None and math.dist(prior, ball) < .03) or t - inside > 5:
                    rests.append((x - HUB_X, z, t - inside))
                    inside = None
    return rests


def layout(frames):
    """FUEL on the carpet by field band at each phase's first frame."""
    out = {}
    for _, phase, score, _, fuel in frames:
        if phase in PHASES and phase not in out:
            carpet = [(b[0], b[2]) for b in fuel if b is not None and b[1] < ON_CARPET_Y]
            out[phase] = [sum(1 for x, _ in carpet if lo <= x < hi) for lo, hi in BANDS]
    return out


def summary(name, frames):
    rests = hub_rests(frames)
    print(name)
    if rests:
        past = [r[0] for r in rests]
        near = sum(1 <= d < 4 for d in past) / len(past)
        print(f'  FUEL out of the blue HUB: {len(rests)}  at rest {statistics.median(past):.2f} m past its centre '
              f'and {statistics.median(abs(r[1]) for r in rests):.2f} m to the side (medians; '
              f'{100 * near:.0f}% within 1-4 m past)')
    print('  carpet FUEL by band ' + ' '.join(f'[{lo:+.1f},{hi:+.1f})' for lo, hi in BANDS))
    for phase, bands in layout(frames).items():
        print(f'    {phase:10} {bands}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('replay')
    parser.add_argument('traces', nargs='*', help='simulator traces written with FRSIM_TRACE_BALLS=1')
    args = parser.parse_args()
    frames = list(read_keyframes(args.replay))
    summary(f'FRSim replay {Path(args.replay).name} (final blue score {max(f[2] or 0 for f in frames)})', frames)
    counts = [f[3][13] for f in frames]
    print(f'  hopper: most FUEL carried {max(counts)}, capacity {frames[0][3][14]}')
    for trace in args.traces:
        summary(f'simulator trace {Path(trace).name}', read_trace(trace))


if __name__ == '__main__':
    main()
