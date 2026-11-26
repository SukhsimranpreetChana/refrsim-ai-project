"""Extract robot pose and hopper labels from a completed solo FRSim replay."""

import argparse
import collections
import json
import math
import struct
import sys
from pathlib import Path

from replay_profile import read_replay, replay_match


KEYFRAME, DELTA = 3, 4
TICKS_PER_SECOND = 60
POSITION_UNITS_PER_METER = 2000
QUATERNION_SCALE = 32767
ROBOT_STATE = struct.Struct('<15h')


def read_uint(stream):
    data = stream.read(4)
    if len(data) != 4:
        raise ValueError('truncated replay frame length')
    return struct.unpack('<I', data)[0]


def read_varint(frame, offset):
    value = 0
    for shift in range(0, 32, 7):
        byte = frame[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise ValueError('invalid replay delta run')


def apply_delta(frame, state):
    count = struct.unpack_from('<H', frame, 20)[0]
    cursor, offset = 0, 22
    for _ in range(count):
        skip, offset = read_varint(frame, offset)
        length, offset = read_varint(frame, offset)
        cursor += skip
        if not length or offset + 2 * length > len(frame):
            raise ValueError('invalid replay delta run length')
        if cursor >= len(state):
            break
        take = min(length, len(state) - cursor)
        state[cursor:cursor + take] = struct.unpack_from(f'<{take}h', frame, offset)
        cursor += length
        offset += 2 * length
        if cursor >= len(state):
            break


def pose_labels(path, header, robot, video_offset):
    file_size = path.stat().st_size
    with path.open('rb') as stream:
        stream.seek(5)
        stream.seek(read_uint(stream), 1)
        count = read_uint(stream)
        end_tick = round(header['durationMs'] * TICKS_PER_SECOND / 1000)
        if count != end_tick // 2 + 1:
            raise ValueError('expected the replay to contain 30 pose frames per second')
        state = None
        for index in range(count):
            size = read_uint(stream)
            if size > file_size - stream.tell():
                raise ValueError('truncated replay frame')
            frame = stream.read(size)
            if len(frame) != size:
                raise ValueError('truncated replay frame')
            kind, _, tick = struct.unpack_from('<HHI', frame)
            if tick != 2 * index:
                raise ValueError('unexpected replay frame timing')
            if kind == KEYFRAME:
                robots, robot_id, words = struct.unpack_from('<HHH', frame, 20)
                if robots != 1 or robot_id != robot['id'] or words < ROBOT_STATE.size // 2:
                    raise ValueError('unexpected solo robot state layout')
                state = list(ROBOT_STATE.unpack_from(frame, 26))
            elif kind == DELTA and state is not None:
                apply_delta(frame, state)
            else:
                raise ValueError('unsupported replay frame type')

            x, y, z = (component / POSITION_UNITS_PER_METER for component in state[:3])
            qx, qy, qz, qw = (component / QUATERNION_SCALE for component in state[3:7])
            if abs(math.hypot(qx, qy, qz, qw) - 1) > 0.01 or min(state[13:15]) < 0:
                raise ValueError('invalid robot pose or hopper state in replay')
            heading = math.degrees(math.atan2(2 * (qw * qy + qx * qz), 1 - 2 * (qy * qy + qz * qz)))
            time = tick / TICKS_PER_SECOND
            row = {
                'replay_time_s': round(time, 6),
                'robot': robot['team'],
                'alliance': robot['alliance'],
                'position_m': [x, y, z],
                'yaw_deg': round(heading, 4),
                'hopper_fuel': state[13],
                'hopper_capacity': state[14],
            }
            if video_offset is not None:
                row['video_time_s'] = round(time + video_offset, 6)
            yield row
        if stream.read(1):
            raise ValueError('unexpected data after the last replay frame')


def score_spans(header, side):
    changes = collections.Counter()
    for time, event in header['events']:
        if event['t'] == 'score' and event['alliance'] == side and event['points'] > 0:
            changes[time / 1000] += event['points']
    start, score = 0, 0
    spans = {}
    for end, points in sorted(changes.items()):
        if start < end:
            spans[score] = (start, end)
        start, score = end, score + points
    if score != header['meta']['score'][side]:
        raise ValueError('replay score events do not add up to the displayed final score')
    spans[score] = (start, header['durationMs'] / 1000)
    return spans


def match_video_clock(header, side, hud_path):
    spans = score_spans(header, side)
    observations = []
    with hud_path.open(encoding='utf-8-sig') as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                time, score = row['time_s'], row['scores'][side]
                if score is not None:
                    if not math.isfinite(time) or type(score) is not int or score < 0:
                        raise ValueError('invalid HUD score observation')
                    observations.append((time, score))

    # A displayed score constrains the clock offset to the period that score lasted.
    edges = collections.Counter()
    for time, score in observations:
        if score in spans:
            start, end = spans[score]
            edges[time - end] += 1
            edges[time - start] -= 1
    boundaries = sorted(edges)
    coverage, best = 0, 0
    candidates = []
    for low, high in zip(boundaries, boundaries[1:]):
        coverage += edges[low]
        if coverage > best:
            best = coverage
            candidates = [(low, high)]
        elif coverage == best and candidates:
            if candidates[-1][1] == low:
                candidates[-1] = (candidates[-1][0], high)
            else:
                candidates.append((low, high))
    if len(candidates) != 1 or best < 0.8 * len(observations):
        raise ValueError('HUD scores did not identify a matching replay clock')
    low, high = candidates[0]
    offset = (low + high) / 2
    distinct = {score for time, score in observations if score in spans
                and spans[score][0] <= time - offset < spans[score][1]}
    if high - low > 0.25 or len(distinct) < 6:
        raise ValueError('HUD scores leave the replay clock ambiguous')
    print(f'Video offset {offset:+.3f}s ({best}/{len(observations)} exact score readings)', file=sys.stderr)
    return offset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    sync = parser.add_mutually_exclusive_group()
    sync.add_argument('--hud-jsonl', type=Path, help='matching frsim-hud.py --scores observations')
    sync.add_argument('--video-offset', type=float, help='known video time minus replay time, in seconds')
    args = parser.parse_args()
    try:
        header = read_replay(args.replay)
        match = replay_match(args.replay, header)
        robots = header['meta']['robots']
        if match['group'] != 'solo' or len(robots) != 1:
            raise ValueError('expected one robot in a completed solo match')
        robot = robots[0]
        offset = args.video_offset
        if offset is not None and not math.isfinite(offset):
            raise ValueError('--video-offset must be finite')
        if args.hud_jsonl is not None:
            offset = match_video_clock(header, robot['alliance'], args.hud_jsonl)
        rows = list(pose_labels(args.replay, header, robot, offset))
    except (OSError, IndexError, KeyError, TypeError, ValueError, struct.error) as error:
        parser.error(str(error))
    for row in rows:
        print(json.dumps(row))


if __name__ == '__main__':
    main()
