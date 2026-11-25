"""Compare FUEL by shift in an FRSim replay and a local paired evaluation."""
import argparse
import json
import statistics
from pathlib import Path

from replay_profile import ALLIANCES, WINDOW, read_replay, replay_match


SHIFTS = (
    ('TRANSITION SHIFT', 10), ('SHIFT 1', 25), ('SHIFT 2', 25),
    ('SHIFT 3', 25), ('SHIFT 4', 25), ('END GAME', 30),
)
METRICS = ('Final score', 'AUTO FUEL', 'TELEOP FUEL', *(name for name, _ in SHIFTS))


def opposite(side):
    return ALLIANCES[1 - ALLIANCES.index(side)]


def replay_scores(replay, side):
    active = [color for color in ALLIANCES if replay['rosters'][color]]
    curve = replay['curves'][active.index(side)]
    windows = curve['teleop']
    offset = 0
    shifts = []
    for _, seconds in SHIFTS:
        end = offset + seconds // WINDOW
        shifts.append(sum(windows[offset:end]))
        offset = end
    return (replay['scores'][side], sum(curve['auto']), sum(windows), *shifts)


def paired_scores(path, arm, expected):
    scores = []
    with path.open(encoding='utf-8-sig') as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                pair = json.loads(line)
                game = pair[arm]
                side = pair['alliance']
                roster = tuple(sorted(str(r['robot']) for r in game['robots'] if r['alliance'] == color)
                               for color in (side, opposite(side)))
                if roster != expected:
                    continue
                trace = game.get('shifts', [])
                if [shift['name'] for shift in trace] != [name for name, _ in SHIFTS]:
                    raise ValueError('run eval-paired.mjs with --trace-shifts')
                summary = game[side]
                teleop = summary['fuel'] - summary['autoFuel']
                shifts = [shift[side]['fuel'] for shift in trace]
                if sum(shifts) != teleop:
                    raise ValueError('shift FUEL does not add up to the reported TELEOP FUEL')
                scores.append((summary['total'], summary['autoFuel'], teleop, *shifts))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f'{path.name} line {number}: {error}') from error
    if not scores:
        raise ValueError('no local runs have the replay’s robot numbers on both sides')
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path, help='exported .frcreplay from a completed FRSim match')
    parser.add_argument('--side', choices=ALLIANCES, help='alliance in the replay (default: higher-scoring side)')
    parser.add_argument('--paired', type=Path, help='JSONL from eval-paired.mjs --trace-shifts')
    parser.add_argument('--arm', choices=('a', 'b'), default='b', help='local policy to compare (default: b)')
    args = parser.parse_args()

    try:
        replay = replay_match(args.replay, read_replay(args.replay))
        rosters = replay['rosters']
        side = args.side or max((color for color in ALLIANCES if rosters[color]), key=replay['scores'].get)
        if not rosters[side]:
            raise ValueError(f'the replay has no {side} robots')
        expected = tuple(sorted(rosters[color]) for color in (side, opposite(side)))
        results = replay_scores(replay, side)
        paired = paired_scores(args.paired, args.arm, expected) if args.paired else []
    except (IndexError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    ours, theirs = (', '.join(robots) or 'none' for robots in expected)
    print(f'FRSim {replay["group"]}  {side} [{ours}] vs [{theirs}]  {args.replay.name}')
    heading = f'{"Metric":<19} {"FRSim":>8}'
    if paired:
        print(f'Local arm {args.arm.upper()}  {len(paired)} matching runs  {args.paired.name}')
        print(f'{heading} {"Local avg":>10} {"FRSim − local":>14}')
        for label, points, runs in zip(METRICS, results, zip(*paired)):
            average = statistics.mean(runs)
            print(f'{label:<19} {points:>8} {average:>10.1f} {points - average:>+14.1f}')
    else:
        print(heading)
        for label, points in zip(METRICS, results):
            print(f'{label:<19} {points:>8}')


if __name__ == '__main__':
    main()
