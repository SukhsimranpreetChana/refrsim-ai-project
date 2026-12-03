"""Fit 4414 solo route and scoring priors from the archived replay exports."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median


REPLAY = 'rebuilt-2026-11-05-0908-4414.frcreplay'
POSITION_UNITS_PER_METER = 2000
HOME_X = -4.7


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def fit(keyframes, events, summary):
    poses = [(float(row['elapsed_s']), row['phase'], row['blue_hub_active'] == 'True',
              int(row['candidate_x_raw']) / POSITION_UNITS_PER_METER,
              int(row['candidate_z_raw']) / POSITION_UNITS_PER_METER) for row in keyframes]
    if not poses or poses[0][1] != 'auto' or poses[-1][0] < 162:
        raise ValueError('expected a complete solo 4414 trajectory')
    sweep = [(t, x, z) for t, phase, _, x, z in poses if phase == 'auto' and t <= 3 and -1.5 < x < 1.5]
    if len(sweep) < 2:
        raise ValueError('no opening sweep in the recorded trajectory')
    first_home = next((t for t, phase, _, x, _ in poses if phase == 'auto' and t > sweep[-1][0]
                       and x <= HOME_X), None)
    scored = Counter()
    auto = 0
    for event in events:
        if event['replay'] != REPLAY:
            continue
        points = int(event['points'])
        scored[int(event['time_ms']) // 1000] += points
        if event['auto'] == 'True':
            auto += points
    total = sum(scored.values())
    if (total, auto) != (int(summary['score']), int(summary['auto_fuel'])):
        raise ValueError('replay scoring events do not reconcile with the match summary')

    # The archived Blue robot scored throughout both of these active shifts.
    # Fit their positions and within-burst scoring rate without guessing the input keys.
    active = [(t, x) for t, phase, lit, x, _ in poses if lit and phase in ('shift2', 'shift4')]
    if len(active) < 25 or first_home is None:
        raise ValueError('expected a loaded AUTO return and two Blue scoring shifts')
    active_seconds = (list(range(58, 83)) + list(range(108, 133)))
    burst = [scored[second] for second in active_seconds if scored[second] >= 6]
    return {
        'format': 'frsim-4414-solo-profile',
        'replay': REPLAY,
        'score': total,
        'auto_fuel': auto,
        'transition_fuel': sum(scored[t] for t in range(23, 33)),
        'first_return_s': round(first_home, 2),
        'opening_sweep_x_m': round(median(x for _, x, _ in sweep), 3),
        'opening_sweep_width_m': round(abs(sweep[-1][2] - sweep[0][2]), 3),
        'scoring_zone_x_m': round(median(x for _, x in active), 3),
        'active_samples_home': sum(x <= HOME_X for _, x in active),
        'active_samples': len(active),
        'scoring_burst_fuel_per_second': median(burst),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keyframes', type=Path, default=Path('expert-replays/expert_4414_keyframes.csv'))
    parser.add_argument('--scoring-events', type=Path, default=Path('expert-replay-data/scoring_events.csv'))
    parser.add_argument('--summary', type=Path, default=Path('expert-replay-data/replay_summary.csv'))
    parser.add_argument('--out', type=Path, help='write the fitted profile as UTF-8 JSON')
    args = parser.parse_args()
    try:
        summary = next(row for row in read_csv(args.summary) if row['replay'] == REPLAY and row['team'] == '4414')
        profile = json.dumps(fit(read_csv(args.keyframes), read_csv(args.scoring_events), summary), indent=2)
        if args.out:
            args.out.write_text(profile + '\n', encoding='utf-8')
        else:
            print(profile)
    except (OSError, ValueError, KeyError, StopIteration) as error:
        parser.error(str(error) or 'the 4414 replay is missing from the summary')


if __name__ == '__main__':
    main()
