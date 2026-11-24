"""Fit scoring pace from complete FRSim solo and multiplayer matches.

Replay score events label when FUEL went in. The resulting profile weights
simulator demonstrations around expert scoring windows during behavior cloning.
"""
import argparse
import collections
import csv
import hashlib
import json
import statistics
import struct
from pathlib import Path

PHASES = {'auto': 20, 'teleop': 140}
ALLIANCES = ('blue', 'red')
GAP_SECONDS = 3
SETTLE_SECONDS = 3
WINDOW = 5
FORMAT = 'frsim-replay-scoring-profile'


def bins():
    return {phase: [0] * (seconds // WINDOW) for phase, seconds in PHASES.items()}


def record_score(curve, starts, time_ms, points, phase):
    window = (time_ms - starts[phase]) // (1000 * WINDOW)
    if window < -1 or window > len(curve[phase]):
        raise ValueError(f'{phase} score at {time_ms} ms outside its scoring period')
    # Late FUEL credited in the gap or scoring settle goes in the final window.
    window = min(len(curve[phase]) - 1, max(0, window))
    curve[phase][window] += points


def validate_curve(curve, auto, teleop):
    if (sum(curve['auto']), sum(curve['teleop'])) != (auto, teleop):
        raise ValueError('score events do not reconcile with the final FUEL totals')


def read_replay(path):
    with path.open('rb') as file:
        prefix = file.read(9)
        if len(prefix) != 9 or prefix[:5] != b'RBRP\x02':
            raise ValueError(f'{path.name}: expected an RBRP v2 replay')
        size = struct.unpack_from('<I', prefix, 5)[0]
        if size > path.stat().st_size - 13:
            raise ValueError(f'{path.name}: incomplete replay header')
        return json.loads(file.read(size))


def replay_match(path, header):
    meta = header['meta']
    kind = meta['kind']
    if kind not in ('solo', 'room') or header.get('overflow'):
        raise ValueError('expected a complete solo or room match')
    final = header['metas'][-1][1]
    if final['phase'] != 'done':
        raise ValueError('replay was recorded before the match ended')
    events = header['events']
    phase_times = {event['phase']: t for t, event in events if event['t'] == 'phase'}
    starts = {'auto': phase_times['auto'], 'teleop': phase_times['transition']}
    if starts['teleop'] - starts['auto'] != (PHASES['auto'] + GAP_SECONDS) * 1000:
        raise ValueError('expected 20 seconds of AUTO and a 3-second gap')
    if phase_times['settle'] - starts['teleop'] != PHASES['teleop'] * 1000:
        raise ValueError('expected 140 seconds of teleop')
    rosters = {side: [str(r['team']) for r in meta['robots'] if r['alliance'] == side] for side in ALLIANCES}
    active_sides = [side for side in ALLIANCES if rosters[side]]
    curves = {side: bins() for side in active_sides}
    for time, event in events:
        if event['t'] == 'score' and event['points'] > 0 and event['alliance'] in curves:
            phase = 'auto' if event['auto'] else 'teleop'
            record_score(curves[event['alliance']], starts, time, event['points'], phase)
    for side in active_sides:
        score = final['score'][side]
        validate_curve(curves[side], score['autoFuel'], score['teleFuel'])
        if score['total'] != meta['score'][side]:
            raise ValueError(f'{side} final score does not match the replay metadata')
    group = 'solo' if kind == 'solo' else 'v'.join(str(n) for n in sorted(map(len, rosters.values()), reverse=True))
    return {
        'file': path.name, 'group': group, 'curves': list(curves.values()), 'rosters': rosters,
        'scores': meta['score'], 'auto': {side: final['score'][side]['autoFuel'] for side in active_sides},
    }


def read_solo_csv(folder, originals):
    """Use the checked-in analysis of the earlier leaderboard replays."""
    with (folder / 'replay_summary.csv').open(newline='', encoding='utf-8-sig') as file:
        summary = {row['replay']: row for row in csv.DictReader(file) if row['replay'] not in originals}
    curves = {name: bins() for name in summary}
    starts = {}
    standard_duration = sum(PHASES.values()) + GAP_SECONDS + SETTLE_SECONDS
    for name, row in summary.items():
        # These exports start either at AUTO or at the preceding 3-second countdown.
        auto_s = float(row['duration_s']) - standard_duration
        if not (abs(auto_s) < .04 or abs(auto_s - 3) < .04):
            raise ValueError(f'{name}: expected a standard solo match duration')
        auto_ms = round(auto_s * 1000)
        starts[name] = {'auto': auto_ms, 'teleop': auto_ms + (PHASES['auto'] + GAP_SECONDS) * 1000}
    with (folder / 'scoring_events.csv').open(newline='', encoding='utf-8-sig') as file:
        for row in csv.DictReader(file):
            name = row['replay']
            if name in curves and int(row['points']) > 0:
                phase = 'auto' if row['auto'] == 'True' else 'teleop'
                record_score(curves[name], starts[name], int(row['time_ms']), int(row['points']), phase)
    matches = []
    for name, row in summary.items():
        auto, teleop = int(row['auto_fuel']), int(row['tele_fuel'])
        validate_curve(curves[name], auto, teleop)
        matches.append({
            'file': name, 'group': 'solo', 'curves': [curves[name]], 'rosters': {'blue': [row['team']], 'red': []},
            'scores': {'blue': int(row['score']), 'red': 0}, 'auto': {'blue': auto},
        })
    return matches


def match_shares(match, phase):
    values = [sum(points) for points in zip(*(c[phase] for c in match['curves']))]
    total = sum(values)
    return [v / total for v in values] if total else [1 / len(values)] * len(values)


def fit(matches):
    training = [match for match in matches if match['split'] == 'train']
    phases = {}
    for phase in PHASES:
        # Normalize each match to its own total, then give solo and room samples equal weight.
        populations = [[match_shares(m, phase) for m in training if (m['group'] == 'solo') == solo] for solo in (True, False)]
        patterns = [[statistics.mean(col) for col in zip(*group)] for group in populations if group]
        share = [statistics.mean(col) for col in zip(*patterns)]
        # Give the five seconds leading into a scoring burst some weight as well.
        weights = [round(min(1.6, max(.65, .5 + .25 * len(share) * (p + q))), 5)
                   for p, q in zip(share, share[1:] + share[-1:])]
        phases[phase] = {'score_share': share, 'demo_weights': weights}
    return phases


def demo_weights(path, obs):
    """Map the profile's 5-second bins to the simulator's live observation clock."""
    import numpy as np

    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if data.get('format') != FORMAT or data.get('version') != 1 or data.get('window_seconds') != WINDOW:
        raise ValueError('Unsupported replay scoring profile')
    layout = json.loads(Path(__file__).with_name('gpusim-params.json').read_text())['obs']['layout']
    match_index = next(i for i, (name, _) in enumerate(layout) if name == 'match')
    offset = sum(width for _, width in layout[:match_index])
    if obs.shape[1] < offset + 4:
        raise ValueError('The demonstration observation is missing the match clock')
    weights = np.ones(len(obs), dtype=np.float32)
    for col, (phase, seconds) in enumerate(PHASES.items()):
        curve = np.array(data['phases'][phase]['demo_weights'], dtype=np.float32)
        if curve.shape != (seconds // WINDOW,) or not np.all(np.isfinite(curve)) or np.any(curve <= 0):
            raise ValueError(f'Invalid demonstration weights for {phase}')
        active = obs[:, offset + col] > .5
        elapsed = (1 - obs[active, offset + 3]) * seconds
        index = np.clip(np.floor(elapsed / WINDOW).astype(int), 0, len(curve) - 1)
        weights[active] = curve[index]
    return weights


def write_profile(matches, duplicates, output):
    groups = collections.defaultdict(list)
    for match in sorted(matches, key=lambda m: m['file']):
        groups[match['group']].append(match)
    # Reserve whole games for checking the fitted timing, with at least one in groups of four or more.
    for group in groups.values():
        holdouts = range(4, len(group), 5) if len(group) >= 5 else ([len(group) - 1] if len(group) == 4 else [])
        for i, match in enumerate(group):
            match['split'] = 'held_out' if i in holdouts else 'train'
    phases = fit(matches)
    counts = []
    for name, group in sorted(groups.items()):
        high_scores = [max(m['scores'].values()) for m in group]
        counts.append({
            'mode': name, 'matches': len(group), 'held_out': sum(m['split'] == 'held_out' for m in group),
            'median_high_score': statistics.median(high_scores), 'max_high_score': max(high_scores),
        })
    checks = {}
    heldout = [m for m in matches if m['split'] == 'held_out']
    if heldout:
        for phase, part in phases.items():
            p = part['score_share']
            labels = [match_shares(m, phase) for m in heldout]
            checks[phase] = {
                'profile_mae': statistics.mean(abs(v - x) for row in labels for v, x in zip(row, p)),
                'uniform_mae': statistics.mean(abs(v - 1 / len(p)) for row in labels for v in row),
            }
    data = {
        'format': FORMAT, 'version': 1, 'window_seconds': WINDOW, 'groups': counts,
        'duplicates': duplicates, 'phases': phases, 'heldout_score_share_error': checks,
        'chassis': sorted({r for m in matches for roster in m['rosters'].values() for r in roster}, key=int),
        'matches': [{k: v for k, v in match.items() if k != 'curves'} for match in matches],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write('\n')
    for row in counts:
        print(f"{row['mode']}: {row['matches']} matches ({row['held_out']} held out), highest score {row['max_high_score']}")
    print(f'Excluded {len(duplicates)} duplicate files. Saved {output}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replays', type=Path, help='directory of exported .frcreplay files from FRSim')
    parser.add_argument('--solo-csv', type=Path, help='directory with the repository solo scoring CSVs')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    matches, duplicates, seen = [], [], {}
    if args.replays:
        for path in sorted(args.replays.glob('*.frcreplay')):
            try:
                header = read_replay(path)
                key = header['meta']['id']
                if key in seen:
                    previous = seen[key]
                    with path.open('rb') as current, previous.open('rb') as original:
                        if hashlib.file_digest(current, 'sha256').digest() != hashlib.file_digest(original, 'sha256').digest():
                            raise ValueError(f'{previous.name} has the same replay ID and different contents')
                    duplicates.append({'file': path.name, 'same_as': previous.name})
                    continue
                seen[key] = path
                matches.append(replay_match(path, header))
            except (KeyError, ValueError, OSError, IndexError) as error:
                parser.error(f'{path.name}: {error}')
    if args.solo_csv:
        matches.extend(read_solo_csv(args.solo_csv, {m['file'] for m in matches if m['group'] == 'solo'}))
    if not matches:
        parser.error('No complete replays found. Supply --replays and/or --solo-csv.')
    write_profile(matches, duplicates, args.out)


if __name__ == '__main__':
    main()
