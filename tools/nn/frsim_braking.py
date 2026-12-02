"""Fit a braking model from 4414 practice logs, or use it in the live pilot."""

import argparse
import json
from dataclasses import dataclass
from math import tanh
from pathlib import Path
from statistics import mean


CHECKPOINT = Path(__file__).with_name('frsim-4414-v52-braking.json')
STRONG_POSES = {'multiple_tags', 'adjusted_camera'}
TARGET_STOP_X = 6.30


@dataclass(frozen=True)
class BrakingModel:
    scale: float
    rate: float
    center: float

    def coast_seconds(self, seconds):
        # One tanh hidden unit. Output is forward travel divided by entry
        # speed, with a zero intercept and a finite stopping distance.
        return self.scale * (tanh(self.rate * (seconds - self.center))
                             + tanh(self.rate * self.center))

    def stop_x(self, x, speed, frame_age):
        if not (3.9 <= x <= 5.15 and 3.5 <= speed <= 4.6 and 0 <= frame_age <= .20):
            return None
        return x + speed * (frame_age + self.coast_seconds(1.0))


def load_model(path=CHECKPOINT):
    with path.open(encoding='utf-8') as file:
        return BrakingModel(**json.load(file))


def return_traces(path):
    """Read observed travel after S was released. Keep each return together."""
    with path.open(encoding='utf-8-sig') as file:
        rows = [json.loads(line) for line in file]
    result = rows[-1] if rows else {}
    if str(result.get('game_build')).lower() != 'v52' or result.get('robot') != '4414':
        return
    side = 1 if result.get('alliance') == 'red' else -1
    for index, (previous, release) in enumerate(zip(rows, rows[1:]), 1):
        if (previous.get('return_state') != 'returning' or release.get('return_state') != 'settling'
                or 's' not in (release.get('keys_held_at_capture') or ())
                or 's' in release.get('keys_requested_after_frame', ())):
            continue
        if any(row.get('position_source') not in STRONG_POSES for row in (previous, release)):
            continue
        period = release['time_s'] - previous['time_s']
        age = release['frame_age_ms'] / 1000
        if not (.10 <= period <= .30 and 0 <= age <= .20):
            continue
        x = release['position_x_m']
        speed = side * (x - previous['position_x_m']) / period
        if not 3.5 <= speed <= 4.6:
            continue
        points = []
        for sample in rows[index + 1:]:
            elapsed = sample.get('time_s', float('inf')) - release['time_s'] - age
            if elapsed > 1.3 or sample.get('return_state') not in ('settling', 'parked'):
                break
            position = sample.get('position_x_m')
            z = sample.get('position_z_m')
            if elapsed > 0 and position is not None and z is not None and abs(z - release['position_z_m']) < .15:
                travelled = side * (position - x)
                points.append((elapsed, travelled / speed - age))
        if len(points) >= 5 and points[-1][0] >= .9 and any(
            row.get('return_state') == 'parked' for row in rows[index + 1:]
        ):
            yield speed, points


def fit(traces):
    from scipy.optimize import least_squares

    points = [point for _, trace in traces for point in trace]

    def residual(weights):
        model = BrakingModel(*weights)
        return [model.coast_seconds(t) - travel for t, travel in points]

    fit_result = least_squares(residual, (.21, 3.8, .12), bounds=((.1, 1, 0), (.6, 9, .35)))
    return BrakingModel(*fit_result.x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    traces = [trace for file in args.logs for trace in return_traces(file)]
    if len(traces) < 3:
        parser.error('need at least three distinct v52 4414 returns with held S, release and parked pose')
    errors = []
    for index, (speed, points) in enumerate(traces):
        model = fit(traces[:index] + traces[index + 1:])
        errors.append(speed * abs(model.coast_seconds(1.0) - mean(value for _, value in points[-2:])))
    print(f'{len(traces)} returns, leave-one-return-out stopping error '
          f'{mean(errors):.3f} m mean, {max(errors):.3f} m max')
    model = fit(traces)
    args.out.write_text(json.dumps(vars(model), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
