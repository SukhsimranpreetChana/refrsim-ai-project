"""Score evidence and cycle measurements from a live FRSim match."""

import base64
from collections import Counter
from io import BytesIO
import math
import re
import subprocess

from PIL import Image, ImageOps

from frsim_hud import OCR_ENV, tesseract_executable


PLAYING = ('auto', 'transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame')


class MatchMetrics:
    def __init__(self):
        self.phases = {}
        self.cycles = []
        self.cycle = None
        self.last_inside = None
        self.last_score = None
        self.last_time = None
        self.empty_volley = self.longest_empty_volley = 0.

    def observe(self, row, keys, controls):
        phase = row['phase']
        now = row['capture_s']
        elapsed = 0. if self.last_time is None else now - self.last_time
        self.last_time = now
        if phase not in PLAYING:
            self.empty_volley = 0.
            return
        dt = min(.28, max(0., elapsed))
        score = row['scores']['blue']
        fill = row['hopper_fill']
        inside = row['inside_blue_zone']
        speed = math.hypot(*row['velocity_mps']) if row['velocity_mps'] is not None else None
        driving = bool(set(keys) & set('wasd'))
        shooting = 'space' in keys and controls.get('shoot') is True
        feeding = 'space' in keys and controls.get('pass') is True
        stat = self.phases.setdefault(phase, {'start_s': now, 'start_load_estimate': fill, 'started_home': inside,
                                               'time': Counter(), 'score_credits_seen': 0})
        for name, occurred in (
            ('drive_s', driving),
            ('drive_below_0_25_mps_s', driving and speed is not None and speed < .25),
            ('drive_with_low_visual_load_s', driving and fill is not None and fill <= .15),
            ('intake_s', 'f' in keys),
            ('score_trigger_s', shooting),
            ('feed_trigger_s', feeding),
            ('waiting_loaded_at_closed_hub_s', inside and row['hub_lights']['blue'] is False
             and not driving and fill is not None and fill >= .45),
        ):
            if occurred:
                stat['time'][name] += dt
        if shooting and stat.get('first_score_trigger_s') is None:
            stat['first_score_trigger_s'] = now
        if row['hub_lights']['blue'] is True:
            stat.setdefault('hub_open_seen_s', now)
        gained = max(0, score - self.last_score) if score is not None and self.last_score is not None else 0
        if score is not None:
            self.last_score = score
        if gained:
            stat['score_credits_seen'] += gained
            stat.setdefault('first_score_credit_s', now)
            if self.cycle is not None:
                self.cycle['score_credits_seen'] += gained
        if elapsed > .6 or driving or gained or not shooting or speed is None or speed >= .25:
            self.empty_volley = 0.
        else:
            self.empty_volley += dt
            self.longest_empty_volley = max(self.longest_empty_volley, self.empty_volley)
        if inside is False and self.last_inside is not False:
            if self.cycle is not None:
                self.cycles.append(self.cycle)
            self.cycle = {'departed_s': now, 'departure_phase': phase,
                          'departure_load_estimate': fill, 'score_credits_seen': 0}
        if inside is True and self.cycle is not None and 'returned_s' not in self.cycle:
            self.cycle.update(returned_s=now, return_phase=phase, return_load_estimate=fill,
                              trip_s=round(now - self.cycle['departed_s'], 2))
        if inside is False and self.cycle is not None and fill is not None:
            peak = self.cycle.get('peak_outside_load_estimate', 0.)
            self.cycle['peak_outside_load_estimate'] = max(peak, fill)
        if inside is not None:
            self.last_inside = inside

    def summary(self):
        phases = {}
        for phase, stat in self.phases.items():
            values = {key: round(val, 2) if isinstance(val, float) else val
                      for key, val in stat.items() if key != 'time'}
            values.update({key: round(val, 2) for key, val in stat['time'].items()})
            if 'first_score_trigger_s' in stat and 'hub_open_seen_s' in stat:
                values['score_trigger_after_observed_open_s'] = round(
                    stat['first_score_trigger_s'] - stat['hub_open_seen_s'], 2)
            phases[phase] = values
        return {'phases': phases, 'cycles': [*self.cycles, *([self.cycle] if self.cycle is not None else [])],
                'longest_parked_score_attempt_without_credit_s': round(self.longest_empty_volley, 2)}


def fuel_breakdown(text, total):
    """Read a single scorecard whose figures agree with the confirmed HUD total."""
    if total is None:
        return None
    def value(label):
        matches = re.findall(rf'^\s*{label}\s*[:|]?\s*(\d[\d,]*)\s*$', text, re.I | re.M)
        return int(matches[0].replace(',', '')) if len(matches) == 1 else None
    auto = value(r'AUTO\s+FUEL')
    teleop = value(r'TELE\s*OP\s+FUEL')
    if auto is None or teleop is None:
        return None
    tower = value('TOWER')
    fouls = value(r'FOUL\s+POINTS(?:\s+RECEIVED)?')
    if auto + teleop + (tower or 0) + (fouls or 0) != total:
        return None
    return {'auto_fuel': auto, 'teleop_fuel': teleop, 'fuel_points': auto + teleop,
            'tower_points': tower, 'foul_points_received': fouls, 'total_points': total}


def robot_counters(text):
    if not re.search(r'LAUNCHED\s+PASSED\s+INTAKED\b', text, re.I):
        return None
    rows = re.findall(r'^.*\b4414\b.*?\s+(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)\s*$', text, re.M)
    if len(rows) != 1:
        return None
    launched, passed, intaked = (int(count.replace(',', '')) for count in rows[0])
    if passed > launched:
        return None
    return {'launched': launched, 'passed': passed, 'intaked': intaked}


def read_score_evidence(image, total):
    width, height = image.size
    # Keep the game results pane and omit the edges of the desktop.
    pane = image.crop((int(width * .16), int(height * .12), int(width * .84), int(height * .87)))
    stream = BytesIO()
    pane.thumbnail((1450, 900))
    pane.save(stream, format='JPEG', quality=79)
    evidence = {'results_image_jpeg': base64.b64encode(stream.getvalue()).decode('ascii'), 'ocr': []}
    cards = []
    counters = []
    gray = ImageOps.grayscale(pane)
    for start, stop in ((0, gray.width), (0, gray.width // 2), (gray.width // 2, gray.width)):
        region = gray.crop((start, 0, stop, gray.height))
        pixels = ImageOps.invert(ImageOps.autocontrast(region)).tobytes()
        data = f'P5\n{region.width} {region.height}\n255\n'.encode() + pixels
        try:
            result = subprocess.run([tesseract_executable(), 'stdin', 'stdout', '--psm', '6'],
                                    input=data, capture_output=True, check=True, timeout=2., env=OCR_ENV)
        except (OSError, subprocess.SubprocessError):
            continue
        text = result.stdout.decode('utf-8', errors='replace').strip()
        evidence['ocr'].append(text[:2400])
        card = fuel_breakdown(text, total)
        if card is not None and card not in cards:
            cards.append(card)
        stats = robot_counters(text)
        if stats is not None and stats not in counters:
            counters.append(stats)
    if len(counters) == 1:
        evidence['robot_counters'] = counters[0]
    return cards[0] if len(cards) == 1 else None, evidence
