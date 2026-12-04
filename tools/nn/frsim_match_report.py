"""Score evidence and cycle measurements from a live FRSim match."""

import base64
from collections import Counter
from io import BytesIO
import math
import re
import subprocess

from PIL import Image, ImageOps

from frsim_hud import CONSOLE_FLAGS, OCR_ENV, tesseract_executable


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
        self.turn_key_total = 0.
        self.pose_lost_at = None
        self.longest_pose_gap = 0.

    def observe(self, row, keys, controls, heading=None):
        phase = row['phase']
        now = row['capture_s']
        elapsed = 0. if self.last_time is None else now - self.last_time
        self.last_time = now
        turn_total = sum(row['turn_key_s'].values()) if row.get('turn_key_s') else self.turn_key_total
        turning = max(0., turn_total - self.turn_key_total)
        self.turn_key_total = turn_total
        if phase not in PLAYING:
            self.empty_volley = 0.
            self.pose_lost_at = None
            return
        dt = min(.28, max(0., elapsed))
        pose_missing = row.get('position_x_m') is None
        if pose_missing:
            if self.pose_lost_at is None:
                self.pose_lost_at = now
            self.longest_pose_gap = max(self.longest_pose_gap, now - self.pose_lost_at)
        elif self.pose_lost_at is not None:
            self.longest_pose_gap = max(self.longest_pose_gap, now - self.pose_lost_at)
            self.pose_lost_at = None
        score = row['scores']['blue']
        fill = row['hopper_fill']
        inside = row['inside_blue_zone']
        speed = math.hypot(*row['velocity_mps']) if row['velocity_mps'] is not None else None
        driving = bool(set(keys) & set('wasd'))
        shooting = 'space' in keys and controls.get('shoot') is True
        feeding = 'space' in keys and controls.get('pass') is True
        stat = self.phases.setdefault(phase, {'start_s': now, 'start_load_estimate': fill, 'started_home': inside,
                                               'time': Counter(), 'score_credits_seen': 0})
        stat['time']['turn_key_s'] += min(dt, turning)
        stat['time']['heading_from_turn_keys_s'] += dt if heading and heading.get('source') == 'turn_key_estimate' else 0.
        for name, occurred in (
            ('drive_s', driving),
            ('drive_below_0_25_mps_s', driving and speed is not None and speed < .25),
            ('drive_with_low_visual_load_s', driving and fill is not None and fill <= .15),
            ('intake_s', 'f' in keys),
            ('score_trigger_s', shooting),
            ('feed_trigger_s', feeding),
            ('pose_missing_s', pose_missing),
            ('field_markings_pose_s', row.get('position_source') == 'field_markings'),
            ('heading_missing_s', row.get('yaw_rad') is None),
            ('violet_heading_s', row.get('yaw_source') == 'violet_rear_rail'),
            ('waiting_loaded_at_closed_hub_s', inside and row['hub_lights']['blue'] is False
             and not driving and fill is not None and fill >= .45),
        ):
            if occurred:
                stat['time'][name] += dt
        if shooting and stat.get('first_score_trigger_s') is None:
            stat['first_score_trigger_s'] = now
        if inside is True:
            if 'first_home_s' not in stat:
                stat.update(first_home_s=now, first_home_load_estimate=fill)
            if driving and 'f' in keys and 'first_score_trigger_s' in stat:
                stat.setdefault('first_moving_intake_after_trigger_s', now)
        if row['hub_lights']['blue'] is True:
            stat.setdefault('hub_open_seen_s', now)
        gained = max(0, score - self.last_score) if score is not None and self.last_score is not None else 0
        if score is not None:
            self.last_score = score
        if gained:
            stat['score_credits_seen'] += gained
            stat.setdefault('first_score_credit_s', now)
            age = row.get('score_age_s')
            trigger = stat.get('first_score_trigger_s')
            if trigger is not None and age is not None and now - age >= trigger:
                if 'first_score_credit_after_trigger_s' not in stat:
                    stat.update(first_score_credit_after_trigger_s=now, first_score_credit_age_s=age)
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
            for label, start, end in (
                ('home_to_score_trigger_s', 'first_home_s', 'first_score_trigger_s'),
                ('trigger_to_first_credit_seen_s', 'first_score_trigger_s', 'first_score_credit_after_trigger_s'),
                ('trigger_to_moving_intake_s', 'first_score_trigger_s', 'first_moving_intake_after_trigger_s'),
            ):
                if start in stat and end in stat:
                    values[label] = round(stat[end] - stat[start], 2)
            phases[phase] = values
        return {'phases': phases, 'cycles': [*self.cycles, *([self.cycle] if self.cycle is not None else [])],
                'longest_pose_gap_s': round(self.longest_pose_gap, 2),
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


def results_crop(image):
    width, height = image.size
    pane = image.crop((int(width * .16), int(height * .12), int(width * .84), int(height * .87)))
    pane.thumbnail((1450, 900))
    return pane


def blue_results_anchor(pane):
    """Locate the wide solid Blue score banner on the solo results page."""
    width, height = pane.size
    pixels = pane.load()

    def blue(x, y):
        red, green, value = pixels[x, y]
        return value >= 185 and value - red >= 105 and value - green >= 60

    columns = [width * i // 100 for i in (52, 57, 62, 67, 72, 77)]
    rows = [y for y in range(height // 14, height * 2 // 5)
            if sum(blue(x, y) for x in columns) >= 5]
    if not rows or len(rows) < height * .10 or len(rows) < .80 * (rows[-1] - rows[0] + 1):
        return None
    center = width // 2
    y = rows[len(rows) // 4]
    right = max((x for x in range(columns[-2], width * 9 // 10) if blue(x, y)), default=center)
    scale = (right - center + 1) / 432
    if not .7 <= scale <= 1.4 or not 143 <= (rows[-1] - rows[0] + 1) / scale <= 178:
        return None
    return center, rows[0], scale


def ocr_image(image, *, threshold=None, psm=6, digits=False):
    gray = ImageOps.grayscale(image)
    if threshold is None:
        ink = ImageOps.invert(ImageOps.autocontrast(gray))
    else:
        gray = gray.resize((gray.width * 3, gray.height * 3), Image.Resampling.LANCZOS)
        ink = gray.point(lambda n: 0 if n >= threshold else 255)
    cmd = [tesseract_executable(), 'stdin', 'stdout', '--psm', str(psm)]
    if digits:
        cmd.extend(('-c', 'tessedit_char_whitelist=0123456789, '))
    data = f'P5\n{ink.width} {ink.height}\n255\n'.encode() + ink.tobytes()
    try:
        result = subprocess.run(cmd, input=data, capture_output=True, check=True,
                                timeout=2., env=OCR_ENV, creationflags=CONSOLE_FLAGS)
    except (OSError, subprocess.SubprocessError):
        return ''
    return result.stdout.decode('utf-8', errors='replace').strip()


def personal_breakdown(text):
    """Cross-check the player's scoring rows with the game's hit count."""
    if not re.search(r'^Your\s+score\s+4414\b', text, re.I | re.M):
        return None
    auto = re.search(r'^Auto\s+(\d[\d,]*)\s+FUEL\b', text, re.I | re.M)
    teleop = re.search(r'^Tele\s*op\s+(\d[\d,]*)\s+FUEL\b', text, re.I | re.M)
    accuracy = re.search(r'^Accuracy\s+(\d[\d,]*)\s+[o0]f\s+(\d[\d,]*)\s+shots\b', text, re.I | re.M)
    if not auto or not teleop or not accuracy:
        return None
    a, t, hits, attempts = (int(s.replace(',', '')) for s in (auto[1], teleop[1], *accuracy.groups()))
    if a + t != hits or hits > attempts:
        return None
    card = {'auto_fuel': a, 'teleop_fuel': t, 'fuel_points': hits, 'zone_shots': attempts,
            'zone_misses': attempts - hits, 'shot_accuracy_pct': round(100 * hits / attempts) if attempts else None}
    fed = re.search(r'^Fed\s+(\d[\d,]*)\s+FUEL\b', text, re.I | re.M)
    fouls = re.search(r'^Fouls\s+(?:None\s+)?(\d+)\s*$', text, re.I | re.M)
    if fed:
        card['fed_fuel'] = int(fed[1].replace(',', ''))
    if fouls:
        card['fouls'] = int(fouls[1])
    return card


def alliance_breakdown(text, total):
    values = re.findall(r'^\s*(\d[\d,]*)\s*$', text, re.M)
    if len(values) != 5 or total is None:
        return None
    auto, teleop, tower, fouls, score = (int(v.replace(',', '')) for v in values)
    if auto + teleop + tower + fouls != score or score != total:
        return None
    return {'auto_fuel': auto, 'teleop_fuel': teleop, 'fuel_points': auto + teleop,
            'tower_points': tower, 'foul_points_received': fouls, 'total_points': score}


def read_solo_results(pane, total):
    """Read both the personal card and the Blue alliance breakdown."""
    anchor = blue_results_anchor(pane)
    if anchor is None:
        return None, None, []
    center, top, scale = anchor

    def region(left, upper, right, bottom):
        return pane.crop(tuple(round(origin + offset * scale) for origin, offset in
                               zip((center, top, center, top), (left, upper, right, bottom))))

    # Separate the right-aligned alliance figures from the labels and bar charts.
    alliance_text = ocr_image(region(16, 241, 426, 504), threshold=105)
    digits_text = ocr_image(region(389, 262, 426, 491), threshold=162, digits=True)
    banner_text = ocr_image(region(6, 65, 155, 156), threshold=174, psm=7, digits=True)
    mine = region(-429, 189, -17, 473)
    personal_text = ocr_image(mine, threshold=105)
    personal = personal_breakdown(personal_text)
    if personal is None:
        retry = ocr_image(mine, threshold=97)
        personal = personal_breakdown(retry)
        personal_text += '\n' + retry
    ocr = [alliance_text, digits_text, banner_text, personal_text]

    alliance = None
    if re.search(r'Auto\s+FUEL.*Tele\s*op\s+FUEL', alliance_text, re.I | re.S):
        banner = banner_text.replace(',', '').strip()
        banner_score = int(banner) if banner.isdecimal() else None
        if total is not None and banner_score is not None and banner_score < total:
            banner_score = None
        alliance = alliance_breakdown(digits_text, total) or alliance_breakdown(digits_text, banner_score)
        if alliance is None and (total is not None or banner_score is not None):
            split = '\n'.join(ocr_image(region(389, mid - 11, 426, mid + 11), threshold=165,
                                        psm=7, digits=True) for mid in (280, 327, 374, 422, 478))
            ocr.append(split)
            alliance = alliance_breakdown(split, total) or alliance_breakdown(split, banner_score)
    if personal is not None:
        limit = alliance['fuel_points'] if alliance else total
        if ((limit is not None and personal['fuel_points'] > limit) or
                (alliance and any(personal[k] > alliance[k] for k in ('auto_fuel', 'teleop_fuel')))):
            return alliance, None, ocr
        chart = region(-425, 506, -18, 523)
        for threshold in (65, 73):
            period = ocr_image(chart, threshold=threshold, psm=7, digits=True)
            ocr.append(period)
            values = [int(v.replace(',', '')) for v in re.findall(r'\d[\d,]*', period)]
            if (len(values) == len(PLAYING) and values[0] == personal['auto_fuel']
                    and sum(values) == personal['fuel_points']):
                personal['fuel_by_period'] = dict(zip(PLAYING, values))
                break
    return alliance, personal, ocr


def read_score_evidence(image, total):
    pane = results_crop(image)
    stream = BytesIO()
    pane.save(stream, format='JPEG', quality=79)
    alliance, personal, ocr = read_solo_results(pane, total)
    evidence = {'results_image_jpeg': base64.b64encode(stream.getvalue()).decode('ascii'), 'ocr': ocr}
    if personal is not None:
        evidence['personal'] = personal
    if alliance is not None:
        return alliance, evidence
    cards = []
    counters = []
    for start, stop in ((0, pane.width), (0, pane.width // 2), (pane.width // 2, pane.width)):
        text = ocr_image(pane.crop((start, 0, stop, pane.height)))
        if not text:
            continue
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
