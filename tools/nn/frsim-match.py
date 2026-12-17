"""Play a Blue 4414 Singleplayer Normal practice match from a saved REBUILT policy."""

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from zipfile import ZipFile

from PIL import Image

from frsim_camera import FIELD_SIZE
from frsim_capture import HUD_CROP, screen_images
from frsim_hud import (CONSOLE_FLAGS, HEIGHT, HUB_BADGE_X, WIDTH, badge_light, phase_from_teleop_clock,
                       read_clock, read_phase, read_score, tesseract_executable)
from frsim_live_vision import LiveVision
from frsim_match_drive import CONTROL_AGE, MatchDrive, VirtualXbox, game_window_matches
from frsim_match_report import MatchMetrics, blue_results_anchor, read_score_evidence, results_crop
from frsim_play_again import click_screen, find_play_again, frame_jpeg, frame_to_screen
from frsim_space_test import KEY_UP, PLAYING_PHASES, VK_F8, WindowsKeyboard
from frsim_video import crop_arg


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / 'js/nn/shared/all-robot-model.json'
TRANSFER = ROOT / 'tools/nn/frsim-4414-transfer-heads.json'
TEACHER = ROOT / 'tools/nn/frsim-4414-teacher-heads.json'
LIVE_BASELINE = '03824b72160b4489ef81d40f915e16da412ed961'
EXPERT_BASELINE = 'fbcf164c87556975538594421fcac56b099a0f9a'
ADAPTIVE_BASELINE = '3c0221e17d46d880a789f953423f77ef976baebe'
PERSONAL_FUEL = 'game_personal_breakdown'
SIDES = ('blue', 'red')
END_READBACK_SECONDS = 4.0
# After the buzzer the HUD score only rises by FUEL still in the air or in the HUB: up to 65 points, within a
# few seconds. Later the HUD goes and its OCR read a steady 713-720 whatever the match
# scored, which became the final score of 60 of 120 matches that day (one went 579 -> 713).
POST_END_CREDIT_S = 4.0
POST_END_CREDIT_MAX = 70
# So late, the HUD may have gone: from then on the score only goes up by this much at a read.
POST_END_HUD_S = 1.35
POST_END_STEP = 16
RESULTS_WAIT_SECONDS = 10.0
# R does not always restart from the results screen. After it has had a chance, click Play again,
# which stays disabled while the score is counting, so keep trying for a while.
RESTART_TIMEOUT = 30.
PLAY_AGAIN_AFTER, PLAY_AGAIN_EVERY = 5., 2.5
# The menu is searched for only once the HUD has shown no countdown or match for this long.
MENU_QUIET_SECONDS = 2.
# A restarted match whose first seconds were missed is restarted again, at most this many times.
MISSED_START_RETRIES = 2
MATCH_PHASES = PLAYING_PHASES | {'starting', 'auto_scoring'}
HUD_MAX_AGE = 1.45
# How long the match clock is carried from the last HUD clock change when OCR falls behind. Late in a
# 2026-12-08 batch, one HUD read (clock, label and both scores) took about a second, so reads went
# stale every second and the robot stopped and released the shooter for ~0.4 s each time.
HUD_CLOCK_GRACE = 5.
BATCH_FOCUS_WAIT = 25.
PHASE_CLOCKS = {
    'auto': (0, 20), 'transition': (130, 140), 'shift1': (105, 130),
    'shift2': (80, 105), 'shift3': (55, 80), 'shift4': (30, 55), 'endgame': (0, 30),
}
SCORE_CEILING_BASE, SCORE_CEILING_RATE = 60, 14
TELEOP_ORDER = ('transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame')
# FRSim pauses exactly 3 s between AUTO's end and the transition, and its countdown before AUTO lasts
# exactly 3 s (all 9 replays of 2026-12-09).
AUTO_GAP_SECONDS = 3.
COUNTDOWN_SECONDS = 3.
# How long into either wait the driver's first move is held from, and at most until.
HOLD_START_AFTER, HOLD_START_UNTIL = 1., 5.
PREVIOUS_PHASE = {
    'auto': 'starting', 'transition': 'auto_scoring', 'shift1': 'transition', 'shift2': 'shift1',
    'shift3': 'shift2', 'shift4': 'shift3', 'endgame': 'shift4',
}


class MatchLog:
    def __init__(self, file):
        self.file = file
        self.start = time.monotonic()
        self.lock = threading.Lock()
        self.round_number = None
        self.last_sample = None

    def emit(self, kind, **fields):
        with self.lock:
            if kind == 'frame' and self.round_number is not None:
                phase = fields['observation']['phase']
                action = fields['execution']
                guards = tuple(action.get('events', []))
                controls = (fields['proposal'] or {}).get('controls', {})
                plan = (controls.get('solo_plan') or {}).get('kind')
                pickup_turn = 'turn_at_visible_pickup' in controls.get('reasons', ())
                pose_source = fields['observation'].get('position_source')
                sample = (self.round_number, phase, action['source'], action['reason'], plan, pickup_turn, pose_source)
                capture_s = fields['capture_s']
                if not guards and self.last_sample and self.last_sample[0] == sample:
                    if capture_s - self.last_sample[1] < 1.2:
                        return
                self.last_sample = (sample, capture_s)
            row = {'type': kind, 'time_s': round(time.monotonic() - self.start, 3), **fields}
            if self.round_number is not None:
                row['round'] = self.round_number
            self.file.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
            self.file.flush()

    def input(self, keys, down):
        self.emit('control', keys=keys, event='down' if down else 'up')


class LivePolicy:
    def __init__(self, path, adapter=None, *, solo_plan=False, solo_feed=False, code_root=ROOT, gamepad=None,
                 expert_route=None, adaptive_cycles=False, params=None, brain_weights=None):
        self.path = path
        self.params = params
        self.brain_weights = brain_weights
        self.code_root = code_root
        self.adapter = adapter
        self.solo_plan = solo_plan
        self.solo_feed = solo_feed
        self.gamepad = gamepad
        self.expert_route = expert_route
        self.adaptive_cycles = adaptive_cycles
        self.process = None
        self.responses = SimpleQueue()

    def response(self, timeout):
        try:
            line = self.responses.get(timeout=timeout)
        except Empty:
            raise RuntimeError('Policy process did not answer in time') from None
        if not line:
            raise RuntimeError('Policy process exited. Check the checkpoint and Node error in the terminal.')
        return json.loads(line)

    def read_responses(self):
        for line in self.process.stdout:
            self.responses.put(line)
        self.responses.put(None)

    def __enter__(self):
        command = ['node', '--import', (self.code_root / 'tools/node-env.mjs').as_uri(),
                   str(self.code_root / 'tools/nn/frsim-live-policy.mjs'), str(self.path.resolve())]
        if self.adapter:
            command.append(str(self.adapter.resolve()))
        if self.solo_feed:
            command.append('--solo-feed')
        elif self.solo_plan:
            command.append('--solo-plan')
        if self.adaptive_cycles:
            command.append('--adaptive-cycles')
        elif self.gamepad is not None:
            command.append('--expert-cycles')
        if self.expert_route is not None:
            command.extend(['--expert-route', str(self.expert_route.resolve())])
        if self.params:
            command.extend(['--params', json.dumps(self.params, separators=(',', ':'))])
        if self.brain_weights:
            command.extend(['--brain-weights', json.dumps(self.brain_weights, separators=(',', ':'))])
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8', bufsize=1,
            creationflags=CONSOLE_FLAGS)
        self.reader = threading.Thread(target=self.read_responses, daemon=True)
        self.reader.start()
        try:
            self.metadata = self.response(7.)
        except BaseException:
            self.__exit__()
            raise
        return self

    @property
    def bridges_pose(self):
        """Whether the controller drives through position dropouts itself (pose_bridge_s)."""
        params = (getattr(self, 'metadata', None) or {}).get('params') or {}
        return (params.get('pose_bridge_s') or 0) > 0

    def decide(self, observation):
        self.process.stdin.write(json.dumps(observation, allow_nan=False) + '\n')
        self.process.stdin.flush()
        return self.response(.20)

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=3.)
        self.reader.join(timeout=1.)
        self.process.stdin.close()
        self.process.stdout.close()


def hold_start(policy, coming, row):
    """The learned driver's first move of the coming period, to hold until it begins (hold_starts), or None."""
    params = (getattr(policy, 'metadata', None) or {}).get('params') or {}
    if (not coming or not (params.get('hold_starts') and params.get('learned_driver'))
            or getattr(policy, 'gamepad', None) is None or row.get('position_x_m') is None):
        return None
    held = policy.decide({**row, 'phase': coming, 'clock_s': PHASE_CLOCKS[coming][1], 'clock_age_s': 0.,
                          'hub_lights': {'blue': True, 'red': True}, 'scores': row.get('scores') or {}, 'hold_start': True})
    return held if held and not held.get('no_pose') else None


def try_read(reader, *args, **kwargs):
    try:
        return reader(*args, **kwargs)
    except (OSError, subprocess.SubprocessError):
        return None


def read_board(hud, read_scores):
    clock = try_read(read_clock, hud)
    by_clock = phase_from_teleop_clock(clock)
    phase = by_clock if by_clock and by_clock.startswith('shift') else try_read(read_phase, hud, retry=True)
    scores = {side: try_read(read_score, hud, side, retry=True) for side in SIDES} if read_scores else {}
    return phase, clock, scores


def read_scores_only(hud):
    """The score OCR on its own, so a clock read never waits behind it."""
    return None, None, {side: try_read(read_score, hud, side, retry=True) for side in SIDES}


def driver_version():
    """Which learned driver this checkout plays, for the console. On 2026-12-16 a whole batch played round 20 while round
    348 waited to be merged, and nothing said so."""
    try:
        saved = (Path(__file__).parent / 'frsim-driver-policy.json').read_text(encoding='utf-8')
        return f', round {json.loads(saved)["round"]}'
    except (OSError, ValueError, KeyError):
        return ''


def teleop_phase(clock):
    """The TELEOP period a countdown clock is in. It runs 140 -> 0 across the transition and every shift."""
    for low, phase in ((130, 'transition'), (105, 'shift1'), (80, 'shift2'), (55, 'shift3'), (30, 'shift4')):
        if clock > low:
            return phase
    return 'endgame' if clock > -.5 else None


def score_ceiling(phase, clock, teleop):
    """Most points an alliance can plausibly have at this point of a match.

    One robot averages under 8 points a second even in the 1,251-point expert replay, so 14 a
    second plus a margin leaves room for any real score while rejecting OCR misreads.
    """
    if phase == 'auto':
        elapsed = 20 - (clock if clock is not None else 0)
    elif phase in PHASE_CLOCKS:
        elapsed = 160 - (clock if clock is not None else PHASE_CLOCKS[phase][0])
    else:
        elapsed = 170 if teleop else 0
    return SCORE_CEILING_BASE + SCORE_CEILING_RATE * max(0, elapsed)


class LiveHud:
    """Keep OCR off the key-hold watchdog's critical path."""

    def __init__(self, pool):
        self.pool = pool
        self.job = None
        # Whether the job in flight reads only the scores, and whether the last one submitted did
        # (True at first, so the first job reads the clock).
        self.job_scores_only = False
        self.last_scores_only = True
        self.job_time = -math.inf
        self.requested_scores = -math.inf
        self.updated = -math.inf
        self.phase = None
        self.clock = None
        self.clock_at = -math.inf
        self.teleop = False
        self.zero_end_reads = 0
        self.prior_scores = {}
        self.confirmed = {}
        self.score_time = {}
        # The confirmed scores when the match ended, and when; then each new raw read after it, for the log.
        self.end_scores = None
        self.ending_at = None
        self.post_end_reads = []
        # Capture time of the latest HUD read showing a countdown or a match in progress.
        self.match_seen_at = -math.inf
        # When AUTO's clock reaches 0, by the latest AUTO clock read.
        self.auto_end, self.auto_ends = None, {}
        # Capture time of the first read in the current run of countdown ('starting') reads.
        self.countdown_at = None

    def update_clock(self, phase, clock):
        limits = PHASE_CLOCKS.get(phase)
        if limits is None:
            self.clock, self.clock_at = clock, self.job_time
            return
        low, high = limits
        if clock is not None and not low <= clock <= high:
            clock = None
        if phase != self.phase:
            if clock is None and PREVIOUS_PHASE.get(phase) == self.phase and self.phase is not None:
                clock = high
            self.clock, self.clock_at = clock, self.job_time
        elif clock is not None and clock != self.clock:
            elapsed = self.job_time - self.clock_at
            if self.clock is None or abs(self.clock - elapsed - clock) <= 2.5:
                self.clock, self.clock_at = clock, self.job_time

    def observe(self, hud, timestamp, ending):
        lights = {side: badge_light(hud, x, 101, side) for side, x in HUB_BADGE_X.items()}
        if self.job is not None and self.job.done() and self.job_scores_only:
            self.read_scores(self.job.result()[2], ending)
            self.job = None
        elif self.job is not None and self.job.done():
            phase, clock, scores = self.job.result()
            phase = phase or phase_from_teleop_clock(clock)
            if phase is None and clock is not None and 0 <= clock <= 30:
                if self.teleop and self.phase in ('shift4', 'endgame'):
                    phase = 'endgame'
                elif not self.teleop and 0 < clock <= 20 and all(lights.values()):
                    phase = 'auto'
            if phase is not None:
                self.update_clock(phase, clock)
                if phase == 'starting' and self.phase != 'starting':
                    self.countdown_at = self.job_time
                self.phase = phase
                self.updated = self.job_time
                if phase in MATCH_PHASES:
                    self.match_seen_at = self.job_time
                self.teleop |= phase in PLAYING_PHASES and phase != 'auto'
            self.zero_end_reads = self.zero_end_reads + 1 if phase == 'endgame' and clock == self.clock == 0 else 0
            self.read_scores(scores, ending)
            self.job = None
        if self.job is None and timestamp - self.job_time >= .26:
            due = timestamp - self.requested_scores >= (.30 if ending else .94)
            # Alternate: a score read never delays the next clock read by more than one job. Once the
            # match has ended only the scores matter: alternating there left 12 of 20 final scores
            # unconfirmed when the HUD went (Dec 8), and the trainer couldn't count those matches.
            self.job_scores_only = self.last_scores_only = bool(ending) or (due and not self.last_scores_only)
            if self.job_scores_only:
                self.requested_scores = timestamp
            self.job_time = timestamp
            self.job = (self.pool.submit(read_scores_only, hud) if self.job_scores_only
                        else self.pool.submit(read_board, hud, False))

        if self.phase == 'auto' and self.clock is not None:
            # Each new second is read up to 0.9 s after it shows, never before, so the earliest answers are the closest. The
            # third earliest, in case a digit was misread.
            self.auto_ends[self.clock] = self.clock_at + self.clock
            self.auto_end = sorted(self.auto_ends.values())[min(2, len(self.auto_ends) - 1)]
        fresh = timestamp - self.updated <= HUD_MAX_AGE
        estimated = (self.clock - (timestamp - self.clock_at)) if self.clock is not None else None
        # When OCR falls behind, carry the clock from its last change while the HUD is still on screen
        # (a HUB badge reads lit). TELEOP's clock runs on across shifts, so the carried clock also
        # crosses shift boundaries. A fresh read is still required to stop the match.
        # The grace runs from the later of the last clock change and the last fresh phase read: FRSim's
        # End Game clock is gold and unreadable, so its last change was End Game's start and the carry
        # used to lapse 5 s in. After that the robot stopped and let go of the trigger whenever a read ran
        # late: 28% of End Game frames in all 20 matches of the 2026-12-09 batch.
        anchor = max(self.clock_at, self.updated)
        tracked = None
        if (not fresh and not ending and estimated is not None and timestamp - anchor <= HUD_CLOCK_GRACE
                and any(light is True for light in lights.values())):
            if self.teleop and self.phase in PHASE_CLOCKS and self.phase != 'auto':
                tracked = teleop_phase(estimated)
            elif not self.teleop and self.phase == 'auto' and estimated > .6:
                tracked = 'auto'
        phase = self.phase if fresh else tracked
        clock = self.clock if phase is not None else None
        age = timestamp - self.clock_at if clock is not None else None
        predicted = None if ending else self.predict(timestamp, estimated, fresh, lights)
        if predicted is not None:
            phase, clock, age = predicted
        if clock is not None and phase in PHASE_CLOCKS:
            seconds = math.floor(age)
            clock = max(PHASE_CLOCKS[phase][0], clock - seconds)
            age -= seconds
        return {'phase': phase, 'clock_s': clock,
                'clock_age_s': round(age, 3) if age is not None else None,
                'clock_source': ('predicted' if predicted is not None else 'tracked' if tracked is not None
                                 else 'hud' if clock is not None else None),
                'end_confirmed': fresh and (self.phase == 'final_scoring' or self.zero_end_reads >= 2),
                'hub_lights': lights, 'blue_hub_lit': lights['blue'],
                'score_age_s': round(timestamp - self.score_time['blue'], 3) if 'blue' in self.score_time else None,
                'scores': {side: self.confirmed.get(side) for side in SIDES}}

    def predict(self, timestamp, estimated, fresh, lights):
        """A new period the clock says has started before its label reads: (phase, clock, age) or None.

        Live, a new period's label read a median 0.7 s late (shift 1 1.25 s), and the trainer idled for the
        first of those seconds of the transition. The clock carried from its last change is late only by the
        time between reads. TELEOP's clock runs across every period, and the transition starts exactly 3 s
        after AUTO's clock reaches 0.

        AUTO starts exactly 3 s after the countdown does. Its clock stays at 20 and both HUB badges are lit
        through the countdown, so the countdown's first read is the only mark: AUTO has started by 3 s after
        it, never later. The trainer acted a mean 0.93 s into AUTO waiting for the label; from that read it
        acts at most one read interval in. The countdown must still have been read close to that start.
        """
        if not any(light is True for light in lights.values()):
            return None
        if not self.teleop and self.phase == 'starting' and self.countdown_at is not None:
            start = self.countdown_at + COUNTDOWN_SECONDS
            elapsed = timestamp - start
            if 0 <= elapsed <= HUD_CLOCK_GRACE and self.updated >= start - HUD_MAX_AGE:
                return 'auto', PHASE_CLOCKS['auto'][1], elapsed
            return None
        if fresh and self.teleop and self.phase in TELEOP_ORDER and estimated is not None:
            ahead = teleop_phase(estimated)
            if ahead is not None and TELEOP_ORDER.index(ahead) > TELEOP_ORDER.index(self.phase):
                return ahead, self.clock, timestamp - self.clock_at
        elif not self.teleop and self.auto_end is not None and self.phase in ('auto', 'auto_scoring'):
            elapsed = timestamp - (self.auto_end + AUTO_GAP_SECONDS)
            if 0 <= elapsed <= HUD_CLOCK_GRACE:
                return 'transition', PHASE_CLOCKS['transition'][1], elapsed
        return None

    def coming_start(self, timestamp):
        """The period FRSim is counting down to ('auto' or 'transition'), from a second into either 3 s wait, or None.

        The driver's first move is held through it (hold_starts): FRSim takes a stick that is already held the moment
        the robots are enabled, and every player is moving 0.07 s into AUTO."""
        if self.teleop:
            return None
        if self.phase == 'starting':
            coming, since = 'auto', self.countdown_at
        elif self.phase in ('auto', 'auto_scoring'):
            coming, since = 'transition', self.auto_end
        else:
            return None
        return coming if since is not None and HOLD_START_AFTER <= timestamp - since <= HOLD_START_UNTIL else None

    def read_scores(self, scores, ending):
        if not ending and self.phase in (None, 'starting'):
            # Nobody has scored yet. On 2026-12-16 the menu's Winter Pass level, where the HUD's score goes, was read
            # as a score of 32-34 before 37 of 40 matches; AUTO lost those points and the matches didn't count.
            self.confirmed.clear()
            self.score_time.clear()
            self.prior_scores.clear()
            return
        ceiling = score_ceiling(self.phase, self.clock, self.teleop)
        if ending and self.end_scores is None:
            self.end_scores, self.ending_at = dict(self.confirmed), self.job_time
        if ending and len(self.post_end_reads) < 60 and (not self.post_end_reads or self.post_end_reads[-1][1] != scores):
            self.post_end_reads.append((round(self.job_time - self.ending_at, 2), dict(scores)))
        for side, points in scores.items():
            # A misread such as 2921 at the start of AUTO once stuck for a whole match: the
            # first confirmation accepted it and every real (lower) reading looked like a drop.
            if self.confirmed.get(side, 0) > ceiling:
                self.confirmed.pop(side, None)
                self.score_time.pop(side, None)
                self.prior_scores.pop(side, None)
            if points is not None and points > ceiling:
                points = None
            if points is not None and ending and side in self.confirmed:
                base = self.end_scores.setdefault(side, self.confirmed[side])
                since = self.job_time - self.ending_at
                # Once the HUD may have gone, only a small step up from the last read: what shows there then is a menu's
                # number, and one within reach would be taken for the final score.
                most = base + POST_END_CREDIT_MAX if since <= POST_END_HUD_S else (
                    max(self.confirmed[side], self.prior_scores.get(side, (0,))[0]) + POST_END_STEP)
                if since > POST_END_CREDIT_S or points > most:
                    points = None
            if points is not None:
                prior = self.prior_scores.get(side)
                if prior is not None and self.job_time - prior[1] <= 3. and prior[0] >= self.confirmed.get(side, 0):
                    plausible = side not in self.confirmed or (
                        prior[0] - self.confirmed[side] <= 32 * (prior[1] - self.score_time[side]) + 3)
                    advance = 0 < points - prior[0] <= 32 * (self.job_time - prior[1]) + 3
                    if plausible and points == prior[0]:
                        self.confirmed[side], self.score_time[side] = points, self.job_time
                    elif plausible and advance and not ending and side in self.confirmed:
                        self.confirmed[side], self.score_time[side] = prior
                self.prior_scores[side] = (points, self.job_time)


class MenuSearch:
    """Look for the results screen's Play again button on a worker thread.

    A whole-frame OCR pass takes about three seconds. Run inline, it left every HUD read older than
    HUD_MAX_AGE, so a match it had just restarted never looked started: the robot stood still while
    the trainer kept searching and pressing menu buttons during AUTO.
    """

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='frsim-menu')
        self.job = None
        self.started = None

    def busy(self):
        return self.job is not None

    def start(self, frame, timestamp, picture=False):
        self.started = timestamp
        self.job = self.pool.submit(self._search, frame, picture)

    @staticmethod
    def _search(frame, picture):
        return find_play_again(frame), frame_jpeg(frame) if picture else None

    def take(self):
        """(capture time, button centre or None, JPEG or None) once a search has finished, else None."""
        if self.job is None or not self.job.done():
            return None
        job, self.job = self.job, None
        try:
            spot, picture = job.result()
        except (OSError, ValueError, subprocess.SubprocessError):
            spot, picture = None, None
        return self.started, spot, picture

    def discard(self):
        """Forget a running search, e.g. after a restart made its frame meaningless."""
        self.job = None

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def run_match(args, keyboard, policy, log, *, window=None, fresh=False):
    pose = LiveVision()
    pose_lost_at = None
    saved_outage = False
    driver = None
    f8_down = keyboard.key_down(VK_F8) if window else False
    metrics = MatchMetrics()
    armed_at = 0. if window else None
    start_state = None
    terminal_frame = None
    first_results_frame = None
    results_at = None
    readback_focus_lost = False
    pregame_focus_lost_at = None
    resetting = window is not None
    requested_breakdown = False
    selected_expert_route = getattr(policy, 'expert_route', None) is not None
    adaptive = getattr(policy, 'adaptive_cycles', False)
    read_results = fresh or selected_expert_route or adaptive
    expert_route_started = False
    adaptive_started = False
    last_wait_log = -math.inf
    retried_restart = False
    next_play_again, play_again_misses = 0., 0
    missed_starts = 0
    captured = 0.
    turn_sent = turn_until = None
    turn_keys = None
    score_held = False
    ending = None
    finish = 'capture_timeout'
    reason_detail = None
    proposals = 0
    played = holding = False
    played_at = None
    executed = {'checkpoint': Counter(), 'solo_plan': Counter()}
    fallbacks = Counter()

    def on_capture(_, stamp):
        nonlocal captured, turn_keys, score_held
        captured = stamp
        turn_keys = driver.turn_seconds() if driver else None
        score_held = driver is not None and 'space' in driver.keys()

    if not window:
        print('Focus FRSim and hold F8 once to arm. Start the prepared practice match.', file=sys.stderr, flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        board = LiveHud(pool)
        menu = MenuSearch()
        try:
            for timestamp, frame in screen_images(args.screen, args.fps, None, on_capture=on_capture):
                if ending is None and timestamp >= (played_at or 0.) + args.seconds:
                    break
                foreground = keyboard.foreground()
                down = keyboard.key_down(VK_F8)
                pressed, f8_down = down and not f8_down, down
                if window is None:
                    if pressed and foreground and args.window_title.casefold() in foreground[1].casefold():
                        window = foreground
                        armed_at = timestamp
                        log.emit('armed', capture_s=round(timestamp, 3), window=foreground[1])
                        print('Armed. Waiting for a playable HUD and field localization.', file=sys.stderr, flush=True)
                    continue
                if pressed:
                    finish = 'disarmed'
                    break
                if not game_window_matches(window, foreground, args.window_title):
                    if fresh and not played:
                        if pregame_focus_lost_at is None:
                            pregame_focus_lost_at = timestamp
                            log.emit('pregame_focus_wait', capture_s=round(timestamp, 3),
                                     same_window=foreground is not None and foreground[0] == window[0])
                            print('Waiting for FRSim focus before starting the match.', file=sys.stderr, flush=True)
                        if timestamp - pregame_focus_lost_at >= BATCH_FOCUS_WAIT:
                            finish = 'focus_lost_before_start'
                            break
                        continue
                    if not readback_focus_lost:
                        log.emit('focus_lost', capture_s=round(timestamp, 3), after_match=ending is not None,
                                 same_window=foreground is not None and foreground[0] == window[0])
                    if ending is None:
                        finish = 'focus_lost'
                        break
                    readback_focus_lost = True
                    elapsed = timestamp - ending
                    if elapsed >= RESULTS_WAIT_SECONDS or (elapsed >= END_READBACK_SECONDS and terminal_frame is not None):
                        finish = 'match_end'
                        break
                    continue
                if pregame_focus_lost_at is not None:
                    pregame_focus_lost_at = None
                    start_state = None
                    board, pose = LiveHud(pool), LiveVision()
                    menu.discard()
                    armed_at = timestamp
                    retried_restart = False
                    log.emit('pregame_focus_recovered', capture_s=round(timestamp, 3))
                    if resetting:
                        stopped = restart_game(args, keyboard, window)
                        if stopped:
                            finish = stopped
                            break
                    continue
                if readback_focus_lost:
                    readback_focus_lost = False
                    log.emit('results_focus_recovered', capture_s=round(timestamp, 3))

                hud = frame.crop(HUD_CROP).resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC).tobytes()
                state = board.observe(hud, timestamp, ending is not None)
                phase = state['phase']
                if played and ending is None and state['end_confirmed']:
                    driver.close('match_end')
                    ending = timestamp
                    log.emit('end_observed', capture_s=round(timestamp, 3), phase=phase, clock_s=state['clock_s'])
                    print('Match ended. Reading the scoreboard.', file=sys.stderr, flush=True)
                if ending is not None:
                    elapsed = timestamp - ending
                    if read_results and blue_results_anchor(results_crop(frame)):
                        if results_at is None:
                            log.emit('results_panel_seen', capture_s=round(timestamp, 3))
                            first_results_frame = frame
                        results_at = timestamp
                        terminal_frame = frame
                    if (read_results and not requested_breakdown and args.breakdown_key == 'b'
                            and phase == 'final_scoring' and 1. >= elapsed >= .55):
                        requested_breakdown = True
                        log.emit('breakdown_requested', capture_s=timestamp)
                        stopped = press_game_key(keyboard, window, args.window_title, ord('B'), .09)
                        if stopped:
                            finish = stopped
                            break
                    finished_readback = elapsed >= END_READBACK_SECONDS and (not read_results or terminal_frame is not None)
                    if finished_readback or elapsed >= RESULTS_WAIT_SECONDS:
                        finish = 'match_end'
                        break
                    continue

                row = pose.observe(frame, timestamp, turn=driver.last_turn if driver else 0., turn_sent_s=turn_sent,
                                   turn_until_s=turn_until, phase=phase, hub_lit=state.get('blue_hub_lit')) | state | {
                    'drive_frame': args.drive_frame, 'capture_s': timestamp, 'turn_key_s': turn_keys, 'score_held': score_held,
                }
                if start_state is None and phase == 'auto' and (row['clock_s'] or 0) >= 17 and row['position_x_m'] is not None:
                    start_state = {key: row[key] for key in ('capture_s', 'clock_s', 'position_x_m', 'position_z_m', 'yaw_rad', 'scores')}
                    if row['camera']:
                        start_state['camera_forward_x'] = row['camera']['basis'][2][0]
                    log.emit('start_pose', **start_state)
                if fresh and start_state is None:
                    clock = row['clock_s']
                    if phase in PLAYING_PHASES and (phase != 'auto' or (clock or 0) < 17):
                        if not resetting:
                            log.emit('restart_for_fresh_start', capture_s=timestamp)
                            stopped = restart_game(args, keyboard, window)
                            if stopped:
                                finish = stopped
                                break
                            resetting, armed_at = True, timestamp
                            board, pose = LiveHud(pool), LiveVision()
                            menu.discard()
                            continue
                        # A restarted match whose start went unseen used to leave the robot parked until
                        # RESTART_TIMEOUT. Restart it now: the route and the score need the whole match.
                        # The grace lets a restart key take effect before the old match on screen counts.
                        if (missed_starts < MISSED_START_RETRIES and timestamp - armed_at >= 3.
                                and (phase != 'auto' or (clock is not None and clock < 16))):
                            missed_starts += 1
                            log.emit('restart_missed_start', capture_s=round(timestamp, 3), phase=phase, clock_s=clock,
                                     located=row['position_x_m'] is not None, attempt=missed_starts)
                            stopped = restart_game(args, keyboard, window)
                            if stopped:
                                finish = stopped
                                break
                            armed_at, retried_restart = timestamp, False
                            board, pose = LiveHud(pool), LiveVision()
                            menu.discard()
                            continue
                    if resetting and timestamp - armed_at > RESTART_TIMEOUT:
                        finish = 'restart_unconfirmed'
                        break
                    if (resetting and args.restart_key == 'r' and not retried_restart and timestamp - armed_at >= 4.
                            and (phase == 'final_scoring' or (phase is None and blue_results_anchor(results_crop(frame))))):
                        retried_restart = True
                        log.emit('restart_retry', capture_s=timestamp)
                        stopped = press_game_key(keyboard, window, args.window_title, ord('R'), 1.1)
                        if stopped:
                            finish = stopped
                            break
                    menu_screen = (resetting and phase not in MATCH_PHASES and timestamp - armed_at >= PLAY_AGAIN_AFTER
                                   and timestamp - board.match_seen_at >= MENU_QUIET_SECONDS)
                    searched = menu.take() if menu_screen else None
                    if searched is not None:
                        searched_at, spot, picture = searched
                        # Act only if nothing has shown a countdown or a match since the searched frame.
                        if board.match_seen_at < searched_at:
                            stopped, found = play_again(args, keyboard, window, spot, log, searched_at,
                                                        play_again_misses, getattr(policy, 'gamepad', None), picture)
                            play_again_misses = 0 if found else play_again_misses + 1
                            if stopped:
                                finish = stopped
                                break
                    elif menu_screen and not menu.busy() and timestamp >= next_play_again:
                        next_play_again = timestamp + PLAY_AGAIN_EVERY
                        menu.start(frame, timestamp, picture=play_again_misses in (0, 3))
                played |= phase in PLAYING_PHASES and (not fresh or start_state is not None)
                if played_at is None and driver is not None and driver.abort_reason == 'focus_lost':
                    # Only the countdown's held move was lost with the focus. The next frame in focus starts again.
                    driver, holding = None, False
                held = hold_start(policy, board.coming_start(timestamp), row) if phase not in PLAYING_PHASES else None
                if held and not played:
                    if driver is None:
                        driver = MatchDrive(keyboard, window, args.fps, solo_feed=args.solo_feed,
                                            window_title=args.window_title, gamepad=getattr(policy, 'gamepad', None))
                    action = driver.observe(row, held, captured)
                    if not holding:
                        holding = True
                        log.emit('held_start', capture_s=round(timestamp, 3), coming='auto', gamepad=action.get('gamepad'))
                if not played:
                    if adaptive and timestamp - last_wait_log >= 2.:
                        log.emit('match_wait', capture_s=round(timestamp, 3), phase=phase, clock_s=row['clock_s'],
                                 position_source=row.get('position_source'), hub_lights=row.get('hub_lights'))
                        last_wait_log = timestamp
                    continue
                if played_at is None:
                    played_at = timestamp
                if driver is None:
                    driver = MatchDrive(keyboard, window, args.fps, solo_feed=args.solo_feed,
                                        window_title=args.window_title, gamepad=getattr(policy, 'gamepad', None))
                network = held
                # With pose_bridge_s the controller keeps driving through a short position dropout on a
                # dead-reckoned position, and answers no_pose once it's too old; then the guard searches.
                if phase in PLAYING_PHASES and (row['position_x_m'] is not None or getattr(policy, 'bridges_pose', False)):
                    row['frame_age_ms'] = round((time.monotonic() - captured) * 1000)
                    network = policy.decide(row)
                    if network and network.get('no_pose'):
                        network = None
                    else:
                        proposals += 1
                waiting_for_route = False
                if selected_expert_route and network:
                    controls = network['controls']
                    waiting_for_route = not expert_route_started and 'expert_route_unavailable' in controls['reasons']
                    if 'expert_start_mismatch' in controls['reasons']:
                        finish = 'expert_start_mismatch'
                        expected = policy.metadata['expert_route_start']
                        x, z = row['position_x_m'], row['position_z_m']
                        if policy.metadata.get('expert_route_either_trench'):
                            reason_detail = ('Place Blue 4414 at either trench in FRSim’s Starting spot map. '
                                             'Arm with F8 before starting a fresh Normal match.')
                        elif abs(expected['z']) > 2.75:
                            trench = 'Right Trench' if expected['z'] > 0 else 'Left Trench'
                            reason_detail = (f'This expert route needs a fresh start in {trench}. '
                                             'Select that lane and arm with F8 before starting the match.')
                        else:
                            reason_detail = (f'Start near x={expected["x"]:.2f} m, z={expected["z"]:.2f} m. '
                                             'Arm with F8 before starting a fresh match.')
                        fallbacks[finish] += 1
                        log.emit('expert_route_start', accepted=False, capture_s=round(timestamp, 3),
                                 phase=phase, clock_s=row['clock_s'], expected=expected, observed={'x': x, 'z': z})
                        break
                row['frame_age_ms'] = round((time.monotonic() - captured) * 1000)
                action = driver.observe(row, None if waiting_for_route else network, captured)
                # The heading tracker models this turn from when it was sent until the input lease expires.
                turn_sent, turn_until = timestamp + row['frame_age_ms'] / 1000, timestamp + CONTROL_AGE
                if selected_expert_route and network and not expert_route_started and action.get('gamepad') is not None:
                    plan = (network['controls'].get('solo_plan') or {}).get('kind')
                    if plan in ('expert_cycle', 'expert_rejoin', 'driver'):
                        expert_route_started = True
                        log.emit('expert_route_start', accepted=True, capture_s=round(timestamp, 3), phase=phase,
                                 clock_s=row['clock_s'])
                        print(f'Learned driver active{driver_version()}.' if plan == 'driver' else 'Expert route active.', file=sys.stderr, flush=True)
                if 'gamepad_no_motion_keyboard_fallback' in action['events']:
                    print('The starting pose stayed still with Xbox input. Switched to keyboard controls.',
                          file=sys.stderr, flush=True)
                pad = action.get('gamepad')
                active_pad = pad and any(pad.values())
                if adaptive and (active_pad or action.get('keyboard')) and not adaptive_started:
                    adaptive_started = True
                    backend = 'gamepad' if active_pad else 'keyboard'
                    log.emit('adaptive_controller_start', capture_s=round(timestamp, 3), phase=phase,
                             clock_s=row['clock_s'], input_backend=backend)
                    print(f'Adaptive controller active using {backend} input.', file=sys.stderr, flush=True)
                keys = driver.keys()
                metrics.observe(row, keys, network['controls']['executed'] if network else {},
                                network.get('heading') if network else None)
                if action['source'] in executed:
                    counts = executed[action['source']]
                    if set(keys) & set('wasd'):
                        counts['drive'] += 1
                    if 'a' in keys or 'd' in keys:
                        counts['strafe'] += 1
                    if 'j' in keys or 'l' in keys:
                        counts['turn'] += 1
                    if 'space' in keys:
                        counts['feed' if network['controls']['executed']['pass'] else 'shoot'] += 1
                    if 'f' in keys:
                        counts['intake'] += 1
                fallbacks.update(action.get('guards', []))
                fallbacks.update(action['events'])
                log.emit('frame', capture_s=round(timestamp, 3), observation=row, proposal=network,
                         execution=action, held_keys=keys)
                if phase in PLAYING_PHASES and row['position_x_m'] is None:
                    if pose_lost_at is None:
                        pose_lost_at = timestamp
                    if (not saved_outage and timestamp - pose_lost_at >= 2.5
                            and row.get('clock_age_s') is not None
                            and game_window_matches(window, keyboard.foreground(), args.window_title)):
                        evidence = BytesIO()
                        frame.resize(FIELD_SIZE, Image.Resampling.BICUBIC).save(evidence, 'JPEG', quality=82)
                        log.emit('pose_outage_evidence', capture_s=round(timestamp, 3), phase=phase,
                                 started_s=round(pose_lost_at, 3), clock_s=row['clock_s'],
                                 frame_jpeg=base64.b64encode(evidence.getvalue()).decode('ascii'))
                        saved_outage = True
                else:
                    pose_lost_at = None
                if driver.abort_reason:
                    finish = driver.abort_reason
                    break
            if finish == 'capture_timeout' and ending is not None:
                finish = 'match_end'
            if finish == 'capture_timeout' and not played:
                finish = 'no_playable_match' if window else 'never_armed'
        except KeyboardInterrupt:
            finish = 'interrupted'
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            finish, reason_detail = 'capture_or_policy_error', str(error)
        finally:
            menu.close()
            if driver is not None:
                driver.close(finish)
                if driver.abort_reason == 'input_release_error':
                    finish = driver.abort_reason
    last_score = {side: board.confirmed.get(side) for side in SIDES}
    final_score = {side: last_score[side] if ending is not None and board.score_time.get(side, -1) >= ending
                   else None for side in SIDES}
    action_counts = {source: dict(counts) for source, counts in executed.items()}
    components = None
    personal = None
    robot_counters = None
    if read_results and terminal_frame is not None:
        components, evidence = read_score_evidence(terminal_frame, final_score['blue'])
        personal = evidence.get('personal')
        robot_counters = evidence.get('robot_counters')
        log.emit('score_evidence', capture='results', score_components=components, **evidence)
        if (components is None or personal is None) and first_results_frame is not terminal_frame:
            first_components, evidence = read_score_evidence(first_results_frame, final_score['blue'])
            components = components or first_components
            if components is None or first_components == components:
                personal = personal or evidence.get('personal')
            robot_counters = robot_counters or evidence.get('robot_counters')
            log.emit('score_evidence', capture='earlier_results', score_components=first_components, **evidence)
        if components is not None:
            final_score['blue'] = components['total_points']
    elif read_results and ending is not None:
        log.emit('results_panel_unseen', last_hud_score=last_score)
    if ending is not None:
        log.emit('post_end_scores', end_score=board.end_scores, reads=board.post_end_reads)
    result = {
        'reason': finish, 'detail': reason_detail, 'checkpoint': policy.metadata['checkpoint'],
        'final_score': final_score, 'last_confirmed_score': last_score, 'last_phase': board.phase,
        'fuel_points': personal['fuel_points'] if personal else None,
        'fuel_source': PERSONAL_FUEL if personal else None,
        'alliance_fuel_points': components['fuel_points'] if components else None, 'score_components': components,
        'personal_score': personal, 'robot_counters': robot_counters,
        'results_frame_s': round(results_at, 3) if results_at is not None else None,
        'start_pose': start_state, 'match_end_observed': ending is not None, 'model_frames': proposals,
        'observed_match_s': round(ending - start_state['capture_s'], 2)
        if ending is not None and start_state is not None else None,
        'checkpoint_actions': action_counts['checkpoint'], 'solo_plan_actions': action_counts['solo_plan'],
        'scripted_fallbacks': dict(fallbacks), 'telemetry': metrics.summary(),
    }
    if components and robot_counters:
        result['uncredited_nonpass_launches'] = max(0, robot_counters['launched']
                                                   - robot_counters['passed'] - components['fuel_points'])
    log.emit('match_result', **result)
    print(f'Finished ({finish}). Model decisions: {proposals}. Action counts: {action_counts}.',
          file=sys.stderr, flush=True)
    if reason_detail:
        print(reason_detail, file=sys.stderr, flush=True)
    return result, window


def log_policy(args, policy, log, **settings):
    if policy.adaptive_cycles:
        controller = 'adaptive_gamepad' if policy.gamepad is not None else 'adaptive_keyboard'
    else:
        controller = 'expert_cycle_gamepad' if policy.gamepad is not None else 'carry_aware_keyboard'
    log.emit('session', robot='4414', alliance='blue', game_build=args.game_build, **policy.metadata,
             drive_controller=controller,
             drive_frame=args.drive_frame, restricted_outputs=['pass'],
             planned_space_feed=args.solo_feed, **settings)


def press_game_key(keyboard, window, title, code, seconds):
    if not game_window_matches(window, keyboard.foreground(), title):
        return 'focus_lost'
    if keyboard.key_down(VK_F8):
        return 'disarmed'
    try:
        keyboard.key_events((code,), 0)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if not game_window_matches(window, keyboard.foreground(), title):
                return 'focus_lost'
            if keyboard.key_down(VK_F8):
                return 'disarmed'
            time.sleep(.02)
    finally:
        keyboard.key_events((code,), KEY_UP)
    return None


def play_again(args, keyboard, window, spot, log, timestamp, misses, gamepad=None, picture=None):
    """Act on a finished MenuSearch. Returns (stop reason or None, whether the button was found).

    spot is the button's centre in frame pixels, or None when OCR did not find it. Then the menu's
    own controls are tried: FRSim's controller navigation moves focus to the primary button (Play
    again) on the first A press and activates it on the next, and Enter activates whichever button
    has focus. The caller must only get here while the HUD shows no countdown or match, because
    A and Enter mean something else on the field.
    """
    if spot is None:
        detail = {'capture_s': round(timestamp, 3), 'misses': misses + 1, 'pressed': []}
        if picture is not None:
            detail['frame_jpeg'] = picture
        stopped = None
        if misses >= 1:
            if not game_window_matches(window, keyboard.foreground(), args.window_title):
                stopped = 'focus_lost'
            elif keyboard.key_down(VK_F8):
                stopped = 'disarmed'
            elif gamepad is not None:
                try:
                    gamepad.press_a()
                    detail['pressed'].append('pad_a')
                except OSError as error:
                    detail['pad_error'] = str(error)
            if stopped is None and misses >= 2 and misses % 2 == 0:
                stopped = press_game_key(keyboard, window, args.window_title, 0x0D, .08)
                detail['pressed'].append('enter')
        log.emit('play_again_not_found', **detail)
        return stopped, False
    if not game_window_matches(window, keyboard.foreground(), args.window_title):
        return 'focus_lost', True
    if keyboard.key_down(VK_F8):
        return 'disarmed', True
    x, y = frame_to_screen(spot, args.screen)
    click_screen(x, y)
    log.emit('play_again_click', capture_s=round(timestamp, 3), frame_xy=[round(v) for v in spot], screen_xy=[x, y])
    return None, True


def restart_game(args, keyboard, window):
    key, hold = (ord('R'), .12) if args.restart_key == 'r' else (0x08, 1.10)
    return press_game_key(keyboard, window, args.window_title, key, hold)


def wait_for_batch_focus(args, keyboard, window, log):
    foreground = keyboard.foreground()
    if game_window_matches(window, foreground, args.window_title):
        return None
    log.emit('batch_focus_wait', timeout_s=BATCH_FOCUS_WAIT,
             same_window=foreground is not None and foreground[0] == window[0])
    print('Controls released. Waiting for the FRSim window to regain focus.', file=sys.stderr, flush=True)
    deadline = time.monotonic() + BATCH_FOCUS_WAIT
    while time.monotonic() < deadline:
        if keyboard.key_down(VK_F8):
            return 'disarmed'
        if game_window_matches(window, keyboard.foreground(), args.window_title):
            log.emit('batch_focus_recovered')
            return None
        time.sleep(.08)
    return 'focus_lost_between_matches'


def same_start(reference, result):
    pose = result['start_pose']
    duration = result['observed_match_s']
    if (pose is None or duration is None or not 156 <= duration <= 168
            or any(score not in (None, 0) for score in pose['scores'].values())):
        return False
    if reference is None:
        return True
    displacement = math.hypot(pose['position_x_m'] - reference['position_x_m'],
                              pose['position_z_m'] - reference['position_z_m'])
    yaw, previous_yaw = pose.get('yaw_rad'), reference.get('yaw_rad')
    return displacement <= .45 and (yaw is None or previous_yaw is None
                                   or abs(math.remainder(yaw - previous_yaw, math.tau)) <= .42)


def paired_deltas(results):
    completed = [r for r in results if r['same_setup'] and r['reason'] == 'match_end']
    baseline = next((r for r in completed if r['group'] == 'baseline'), None)
    candidate = next((r for r in completed if r['group'] == 'candidate'), None)
    if baseline is None or candidate is None:
        return None

    def measurements(round_result):
        shift4 = round_result['shift4_timing'] or {}
        endgame = round_result['endgame_timing'] or {}
        personal = round_result['personal_score'] or {}
        return {
            'total_points': round_result['final_score']['blue'], 'personal_fuel': round_result['fuel_points'],
            'auto_fuel': personal.get('auto_fuel'),
            'fed_fuel': personal.get('fed_fuel'),
            'shift4_fuel': personal.get('fuel_by_period', {}).get('shift4'),
            'endgame_fuel': personal.get('fuel_by_period', {}).get('endgame'),
            'endgame_turn_key_s': endgame.get('turn_key_s'),
            'endgame_heading_from_turn_keys_s': endgame.get('heading_from_turn_keys_s'),
            **round_result.get('tracking', {}),
            **{key: shift4.get(key) for key in ('score_trigger_after_observed_open_s', 'home_to_score_trigger_s',
                                                'trigger_to_first_credit_seen_s', 'trigger_to_moving_intake_s')},
        }

    a, b = measurements(baseline), measurements(candidate)
    return {key: round(b[key] - a[key], 2) for key in a if a[key] is not None and b[key] is not None}


def run_batch(args, adapter, keyboard, log, baseline_root, gamepad=None, *, baseline_revision=None):
    order = [('baseline', False)] if baseline_root else []
    order.extend([('candidate', False)] * args.rounds)
    target = args.target_fuel
    results, window, reference = [], None, None
    reason, qualified = 'batch_complete', False
    saved = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    diff = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'js', 'tools/nn'], cwd=ROOT)
    log.emit('batch_start', candidate_commit=saved, candidate_has_local_changes=diff.returncode == 1,
             baseline_commit=baseline_revision,
             match_settings={'mode': 'Singleplayer Normal', 'robot': 4414, 'alliance': 'blue',
                             'auto_seconds': 20, 'teleop_seconds': 140, 'restart_key': args.restart_key},
             target_fuel=target, fuel_unit='personal_robot_fuel', required_passes=4, verification_matches=5)
    try:
        while order:
            kind, retry = order.pop(0)
            baseline = kind == 'baseline'
            log.round_number = len(results) + 1
            source = baseline_root if baseline else ROOT
            checkpoint = source / CHECKPOINT.relative_to(ROOT) if baseline else args.policy
            baseline_heads = TEACHER if args.adaptive_cycles else TRANSFER
            heads = source / baseline_heads.relative_to(ROOT) if baseline else adapter
            route = None if baseline else args.expert_route
            with LivePolicy(checkpoint, heads, solo_feed=True, code_root=source, gamepad=gamepad,
                            expert_route=route, adaptive_cycles=args.adaptive_cycles,
                            brain_weights=None if baseline else args.brain_weights_loaded) as policy:
                revision = baseline_revision if baseline else saved
                log_policy(args, policy, log, group=kind, commit=revision, field_markings=True)
                if window:
                    print(f'Restarting for match {log.round_number} ({kind}).', file=sys.stderr, flush=True)
                    restart_error = wait_for_batch_focus(args, keyboard, window, log)
                    if restart_error is None:
                        restart_error = restart_game(args, keyboard, window)
                    if restart_error:
                        reason = restart_error
                        break
                outcome, window = run_match(args, keyboard, policy, log, window=window, fresh=True)
            comparable = same_start(reference, outcome)
            if reference is None and comparable:
                reference = outcome['start_pose']
            result = {key: outcome.get(key) for key in ('reason', 'final_score', 'fuel_points', 'fuel_source',
                                                     'alliance_fuel_points', 'personal_score', 'score_components',
                                                     'robot_counters', 'uncredited_nonpass_launches',
                                                     'last_confirmed_score', 'start_pose', 'observed_match_s',
                                                     'results_frame_s')}
            phases = outcome['telemetry']['phases']
            result['auto_timing'] = phases.get('auto')
            result['shift4_timing'] = phases.get('shift4')
            result['endgame_timing'] = phases.get('endgame')
            result['off_shift_timing'] = {name: phase for name, phase in phases.items()
                                          if name.startswith('shift') and 'hub_open_seen_s' not in phase}
            result['tracking'] = {
                'pose_missing_s': round(sum(phase.get('pose_missing_s', 0.) for phase in phases.values()), 2),
                'field_markings_pose_s': round(sum(phase.get('field_markings_pose_s', 0.) for phase in phases.values()), 2),
                'longest_pose_gap_s': outcome['telemetry'].get('longest_pose_gap_s'),
            }
            fallback_counts = outcome.get('scripted_fallbacks', {})
            result['estimated_pickup_turn_frames'] = fallback_counts.get('turn_at_visible_pickup', 0)
            result['endgame_refill_frames'] = {name: count for name, count in fallback_counts.items()
                                              if name.endswith('_endgame_refill')}
            result['midfield_refill_frames'] = {name: count for name, count in fallback_counts.items()
                                               if name.endswith('_midfield_refill')}
            result['midfield_camera_flips'] = fallback_counts.get('camera_flip_for_midfield', 0)
            result['expert_cycle_frames'] = {name: count for name, count in fallback_counts.items()
                                             if name.startswith('expert_')}
            result.update(round=log.round_number, group=kind, same_setup=comparable)
            result['weights'] = {'commit': revision, 'checkpoint_sha256': policy.metadata['sha256'],
                                 'transfer': policy.metadata['transfer'], 'version': policy.metadata['version']}
            results.append(result)
            if outcome['reason'] == 'focus_lost' and not retry and not outcome.get('match_end_observed'):
                log.emit('batch_focus_retry', group=kind, timeout_s=BATCH_FOCUS_WAIT)
                order.insert(0, (kind, True))
                continue
            if outcome['reason'] != 'match_end':
                reason = outcome['reason']
                break
            if not comparable:
                reason = 'match_setup_changed'
                break
            if (kind == 'candidate' and outcome['fuel_source'] == PERSONAL_FUEL
                    and (outcome['fuel_points'] or 0) >= target and not qualified):
                qualified = True
                order = [('verification', False)] * 5
    except KeyboardInterrupt:
        reason = 'interrupted'
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        reason = 'batch_error'
        log.emit('batch_error', detail=str(error))
    finally:
        log.round_number = None
        completed = [r for r in results if r['group'] == 'verification' and r['same_setup']
                     and r['reason'] == 'match_end']
        verified = [r for r in completed if r['fuel_source'] == PERSONAL_FUEL and r['fuel_points'] is not None]
        passes = sum(r['fuel_points'] >= target for r in verified)
        best = max((r for r in results if r['same_setup'] and r['fuel_points'] is not None),
                   key=lambda r: r['fuel_points'], default=None)
        log.emit('batch_result', reason=reason, matches=results, target_fuel=target, qualification_seen=qualified,
                 verification_matches=len(completed), verification_reads=len(verified), verification_passes=passes,
                 best_verified=best, milestone_met=len(completed) == 5 and passes >= 4,
                 candidate_minus_baseline=paired_deltas(results))
    print(f'Batch finished ({reason}). Report saved to {args.log}.', file=sys.stderr, flush=True)
    return 'match_end' if reason == 'batch_complete' else reason


def archived_baseline(destination, revision):
    archive = destination / 'baseline.zip'
    with archive.open('wb') as file:
        subprocess.run(['git', 'archive', '--format=zip', revision, 'js', 'tools/node-env.mjs',
                        'tools/resolve-hook.mjs', 'tools/nn', 'package.json'], cwd=ROOT,
                       stdout=file, stderr=subprocess.PIPE, check=True)
    with ZipFile(archive) as package:
        package.extractall(destination)
    archive.unlink()
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', required=True, type=crop_arg, metavar='LEFT,TOP,WIDTH,HEIGHT')
    parser.add_argument('--policy', type=Path, default=CHECKPOINT, help='exported REBUILT MLP checkpoint')
    parser.add_argument('--adapter', type=Path, help='trained transfer heads for the selected checkpoint')
    parser.add_argument('--base-policy', action='store_true', help='use the original output heads')
    parser.add_argument('--solo-plan', action='store_true', help='use the replay-informed 4414 scoring planner')
    parser.add_argument('--solo-feed', action='store_true',
                        help='stockpile in a Blue 4414 solo match where Space feeds outside the zone')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--adaptive-cycles', action='store_true',
                      help='choose 4414 pickup and scoring trips from the live field with a virtual Xbox controller')
    mode.add_argument('--expert-cycles', action='store_true',
                      help='track a 4414 solo expert route with a virtual Xbox controller')
    parser.add_argument('--keyboard-controls', action='store_true', help='start adaptive cycles with keyboard input')
    parser.add_argument('--expert-route', type=Path, help='select an expert route JSON file')
    parser.add_argument('--params', type=Path, help='expert-cycles controller parameters (see frsim-params.mjs)')
    parser.add_argument('--brain-weights', type=Path,
                        help='with --adaptive-cycles: the seeing AI\'s decision weights, such as tools/nn/frsim-brain.json')
    parser.add_argument('--game-build', default=None, help='FRSim build shown in the game menu, for the log')
    parser.add_argument('--drive-frame', choices=('camera', 'robot'), default='camera')
    parser.add_argument('--log', type=Path, default=Path('runs/frsim-4414-full-match.jsonl'),
                        help='single JSONL output for the session, controls and final scoreboard')
    parser.add_argument('--seconds', type=float, default=240., help='time limit for setup and, separately, for play')
    parser.add_argument('--fps', type=float, default=6.)
    parser.add_argument('--window-title', default='Rebuilt Sim')
    parser.add_argument('--rounds', type=int, default=1, help='number of candidate matches in a solo batch')
    parser.add_argument('--compare-baseline', action='store_true', help='run the pinned live baseline first')
    parser.add_argument('--target-fuel', type=int, default=1000, help='FUEL qualification score for five extra matches')
    parser.add_argument('--restart-key', choices=('r', 'backspace'), default='r')
    parser.add_argument('--breakdown-key', choices=('b', 'none'), default='none',
                        help='score breakdown binding to try during final scoring in a batch')
    args = parser.parse_args()
    if sys.platform != 'win32':
        parser.error('live input requires Windows and the FRSim practice window')
    if not args.window_title.strip() or not all(math.isfinite(n) and n > 0 for n in (args.fps, args.seconds)):
        parser.error('provide a window title and positive finite capture timing')
    if tesseract_executable() is None:
        parser.error('Tesseract is required for live scoreboard observations')
    if args.base_policy and args.adapter:
        parser.error('--base-policy and --adapter are mutually exclusive')
    if (args.adaptive_cycles or args.expert_cycles) and not args.solo_feed:
        parser.error('--adaptive-cycles and --expert-cycles require --solo-feed')
    if args.keyboard_controls and not args.adaptive_cycles:
        parser.error('--keyboard-controls requires --adaptive-cycles')
    if args.params is not None and not (args.expert_cycles and args.params.is_file()):
        parser.error('--params needs --expert-cycles and an existing JSON file')
    params = json.loads(args.params.read_text(encoding='utf-8-sig')) if args.params else None
    if args.brain_weights is not None and not (args.adaptive_cycles and args.brain_weights.is_file()):
        parser.error('--brain-weights needs --adaptive-cycles and an existing JSON file')
    brain = json.loads(args.brain_weights.read_text(encoding='utf-8-sig')) if args.brain_weights else None
    args.brain_weights_loaded = brain.get('weights', brain) if brain else None
    if args.expert_route is not None:
        if not args.expert_cycles:
            parser.error('--expert-route requires --expert-cycles')
        if not args.expert_route.is_file():
            parser.error(f'expert route file not found at {args.expert_route}')
    batch = args.rounds > 1 or args.compare_baseline
    if args.rounds < 1 or args.target_fuel < 1 or (batch and not args.solo_feed):
        parser.error('use positive rounds and target FUEL, with --solo-feed for a private solo batch')
    if batch and args.log.exists():
        parser.error(f'a batch report already exists at {args.log}. Use a fresh --log path.')
    adapter = args.adapter
    if not args.base_policy and adapter is None and args.policy.resolve() == CHECKPOINT:
        adapter = TEACHER if args.adaptive_cycles else TRANSFER
    try:
        gamepad = VirtualXbox() if (args.adaptive_cycles or args.expert_cycles) and not args.keyboard_controls else None
    except RuntimeError as error:
        if not args.adaptive_cycles:
            parser.error(str(error))
        print(f'{error} Using adaptive keyboard controls.', file=sys.stderr, flush=True)
        gamepad = None
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open('x' if batch else 'w', encoding='utf-8', newline='\n') as file:
        log = MatchLog(file)
        try:
            keyboard = WindowsKeyboard(on_event=log.input)
            if batch:
                with TemporaryDirectory(prefix='.frsim-batch-', dir=ROOT) as staging:
                    revision = baseline_root = None
                    if args.compare_baseline:
                        revision = ADAPTIVE_BASELINE if args.adaptive_cycles else (
                            EXPERT_BASELINE if args.expert_cycles else LIVE_BASELINE)
                        baseline_root = archived_baseline(Path(staging), revision)
                    return run_batch(args, adapter, keyboard, log, baseline_root, gamepad, baseline_revision=revision)
            with LivePolicy(args.policy, adapter, solo_plan=args.solo_plan, solo_feed=args.solo_feed, gamepad=gamepad,
                            expert_route=args.expert_route, adaptive_cycles=args.adaptive_cycles,
                            params=params, brain_weights=args.brain_weights_loaded) as policy:
                log_policy(args, policy, log)
                result, _ = run_match(args, keyboard, policy, log)
                return result['reason']
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            log.emit('match_result', reason='startup_error', checkpoint=str(args.policy), detail=str(error))
            parser.error(str(error))


if __name__ == '__main__':
    sys.exit(0 if main() == 'match_end' else 1)
