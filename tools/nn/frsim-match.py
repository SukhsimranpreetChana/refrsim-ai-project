"""Play a Blue 4414 Singleplayer Normal practice match from a saved REBUILT policy."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
import threading
import time

from PIL import Image

from frsim_braking import load_model
from frsim_capture import HUD_CROP, screen_images
from frsim_hud import (HEIGHT, HUB_BADGE_X, WIDTH, badge_light, phase_from_teleop_clock,
                       read_clock, read_phase, read_score, tesseract_executable)
from frsim_live_vision import LiveVision
from frsim_match_drive import MatchDrive
from frsim_space_test import CAMERA_FIXES, PLAYING_PHASES, VK_F8, WindowsKeyboard
from frsim_video import crop_arg


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / 'js/nn/shared/all-robot-model.json'
SIDES = ('blue', 'red')
END_READBACK_SECONDS = 4.0
HUD_MAX_AGE = 1.45


class MatchLog:
    def __init__(self, file):
        self.file = file
        self.start = time.monotonic()
        self.lock = threading.Lock()

    def emit(self, kind, **fields):
        with self.lock:
            row = {'type': kind, 'time_s': round(time.monotonic() - self.start, 3), **fields}
            self.file.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
            self.file.flush()

    def input(self, keys, down):
        self.emit('control', keys=keys, event='down' if down else 'up')


class LivePolicy:
    def __init__(self, path):
        self.path = path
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
        self.process = subprocess.Popen(
            ['node', '--import', (ROOT / 'tools/node-env.mjs').as_uri(),
             str(ROOT / 'tools/nn/frsim-live-policy.mjs'), str(self.path.resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8', bufsize=1)
        self.reader = threading.Thread(target=self.read_responses, daemon=True)
        self.reader.start()
        try:
            self.metadata = self.response(7.)
        except BaseException:
            self.__exit__()
            raise
        return self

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


def try_read(reader, *args, **kwargs):
    try:
        return reader(*args, **kwargs)
    except (OSError, subprocess.SubprocessError):
        return None


def read_board(hud, read_scores):
    phase = try_read(read_phase, hud, retry=True)
    clock = try_read(read_clock, hud)
    scores = {side: try_read(read_score, hud, side, retry=True) for side in SIDES} if read_scores else {}
    return phase, clock, scores


class LiveHud:
    """Keep OCR off the key-hold watchdog's critical path."""

    def __init__(self, pool):
        self.pool = pool
        self.job = None
        self.job_time = -math.inf
        self.requested_scores = -math.inf
        self.updated = -math.inf
        self.phase = None
        self.clock = None
        self.teleop = False
        self.zero_end_reads = 0
        self.prior_scores = {}
        self.confirmed = {}
        self.score_time = {}

    def observe(self, hud, timestamp, ending):
        lights = {side: badge_light(hud, x, 101, side) for side, x in HUB_BADGE_X.items()}
        if self.job is not None and self.job.done():
            phase, clock, scores = self.job.result()
            phase = phase or phase_from_teleop_clock(clock)
            if phase is None and clock is not None and 0 <= clock <= 30:
                if self.teleop and self.phase in ('shift4', 'endgame'):
                    phase = 'endgame'
                elif not self.teleop and 0 < clock <= 20 and all(lights.values()):
                    phase = 'auto'
            if phase is not None:
                self.phase, self.clock = phase, clock
                self.updated = self.job_time
                self.teleop |= phase in PLAYING_PHASES and phase != 'auto'
            self.zero_end_reads = self.zero_end_reads + 1 if phase == 'endgame' and clock == 0 else 0
            for side, points in scores.items():
                if points is not None:
                    prior = self.prior_scores.get(side)
                    if (prior is not None and prior[0] == points and self.job_time - prior[1] <= 3.
                            and points >= self.confirmed.get(side, 0)):
                        self.confirmed[side] = points
                        self.score_time[side] = self.job_time
                    self.prior_scores[side] = (points, self.job_time)
            self.job = None
        if self.job is None and timestamp - self.job_time >= .26:
            read_scores = timestamp - self.requested_scores >= (.30 if ending else .94)
            if read_scores:
                self.requested_scores = timestamp
            self.job_time = timestamp
            self.job = self.pool.submit(read_board, hud, read_scores)

        fresh = timestamp - self.updated <= HUD_MAX_AGE
        return {'phase': self.phase if fresh else None, 'clock_s': self.clock if fresh else None,
                'end_confirmed': fresh and (self.phase == 'final_scoring' or self.zero_end_reads >= 2),
                'hub_lights': lights, 'blue_hub_lit': lights['blue'],
                'scores': {side: self.confirmed.get(side) for side in SIDES}}


def run_match(args, keyboard, policy, log):
    pose = LiveVision()
    window = None
    driver = None
    f8_down = False
    captured = 0.
    ending = None
    finish = 'capture_timeout'
    reason_detail = None
    proposals = 0
    played = False
    executed = Counter()
    fallbacks = Counter()

    def on_capture(_, stamp):
        nonlocal captured
        captured = stamp

    print('Focus FRSim and hold F8 once to arm. Start the prepared practice match.', file=sys.stderr, flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        board = LiveHud(pool)
        try:
            for timestamp, frame in screen_images(args.screen, args.fps, args.seconds, on_capture=on_capture):
                foreground = keyboard.foreground()
                down = keyboard.key_down(VK_F8)
                pressed, f8_down = down and not f8_down, down
                if window is None:
                    if pressed and foreground and args.window_title.casefold() in foreground[1].casefold():
                        window = foreground
                        driver = MatchDrive(keyboard, window, load_model())
                        log.emit('armed', capture_s=round(timestamp, 3), window=foreground[1])
                        print('Armed. Waiting for a playable HUD and a settled BUMP start.', file=sys.stderr, flush=True)
                    continue
                if foreground != window or pressed:
                    finish = 'focus_lost' if foreground != window else 'disarmed'
                    break

                hud = frame.crop(HUD_CROP).resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC).tobytes()
                state = board.observe(hud, timestamp, ending is not None)
                phase = state['phase']
                played |= phase in PLAYING_PHASES
                if played and ending is None and state['end_confirmed']:
                    driver.close('match_end')
                    ending = timestamp
                    log.emit('end_observed', capture_s=round(timestamp, 3), phase=phase, clock_s=state['clock_s'])
                    print('Match ended. Reading the scoreboard.', file=sys.stderr, flush=True)
                if ending is not None:
                    if timestamp - ending >= END_READBACK_SECONDS:
                        finish = 'match_end'
                        break
                    continue

                row = pose.observe(frame, timestamp) | state
                network = None
                if phase in PLAYING_PHASES and (row['position_source'] in CAMERA_FIXES or driver.park_fix(row)):
                    network = policy.decide(row)
                    proposals += 1
                row['frame_age_ms'] = round((time.monotonic() - captured) * 1000)
                action = driver.observe(row, network, captured)
                if action['source'] == 'checkpoint' and action['action'] in ('collect', 'return', 'shoot'):
                    executed[action['action']] += 1
                if action['source'] == 'fallback':
                    fallbacks[action['reason']] += 1
                log.emit('frame', capture_s=round(timestamp, 3), observation=row, proposal=network,
                         execution=action, requested_keys=driver.keys(),
                         route_state=driver.route.state if driver.route else None,
                         return_brake=driver.route.return_decision if driver.route else None)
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
            if driver is not None:
                try:
                    driver.close(finish)
                except OSError as error:
                    finish, reason_detail = 'input_release_error', str(error)
    last_score = {side: board.confirmed.get(side) for side in SIDES}
    final_score = {side: last_score[side] if ending is not None and board.score_time.get(side, -1) >= ending
                   else None for side in SIDES}
    log.emit('match_result', reason=finish, detail=reason_detail, checkpoint=policy.metadata['checkpoint'],
             final_score=final_score, last_confirmed_score=last_score, last_phase=board.phase,
             match_end_observed=ending is not None, model_frames=proposals,
             checkpoint_actions=dict(executed), scripted_fallbacks=dict(fallbacks))
    print(f'Finished ({finish}). Model decisions: {proposals}. Checkpoint actions: {dict(executed)}.',
          file=sys.stderr, flush=True)
    if reason_detail:
        print(reason_detail, file=sys.stderr, flush=True)
    return finish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', required=True, type=crop_arg, metavar='LEFT,TOP,WIDTH,HEIGHT')
    parser.add_argument('--policy', type=Path, default=CHECKPOINT, help='exported REBUILT MLP checkpoint')
    parser.add_argument('--log', type=Path, default=Path('runs/frsim-4414-full-match.jsonl'),
                        help='single JSONL output for the session, controls and final scoreboard')
    parser.add_argument('--seconds', type=float, default=240., help='maximum time including the pre-match wait')
    parser.add_argument('--fps', type=float, default=6.)
    parser.add_argument('--window-title', default='Rebuilt Sim')
    args = parser.parse_args()
    if sys.platform != 'win32':
        parser.error('live input requires Windows and the FRSim practice window')
    if not args.window_title.strip() or not all(math.isfinite(n) and n > 0 for n in (args.fps, args.seconds)):
        parser.error('provide a window title and positive finite capture timing')
    if tesseract_executable() is None:
        parser.error('Tesseract is required for live scoreboard observations')
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open('w', encoding='utf-8', newline='\n') as file:
        log = MatchLog(file)
        try:
            with LivePolicy(args.policy) as policy:
                log.emit('session', robot='4414', alliance='blue', game_build='v52', **policy.metadata,
                         driving='BUMP lane, forward/reverse and intake/score',
                         restricted_outputs=['strafe', 'turn', 'pass', 'outtake'],
                         observation='screen pose, visible FUEL, hopper estimate, HUD, training means for unseen fields')
                return run_match(args, WindowsKeyboard(on_event=log.input), policy, log)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            log.emit('match_result', reason='startup_error', checkpoint=str(args.policy), detail=str(error))
            parser.error(str(error))


if __name__ == '__main__':
    sys.exit(0 if main() == 'match_end' else 1)
