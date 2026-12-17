from importlib.util import module_from_spec, spec_from_file_location
from concurrent.futures import Future
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

from frsim_match_drive import MatchDrive, VirtualXbox, glided


def load_match():
    spec = spec_from_file_location('frsim_match', Path(__file__).with_name('frsim-match.py'))
    match = module_from_spec(spec)
    spec.loader.exec_module(match)
    return match


class Device:
    def __init__(self):
        self.sent = []
        self.reset()

    def reset(self):
        self.current = {'left': (0, 0), 'right': (0, 0), 'lt': 0, 'rt': 0, 'lb': False}

    def left_joystick_float(self, x_value_float, y_value_float):
        self.current['left'] = (x_value_float, y_value_float)

    def right_joystick_float(self, x_value_float, y_value_float):
        self.current['right'] = (x_value_float, y_value_float)

    def left_trigger_float(self, value_float):
        self.current['lt'] = value_float

    def right_trigger_float(self, value_float):
        self.current['rt'] = value_float

    def press_button(self, button):
        assert button == 'LB'
        self.current['lb'] = True

    def update(self):
        self.sent.append(self.current.copy())


class Keyboard:
    window = (10, 'Rebuilt Sim test')

    def __init__(self):
        self.current = self.window
        self.events = []

    def foreground(self):
        return self.current

    def key_events(self, keys, flags):
        self.events.append((keys, flags))


class GamepadLeaseTest(TestCase):
    def test_missing_windows_bus_reports_the_driver_install_command(self):
        error = RuntimeError('Error: VIGEM_ERROR_BUS_NOT_FOUND')
        with self.assertRaisesRegex(RuntimeError, r'winget install --id ViGEm\.ViGEmBus') as raised:
            with patch('builtins.__import__', side_effect=error):
                VirtualXbox()
        self.assertIs(raised.exception.__cause__, error)

    def test_missing_python_package_reports_the_pip_install_command(self):
        with patch.dict(sys.modules, {'vgamepad': None}):
            with self.assertRaisesRegex(RuntimeError, r'python -m pip install vgamepad'):
                VirtualXbox()

    def test_reports_neutral_on_stale_frame_timeout_and_focus_loss(self):
        api = SimpleNamespace(VX360Gamepad=Device, XUSB_BUTTON=SimpleNamespace(XUSB_GAMEPAD_LEFT_SHOULDER='LB', XUSB_GAMEPAD_A='A'))
        with patch.dict(sys.modules, {'vgamepad': api}):
            pad = VirtualXbox()

        keyboard = Keyboard()
        drive = MatchDrive(keyboard, keyboard.window, 6., gamepad=pad)
        state = {'phase': 'shift1', 'position_x_m': -1.}
        commands = {'right': .2, 'forward': .8, 'turn': -.3, 'intake': True, 'score': True, 'outtake': False}
        network = {'controls': {'keys': ['f', 'space'], 'turn': -.3, 'gamepad': commands, 'reasons': ['expert_cycle'],
                                'solo_plan': {'kind': 'expert_cycle'}}}
        try:
            out = drive.observe(state, network, time.monotonic())
            assert out['gamepad'] == commands and not keyboard.events
            assert drive.keys() == ['d', 'f', 'l', 'space', 'w']
            assert pad.device.sent[-1] == {'left': (.2, .8), 'right': (.3, 0), 'lt': 1, 'rt': 1, 'lb': False}
            drive.observe(state, network, time.monotonic() - .5)
            assert drive.keys() == [] and pad.device.sent[-1]['rt'] == 0
            drive.observe(state, network, time.monotonic())
            deadline = time.monotonic() + .8
            while time.monotonic() < deadline and pad.device.sent[-1]['left'] != (0, 0):
                time.sleep(.015)
            # The sticks go first; the triggers stay held a little longer, so the shooter keeps spinning.
            assert pad.device.sent[-1]['left'] == (0, 0) and pad.device.sent[-1]['rt'] == 1
            assert drive.keys() == ['f', 'space']
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and drive.keys():
                time.sleep(.015)
            assert drive.keys() == [] and pad.device.sent[-1]['rt'] == 0
            drive.observe(state, network, time.monotonic())
            keyboard.current = (11, 'Other')
            deadline = time.monotonic() + .3
            while time.monotonic() < deadline and drive.keys():
                time.sleep(.015)
            assert drive.abort_reason == 'focus_lost' and drive.keys() == [] and pad.device.sent[-1]['rt'] == 0
        finally:
            drive.close('end')

    def test_adaptive_start_releases_a_stalled_pad_and_uses_keyboard(self):
        keyboard = Keyboard()
        pad = Mock()
        state = {'phase': 'auto', 'position_x_m': -3.863, 'position_z_m': -3.3955,
                 'position_source': 'field_tags'}
        commands = {'right': 0., 'forward': .84, 'turn': 0., 'intake': False, 'score': False, 'outtake': False}
        network = {'controls': {'keys': ['analog'], 'turn': 0., 'gamepad': commands,
                                'keyboard': {'keys': ['w'], 'turn': 0.}, 'reasons': ['clear_starting_trench'],
                                'solo_plan': {'kind': 'clear_starting_trench'}}}
        for moves in (False, True):
            with self.subTest(moves=moves):
                pad.reset_mock()
                clock = [10.]
                with patch('frsim_match_drive.time.monotonic', side_effect=lambda: clock[0]):
                    drive = MatchDrive(keyboard, keyboard.window, 6., gamepad=pad)
                    try:
                        for frame in range(7):
                            clock[0] = 10. + frame / 6
                            current = {**state, 'position_x_m': state['position_x_m'] + (.09 * frame if moves else 0)}
                            output = drive.observe(current, network, clock[0])
                        if moves:
                            self.assertEqual(output['gamepad'], commands)
                            self.assertEqual(output['events'], [])
                            self.assertGreater(pad.apply.call_count, 1)
                            self.assertTrue(all(call.args == (commands,) for call in pad.apply.call_args_list))
                        else:
                            self.assertEqual(output['events'], ['gamepad_no_motion_keyboard_fallback'])
                            self.assertEqual(output['keyboard'], ['w'])
                            pad.apply.assert_called_with(None)
                            self.assertEqual(drive.keys(), ['w'])
                    finally:
                        drive.close('end')
                self.assertEqual(drive.keys(), [])


class GlideTest(TestCase):
    PAD = {'right': 0., 'forward': .5, 'turn': .3, 'intake': True, 'score': True, 'outtake': False}

    def speed(self, pad):
        size = math.hypot(pad['right'], pad['forward'])
        return max(0., size - .12) / .88

    def test_the_stick_approaches_its_goal_in_robot_speed(self):
        # The same law as the simulator's (frsim-live-flaws.test.mjs): two thirds of the way after the time constant.
        sent, goal = self.PAD, {**self.PAD, 'forward': -.5, 'turn': -.2, 'score': False, 'glide_s': .15}
        for _ in range(15):
            sent = glided(sent, goal, .01)
        full = self.speed(self.PAD)
        self.assertAlmostEqual(self.speed(sent), full * abs(1 - 2 * (1 - math.exp(-1))), 6)
        self.assertLess(sent['forward'], 0)
        self.assertEqual((sent['turn'], sent['score']), (-.2, False), 'turning and the triggers act at once')
        for _ in range(100):
            sent = glided(sent, {**goal, 'forward': 0.}, .01)
        self.assertEqual((sent['right'], sent['forward']), (0., 0.), 'and it comes to rest')

    def test_a_live_pad_glides_between_frames_and_stops_when_frames_do(self):
        keyboard, pad, sent = Keyboard(), Mock(), []
        pad.apply.side_effect = lambda state: sent.append((time.monotonic(), None if state is None else state['forward']))
        row = {'phase': 'shift2', 'position_x_m': -6., 'velocity_mps': (1., 0.)}
        act = lambda **pad_: {'controls': {'keys': ['analog'], 'turn': 0., 'reasons': [], 'gamepad': {**self.PAD, **pad_}}}
        drive = MatchDrive(keyboard, keyboard.window, 6., gamepad=pad)
        try:
            drive.observe(row, act(), time.monotonic())
            start = time.monotonic()
            drive.observe(row, act(forward=-.5, glide_s=.1), start)
            time.sleep(.3)
            moves = [f for t, f in sent if f is not None and t >= start]
            self.assertGreater(len(moves), 6, 'it moves many times between two frames')
            self.assertEqual(moves, sorted(moves, reverse=True), 'one way')
            self.assertGreater(moves[0], .3, 'from where it was')
            self.assertLess(moves[-1], -.4)
            drive.observe(row, act(forward=.2), time.monotonic())
            self.assertEqual(sent[-1][1], .2, 'without a glide it jumps')
            drive.observe(row, act(forward=.5, glide_s=.1), time.monotonic())
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and drive.keys():
                time.sleep(.015)
            self.assertEqual(drive.keys(), [], 'the lease still runs out')
            self.assertIsNone(drive.lease.goal)
        finally:
            drive.close('end')

    def test_a_resting_robot_is_started_at_once(self):
        keyboard, pad = Keyboard(), Mock()
        drive = MatchDrive(keyboard, keyboard.window, 6., gamepad=pad)
        try:
            row = {'phase': 'shift2', 'position_x_m': -6., 'velocity_mps': (0., 0.)}
            small = {'controls': {'keys': ['analog'], 'turn': 0., 'reasons': [], 'gamepad': {**self.PAD, 'forward': .2, 'glide_s': .15}}}
            drive.observe(row, small, time.monotonic())
            out = drive.observe(row, small, time.monotonic())
            self.assertIn('drive_breakaway', out['events'])
            self.assertAlmostEqual(pad.apply.call_args.args[0]['forward'], .3)
            self.assertNotIn('glide_s', out['gamepad'])
            self.assertIn('glide_s', small['controls']['gamepad'], 'the policy\'s own answer is left as it was')
        finally:
            drive.close('end')


class BreakawayTest(TestCase):
    def test_small_push_on_a_resting_robot_is_raised_to_the_breakaway(self):
        from frsim_match_drive import DRIVE_BREAKAWAY, breakaway
        pad = {'forward': .15, 'right': .15, 'turn': .2, 'intake': True, 'score': False, 'outtake': False}
        raised = breakaway(pad, [0., .05])
        self.assertAlmostEqual(math.hypot(raised['forward'], raised['right']), DRIVE_BREAKAWAY)
        self.assertAlmostEqual(raised['forward'], raised['right'])
        self.assertEqual((raised['turn'], raised['intake']), (.2, True))
        self.assertIs(breakaway(pad, [.6, 0.]), pad)
        stop = {**pad, 'forward': .05, 'right': 0.}
        self.assertIs(breakaway(stop, [0., 0.]), stop)
        self.assertIs(breakaway(stop, None), stop)
        full = {**pad, 'forward': .7, 'right': 0.}
        self.assertIs(breakaway(full, [0., 0.]), full)


class LiveRouteTest(TestCase):
    def test_a_position_lost_inside_the_hub_net_is_driven_out_of_before_anything_else(self):
        # 2026-12-16: two matches stood at midfield from AUTO to the end. Both cameras were inside a HUB's net there.
        ahead, behind = {'basis': [[0, 0, 1], [0, -1, 0], [1, 0, 0]]}, {'basis': [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]}
        still = {'controls': {'keys': [], 'turn': 0., 'reasons': [], 'gamepad': {'right': 0., 'forward': 0., 'turn': 0.,
                 'intake': False, 'score': False, 'outtake': False}, 'keyboard': {'keys': [], 'turn': 0.}}}
        for x, z, speed, camera, right in ((.4, .9, 0., ahead, 1), (.4, .1, -1.2, ahead, -1), (-.4, -.5, 0., behind, 1),
                                           (3.4, .1, 0., ahead, None), (.4, 2.4, 0., ahead, None)):
            with self.subTest(x=x, z=z, speed=speed):
                keyboard, clock = Keyboard(), [10.]
                with patch('frsim_match_drive.time.monotonic', side_effect=lambda: clock[0]):
                    drive = MatchDrive(keyboard, keyboard.window, 6., gamepad=Mock())
                    try:
                        drive.observe({'phase': 'auto', 'position_x_m': x, 'position_z_m': z, 'velocity_mps': [0., speed],
                                       'camera': camera}, still, clock[0])
                        rows = []
                        for frame in range(1, 14):
                            clock[0] = 10. + frame / 6
                            rows.append(drive.observe({'phase': 'auto', 'position_x_m': None}, None, clock[0]))
                    finally:
                        drive.close('end')
                leaving = [row for row in rows if row['reason'] == 'leaving_the_net']
                if right is None:
                    self.assertEqual(leaving, [])
                    continue
                self.assertGreaterEqual(len(leaving), 6)
                self.assertTrue(all(row['gamepad']['right'] * right > .5 for row in leaving))
                self.assertNotIn('camera_flip_for_tags', [event for row in leaving for event in row['events']])
                self.assertIn('camera_flip_for_tags', [event for row in rows for event in row['events']],
                              'then the camera search as before')

    def test_lost_pose_flips_the_camera_then_turns_to_find_tags(self):
        # Live, one match lost its pose at midfield in shift 3 and stood still for 55 s.
        for gamepad in (True, False):
            with self.subTest(gamepad=gamepad):
                keyboard = Keyboard()
                pad = Mock() if gamepad else None
                clock = [10.]
                with patch('frsim_match_drive.time.monotonic', side_effect=lambda: clock[0]):
                    drive = MatchDrive(keyboard, keyboard.window, 6., gamepad=pad)
                    try:
                        reasons, events = [], []
                        for frame in range(20):
                            clock[0] = 10. + frame / 6
                            out = drive.observe({'phase': 'shift3', 'position_x_m': None}, None, clock[0])
                            reasons.append(out['reason'])
                            events += out['events']
                        self.assertEqual(events.count('camera_flip_for_tags'), 2)
                        self.assertEqual(reasons[:15].count('searching_for_tags'), 0, 'waits for the camera flips first')
                        self.assertEqual(reasons[-1], 'searching_for_tags')
                        self.assertIn('turn_to_find_tags', events)
                        if gamepad:
                            turn = pad.apply.call_args.args[0]
                            self.assertEqual((turn['turn'], turn['forward'], turn['right']), (.5, 0., 0.))
                        else:
                            self.assertEqual(drive.keys(), ['j'])
                        back = drive.observe({'phase': 'shift3', 'position_x_m': -1.},
                                             {'controls': {'keys': [], 'turn': 0., 'reasons': [],
                                                           'gamepad': {'right': 0., 'forward': 0., 'turn': 0., 'intake': False,
                                                                       'score': False, 'outtake': False},
                                                           'keyboard': {'keys': [], 'turn': 0.}}}, clock[0])
                        self.assertIn('pose_reacquired', back['events'])
                    finally:
                        drive.close('end')

    def test_hud_gap_carries_the_clock_across_a_shift_boundary(self):
        match = load_match()
        hud = match.LiveHud(Mock())
        hud.phase, hud.teleop, hud.updated, hud.clock_at, hud.clock = 'shift2', True, 1., 1., 83
        hud.job = Future()
        pixels = bytes(3 * match.WIDTH * match.HEIGHT)
        with patch.object(match, 'badge_light', side_effect=lambda _hud, _x, _y, side: side == 'blue'):
            continuing = hud.observe(pixels, 3., False)
            crossed = hud.observe(pixels, 4.5, False)
            expired = hud.observe(pixels, 6.5, False)
        self.assertEqual((continuing['phase'], continuing['clock_s'], continuing['clock_source']), ('shift2', 81, 'tracked'))
        self.assertEqual((crossed['phase'], crossed['clock_s'], crossed['clock_source']), ('shift3', 80, 'tracked'))
        self.assertFalse(crossed['end_confirmed'])
        self.assertIsNone(expired['phase'])
        with patch.object(match, 'badge_light', return_value=None):
            self.assertIsNone(hud.observe(pixels, 3., False)['phase'])

    def test_hud_gap_carries_auto_and_end_game_but_not_past_auto(self):
        match = load_match()
        pixels = bytes(3 * match.WIDTH * match.HEIGHT)
        hud = match.LiveHud(Mock())
        hud.phase, hud.teleop, hud.updated, hud.clock_at, hud.clock = 'auto', False, 0., 0., 4
        hud.job = Future()
        with patch.object(match, 'badge_light', return_value=True):
            self.assertEqual(hud.observe(pixels, 2., False)['phase'], 'auto')
            self.assertIsNone(hud.observe(pixels, 3.6, False)['phase'])
            hud.phase, hud.teleop, hud.updated, hud.clock_at, hud.clock = 'shift4', True, 10., 10., 32
            self.assertEqual((hud.observe(pixels, 12.5, False)['phase'], hud.observe(pixels, 12.5, False)['clock_s']),
                             ('endgame', 30))
            self.assertIsNone(hud.observe(pixels, 12.5, True)['phase'])

    def test_end_game_carry_lasts_while_the_phase_label_still_reads(self):
        # FRSim's End Game clock is gold and unreadable. The carry used to lapse 5 s after its last change,
        # so every late read after that stopped the robot: 28% of End Game frames on 2026-12-09.
        match = load_match()
        pixels = bytes(3 * match.WIDTH * match.HEIGHT)
        hud = match.LiveHud(Mock())

        def capture(phase, clock, stamp):
            hud.job = Future()
            hud.job.set_result((phase, clock, {}))
            hud.job_time = stamp
            return hud.observe(pixels, stamp, False)

        def between(stamp):
            hud.job = Future()
            return hud.observe(pixels, stamp, False)

        with patch.object(match, 'badge_light', return_value=True):
            capture('shift2', 90, 40.)
            capture('shift4', 31, 100.)
            for stamp in (101.5, 104., 106.5, 109.):
                self.assertEqual(capture('endgame', None, stamp)['phase'], 'endgame')
            late = between(110.6)
            self.assertEqual((late['phase'], late['clock_source'], late['clock_s']), ('endgame', 'tracked', 21))
            self.assertIsNone(between(114.6)['phase'], 'no fresh read for 5.6 s: the carry lapses')

    def test_a_new_period_starts_with_the_clock_before_its_label_reads(self):
        # Live, the label of a new period read a median 0.7 s late, the carried clock only ~0.2 s.
        match = load_match()
        pixels = bytes(3 * match.WIDTH * match.HEIGHT)
        hud = match.LiveHud(Mock())

        def capture(phase, clock, stamp):
            hud.job = Future()
            hud.job.set_result((phase, clock, {}))
            hud.job_time = stamp
            return hud.observe(pixels, stamp, False)

        def between(stamp, ending=False):
            hud.job = Future()
            return hud.observe(pixels, stamp, ending)

        with patch.object(match, 'badge_light', return_value=True):
            capture('shift1', 106, 50.)
            self.assertEqual(between(50.9)['phase'], 'shift1')
            crossed = between(51.1)
            self.assertEqual((crossed['phase'], crossed['clock_s'], crossed['clock_source']), ('shift2', 105, 'predicted'))
            self.assertAlmostEqual(crossed['clock_age_s'], .1)
            self.assertEqual(between(51.1, ending=True)['phase'], 'shift1', 'nothing is predicted once the match ends')
            self.assertEqual(capture('shift2', 105, 51.3)['clock_source'], 'hud')

        # The transition starts 3 s after AUTO's clock reaches 0, before its label reads.
        hud = match.LiveHud(Mock())
        with patch.object(match, 'badge_light', return_value=True):
            capture('auto', 2, 100.)
            capture('auto_scoring', None, 102.4)
            self.assertEqual(between(103.5)['phase'], 'auto_scoring')
            started = between(105.2)
            self.assertEqual((started['phase'], started['clock_s'], started['clock_source']),
                             ('transition', 140, 'predicted'))
            self.assertAlmostEqual(started['clock_age_s'], .2)
            self.assertEqual(between(106.4)['clock_s'], 139)
            confirmed = capture('transition', 139, 106.6)
            self.assertEqual((confirmed['phase'], confirmed['clock_source']), ('transition', 'hud'))
        with patch.object(match, 'badge_light', return_value=None):
            hud = match.LiveHud(Mock())
            capture('auto', 2, 100.)
            capture('auto_scoring', None, 102.4)
            self.assertNotEqual(between(105.2)['phase'], 'transition', 'no lit badge: the HUD may be gone')

    def test_auto_starts_three_seconds_after_the_countdown_is_first_read(self):
        # Live, the trainer acted a mean 0.93 s into AUTO, waiting for its label. The countdown's clock reads
        # 20 throughout and both badges are lit, so its first read is the mark: AUTO has started 3 s after it.
        match = load_match()
        pixels = bytes(3 * match.WIDTH * match.HEIGHT)
        hud = match.LiveHud(Mock())

        def capture(phase, clock, stamp):
            hud.job = Future()
            hud.job.set_result((phase, clock, {}))
            hud.job_time = stamp
            return hud.observe(pixels, stamp, False)

        def between(stamp):
            hud.job = Future()
            return hud.observe(pixels, stamp, False)

        with patch.object(match, 'badge_light', return_value=True):
            capture('starting', 20, 10.)
            capture('starting', 20, 11.)
            capture('starting', 20, 12.6)
            self.assertEqual(between(12.9)['phase'], 'starting', 'not before 3 s after the first countdown read')
            started = between(13.2)
            self.assertEqual((started['phase'], started['clock_s'], started['clock_source']), ('auto', 20, 'predicted'))
            self.assertAlmostEqual(started['clock_age_s'], .2)
            self.assertEqual(between(14.3)['clock_s'], 19)
            self.assertEqual([hud.coming_start(t) for t in (10.5, 11.5, 12.9, 16.)], [None, 'auto', 'auto', None],
                             'the first move is held through the countdown, not for ever')
            confirmed = capture('auto', 19, 14.4)
            self.assertEqual((confirmed['phase'], confirmed['clock_source']), ('auto', 'hud'))

            # AUTO's end is known from the seconds read soonest after they showed: 33.2, though one read says 33.8, and one,
            # misread, 32.
            for clock, stamp in ((18, 15.1), (17, 16.8), (16, 16.), (1, 32.2), (0, 33.1)):
                capture('auto', clock, stamp)
            self.assertAlmostEqual(hud.auto_end, 33.1)
            self.assertEqual([hud.coming_start(t) for t in (33.5, 34.5, 36.5)], [None, 'transition', 'transition'])

            # A HUD that stops reading isn't carried into AUTO.
            hud = match.LiveHud(Mock())
            capture('starting', 20, 10.)
            self.assertNotEqual(between(13.2)['phase'], 'auto', 'no fresh countdown read')
        with patch.object(match, 'badge_light', return_value=None):
            hud = match.LiveHud(Mock())
            capture('starting', 20, 10.)
            capture('starting', 20, 12.6)
            self.assertEqual(between(13.2)['phase'], 'starting', 'no lit badge: the HUD may be gone')

    def test_score_reads_alternate_with_clock_reads(self):
        match = load_match()
        pool = Mock()
        hud = match.LiveHud(pool)
        pixels = bytes(3 * match.WIDTH * match.HEIGHT)
        with patch.object(match, 'badge_light', return_value=True):
            for stamp in (0., .3, .6, .9, 1.2, 1.5):
                hud.observe(pixels, stamp, False)
                done = Future()
                done.set_result((None, None, {'blue': 5, 'red': 0}) if hud.job_scores_only else ('shift2', 90, {}))
                hud.job = done
        kinds = [call.args[0].__name__ for call in pool.submit.call_args_list]
        self.assertEqual(kinds, ['read_board', 'read_scores_only', 'read_board', 'read_board', 'read_board',
                                 'read_scores_only'])
        self.assertEqual(hud.prior_scores['blue'][0], 5)
        self.assertEqual(hud.phase, 'shift2')

    def test_after_the_match_every_read_is_a_score_read(self):
        match = load_match()
        pool = Mock()
        hud = match.LiveHud(pool)
        hud.phase, hud.teleop = 'endgame', True
        pixels = bytes(3 * match.WIDTH * match.HEIGHT)
        with patch.object(match, 'badge_light', return_value=True):
            for stamp in (100., 100.3, 100.6, 100.9):
                hud.observe(pixels, stamp, True)
                done = Future()
                done.set_result((None, None, {'blue': 612, 'red': 0}))
                hud.job = done
        kinds = [call.args[0].__name__ for call in pool.submit.call_args_list]
        self.assertEqual(kinds, ['read_scores_only'] * 4)
        self.assertEqual(hud.confirmed['blue'], 612)
        self.assertGreaterEqual(hud.score_time['blue'], 100.)

    def test_setup_wait_leaves_the_full_match_and_score_readback_time(self):
        match = load_match()
        args = SimpleNamespace(screen=(0, 0, 2560, 1384), fps=6., seconds=165., solo_feed=True,
                               window_title='Rebuilt Sim', drive_frame='camera')
        policy = SimpleNamespace(expert_route=None, adaptive_cycles=False, metadata={'checkpoint': 'test'})
        timestamps = [0., 22., 164., 178., 184., 188.3]
        states = [('starting', 3), ('auto', 20), ('endgame', 19), ('endgame', 5), ('final_scoring', 0), ('final_scoring', 0)]
        hud = Mock(confirmed={}, score_time={}, phase='final_scoring')
        hud.observe.side_effect = [{'phase': phase, 'clock_s': clock, 'end_confirmed': phase == 'final_scoring',
                                    'scores': {'blue': None}, 'hub_lights': {'blue': None}}
                                   for phase, clock in states]
        vision = Mock()
        vision.observe.return_value = {'position_x_m': None, 'position_z_m': None, 'hopper_fill': None,
                                       'inside_blue_zone': None, 'velocity_mps': None}
        driver = Mock(abort_reason=None, keys=Mock(return_value=[]))
        driver.observe.return_value = {'source': 'guard', 'events': []}
        log = Mock()
        with patch.object(match, 'LiveHud', return_value=hud), patch.object(match, 'LiveVision', return_value=vision), \
                patch.object(match, 'MatchDrive', return_value=driver), \
                patch.object(match, 'screen_images', return_value=iter((time, Mock()) for time in timestamps)):
            result, _ = match.run_match(args, Mock(foreground=Mock(return_value=Keyboard.window),
                                                   key_down=Mock(return_value=False)), policy, log, window=Keyboard.window)
        self.assertEqual(result['reason'], 'match_end')
        self.assertEqual([call.args[0]['clock_s'] for call in driver.observe.call_args_list], [20, 19, 5])

    def test_repeated_bad_final_hud_read_does_not_replace_recent_score(self):
        match = load_match()
        hud = match.LiveHud(Mock())
        pixels = bytes(3 * match.WIDTH * match.HEIGHT)

        def capture(points, stamp, ending=False):
            hud.job = Future()
            hud.job.set_result(('final_scoring' if ending else 'endgame', 0, {'blue': points}))
            hud.job_time = stamp
            return hud.observe(pixels, stamp, ending)['scores']['blue']

        self.assertIsNone(capture(534, 1.0))
        self.assertEqual(capture(534, 1.7), 534)
        self.assertEqual(capture(3023, 2.0, True), 534)
        self.assertEqual(capture(3023, 2.7, True), 534)
        self.assertEqual(capture(539, 3.2, True), 534)
        self.assertEqual(capture(539, 3.9, True), 539)

    def test_implausible_hud_clock_and_unreadable_endgame_keep_phase_time(self):
        match = load_match()
        hud = match.LiveHud(Mock())
        pixels = bytes(3 * match.WIDTH * match.HEIGHT)

        def capture(phase, clock, stamp):
            hud.job = Future()
            hud.job.set_result((phase, clock, {}))
            hud.job_time = stamp
            return hud.observe(pixels, stamp, False)

        self.assertEqual(capture('auto', 20, 0)['clock_s'], 20)
        self.assertEqual(capture('auto', 3619, 1)['clock_s'], 19)
        self.assertEqual(capture('auto', None, 2.4)['clock_s'], 18)
        self.assertEqual(capture('shift4', 32, 131)['clock_s'], 32)
        self.assertEqual(capture('endgame', None, 133)['clock_s'], 30)
        later = capture('endgame', None, 138.25)
        self.assertEqual(later['clock_s'], 25)
        self.assertEqual(later['clock_age_s'], .25)
        self.assertFalse(capture('endgame', None, 164)['end_confirmed'])

    def test_live_match_stops_before_applying_input_at_the_opposite_trench(self):
        match = load_match()
        window = (10, 'Rebuilt Sim test')
        args = SimpleNamespace(screen=(0, 0, 2560, 1384), fps=6., seconds=240., solo_feed=True,
                               window_title='Rebuilt Sim', drive_frame='camera')
        hud = Mock(confirmed={}, score_time={}, phase='auto')
        hud.observe.return_value = {'phase': 'auto', 'clock_s': 20, 'end_confirmed': False}
        vision = Mock()
        vision.observe.return_value = {'position_x_m': -3.512, 'position_z_m': -3.5,
                                       'yaw_rad': None, 'camera': None, 'scores': {'blue': 0, 'red': 0}}
        policy = Mock(expert_route=match.ROOT / 'tools/nn/frsim-4414-800-route.json',
                      metadata={'checkpoint': 'test', 'expert_route_start': {'x': -3.74, 'z': 3.413}})
        policy.decide.return_value = {'controls': {'reasons': ['expert_start_mismatch']}}
        log = Mock()
        with patch.object(match, 'LiveHud', return_value=hud), patch.object(match, 'LiveVision', return_value=vision), \
                patch.object(match, 'MatchDrive') as drive, \
                patch.object(match, 'screen_images', return_value=iter([(1., Mock())])):
            outcome, _ = match.run_match(args, Mock(foreground=Mock(return_value=window),
                                                    key_down=Mock(return_value=False)), policy, log, window=window)
        self.assertEqual(outcome['reason'], 'expert_start_mismatch')
        self.assertIn('Right Trench', outcome['detail'])
        drive.return_value.observe.assert_not_called()
        drive.return_value.close.assert_called_once_with('expert_start_mismatch')

    def test_windows_driver_forwards_the_selected_route_to_the_policy(self):
        directory = Path(__file__).resolve().parent
        match = load_match()
        path = directory / 'frsim-4414-755-route.json'
        route = json.loads(path.read_text())

        def observation(t, phase, clock, fill):
            x, z, yaw = route['pose_x_z_yaw'][t * route['samples_per_second']]
            return {'phase': phase, 'clock_s': clock, 'capture_s': t, 'hopper_fill': fill,
                    'position_x_m': x, 'position_z_m': z, 'yaw_rad': yaw, 'velocity_mps': [0, 0],
                    'omega_rad_s': 0, 'inside_blue_zone': True, 'hub_lights': {'blue': True, 'red': False},
                    'scores': {'blue': 0, 'red': 0}, 'fuel': [], 'drive_frame': 'robot'}

        with match.LivePolicy(match.CHECKPOINT, match.TRANSFER, solo_feed=True,
                              gamepad=object(), expert_route=path) as policy:
            self.assertEqual(policy.metadata['expert_route'], {'path': str(path)})
            policy.decide(observation(0, 'auto', 20, .08))
            controls = policy.decide(observation(121, 'shift4', 42, .52))['controls']
        self.assertTrue(controls['gamepad']['intake'])
        self.assertFalse(controls['gamepad']['score'])

    def test_the_route_controller_drives_through_a_short_position_dropout(self):
        directory = Path(__file__).resolve().parent
        match = load_match()
        path = directory / 'frsim-4414-live-route.json'
        camera = {'center': [-4.2, 2.5, -1.2], 'basis': [[0, 0, -1], [.48, -.87, 0], [.87, .48, 0]],
                  'focal': 553.6, 'optical_center': [639.5, 375.5], 'size': [1280, 692], 'mask': [537, 322, 681, 467]}

        def observation(t, located):
            return {'phase': 'auto', 'clock_s': 17, 'clock_age_s': 0, 'capture_s': t, 'hopper_fill': .5,
                    'position_x_m': -.4 if located else None, 'position_z_m': -1.2 if located else None,
                    'position_source': 'field_tags' if located else 'unknown',
                    'yaw_rad': -.8, 'omega_rad_s': 0, 'velocity_mps': [0, 3.0] if located else None,
                    'inside_blue_zone': False if located else None, 'hub_lights': {'blue': True, 'red': True},
                    'scores': {'blue': 0, 'red': 0}, 'fuel': [], 'camera': camera if located else None,
                    'drive_frame': 'camera'}

        params = {'full_return': True, 'pose_bridge_s': .6}
        with match.LivePolicy(match.CHECKPOINT, match.TRANSFER, solo_feed=True, gamepad=object(),
                              expert_route=path, params=params) as policy:
            self.assertTrue(policy.bridges_pose)
            policy.decide(observation(3.0, True))
            bridged = policy.decide(observation(3.3, False))
            self.assertNotIn('no_pose', bridged)
            self.assertAlmostEqual(bridged['bridged']['x'], -.4, places=3)
            self.assertAlmostEqual(bridged['bridged']['z'], -.3, places=3)
            self.assertIn('gamepad', bridged['controls'])
            self.assertEqual(policy.decide(observation(3.7, False)), {'no_pose': True})
        with match.LivePolicy(match.CHECKPOINT, match.TRANSFER, solo_feed=True, gamepad=object(),
                              expert_route=path, params={'full_return': True}) as policy:
            self.assertFalse(policy.bridges_pose)

    def test_windows_driver_can_pick_fuel_with_an_adaptive_gamepad_and_no_route(self):
        match = load_match()
        observation = {'phase': 'endgame', 'clock_s': 5, 'capture_s': 158, 'hopper_fill': 0.,
                       'position_x_m': -5.166, 'position_z_m': 1.531, 'yaw_rad': 0.,
                       'velocity_mps': [0, 0], 'omega_rad_s': 0, 'inside_blue_zone': True,
                       'hub_lights': {'blue': True, 'red': True}, 'scores': {'blue': 549, 'red': 0},
                       'fuel': [[-5.08 - i * .14, .54 - i * .11] for i in range(5)], 'drive_frame': 'robot'}
        with match.LivePolicy(match.CHECKPOINT, match.TRANSFER, solo_feed=True,
                              gamepad=object(), adaptive_cycles=True) as policy:
            self.assertTrue(policy.metadata['adaptive_cycles'])
            self.assertIsNone(policy.metadata['expert_route'])
            controls = policy.decide(observation)['controls']
        self.assertEqual(controls['solo_plan']['kind'], 'sweep_home_fuel')
        self.assertTrue(controls['gamepad']['intake'])
        self.assertTrue(controls['gamepad']['score'])
        self.assertGreater(abs(controls['gamepad']['right']), .18)

    def test_replay_trained_policy_starts_from_a_partial_hud_with_keyboard(self):
        match = load_match()
        observation = {'phase': 'auto', 'clock_s': None, 'capture_s': 3.2, 'hopper_fill': None,
                       'position_x_m': -3.863, 'position_z_m': -3.3955, 'yaw_rad': 0.,
                       'velocity_mps': [0, 0], 'position_source': 'field_tags',
                       'inside_blue_zone': False, 'hub_lights': {'blue': None, 'red': None},
                       'scores': {'blue': None, 'red': None}, 'fuel': [], 'drive_frame': 'robot'}
        with match.LivePolicy(match.CHECKPOINT, match.TEACHER, solo_feed=True, adaptive_cycles=True) as policy:
            self.assertTrue(policy.metadata['transfer']['replay_teacher'])
            decision = policy.decide(observation)
        keyboard = Keyboard()
        drive = MatchDrive(keyboard, keyboard.window, 6.)
        try:
            output = drive.observe(observation, decision, time.monotonic())
            self.assertIn('w', output['keyboard'])
            self.assertEqual(decision['controls']['solo_plan']['kind'], 'clear_starting_trench')
        finally:
            drive.close('end')
        self.assertEqual(drive.keys(), [])


if __name__ == '__main__':
    main()
