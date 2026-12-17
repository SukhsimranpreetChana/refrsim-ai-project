from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest import TestCase, main, skipIf
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from frsim_capture import CAPTURE_SIZE  # noqa: E402
from frsim_hud import tesseract_executable  # noqa: E402
from frsim_play_again import find_play_again, frame_to_screen  # noqa: E402
from frsim_space_test import KEY_UP, WindowsKeyboard  # noqa: E402

FONTS = [Path(r'C:\Windows\Fonts\bahnschrift.ttf'), Path(r'C:\Windows\Fonts\arialbd.ttf')]


def results_screen(label_at, *, label='PLAY AGAIN', dark_text=False, font_path=None):
    """A results-like frame: dark page, a row of buttons, the banner below."""
    frame = Image.new('RGB', CAPTURE_SIZE, (8, 22, 28))
    draw = ImageDraw.Draw(frame)
    font = ImageFont.truetype(str(font_path), 34)
    x, y = label_at
    buttons = [('MAIN MENU', x - 900), ('BACK TO SINGLEPLAYER', x - 620), ('WATCH', x - 240), (label, x)]
    for text, left in buttons:
        primary = text == label
        fill = (238, 236, 228) if primary and dark_text else (30, 44, 52)
        ink = (10, 20, 26) if primary and dark_text else (238, 236, 228)
        width = draw.textlength(text, font=font)
        draw.rounded_rectangle((left - 30, y - 34, left + width + 30, y + 34), 10, fill=fill)
        draw.text((left, y), text, font=font, fill=ink, anchor='lm')
    draw.rectangle((700, 420, 1860, 760), fill=(60, 130, 246))
    centre = (x + draw.textlength(label, font=font) / 2, y)
    return frame, centre


@skipIf(tesseract_executable() is None, 'Tesseract is not installed')
class PlayAgain(TestCase):
    def test_finds_the_button_in_either_style(self):
        for font in [f for f in FONTS if f.exists()]:
            for dark_text in (False, True):
                frame, centre = results_screen((1500, 150), dark_text=dark_text, font_path=font)
                spot = find_play_again(frame)
                self.assertIsNotNone(spot, f'{font.name} dark_text={dark_text}')
                self.assertLess(abs(spot[0] - centre[0]), 40)
                self.assertLess(abs(spot[1] - centre[1]), 25)

    def test_finds_the_menu_below_the_results_panel(self):
        # Live, the results panel fills the top of the screen and the menu sits underneath it.
        font = next(f for f in FONTS if f.exists())
        frame, centre = results_screen((1500, 1300), font_path=font)
        started = time.monotonic()
        spot = find_play_again(frame)
        self.assertIsNotNone(spot)
        self.assertLess(abs(spot[1] - centre[1]), 25)
        self.assertLess(time.monotonic() - started, 8., 'a search must fit between restart attempts')

    def test_does_not_click_while_the_score_is_counting(self):
        font = next(f for f in FONTS if f.exists())
        frame, _ = results_screen((1500, 150), label='COUNTING', font_path=font)
        self.assertIsNone(find_play_again(frame))


def load_match():
    spec = spec_from_file_location('frsim_match', Path(__file__).with_name('frsim-match.py'))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeKeyboard:
    def __init__(self, window):
        self.window, self.events = window, []

    def foreground(self):
        return self.window

    def key_down(self, key):
        return False

    def key_events(self, keys, flags):
        self.events.append((tuple(keys), bool(flags & KEY_UP)))


class FakePad:
    def __init__(self):
        self.presses = 0

    def press_a(self):
        self.presses += 1


class FakeLog:
    def __init__(self):
        self.rows = []

    def emit(self, kind, **row):
        self.rows.append((kind, row))


class Fallbacks(TestCase):
    """When OCR cannot see the button, the menu's own controls restart the match."""

    def test_pad_a_then_enter_without_ocr(self):
        match = load_match()
        match.find_play_again = lambda frame: None
        window = (1, 'Rebuilt Sim - Google Chrome')
        keyboard, pad, log = FakeKeyboard(window), FakePad(), FakeLog()
        args = SimpleNamespace(window_title='Rebuilt Sim', screen=(0, 0, 2560, 1384))
        pressed = []
        for misses in range(4):
            picture = 'jpeg' if misses in (0, 3) else None
            stopped, found = match.play_again(args, keyboard, window, None, log, 5. + misses, misses, pad, picture)
            self.assertIsNone(stopped)
            self.assertFalse(found)
            pressed.append(log.rows[-1][1]['pressed'])
        self.assertEqual(pressed, [[], ['pad_a'], ['pad_a', 'enter'], ['pad_a']])
        self.assertEqual(keyboard.events, [((0x0D,), False), ((0x0D,), True)])
        self.assertEqual(log.rows[0][1]['frame_jpeg'], 'jpeg', 'the first miss keeps a picture of the screen')

    def test_enter_is_named_in_the_input_log(self):
        # Pressing Enter used to crash the trainer: the input log had no name for it.
        class User32:
            def MapVirtualKeyW(self, key, kind):
                return 28

            def SendInput(self, count, events, size):
                return count

        events = []
        keyboard = WindowsKeyboard(on_event=lambda keys, down: events.append((keys, down)))
        keyboard.user32 = User32()
        keyboard.key_events((0x0D,), 0)
        keyboard.key_events((0x0D,), KEY_UP)
        self.assertEqual(events, [(['enter'], True), (['enter'], False)])


class FakeMenu:
    """A MenuSearch whose search finishes by the next frame."""

    def __init__(self, spot):
        self.spot, self.starts, self.pending = spot, [], None

    def busy(self):
        return self.pending is not None

    def start(self, frame, timestamp, picture=False):
        self.starts.append(timestamp)
        self.pending = (timestamp, self.spot, 'jpeg' if picture else None)

    def take(self):
        found, self.pending = self.pending, None
        return found

    def discard(self):
        self.pending = None

    def close(self):
        pass


def drive_frames(match, frames, menu, coming=None, move=None, losing_focus=()):
    """Run run_match over (capture time, HUD phase, clock) frames with the robot located on its start. coming: the period each
    HUD phase counts down to; move: what the controller answers; losing_focus: the drivers, of those made, whose lease dies."""
    window = (1, 'Rebuilt Sim - Google Chrome')
    keyboard, pad, log = FakeKeyboard(window), FakePad(), FakeLog()
    args = SimpleNamespace(screen=(0, 0, 2560, 1384), fps=6., seconds=165., solo_feed=True, window_title='Rebuilt Sim',
                           drive_frame='camera', restart_key='r', breakdown_key='b')
    policy = SimpleNamespace(expert_route=None, adaptive_cycles=False, metadata={'checkpoint': 'test'}, gamepad=pad,
                             decide=Mock(return_value=move))
    if coming:
        policy.metadata['params'] = {'hold_starts': True, 'learned_driver': True}
    hud = Mock(confirmed={}, score_time={}, phase=None, match_seen_at=float('-inf'))
    states = iter(frames)

    def observe(_pixels, timestamp, _ending):
        _, phase, clock = next(states)
        shown['phase'] = phase
        if phase in match.MATCH_PHASES:
            hud.match_seen_at = timestamp
        return {'phase': phase, 'clock_s': clock, 'end_confirmed': False, 'scores': {'blue': None},
                'hub_lights': {'blue': None}}

    hud.observe.side_effect = observe
    shown = {}
    hud.coming_start.side_effect = lambda _: (coming or {}).get(shown.get('phase'))
    vision = Mock()
    vision.observe.return_value = {'position_x_m': -6.4, 'position_z_m': 1.5, 'yaw_rad': 0., 'camera': None,
                                   'hopper_fill': None, 'inside_blue_zone': True, 'velocity_mps': None}
    drivers = [Mock(abort_reason='focus_lost' if k in losing_focus else None, keys=Mock(return_value=[]),
                    turn_seconds=Mock(return_value=None), last_turn=0.) for k in range(3)]
    for driver in drivers:
        driver.observe.return_value = {'source': 'guard', 'events': []}
    driver = drivers[len(losing_focus)]
    frame = Image.new('RGB', CAPTURE_SIZE)
    with patch.object(match, 'LiveHud', return_value=hud), patch.object(match, 'LiveVision', return_value=vision), \
            patch.object(match, 'MatchDrive', side_effect=drivers), patch.object(match, 'MenuSearch', return_value=menu), \
            patch.object(match, 'MatchMetrics', return_value=Mock()), patch.object(match, 'click_screen') as click, \
            patch.object(match, 'screen_images', return_value=iter((time, frame) for time, _, _ in frames)):
        result, _ = match.run_match(args, keyboard, policy, log, window=window, fresh=True)
    return SimpleNamespace(result=result, keyboard=keyboard, pad=pad, log=log, driver=driver, click=click, policy=policy)


class Restart(TestCase):
    """After Play again, the trainer must notice the new match and drive it."""

    def test_the_search_runs_beside_the_capture_loop(self):
        # Run inline, a ~3 s whole-frame search left every HUD read stale, so a restarted
        # match never looked started and the robot stood still.
        match = load_match()
        gate = threading.Event()
        match.find_play_again = lambda frame: gate.wait(5) and (100., 200.)
        menu = match.MenuSearch()
        started = time.monotonic()
        menu.start(Image.new('RGB', (64, 64)), 7.5)
        self.assertLess(time.monotonic() - started, .5)
        self.assertTrue(menu.busy())
        self.assertIsNone(menu.take())
        gate.set()
        menu.job.result(timeout=5)
        self.assertEqual(menu.take(), (7.5, (100., 200.), None))
        self.assertFalse(menu.busy())
        menu.close()

    def test_a_restarted_match_is_driven(self):
        match = load_match()
        menu = FakeMenu((1850., 1346.))
        frames = [(0., None, None), (5.5, None, None), (6., None, None), (7., 'starting', 3), (9., 'starting', 1),
                  (10., 'auto', 20), (10.5, 'auto', 19), (11., 'auto', 19), (13., None, None), (16., None, None)]
        run = drive_frames(match, frames, menu)
        self.assertEqual(run.click.call_count, 1)
        self.assertEqual(menu.starts, [5.5], 'no search once the countdown shows')
        self.assertEqual((run.pad.presses, run.keyboard.events), (0, []), 'no menu buttons during the match')
        self.assertEqual(run.result['start_pose']['capture_s'], 10.)
        self.assertEqual([call.args[0]['clock_s'] for call in run.driver.observe.call_args_list][:3], [20, 19, 19])

    def test_the_first_move_is_held_through_the_countdown_and_the_pause_after_auto(self):
        match = load_match()
        frames = [(0., None, None), (5.5, None, None), (6., None, None), (7., 'starting', 3), (8.5, 'starting', 2), (9.5, 'starting', 1),
                  (10., 'auto', 20), (10.5, 'auto', 19), (30.5, 'auto_scoring', 0), (31.5, 'auto_scoring', 0), (33.1, 'transition', 140)]
        move = {'controls': {'reasons': ['driver'], 'keys': ['analog'], 'turn': 0, 'executed': {'shoot': False, 'pass': False},
                             'solo_plan': {'kind': 'driver'}, 'gamepad': {'forward': 1., 'right': 0., 'turn': 0.}}}
        run = drive_frames(match, frames, FakeMenu((1850., 1346.)), {'starting': 'auto', 'auto_scoring': 'transition'}, move)
        asked = [call.args[0] for call in run.policy.decide.call_args_list]
        self.assertEqual([(row['phase'], row['clock_s'], bool(row.get('hold_start'))) for row in asked],
                         [('auto', 20, True)] * 3 + [('auto', 20, False), ('auto', 19, False)]
                         + [('transition', 140, True)] * 2 + [('transition', 140, False)])
        self.assertTrue(all(call.args[1] is move for call in run.driver.observe.call_args_list), 'and sent every time')
        self.assertEqual(run.driver.observe.call_count, 8)
        self.assertEqual(len([1 for kind, _ in run.log.rows if kind == 'held_start']), 1)
        self.assertEqual(run.result['start_pose']['capture_s'], 10., 'the match still starts when AUTO does')
        self.assertEqual(run.result['model_frames'], 3, 'a held move is not a decision')

    def test_a_moment_out_of_focus_in_the_countdown_costs_only_the_held_move(self):
        match = load_match()
        frames = [(0., None, None), (5.5, None, None), (7., 'starting', 3), (8.5, 'starting', 2), (9.5, 'starting', 1),
                  (10., 'auto', 20), (10.5, 'auto', 19), (11., 'auto', 19)]
        move = {'controls': {'reasons': ['driver'], 'keys': ['analog'], 'turn': 0, 'executed': {'shoot': False, 'pass': False},
                             'solo_plan': {'kind': 'driver'}, 'gamepad': {'forward': 1., 'right': 0., 'turn': 0.}}}
        run = drive_frames(match, frames, FakeMenu((1850., 1346.)), {'starting': 'auto'}, move, losing_focus=(0,))
        self.assertNotEqual(run.result['reason'], 'focus_lost')
        self.assertEqual(run.result['model_frames'], 3, 'the match is driven by a new driver')
        self.assertGreaterEqual(run.driver.observe.call_count, 3)

    def test_a_missed_start_restarts_at_once(self):
        match = load_match()
        menu = FakeMenu(None)
        frames = [(0., None, None), (4., 'auto', 12), (4.5, 'auto', 12), (5., 'starting', 3),
                  (8., 'auto', 20), (8.5, 'auto', 19)]
        run = drive_frames(match, frames, menu)
        missed = [row for kind, row in run.log.rows if kind == 'restart_missed_start']
        self.assertEqual(len(missed), 1)
        self.assertEqual((missed[0]['phase'], missed[0]['clock_s']), ('auto', 12))
        self.assertEqual(run.keyboard.events, [((ord('R'),), False), ((ord('R'),), True)])
        self.assertEqual(run.result['start_pose']['capture_s'], 8.)
        self.assertEqual(menu.starts, [])

    def test_a_late_start_is_restarted_only_twice(self):
        match = load_match()
        frames = [(0., None, None)] + [(4. + 4 * n, 'auto', 10) for n in range(4)]
        run = drive_frames(match, frames, FakeMenu(None))
        self.assertEqual(len([1 for kind, _ in run.log.rows if kind == 'restart_missed_start']), 2)
        self.assertEqual(run.driver.observe.call_count, 0, 'a late match is not scored as a fresh one')


class Mapping(TestCase):
    def test_frame_points_map_back_to_the_capture_rectangle(self):
        self.assertEqual(frame_to_screen((0, 0), (100, 50, 1280, 692)), (100, 50))
        self.assertEqual(frame_to_screen(CAPTURE_SIZE, (100, 50, 1280, 692)), (1380, 742))


if __name__ == '__main__':
    main()
