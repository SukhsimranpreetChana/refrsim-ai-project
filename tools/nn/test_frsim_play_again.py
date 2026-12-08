from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest import TestCase, main, skipIf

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
        frame = Image.new('RGB', CAPTURE_SIZE)
        pressed = []
        for misses in range(4):
            stopped, found = match.play_again(args, keyboard, window, frame, log, 5. + misses, misses, pad)
            self.assertIsNone(stopped)
            self.assertFalse(found)
            pressed.append(log.rows[-1][1]['pressed'])
        self.assertEqual(pressed, [[], ['pad_a'], ['pad_a', 'enter'], ['pad_a']])
        self.assertEqual(keyboard.events, [((0x0D,), False), ((0x0D,), True)])
        self.assertIn('frame_jpeg', log.rows[0][1], 'the first miss keeps a picture of the screen')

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


class Mapping(TestCase):
    def test_frame_points_map_back_to_the_capture_rectangle(self):
        self.assertEqual(frame_to_screen((0, 0), (100, 50, 1280, 692)), (100, 50))
        self.assertEqual(frame_to_screen(CAPTURE_SIZE, (100, 50, 1280, 692)), (1380, 742))


if __name__ == '__main__':
    main()
