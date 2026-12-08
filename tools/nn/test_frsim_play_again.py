from pathlib import Path
import sys
from unittest import TestCase, main, skipIf

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from frsim_capture import CAPTURE_SIZE  # noqa: E402
from frsim_hud import tesseract_executable  # noqa: E402
from frsim_play_again import find_play_again, frame_to_screen  # noqa: E402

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

    def test_does_not_click_while_the_score_is_counting(self):
        font = next(f for f in FONTS if f.exists())
        frame, _ = results_screen((1500, 150), label='COUNTING', font_path=font)
        self.assertIsNone(find_play_again(frame))


class Mapping(TestCase):
    def test_frame_points_map_back_to_the_capture_rectangle(self):
        self.assertEqual(frame_to_screen((0, 0), (100, 50, 1280, 692)), (100, 50))
        self.assertEqual(frame_to_screen(CAPTURE_SIZE, (100, 50, 1280, 692)), (1380, 742))


if __name__ == '__main__':
    main()
