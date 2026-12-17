from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from unittest import TestCase, main


sys.path.insert(0, str(Path(__file__).parent))
from frsim_hud import HEIGHT, WIDTH  # noqa: E402


def load_match():
    spec = spec_from_file_location('frsim_match', Path(__file__).with_name('frsim-match.py'))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ScriptedJob:
    def __init__(self, result):
        self.value = result

    def done(self):
        return True

    def result(self):
        return self.value


class ScriptedPool:
    """Hands LiveHud one scripted OCR result per read, in order."""

    def __init__(self, reads):
        self.reads = list(reads)

    def submit(self, *args):
        return ScriptedJob(self.reads.pop(0) if self.reads else (None, None, {}))


def confirmed_scores(match, reads, start=0.):
    hud = match.LiveHud(ScriptedPool(reads))
    image = bytes(WIDTH * HEIGHT * 3)
    seen = []
    for step in range(len(reads) + 1):
        row = hud.observe(image, start + .3 * step, ending=False)
        seen.append(row['scores']['blue'])
    return seen


class HudScore(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.match = load_match()

    def test_a_misread_at_the_start_of_auto_never_sticks(self):
        # The trainer saw 2921 read twice at clock 20; it then froze the score for the whole match.
        reads = [('auto', 20, {'blue': 2921, 'red': 0}), ('auto', 20, {'blue': 2921, 'red': 0}),
                 ('auto', 19, {'blue': 0, 'red': 0}), ('auto', 19, {'blue': 0, 'red': 0}),
                 ('auto', 18, {'blue': 4, 'red': 0}), ('auto', 18, {'blue': 4, 'red': 0})]
        seen = confirmed_scores(self.match, reads)
        self.assertNotIn(2921, seen)
        self.assertEqual(seen[-1], 4)

    def test_the_menu_before_a_match_is_not_a_score(self):
        # 2026-12-16: the Winter Pass level sits where the HUD's score goes, and read as 32 until AUTO passed it.
        reads = [(None, None, {'blue': 32}), (None, None, {'blue': 32}), ('starting', 20, {'blue': 32, 'red': 0}),
                 ('starting', 20, {'blue': 32, 'red': 0}), ('auto', 20, {'blue': 0, 'red': 0}), ('auto', 19, {'blue': 0, 'red': 0}),
                 ('auto', 18, {'blue': 6, 'red': 0}), ('auto', 18, {'blue': 6, 'red': 0})]
        seen = confirmed_scores(self.match, reads)
        self.assertNotIn(32, seen)
        self.assertEqual(seen[-1], 6)

    def test_a_stuck_misread_gives_way_to_real_readings(self):
        hud = self.match.LiveHud(ScriptedPool([]))
        hud.confirmed, hud.score_time = {'blue': 2921}, {'blue': 0.}
        hud.pool = ScriptedPool([('shift2', 95, {'blue': 310, 'red': 0}), ('shift2', 95, {'blue': 310, 'red': 0})])
        hud.teleop, hud.phase, hud.clock = True, 'shift2', 95
        hud.clock_at = hud.updated = hud.job_time = 9.9
        image = bytes(WIDTH * HEIGHT * 3)
        rows = [hud.observe(image, 10 + .3 * step, ending=False) for step in range(5)]
        self.assertEqual(rows[-1]['scores']['blue'], 310)

    def test_dim_digits_get_a_lower_threshold(self):
        # While a side's HUB is dark its score drops to a brightness of about 78 on 33-56. 165 read none of them.
        from frsim_hud import HEIGHT, SCORE_BOXES, WIDTH, score_threshold
        left, top, right, bottom = SCORE_BOXES['blue']
        def panel(digits, behind):
            frame = bytearray(bytes(behind) * (WIDTH * HEIGHT))
            for row in range(top + 15, bottom - 15):
                for column in range(left + 20, left + 60):
                    frame[(row * WIDTH + column) * 3:(row * WIDTH + column) * 3 + 3] = bytes(digits)
            return bytes(frame)
        self.assertEqual(score_threshold(panel((250, 250, 250), (65, 133, 246)), SCORE_BOXES['blue']), 165)
        dim = score_threshold(panel((80, 78, 84), (33, 53, 76)), SCORE_BOXES['blue'])
        self.assertTrue(54 < dim < 78, dim)

    def test_real_scores_still_count_up(self):
        reads = [('shift2', 100, {'blue': 300, 'red': 0}), ('shift2', 100, {'blue': 300, 'red': 0}),
                 ('shift2', 99, {'blue': 310, 'red': 0}), ('shift2', 99, {'blue': 310, 'red': 0})]
        seen = confirmed_scores(self.match, reads)
        self.assertEqual(seen[-1], 310)

    def test_a_menu_number_within_reach_is_not_the_final_score(self):
        # A full volley into the buzzer still adds up to 65, but by 1.4 s after it what shows may be a menu's number.
        def final(after, end=660):
            reads = [('endgame', clock, {'blue': end, 'red': 0}) for clock in (1, 1, 0)] + [
                (None, None, {'blue': points, 'red': 0}) for points in after]
            hud = self.match.LiveHud(ScriptedPool(reads))
            image = bytes(WIDTH * HEIGHT * 3)
            for step in range(len(reads) + 1):
                seen = hud.observe(image, 100 + .3 * step, ending=step >= 3)['scores']['blue']
            return seen
        self.assertEqual(final([660] * 6 + [716] * 5), 660)
        self.assertEqual(final([690, 690, 715, 715, 718, 725, 725, 725]), 725, 'the last shots still count')

    def test_after_the_buzzer_only_late_fuel_counts(self):
        # Dec 10: once the HUD went, its OCR read a steady 713-720 whatever the match scored, and that
        # became the final score (579 -> 713 in one match). FUEL still in the air may add a little.
        reads = [('endgame', 1, {'blue': 650, 'red': 0}), ('endgame', 1, {'blue': 650, 'red': 0}),
                 ('endgame', 0, {'blue': 650, 'red': 0}), (None, None, {'blue': 658, 'red': 0}),
                 (None, None, {'blue': 658, 'red': 0}), (None, None, {'blue': 714, 'red': 0}),
                 (None, None, {'blue': 714, 'red': 0}), (None, None, {'blue': 714, 'red': 0})]
        hud = self.match.LiveHud(ScriptedPool(reads))
        image = bytes(WIDTH * HEIGHT * 3)
        seen = [hud.observe(image, 100 + .3 * step, ending=step >= 3)['scores']['blue'] for step in range(len(reads) + 1)]
        self.assertEqual(seen[2], 650)
        self.assertEqual(seen[-1], 658)
        self.assertEqual(hud.end_scores['blue'], 650)
        self.assertIn({'blue': 714, 'red': 0}, [scores for _, scores in hud.post_end_reads])
        # Nothing new counts once the late FUEL has had its time.
        hud.pool = ScriptedPool([(None, None, {'blue': 662, 'red': 0}), (None, None, {'blue': 662, 'red': 0})])
        rows = [hud.observe(image, 106 + .3 * step, ending=True) for step in range(3)]
        self.assertEqual(rows[-1]['scores']['blue'], 658)

    def test_ceiling_leaves_room_for_a_record_match(self):
        self.assertGreater(self.match.score_ceiling('endgame', 0, True), 2000)
        self.assertLess(self.match.score_ceiling('auto', 20, False), 100)


if __name__ == '__main__':
    main()
