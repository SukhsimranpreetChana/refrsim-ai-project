import importlib.util
import re
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('frsim_driver', Path(__file__).with_name('frsim-driver.py'))
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class DriverTest(unittest.TestCase):
    def test_choices_match_the_javascript_driver(self):
        source = Path(__file__).with_name('frsim-driver.mjs').read_text(encoding='utf-8')
        speeds = re.search(r'SPEEDS = Object\.freeze\(\[(.*?)\]\)', source).group(1)
        self.assertEqual([float(v) for v in speeds.split(',')], driver.SPEEDS)
        headings = int(re.search(r'HEADINGS = (\d+);', source).group(1))
        self.assertEqual(driver.HEADS, [len(driver.SPEEDS), len(driver.SPEEDS), headings, 2])
        self.assertEqual(driver.OBS_DIM, 7 + 2 + 6 + 2 + 6 + 3 + 2 + 2 + 16 * 8 + 7 * 7)

    def test_rewards_count_points_first_and_fade_the_rest(self):
        sim = lambda fuel, took, passes, x: {'fuel': fuel, 'intaked': took, 'passes': passes, 'x': x, 'z': 0.}
        ahead, still = [12, 6, 0, 0], [6, 6, 0, 0]
        steps = [{'sim': sim(0, 0, 0, -6.), 'action': ahead}, {'sim': sim(5, 8, 0, -5.5), 'action': ahead},
                 {'sim': sim(5, 8, 4, -5.49), 'action': still}, {'sim': sim(5, 8, 4, -5.49), 'action': still}]
        scale = driver.REWARD_SCALE
        r = driver.step_rewards(steps, final=7)
        self.assertAlmostEqual(r[0], (5 + .25 * 8 + .15 * 6) * scale)
        self.assertAlmostEqual(r[1], (.1 * 4 - driver.STALL_PENALTY) * scale, msg='pushing without moving costs')
        self.assertAlmostEqual(r[2], 0, msg='choosing to stand still does not')
        self.assertAlmostEqual(r[3], 2 * scale, msg='the last step counts what scored after it')
        points = driver.step_rewards(steps, final=7, shape=0.)
        self.assertEqual([round(v / scale, 6) for v in points], [5, 0, 0, 2], msg='faded out, only points are left')

    def test_driving_around_empty_handed_costs_only_outside_our_zone(self):
        run = lambda x0, took: [{'fuel': 0, 'intaked': took * k, 'passes': 0, 'x': x0 + .4 * k, 'z': 0.} for k in range(9)]
        self.assertTrue(driver.empty_drive(run(-2., 0), 4))
        self.assertFalse(driver.empty_drive(run(-2., 1), 4), 'it is picking FUEL up')
        self.assertFalse(driver.empty_drive(run(-8., 0), 4), 'it is home')
        self.assertFalse(driver.empty_drive([{**s, 'x': 0.} for s in run(-2., 0)], 4), 'it is standing still')

    def test_training_plays_the_route_whatever_live_batches_play(self):
        self.assertNotIn('learned_driver', driver.focus_params())
        self.assertIn('full_return', driver.focus_params())

    def test_the_saved_driver_is_mostly_for_our_field(self):
        self.assertEqual(driver.blend(800, 600), 750)
        self.assertGreater(driver.blend(841.1, 715.4), driver.blend(842.9, 659.9))

    def test_returns_and_advantages(self):
        self.assertEqual(driver.returns([1., 0., 2.], 1.), [3., 2., 2.])
        adv, ret = driver.gae([1., 0., 2.], [0., 0., 0.], 1., 1.)
        self.assertEqual(ret, [3., 2., 2.])


if __name__ == '__main__':
    unittest.main()
