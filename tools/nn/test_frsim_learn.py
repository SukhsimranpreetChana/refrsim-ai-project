import importlib.util
import random
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('frsim_learn', Path(__file__).with_name('frsim-learn.py'))
learn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(learn)

SCHEMA = {'pace': [2.0, 1.0, 4.0], 'cost': [2.0, 0.0, 6.0]}


class LearnTest(unittest.TestCase):
    def test_samples_stay_in_range(self):
        rnd = random.Random(3)
        mean = {'pace': 3.9, 'cost': .1}
        spread = {'pace': 2.0, 'cost': 2.0}
        for _ in range(200):
            w = learn.sample(mean, spread, SCHEMA, rnd)
            self.assertTrue(1.0 <= w['pace'] <= 4.0 and 0.0 <= w['cost'] <= 6.0)

    def test_weights_move_toward_the_best_matches_and_keep_some_spread(self):
        mean, spread = {'pace': 2.0, 'cost': 2.0}, {'pace': .45, 'cost': .9}
        elite = [{'pace': 3.0, 'cost': 2.0}, {'pace': 3.2, 'cost': 2.0}]
        new_mean, new_spread = learn.update(mean, spread, elite, SCHEMA)
        self.assertAlmostEqual(new_mean['pace'], .3 * 2.0 + .7 * 3.1, places=3)
        self.assertEqual(new_mean['cost'], 2.0)
        self.assertGreaterEqual(new_spread['cost'], .03 * 6.0, 'the spread never collapses to nothing')

    def test_a_fresh_start_is_the_hand_set_weights(self):
        state = learn.fresh_state(SCHEMA, {'cost': 3.0})
        self.assertEqual(state['mean'], {'pace': 2.0, 'cost': 3.0})
        self.assertAlmostEqual(state['spread']['pace'], .45)
        self.assertIsNone(state['best_check'])

    def test_a_switch_starts_wide_enough_to_be_tried_both_ways(self):
        state = learn.fresh_state({'filter': [0, 0, 1], 'pace': [2.0, 1.0, 4.0]})
        self.assertEqual(state['spread']['filter'], .5)
        rnd = random.Random(5)
        on = sum(learn.sample(state['mean'], state['spread'], {'filter': [0, 0, 1], 'pace': [2.0, 1.0, 4.0]}, rnd)['filter'] > .5
                 for _ in range(400))
        self.assertGreater(on, 40)


    def test_route_mode_puts_learned_settings_on_the_focus_model(self):
        focus = learn.focus_params()
        params = learn.route_params({'track_gain': 3.123456, 'pile_seek': .7, 'route_retime': .2})
        self.assertEqual(params['track_gain'], 3.1235)
        self.assertIs(params['pile_seek'], True)
        self.assertIs(params['route_retime'], False)
        for name, value in focus.items():
            self.assertEqual(params[name], value, 'the focus model\'s own settings stay')

    def test_route_mode_starts_from_the_focus_model_within_each_settings_range(self):
        schema = learn.route_schema()
        self.assertEqual(set(schema), set(learn.ROUTE_TUNED) | set(learn.ROUTE_SWITCHES))
        for name, (value, low, high) in schema.items():
            self.assertTrue(low <= value <= high, name)
        self.assertEqual(schema['pile_seek'], [1, 0, 1])   # on in the focus model since 2026-12-14
        self.assertEqual(schema['dark_pass'], [0, 0, 1])


if __name__ == '__main__':
    unittest.main()
