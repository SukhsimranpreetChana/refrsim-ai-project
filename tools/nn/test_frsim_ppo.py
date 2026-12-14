import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('frsim_ppo', Path(__file__).with_name('frsim-ppo.py'))
ppo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ppo)


class PpoTest(unittest.TestCase):
    def test_reward_is_the_points_scored_after_each_choice(self):
        rollout = {'final': 30, 'steps': [{'score': 0}, {'score': None}, {'score': 12}, {'score': 20}]}
        self.assertEqual(ppo.rewards(rollout, scale=1), [0, 12, 8, 10])

    def test_advantages_and_returns(self):
        adv, ret = ppo.gae([1., 0., 2.], [0., 0., 0.], gamma=1., lam=1.)
        self.assertEqual(ret, [3., 2., 2.])
        self.assertEqual(adv, ret)
        adv, ret = ppo.gae([1.], [.5], gamma=.9, lam=.9)
        self.assertAlmostEqual(adv[0], .5)

    def test_a_held_choice_is_discounted_by_its_length(self):
        steps = [{'t': 0.}, {'t': .5}, {'t': 4.5}, {'t': 5.}]
        g = ppo.discounts(steps, .9)
        self.assertAlmostEqual(g[0], .9)
        self.assertAlmostEqual(g[1], .9 ** 8)
        self.assertAlmostEqual(g[3], .9)
        adv, ret = ppo.gae([0., 1.], [0., 0.], [.5, .5], lam=1.)
        self.assertEqual(ret, [.5, 1.])

    def test_options_match_the_simulator(self):
        js = (Path(__file__).with_name('frsim-option-policy.mjs')).read_text(encoding='utf-8')
        for option in ppo.OPTIONS:
            self.assertIn(f"'{option}'", js)
        self.assertIn(f'OBS_DIM = {ppo.OBS_DIM}', js)

    def test_route_options_match_the_simulator(self):
        js = (Path(__file__).with_name('frsim-option-policy.mjs')).read_text(encoding='utf-8')
        self.assertIn('ROUTE_OPTIONS = Object.freeze([' + ', '.join(f"'{o}'" for o in ppo.ROUTE_OPTIONS) + '])', js)
        self.assertIn(f'ROUTE_OBS_DIM = {ppo.ROUTE_OBS_DIM}', js)

    def test_route_base_has_its_own_state_and_saved_policy(self):
        saved = (ppo.BASE, ppo.OPTIONS, ppo.OBS_DIM, ppo.RUN, ppo.SAVED)
        try:
            ppo.use_base('route')
            self.assertEqual(ppo.OPTIONS[0], 'route')
            self.assertEqual(ppo.RUN.name, 'ppo-route')
            self.assertEqual(ppo.SAVED.name, 'frsim-route-policy.json')
            # Extra route settings are a different game: their own run and saved policy.
            ppo.use_base('route', {'route_retime': True})
            self.assertEqual(ppo.RUN.name, 'ppo-route-route-retime')
            self.assertEqual(ppo.SAVED.name, 'frsim-route-policy-route-retime.json')
            self.assertEqual(ppo.ROUTE_EXTRA, {'route_retime': True})
        finally:
            ppo.BASE, ppo.OPTIONS, ppo.OBS_DIM, ppo.RUN, ppo.SAVED = saved
            ppo.ROUTE_EXTRA = {}


if __name__ == '__main__':
    unittest.main()
