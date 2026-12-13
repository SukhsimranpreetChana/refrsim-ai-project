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

    def test_options_match_the_simulator(self):
        js = (Path(__file__).with_name('frsim-option-policy.mjs')).read_text(encoding='utf-8')
        for option in ppo.OPTIONS:
            self.assertIn(f"'{option}'", js)
        self.assertIn(f'OBS_DIM = {ppo.OBS_DIM}', js)


if __name__ == '__main__':
    unittest.main()
