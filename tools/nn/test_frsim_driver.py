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
        sim = lambda fuel, took, x: {'fuel': fuel, 'intaked': took, 'passes': 0, 'x': x, 'z': 0.}
        ahead, still = [12, 6, 0, 0], [6, 6, 0, 0]
        steps = [{'sim': sim(0, 0, -6.), 'action': ahead}, {'sim': sim(5, 8, -5.5), 'action': ahead},
                 {'sim': sim(5, 8, -5.49), 'action': still}, {'sim': sim(5, 8, -5.49), 'action': still}]
        scale = driver.REWARD_SCALE
        r = driver.step_rewards(steps, final=7)
        self.assertAlmostEqual(r[0], (5 + .15 * 6) * scale)
        self.assertAlmostEqual(r[1], -driver.STALL_PENALTY * scale, msg='pushing without moving costs')
        self.assertAlmostEqual(r[2], 0, msg='choosing to stand still does not')
        self.assertAlmostEqual(r[3], 2 * scale, msg='the last step counts what scored after it')
        points = driver.step_rewards(steps, final=7, shape=0.)
        self.assertEqual([round(v / scale, 6) for v in points], [5, 0, 0, 2], msg='faded out, only points are left')

    def test_fuel_brought_home_counts_early_but_never_twice(self):
        at = lambda t, fuel, home, hopper: {'match_t': t, 'action': [6, 6, 0, 0],
                                            'sim': {'fuel': fuel, 'intaked': 0, 'passes': 0, 'x': -6., 'z': 0., 'home': home, 'hopper': hopper}}
        steps = [at(40, 0, 0, 0), at(50, 0, 100, 50), at(60, 100, 0, 50), at(70, 150, 0, 0)]
        r = [v / driver.REWARD_SCALE for v in driver.step_rewards(steps, final=150)]
        self.assertAlmostEqual(r[0], driver.STOCK * 150, msg='stocking up pays at once')
        self.assertAlmostEqual(r[1], 100 - driver.STOCK * 100, msg='and is paid back when the FUEL is shot')
        self.assertAlmostEqual(sum(r), 150, msg='so over the match only points add up')
        left = driver.step_rewards([at(40, 0, 0, 0), at(50, 0, 100, 0)], final=0)
        self.assertAlmostEqual(sum(left), 0, msg='FUEL never shot earns nothing')
        self.assertGreater(sum(driver.step_rewards([at(40, 0, 0, 0), at(50, 0, 100, 0)], final=0, cut=True)), 0, msg='unless the clip was cut')
        self.assertAlmostEqual(driver.stock(at(162, 0, 300, 100), at(162, 0, 300, 100)['sim']), driver.STOCK * driver.SHOTS_PER_S,
                               msg='a second before the end only a second of shots is worth anything')

    def test_practice_robots_differ_a_little_but_can_all_pick_fuel_up(self):
        import json
        import random
        rng = random.Random(3)
        for _ in range(200):
            args = driver.vary_robot(rng)
            zone, drive, flaws = json.loads(args[1])['zone'], json.loads(args[3]), json.loads(args[5])
            self.assertEqual(args[::2], ['--frsim-intake', '--frsim-drive', '--live-flaws'])
            self.assertTrue(34 <= drive['stator'] <= 60)
            # At 0.65 m ahead round 348 scored 333: the bumper keeps FUEL 0.58 m from the robot's centre.
            self.assertTrue(.68 <= zone['ahead'] <= .74 and .46 <= zone['side'] <= .54 and 40 <= zone['rate'] <= 60)
            self.assertTrue(.12 <= flaws['act_delay_s'] <= .27)

    def test_practice_makes_room_as_soon_as_a_live_batch_starts(self):
        now, live, asked = [0.], [False], []
        watch = driver.LiveWatch(lambda: asked.append(now[0]) or live[0], lambda: now[0])
        self.assertFalse(watch())
        live[0], now[0] = True, 5.
        self.assertFalse(watch(), 'asking takes a second, so not every match asks')
        now[0] = driver.LIVE_CHECK_S
        self.assertTrue(watch())
        self.assertEqual(asked, [0., driver.LIVE_CHECK_S])

    def test_a_cut_match_keeps_its_worth(self):
        self.assertEqual(driver.gae([0.], [0.], 1., 1., after=5.)[1], [5.])

    def test_driving_around_empty_handed_costs_only_outside_our_zone(self):
        run = lambda x0, took: [{'fuel': 0, 'intaked': took * k, 'passes': 0, 'x': x0 + .4 * k, 'z': 0.} for k in range(9)]
        self.assertTrue(driver.empty_drive(run(-2., 0), 4))
        self.assertFalse(driver.empty_drive(run(-2., 1), 4), 'it is picking FUEL up')
        self.assertFalse(driver.empty_drive(run(-8., 0), 4), 'it is home')
        self.assertFalse(driver.empty_drive([{**s, 'x': 0.} for s in run(-2., 0)], 4), 'it is standing still')

    def test_training_plays_the_route_whatever_live_batches_play(self):
        self.assertNotIn('learned_driver', driver.focus_params())
        self.assertIn('full_return', driver.focus_params())

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'needs the PyTorch environment')
    def test_players_teach_only_where_they_did_better(self):
        import types
        import torch

        class Expects:
            """A driver that expects `level` FUEL more from every moment on."""
            def __init__(self, level):
                self.level = level

            def __call__(self, obs):
                return None, torch.full((len(obs),), self.level * driver.REWARD_SCALE)

        steps = [{'match_t': 140 + k / 6, 'obs': [0.] * driver.OBS_DIM, 'action': [6, 6, 0, 0],
                  'sim': {'fuel': 5 * max(0, k - 50), 'intaked': 0, 'passes': 0, 'x': -6., 'z': 0., 'home': 0, 'hopper': 0}} for k in range(100)]
        match = [{'steps': steps, 'final': 250, 'cut': False}]
        args = types.SimpleNamespace(gamma=1., lam=.9)
        judge = lambda level: driver.judge_lessons(torch, Expects(level), match, args, 'cpu', 0., torch.tensor(.02))[2]
        worse, better = judge(0), judge(10000)
        self.assertGreater(worse.max().item(), 0)
        self.assertLessEqual((worse > 0).float().mean().item(), driver.LESSON_SHARE + .01, msg='only the standout moments')
        self.assertLessEqual(worse.max().item(), driver.LESSON_CAP)
        self.assertEqual((better[:-1] > 0).sum().item(), 0, msg='a driver that expects to do better learns nothing from them')

    def test_practice_openings_are_cut_short_and_half_begin_as_a_player_did(self):
        import random
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(driver, 'LESSONS', Path(folder)):
                self.assertFalse(any('guide' in job for job in driver.openings(random.Random(1), 8)), 'no players, no guides')
                (Path(folder) / 'a.json').write_text('[]')
                jobs = driver.openings(random.Random(1), 8)
        self.assertEqual((sum('guide' in job for job in jobs), sum('late' in job for job in jobs)), (2, 2))
        self.assertFalse(any('guide' in job and 'late' in job for job in jobs))
        self.assertTrue(all(driver.OPENING_ENDS[0] <= job['until'] <= driver.OPENING_ENDS[1] for job in jobs))

    def test_a_clip_plays_on_until_its_last_shots_are_counted(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        sent = []
        with patch.object(driver, 'match_cmd', side_effect=lambda seed, extra: sent.append(extra) or []), \
             patch.object(driver, 'live_watch', return_value=False), \
             patch.object(driver.subprocess, 'run', return_value=SimpleNamespace(returncode=1)):
            driver.play({'seed': 1, 'until': 85}, 'p.json', True, '.')
        self.assertEqual(sent[0][sent[0].index('--until') + 1], str(85 + driver.COUNT_S))

    def test_nothing_is_learned_from_shots_nobody_counted(self):
        from types import SimpleNamespace
        import torch
        torch.manual_seed(1)
        net = driver.build(torch)
        steps = [{'t': k / 6, 'match_t': 60 + k / 6, 'obs': [0.] * driver.OBS_DIM, 'action': [6, 6, 0, 0],
                  'sim': {'fuel': 0, 'hopper': 0, 'intaked': 0, 'x': -6., 'z': 1.}} for k in range(60)]
        args = SimpleNamespace(gamma=.997, lam=.97, value_only=False, epochs=1, minibatch=64, vf_coef=.5,
                                                             target_kl=.02, clip=.15, ent_coef=.001, seek_coef=.2)
        opt = torch.optim.Adam(net.parameters(), lr=1e-4)
        learned = {cut: driver.ppo_update(torch, net, opt, [{'steps': steps, 'final': 0, 'cut': cut}], args, 'cpu')['decisions']
                   for cut in (True, False)}
        self.assertEqual(learned[False], 60)
        self.assertEqual(learned[True], sum(s['t'] <= steps[-1]['t'] - driver.COUNT_S for s in steps))

    def test_a_new_best_waits_for_a_live_batch_and_old_rules_are_known(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            new, saved = Path(folder) / 'best-policy.json', Path(folder) / 'saved.json'
            new.write_text('{"round":2}')
            saved.write_text('{"round":1}')
            with patch.object(driver, 'BEST_POLICY', new), patch.object(driver, 'SAVED', saved):
                with patch.object(driver, 'live_watch', return_value=True):
                    self.assertTrue(driver.put_best_in_place())
                    self.assertEqual(saved.read_text(), '{"round":1}', 'the batch goes on with the driver it began with')
                with patch.object(driver, 'live_watch', return_value=False):
                    self.assertFalse(driver.put_best_in_place())
                self.assertEqual(saved.read_text(), '{"round":2}')
                self.assertFalse(new.exists())
        before = driver.rules_now()
        self.assertEqual(before, driver.rules_now())
        with tempfile.TemporaryDirectory() as folder:
            other = Path(folder) / 'focus.json'
            other.write_text('{}')
            with patch.object(driver, 'FOCUS', other):
                self.assertNotEqual(driver.rules_now(), before)

    def test_a_crash_while_the_saved_driver_is_checked_again_keeps_its_score(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            run, saved = Path(folder), Path(folder) / 'saved.json'
            best = run / 'best.json'
            best.write_text(json.dumps({'check': 1069.6, 'rules': 'old'}))
            saved.write_text('{"note":"a"}')
            result = lambda points: {'n': 1, 'mean': points, 'intaked': 1, 'empty_s': 0, 'by_phase': {}}
            with patch.object(driver, 'RUN', run), patch.object(driver, 'SAVED', saved), patch.object(driver, 'BEST_POLICY', run / 'b.json'), \
                 patch.object(driver, 'live_watch', return_value=False), patch.object(driver, 'workers_now', side_effect=lambda n: n):
                with patch.object(driver, 'collect', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                    driver.check_driver(saved, 1, 'a', again=True)
                self.assertEqual(json.loads(best.read_text())['rules'], 'old', 'so the next start checks it again')
                with patch.object(driver, 'collect', return_value=[]), patch.object(driver, 'summary', return_value=result(900.)):
                    driver.check_driver(saved, 1, 'a new one')
                    self.assertEqual(json.loads(best.read_text())['check'], 1069.6, 'a worse driver does not replace it')
                    driver.check_driver(saved, 1, 'a', again=True)
                now = json.loads(best.read_text())
                self.assertEqual((now['check'], now['rules']), (900., driver.rules_now()), 'under new rules its own score may be lower')

    def test_a_shot_counts_from_before_the_light_until_after_it(self):
        self.assertEqual([any(a <= t < b for a, b in driver.LIT) for t in (34, 36, 54, 56, 84, 86, 105, 106)],
                         [True, False, False, True, True, False, False, True])

    def test_the_saved_driver_is_mostly_for_our_field(self):
        self.assertEqual(driver.blend(800, 600, 700), 715)
        self.assertGreater(driver.blend(841.1, 715.4, 700), driver.blend(842.9, 659.9, 700))
        self.assertGreater(driver.blend(1070, 1050, 940), driver.blend(1070, 1050, 890), 'a weaker robot decides between level ones')
        self.assertEqual(driver.weaker_robot(72601), driver.weaker_robot(72604), 'the same for every driver')

    def test_returns_and_advantages(self):
        self.assertEqual(driver.returns([1., 0., 2.], 1.), [3., 2., 2.])
        adv, ret = driver.gae([1., 0., 2.], [0., 0., 0.], 1., 1.)
        self.assertEqual(ret, [3., 2., 2.])


if __name__ == '__main__':
    unittest.main()
