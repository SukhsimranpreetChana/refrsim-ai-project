"""Tests for the champion/challenger trainer's decisions. Run: python tools/nn/test_frsim_train.py"""

from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import random
import tempfile
from unittest import TestCase, main
from unittest.mock import patch


def load_trainer():
    spec = spec_from_file_location('frsim_train', Path(__file__).with_name('frsim-train.py'))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train = load_trainer()
SCHEMA = {
    'adaptive_handoff': {'default': False, 'kind': 'bool'},
    'track_gain': {'default': 3.35, 'min': 2.0, 'max': 5.0, 'kind': 'float'},
    'recirc': {'default': False, 'kind': 'bool'},
    'recirc_min_fuel': {'default': 9, 'min': 4, 'max': 25, 'kind': 'int'},
    'speed_mps': {'default': None, 'min': 3.4, 'max': 4.9, 'kind': 'float'},
}


class Verdict(TestCase):
    def test_one_bad_match_rejects_a_clear_loser(self):
        self.assertEqual(train.verdict([300], [540, 560, 549]), 'reject')

    def test_a_close_first_match_keeps_racing(self):
        self.assertEqual(train.verdict([530], [540, 560, 549]), 'evaluate')

    def test_two_lucky_matches_cannot_promote(self):
        self.assertEqual(train.verdict([700, 690], [540, 560, 549]), 'evaluate')

    def test_a_confirmed_improvement_promotes(self):
        self.assertEqual(train.verdict([640, 655, 630], [540, 560, 549, 552]), 'promote')

    def test_a_tie_is_eventually_rejected(self):
        self.assertEqual(train.verdict([550, 548, 556, 551, 549], [540, 560, 549, 552]), 'reject')

    def test_the_regression_that_started_this_is_caught(self):
        # 549 -> 145 should never have become the default.
        self.assertEqual(train.verdict([145], [549, 507]), 'reject')

    def test_two_outliers_cannot_carry_a_promotion(self):
        # The mean and its standard error say promote; the typical match says no better than the champion.
        self.assertEqual(train.verdict([530, 535, 540, 800, 820], [540, 560, 549, 552]), 'reject')

    def test_promotion_refuses_code_that_changed_after_the_matches(self):
        champion = {'name': 'old', 'commit': 'abc', 'params': {}}
        info = {'commit': 'def', 'dirty': False, 'fingerprint': 'code-new'}
        with patch.object(train, 'worktree_fingerprint', return_value='code-old'):
            winner = train.normalize({'name': 'w', 'params': {'recirc': True}})
        with patch.object(train, 'worktree_info', return_value=info), \
                patch.object(train, 'worktree_fingerprint', return_value='code-new'), \
                patch.object(train, 'save_json') as save:
            result, done = train.promote(champion, winner, [], 'live')
        self.assertFalse(done)
        self.assertIs(result, champion)
        save.assert_not_called()


class Mutation(TestCase):
    def test_mutations_stay_in_range_and_drop_defaults(self):
        rng = random.Random(4)
        for _ in range(300):
            params = train.mutate({}, SCHEMA, .4, rng)
            self.assertNotIn('adaptive_handoff', params)
            for name, value in params.items():
                spec = SCHEMA[name]
                self.assertNotEqual(value, spec['default'])
                if spec['kind'] == 'int':
                    self.assertIsInstance(value, int)
                if spec['kind'] in ('int', 'float'):
                    self.assertTrue(spec['min'] <= value <= spec['max'])

    def test_mutations_change_behaviour_and_skip_inert_recirc_knobs(self):
        rng = random.Random(7)
        for parent in ({}, {'recirc': True}, {'track_gain': 4.0}):
            for _ in range(200):
                child = train.mutate(parent, SCHEMA, .3, rng)
                self.assertNotEqual(child, train.without_inert(parent))
                if not child.get('recirc'):
                    self.assertFalse([k for k in child if k.startswith('recirc_')], child)

    def test_settings_named_by_requires_are_inert_without_their_switch(self):
        schema = {'zone_sweep': {'default': False, 'kind': 'bool'},
                  'zone_min_fuel': {'default': 8, 'min': 3, 'max': 20, 'kind': 'int', 'requires': 'zone_sweep'}}
        self.assertEqual(train.without_inert({'zone_min_fuel': 6}, schema), {})
        self.assertEqual(train.without_inert({'zone_sweep': True, 'zone_min_fuel': 6}, schema),
                         {'zone_sweep': True, 'zone_min_fuel': 6})
        self.assertEqual(train.without_inert({'recirc_min_fuel': 6}), {})

    def test_mutations_aim_at_the_weakest_period(self):
        schema = {**SCHEMA, 'settle_min_fill': {'default': .14, 'min': .05, 'max': .4, 'kind': 'float'}}
        rows = [{'candidate': {'id': 'c'}, 'kind': 'live', 'valid': True,
                 'fuel_by_period': {'auto': 120, 'transition': 50, 'shift1': 25, 'shift2': 250, 'shift3': 25,
                                    'shift4': 250, 'endgame': 40}}]
        gaps = train.period_gaps(rows, 'c', 'live')
        self.assertEqual(gaps['endgame'], 240)
        self.assertEqual(gaps['shift2'], 0)
        weights = train.mutation_weights(schema, gaps)
        self.assertGreater(weights['recirc_min_fuel'], 2.5 * weights['speed_mps'] - 1)
        self.assertGreater(weights['settle_min_fill'], weights['track_gain'])
        rng = random.Random(4)
        picks = [train._weighted_sample(list(schema), weights, 1, rng)[0] for _ in range(600)]
        endgame = sum(name in ('recirc', 'recirc_min_fuel', 'settle_min_fill') for name in picks)
        self.assertGreater(endgame / len(picks), .5, 'End Game settings come up most often')
        self.assertIsNone(train.mutation_weights(schema, {}), 'no matches yet: pick uniformly')

    def test_ids_are_stable_and_depend_on_params(self):
        with patch.object(train, 'worktree_fingerprint', return_value='abc'):
            a = train.normalize({'name': 'x', 'params': {'recirc': True, 'track_gain': 4.0}})
            b = train.normalize({'name': 'y', 'params': {'track_gain': 4.0, 'recirc': True}})
            c = train.normalize({'name': 'x', 'params': {'recirc': True}})
        self.assertEqual(a['id'], b['id'])
        self.assertNotEqual(a['id'], c['id'])

    def test_changed_code_gives_fresh_challenger_ids(self):
        with patch.object(train, 'worktree_fingerprint', return_value='abc'):
            before = train.normalize({'params': {'recirc': True}})
        with patch.object(train, 'worktree_fingerprint', return_value='abc+1234'):
            after = train.normalize({'params': {'recirc': True}})
        self.assertNotEqual(before['id'], after['id'])

    def test_fingerprint_follows_controller_code_only(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'js').mkdir()
            (root / 'tools' / 'nn').mkdir(parents=True)
            files = {'js/a.js': 'a', 'tools/nn/drive.mjs': 'drive', 'tools/nn/FRSIM-TRAINER.md': 'doc',
                     'tools/nn/frsim-train.py': 'trainer', 'tools/nn/x.test.mjs': 'test'}
            for name, text in files.items():
                (root / name).write_text(text)

            def run(*args):
                subprocess.run(['git', *args], cwd=root, check=True, capture_output=True)

            def fingerprint():
                with patch.object(train, 'ROOT', root), patch.object(train, '_fingerprint', None):
                    return train.worktree_fingerprint()

            run('init', '-q')
            untracked = fingerprint()
            run('add', '-A')
            run('-c', 'user.name=t', '-c', 'user.email=t@example.invalid', 'commit', '-qm', 'x')
            self.assertEqual(fingerprint(), untracked, 'committing unchanged code keeps challenger ids')
            for name in ('tools/nn/FRSIM-TRAINER.md', 'tools/nn/frsim-train.py', 'tools/nn/x.test.mjs'):
                (root / name).write_text('edited')
            self.assertEqual(fingerprint(), untracked, 'docs, tests and the trainer do not change the controller')
            (root / 'tools/nn/drive.mjs').write_text('faster')
            self.assertNotEqual(fingerprint(), untracked)


class Scheduling(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.patches = [patch.object(train, 'STATE_FILE', base / 'state.json'),
                        patch.object(train, 'SEEDS_FILE', base / 'seeds.json'),
                        patch.object(train, 'worktree_fingerprint', return_value='abc')]
        for p in self.patches:
            p.start()
        (base / 'seeds.json').write_text(json.dumps({'seeds': [
            {'name': 'recirc', 'params': {'recirc': True}},
            {'name': 'gain', 'params': {'track_gain': 4.0}},
        ]}))
        self.champion = {'name': 'champ', 'commit': 'deadbeef', 'params': {}, 'params_supported': False}

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def scheduler(self):
        return train.Scheduler('live', self.champion, SCHEMA, random.Random(1), confirm=3, margin=25,
                               champion_every=3)

    @staticmethod
    def row(candidate, score, kind='live'):
        return {'kind': kind, 'candidate': candidate, 'valid': True, 'score': score}

    def test_the_champion_plays_first_then_curated_seeds(self):
        sched = self.scheduler()
        champ = sched.champ()
        self.assertEqual(sched.next([])['id'], champ['id'])
        rows = [self.row(champ, 549), self.row(champ, 540)]
        first = sched.next(rows)
        self.assertEqual(first['name'], 'recirc')
        # It keeps racing the same seed until it is promoted or rejected.
        rows.append(self.row(first, 560))
        self.assertEqual(sched.next(rows)['name'], 'recirc')

    def test_a_rejected_seed_moves_on_and_the_champion_is_rechecked(self):
        sched = self.scheduler()
        champ = sched.champ()
        rows = [self.row(champ, 549), self.row(champ, 540)]
        seed = sched.next(rows)
        rows.append(self.row(seed, 200))
        self.assertEqual(sched.judge(rows, seed), 'reject')
        self.assertEqual(sched.next(rows)['name'], 'gain')
        sched.next(rows)
        self.assertEqual(sched.next(rows)['id'], champ['id'], 'champion re-runs after champion_every matches')

    def test_after_the_seeds_it_mutates_the_champion(self):
        sched = self.scheduler()
        champ = sched.champ()
        rows = [self.row(champ, 549), self.row(champ, 540)]
        for name in ('recirc', 'gain'):
            cand = sched.queue(rows)
            self.assertEqual(cand['name'], name)
            rows.append(self.row(cand, 100))
            sched.judge(rows, cand)
        mutation = sched.queue(rows)
        self.assertEqual(mutation['name'], 'mutation')
        self.assertEqual(mutation['commit'], 'WORKTREE')

    def test_a_champion_match_that_decides_a_race_promotes_the_challenger(self):
        # Dec 8: after a champion match dropped its average, full-return-batch3 qualified but was skipped.
        sched = self.scheduler()
        champ = sched.champ()
        seed = sched.queue([])
        code = {'commit': 'c0ffee', 'dirty': False}
        rows = [self.row(champ, s) for s in (478, 632, 533, 636, 429, 468, 467, 585, 475, 578, 535)]
        rows += [{**self.row(seed, s), 'code': code} for s in (651, 472, 633, 539)]
        self.assertEqual(sched.judge(rows, seed), 'evaluate')
        self.assertIsNone(sched.pending_promotion(rows))
        rows.append(self.row(champ, 446))
        self.assertEqual(sched.judge(rows, champ), 'champion')
        self.assertEqual(sched.pending_promotion(rows)['id'], seed['id'])
        info = {'commit': 'later', 'dirty': True, 'fingerprint': 'code-newer'}
        with patch.object(train, 'worktree_info', return_value=info), \
                patch.object(train, 'worktree_fingerprint', return_value='code-newer'), \
                patch.object(train, 'save_json') as save:
            champion, done = train.promote(self.champion, seed, rows, 'live')
        self.assertTrue(done, 'pinned to the commit its matches ran on, though the code moved on since')
        self.assertEqual(champion['commit'], 'c0ffee')
        save.assert_called_once()
        sched.champion = champion
        self.assertEqual(train.champion_ids(champion), {train.champion_candidate(champion)['id'], seed['id']})
        self.assertEqual(sched.champion_scores(rows), [651, 472, 633, 539], 'its matches count for the new champion')
        self.assertIsNone(sched.pending_promotion(rows))

    def test_a_challenger_measured_on_mixed_or_dirty_code_is_not_pinned(self):
        cand = train.normalize({'name': 'x', 'params': {'recirc': True}})
        clean, other = {'commit': 'a', 'dirty': False}, {'commit': 'b', 'dirty': False}
        self.assertEqual(train.measured_commit([{**self.row(cand, 500), 'code': clean}] * 2, cand), 'a')
        self.assertIsNone(train.measured_commit([{**self.row(cand, 500), 'code': clean},
                                                 {**self.row(cand, 510), 'code': other}], cand))
        self.assertIsNone(train.measured_commit([{**self.row(cand, 500), 'code': {'commit': 'a', 'dirty': True}}], cand))
        self.assertIsNone(train.measured_commit([], cand))

    def test_a_simulator_failure_is_skipped_live(self):
        sched = self.scheduler()
        recirc = train.normalize({'name': 'recirc', 'params': {'recirc': True}})
        sched.sim_filter = lambda cand: cand['id'] != recirc['id']
        champ = sched.champ()
        rows = [self.row(champ, 549), self.row(champ, 540)]
        self.assertEqual(sched.next(rows)['name'], 'gain')


class Analysis(TestCase):
    def test_hud_score_changes_are_binned_by_period(self):
        frames = [{'observation': {'phase': phase, 'scores': {'blue': score}}} for phase, score in
                  [('auto', 0), ('auto', 40), ('auto_scoring', 64), ('transition', 64), ('transition', 90),
                   ('shift2', 120), ('endgame', 210), ('endgame', 249)]]
        points, source = train.period_points(frames, {})
        self.assertEqual(source, 'HUD score changes')
        self.assertEqual(points, {'auto': 64, 'transition': 26, 'shift2': 30, 'endgame': 129})

    def test_the_first_reading_after_a_dark_shift_goes_to_the_lit_period_before(self):
        # The HUD's score stands still while our HUB is dark: the jump at the next reading is the end of the
        # transition (and the grace after it), not shift 2.
        frames = [{'observation': {'phase': phase, 'scores': {'blue': score}}} for phase, score in
                  [('transition', 70), ('transition', 95), ('shift1', 95), ('shift1', None), ('shift2', 160),
                   ('shift2', 200), ('shift3', 200), ('shift4', 230), ('shift4', 260)]]
        points, _ = train.period_points(frames, {})
        self.assertEqual(points, {'transition': 90, 'shift2': 70, 'shift4': 30})

    def test_dark_shift_grace_is_compared_with_the_lit_period_before(self):
        self.assertEqual(train.fold_grace({'transition': 50, 'shift1': 25, 'shift2': 250, 'shift3': 25})['transition'], 75)
        self.assertEqual(train.fold_grace({'shift2': 250, 'shift3': 25})['shift3'], 0)

    def test_parked_empty_time_under_a_lit_hub_is_a_leak(self):
        frames = []
        for i in range(30):
            frames.append({'capture_s': i * .5, 'execution': {'guards': ['expert_cycle']}, 'observation': {
                'phase': 'endgame', 'blue_hub_lit': True, 'inside_blue_zone': True, 'velocity_mps': [0, 0],
                'hopper_fill': 0.0, 'scores': {'blue': 549}, 'position_x_m': -5.2, 'yaw_rad': -.5}})
        leak = train.leaks(frames)
        self.assertGreater(leak['parked_empty_while_lit_s'], 10)
        self.assertGreater(leak['lit_without_points_s'], 10)

    def test_periods_come_from_the_breakdown_or_else_the_logged_hud(self):
        breakdown = {'personal_score': {'fuel_by_period': {'auto': 70, 'endgame': 150}}}
        self.assertEqual(train.logged_periods(breakdown, 'missing.jsonl'), ({'auto': 70, 'endgame': 150}, 'personal breakdown'))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        log = Path(folder.name) / 'match.jsonl'
        log.write_text(''.join(json.dumps({'type': 'frame', 'observation': {'phase': phase, 'scores': {'blue': score}}}) + chr(10)
                               for phase, score in [('auto', 0), ('auto', 60), ('shift2', 200), ('endgame', 330)]),
                       encoding='utf-8')
        periods, source = train.logged_periods({}, log)
        self.assertEqual(source, 'HUD score changes')
        self.assertEqual((periods['auto'], periods['shift2'], periods['endgame'], periods['shift4']), (60, 140, 130, 0))
        self.assertEqual(set(periods), set(train.PERIOD_SECONDS))
        self.assertEqual(train.logged_periods({}, Path(folder.name) / 'gone.jsonl'), (None, None))



class ScoreValidation(TestCase):
    def match_log(self, scores):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / 'match.jsonl'
        path.write_text(''.join(json.dumps({'type': 'frame', 'observation': {'scores': {'blue': score}}}) + '\n'
                                for score in scores), encoding='utf-8')
        return path

    def test_a_score_no_robot_could_reach_is_rejected(self):
        self.assertEqual(train.score_problem(2921, 'personal_fuel', None, None), 'implausible_score')

    def test_the_personal_breakdown_is_trusted(self):
        self.assertIsNone(train.score_problem(650, 'personal_fuel', {'scores': {'blue': 2921}}, None))

    def test_a_hud_total_that_started_nonzero_is_a_misread(self):
        start = {'scores': {'blue': 2121}}
        self.assertEqual(train.score_problem(2120, 'alliance_total', start, None), 'hud_score_misread_at_start')

    def test_a_hud_total_that_never_moved_is_frozen(self):
        log = self.match_log([0, 0, 1900, 1900, 1900, 1900])
        self.assertEqual(train.hud_score_changes(log), 1)
        self.assertEqual(train.score_problem(1900, 'alliance_total', {'scores': {'blue': 0}}, log), 'hud_score_frozen')

    def test_a_hud_total_that_counted_up_is_kept(self):
        log = self.match_log([0, 12, 40, 64, 64, 120, 260, 410, 520])
        self.assertIsNone(train.score_problem(520, 'alliance_total', {'scores': {'blue': 0}}, log))

    def test_a_final_score_read_after_the_buzzer_falls_back_to_the_match(self):
        # Dec 10: with the results screen unread, the HUD's OCR after the buzzer read 713 for a 579 match.
        log = self.match_log([0, 120, 400, 579])
        with log.open('a', encoding='utf-8') as file:
            file.write(json.dumps({'type': 'results_panel_unseen', 'last_hud_score': {'blue': 713}}) + '\n')
        self.assertEqual(train.last_match_hud(log), (579, True, False))
        self.assertEqual(train.post_end_correction(713, 'alliance_total', log), (579, 'hud_last'))
        # FUEL still in the air at the buzzer counts, and the results screen is trusted.
        self.assertEqual(train.post_end_correction(596, 'alliance_total', log), (596, 'alliance_total'))
        self.assertEqual(train.post_end_correction(713, 'personal_fuel', log), (713, 'personal_fuel'))
        seen = self.match_log([0, 120, 400, 579])
        self.assertEqual(train.post_end_correction(713, 'alliance_total', seen), (713, 'alliance_total'))
        # On Dec 10 late FUEL added 17 at most. Logs that kept the reads after the buzzer have shown 65 points of it.
        self.assertEqual(train.post_end_correction(630, 'alliance_total', log), (579, 'hud_last'))
        with log.open('a', encoding='utf-8') as file:
            file.write(json.dumps({'type': 'post_end_scores', 'end_score': {'blue': 579}, 'reads': []}) + '\n')
        self.assertEqual(train.post_end_correction(630, 'alliance_total', log), (630, 'alliance_total'))


class FocusTraining(TestCase):
    """`focus` plays one model every match and counts a match whose results screen was missed."""

    def hud_log(self, folder, rows):
        path = Path(folder) / 'runs' / 'match.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps({'type': 'frame', 'observation': {'phase': phase, 'scores': {'blue': score}}}) + '\n'
                                for phase, score in rows), encoding='utf-8')
        return path

    def test_a_missed_results_screen_counts_the_hud_rises(self):
        periods = {'auto': 54, 'transition': 58, 'shift2': 200, 'shift4': 165, 'endgame': 80}
        self.assertEqual(train.hud_fallback(None, None, periods, 'HUD score changes'), (557, 'hud_periods'))

    def test_the_last_shots_count_after_the_buzzer(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        log = self.hud_log(folder.name, [('endgame', 740), ('endgame', 772)])
        with log.open('a', encoding='utf-8') as file:
            file.write(json.dumps({'type': 'post_end_scores', 'end_score': {'blue': 772}, 'reads': [
                [0., {'blue': 804}], [.5, {'blue': 810}], [1., {'blue': None}], [1.5, {'blue': 811}], [2.5, {'blue': 36}], [3.5, {'blue': 815}]]}) + '\n')
        self.assertEqual(train.settled_score(772, log), 811, 'not the menu that follows the HUD')
        self.assertEqual(train.settled_score(None, log), None)
        # 2026-12-16: the menu's 724 was within reach of a match that ended on 697.
        menu = self.hud_log(folder.name, [('endgame', 690), ('endgame', 697)])
        with menu.open('a', encoding='utf-8') as file:
            file.write(json.dumps({'type': 'post_end_scores', 'end_score': {'blue': 697}, 'reads': [
                [0., {'blue': 697}], [2., {'blue': 724}], [2.5, {'blue': 734}]]}) + '\n')
        self.assertEqual(train.settled_score(697, menu), 697)
        self.assertEqual(train.settled_score(772, Path(folder.name) / 'none'), 772)

    def test_a_results_screen_score_is_kept(self):
        periods = {'auto': 54, 'shift2': 200}
        self.assertEqual(train.hud_fallback(575, 'personal_fuel', periods, 'HUD score changes'), (575, 'personal_fuel'))
        self.assertEqual(train.hud_fallback(None, None, None, None), (None, None))

    def test_hud_period_scores_get_the_hud_checks(self):
        log = ScoreValidation.match_log(self, [0, 0, 1900, 1900, 1900, 1900])
        self.assertEqual(train.score_problem(1900, 'hud_periods', {'scores': {'blue': 0}}, log), 'hud_score_frozen')
        self.assertEqual(train.score_problem(600, 'hud_periods', {'scores': {'blue': 2121}}, None), 'hud_score_misread_at_start')

    def test_a_match_with_no_results_screen_is_counted_and_marked_focus(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        rows = [('auto', 0), ('auto', 20), ('auto', 54), ('transition', 112), ('shift2', 200), ('shift2', 312),
                ('shift4', 420), ('endgame', 470), ('endgame', 512)]
        log = self.hud_log(folder.name, rows)
        written = []
        outcome = {'reason': 'match_end', 'start_pose': {'scores': {'blue': 0}}}
        with patch.object(train, 'ROOT', Path(folder.name)), patch.object(train, 'append_history', written.append):
            row = train.record_live({'id': 'abc', 'name': 'focus', 'commit': 'abc123', 'params': {}}, outcome, log, None,
                                    focus=True)
        self.assertEqual((row['score'], row['score_source'], row['valid'], row['focus']), (512, 'hud_periods', True, True))
        self.assertEqual(written, [row])

    def test_the_report_keeps_one_line_per_version_and_marks_the_current_one(self):
        def match(cid, score, valid=True):
            return {'time': '2026-12-09T12:00:00', 'kind': 'live', 'focus': True, 'valid': valid, 'score': score,
                    'candidate': {'id': cid, 'params': {'always_shoot': True}},
                    'fuel_by_period': {'auto': score // 10, 'endgame': score // 5} if score else None}
        rows = [match('old', 540), match('old', 560), match('new', 600), match('new', None, valid=False), match('new', 640),
                {'kind': 'live', 'candidate': {'id': 'challenger'}, 'valid': True, 'score': 900}]
        out = io.StringIO()
        with patch.object(train, 'FOCUS_FILE', Path(__file__)), patch.object(train, 'focus_model', return_value={'id': 'new'}), \
                redirect_stdout(out):
            train.print_focus(rows)
        lines = [line for line in out.getvalue().splitlines() if '  old  ' in line or '  new  ' in line]
        self.assertEqual(len(lines), 2)
        self.assertIn(' 2/ 2 counted  mean   550', lines[0])
        self.assertNotIn('current', lines[0])
        self.assertIn(' 2/ 3 counted  mean   620', lines[1])
        self.assertTrue(lines[1].endswith('<- current'))
        self.assertIn('mean 620, best 640', out.getvalue())
        self.assertNotIn('900', out.getvalue())

    def test_the_simulator_forecast_plays_live_mode_and_judges_the_target(self):
        import argparse
        seen = []

        def fake_run(root, candidate, champion, seed, options):
            seen.append((candidate['params'], options.live_flaws, options.delay_frame))
            return {'valid': True, 'score': 560 + seed % 7, 'fuel_by_period': {'auto': 50, 'endgame': 130}}
        args = argparse.Namespace(params='{"full_return": true}', seeds=8, workers=2, target=700.)
        out = io.StringIO()
        with patch.object(train, 'run_sim', fake_run), patch.object(train, 'load_json', return_value={}), \
                patch.object(train, 'focus_model', return_value={'id': 'f', 'name': 'focus', 'params': {}}), \
                redirect_stdout(out):
            self.assertEqual(train.focus_sim(args), 0)
        self.assertEqual(len(seen), 8)
        self.assertEqual(seen[0], ({'full_return': True}, True, True))
        self.assertIn('Simulator, live mode: mean', out.getvalue())
        self.assertIn('below 700', out.getvalue())
        seeds = []
        held = argparse.Namespace(params=None, seeds=8, workers=2, target=0., held_out=True)
        with patch.object(train, 'run_sim', lambda root, candidate, champion, seed, options: seeds.append(seed) or
                          {'valid': True, 'score': 600, 'fuel_by_period': {}}), \
                patch.object(train, 'load_json', return_value={}), \
                patch.object(train, 'focus_model', return_value={'id': 'f', 'name': 'focus', 'params': {}}), \
                redirect_stdout(io.StringIO()):
            train.focus_sim(held)
        self.assertEqual(sorted(seeds), list(train.HELD_OUT_SEEDS))
        self.assertFalse(set(seeds) & set(range(72601, 72625)))
        options = argparse.Namespace(pose='0,0,0', delay_frame=True, hopper_occlusion=True, live_flaws=True)
        command = train.sim_command(Path(__file__).resolve().parent, {'params': {}}, {'route': 'r.json', 'adapter': 'a.json'}, 1, options)
        self.assertIn('--live', command)


class TargetCheck(TestCase):
    """`focus --target` stops a batch once its matches settle which side of the target the model is on."""

    def test_the_first_604_batch_is_below_700_after_four_matches(self):
        batch = [645, 616, 657, 632, 513, 613, 641, 639, 593, 638]
        self.assertEqual(train.target_check(batch[:3], 700)[0], 'evaluate')
        result, low, high = train.target_check(batch[:4], 700)
        self.assertEqual(result, 'below')
        self.assertLess(high, 700)

    def test_a_model_well_above_the_target_is_confirmed(self):
        self.assertEqual(train.target_check([760, 745, 770, 755], 700)[0], 'above')

    def test_a_model_near_the_target_keeps_playing(self):
        self.assertEqual(train.target_check([690, 710, 700, 705, 695, 715], 700)[0], 'evaluate')

    def test_a_wide_spread_or_one_outlier_cannot_settle_it(self):
        self.assertEqual(train.target_check([560, 580, 590, 1000], 700)[0], 'evaluate')
        self.assertEqual(train.target_check([760, 770, 780, 300], 700)[0], 'evaluate')

    def test_no_target_never_stops(self):
        result, low, high = train.target_check([500, 510, 505, 495, 500], 0)
        self.assertEqual(result, 'evaluate')
        self.assertLess(low, 502)
        self.assertGreater(high, 502)

    def test_against_the_version_before(self):
        before = [645, 616, 657, 632, 513, 613, 641, 639, 593, 638, 671, 640, 592, 590, 584, 574, 542, 660, 595, 454]
        gap, low, high = train.versus([660, 640, 687, 585], before)
        self.assertAlmostEqual(gap, 39, delta=1)
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        gap, low, high = train.versus([720, 735, 700, 745, 710, 730], before)
        self.assertGreater(low, 0)
        self.assertIsNone(train.versus([], before))

    def test_the_report_shows_the_range_and_the_verdict(self):
        rows = [{'time': '2026-12-09T12:00:00', 'kind': 'live', 'focus': True, 'valid': True, 'score': score,
                 'candidate': {'id': 'new', 'params': {}}, 'fuel_by_period': None} for score in (600, 610, 590, 620)]
        out = io.StringIO()
        with patch.object(train, 'FOCUS_FILE', Path(__file__)), patch.object(train, 'focus_model', return_value={'id': 'new'}), \
                redirect_stdout(out):
            train.print_focus(rows, target=700)
        self.assertIn('true average 568-642 (95%, 4 matches): below 700', out.getvalue())

if __name__ == '__main__':
    main()
