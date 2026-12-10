import json
from pathlib import Path
import sys
import tempfile
from unittest import TestCase, main


sys.path.insert(0, str(Path(__file__).parent))
from frsim_replay_fuel import hub_rests, layout, read_keyframes, read_trace  # noqa: E402

REPLAY = Path(__file__).parents[2] / 'expert-replays' / 'rebuilt-2026-11-05-0908-4414.frcreplay'


class ExpertReplayFuel(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = list(read_keyframes(REPLAY))

    def test_keyframes_carry_every_fuel_and_the_hopper(self):
        self.assertEqual(len(self.frames[0][4]), 504)
        start = self.frames[0][3]
        self.assertAlmostEqual(start[0] / 2000, -3.77, places=2)  # the robot's start pose, x
        self.assertEqual(start[13], 8)                            # preload
        self.assertEqual(start[14], 115)                          # 4414's capacity in FRSim

    def test_start_layout_matches_the_field(self):
        self.assertEqual(layout(self.frames)['auto'], [24, 0, 200, 200, 0, 24])

    def test_fuel_comes_to_rest_close_to_the_hub(self):
        rests = hub_rests(self.frames)
        past = sorted(r[0] for r in rests)
        side = sorted(abs(r[1]) for r in rests)
        self.assertGreater(len(past), 1000)
        self.assertAlmostEqual(past[len(past) // 2], 2.41, delta=.1)
        self.assertAlmostEqual(side[len(side) // 2], .8, delta=.1)


class SimulatorTrace(TestCase):
    def test_trace_rows_are_thinned_to_keyframe_spacing(self):
        rows = [{'t': t / 10, 'phase': 'auto', 'fuel': 0, 'all': [[-3.6, .8, 0] if t < 10 else [-1.2, .075, .1], None]}
                for t in range(40)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'trace.jsonl'
            path.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
            frames = read_trace(path)
        self.assertEqual([round(f[0], 1) for f in frames], [0.0, 1.3, 2.6, 3.9])
        rests = hub_rests(frames)
        self.assertEqual(len(rests), 1)
        self.assertAlmostEqual(rests[0][0], 2.445, places=3)


if __name__ == '__main__':
    main()
