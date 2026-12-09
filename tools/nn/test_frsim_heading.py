import math
from unittest import TestCase

from frsim_live_vision import green_rail_trusted
from frsim_world_pose import (
    DEAD_RECKONING_S, TURN_DEADBAND, TURN_GAIN, TURN_LAG_S, TURN_LATENCY_S, Heading, turn_rate, wrap,
)


def held_turn(rate, seconds):
    """Rotation from a yaw rate held for `seconds` after starting at rest, through the response lag."""
    return rate * (seconds - TURN_LAG_S * (1 - math.exp(-seconds / TURN_LAG_S)))


class TurnRateTest(TestCase):
    def test_small_stick_values_do_not_turn_frsim(self):
        self.assertEqual(turn_rate(TURN_DEADBAND - .01), 0.)
        self.assertEqual(turn_rate(-.05), 0.)

    def test_rate_grows_past_the_deadband_in_both_directions(self):
        self.assertAlmostEqual(turn_rate(1.), TURN_GAIN * (1 - TURN_DEADBAND))
        self.assertAlmostEqual(turn_rate(-.6), -TURN_GAIN * (.6 - TURN_DEADBAND))


class HeadingTest(TestCase):
    def test_a_turn_command_carries_the_heading_after_its_latency(self):
        heading = Heading()
        self.assertEqual(heading.observe(0., 1., 'rear_rail'), (1., 0., 'rear_rail', 0.))
        heading.command(.1, .6)
        yaw, omega, source, age = heading.observe(1.5, None)
        expected = 1. + held_turn(turn_rate(.6), 1.5 - .1 - TURN_LATENCY_S)
        self.assertAlmostEqual(yaw, wrap(expected), places=6)
        self.assertAlmostEqual(omega, turn_rate(.6), places=3)
        self.assertEqual((source, age), ('turn_estimate', 1.5))

    def test_the_turn_stops_when_the_input_lease_expires(self):
        heading = Heading()
        heading.observe(0., 0.)
        heading.command(0., 1., until=.42)
        yaw, omega, _, _ = heading.observe(3., None)
        held = held_turn(turn_rate(1.), .42)
        coast = turn_rate(1.) * (1 - math.exp(-.42 / TURN_LAG_S)) * TURN_LAG_S
        self.assertAlmostEqual(yaw, wrap(held + coast), places=4)
        self.assertAlmostEqual(omega, 0., places=6)

    def test_a_newer_command_replaces_the_older_lease_expiry(self):
        heading = Heading()
        heading.observe(0., 0.)
        heading.command(0., 1., until=.42)
        heading.command(.2, 1., until=.62)
        self.assertEqual([round(t, 3) for t, _ in heading.pending], [.17, .37, .79])

    def test_a_reading_far_from_the_carried_heading_needs_a_second_reading_to_agree(self):
        heading = Heading()
        heading.observe(0., 0.)
        self.assertEqual(heading.observe(.2, 1.6)[2], 'turn_estimate')
        yaw, _, source, age = heading.observe(.4, 1.62)
        self.assertEqual((source, age), ('rear_rail', 0.))
        self.assertAlmostEqual(yaw, 1.62)

    def test_a_reading_near_the_carried_heading_is_taken(self):
        heading = Heading()
        heading.observe(0., 0.)
        self.assertEqual(heading.observe(.2, .3, 'violet_rear_rail')[2], 'violet_rear_rail')

    def test_the_heading_is_dropped_long_after_the_last_trusted_reading(self):
        heading = Heading()
        heading.observe(0., .5)
        self.assertEqual(heading.observe(DEAD_RECKONING_S - 1, None)[2], 'turn_estimate')
        self.assertEqual(heading.observe(DEAD_RECKONING_S + 1, None), (None, None, 'unknown', None))
        self.assertEqual(heading.observe(DEAD_RECKONING_S + 1.2, -2.)[0], -2.)

    def test_nothing_is_reported_before_the_first_reading(self):
        heading = Heading()
        heading.command(0., 1.)
        self.assertEqual(heading.observe(1., None), (None, None, 'unknown', None))


class GreenRailTrustTest(TestCase):
    def test_green_readings_are_trusted_while_the_blue_hub_is_lit(self):
        for phase in ('auto', 'transition', 'shift2', 'shift4', None):
            self.assertTrue(green_rail_trusted(phase, None))
        self.assertTrue(green_rail_trusted('shift1', True))

    def test_green_readings_are_ignored_in_dark_shifts_and_end_game(self):
        self.assertFalse(green_rail_trusted('shift1', False))
        self.assertFalse(green_rail_trusted('shift3', None))
        self.assertFalse(green_rail_trusted('endgame', True))
