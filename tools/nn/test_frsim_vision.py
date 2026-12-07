from unittest import TestCase

import numpy as np

from frsim_live_vision import BUMP_HEIGHT, BUMP_HALF_DEPTH, FUEL_RADIUS, HUB_X, fuel_surface_depth


class FuelProjectionTest(TestCase):
    def test_ball_centers_on_both_bump_faces_project_to_the_raised_surface(self):
        for hub in (-HUB_X, HUB_X):
            for dx in (-.37, -.09, .10, .34):
                with self.subTest(hub=hub, dx=dx):
                    center = np.array([hub + np.sign(dx) * 3.1, 2.53, 1.55])
                    elevation = BUMP_HEIGHT * (1 - abs(dx) / BUMP_HALF_DEPTH)
                    point = np.array([hub + dx, FUEL_RADIUS + elevation, 1.52])
                    rays = ((point - center) / 4.3)[None, :]
                    np.testing.assert_allclose(fuel_surface_depth(center, rays), [4.3])

    def test_ball_under_the_trench_projects_to_the_carpet(self):
        center = np.array([-7., 2.53, 3.35])
        point = np.array([-HUB_X, FUEL_RADIUS, 3.35])
        np.testing.assert_allclose(fuel_surface_depth(center, (point - center)[None, :]), [1.])
