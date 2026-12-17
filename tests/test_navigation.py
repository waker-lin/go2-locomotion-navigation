import unittest

import numpy as np

from src.active_batch import pack_fdm
from src.geometry import geometry_cost, obstacle_xy
from src.route_guidance import RouteGuide, distance_field, shortest_path


class ActiveBatch(unittest.TestCase):
    def setUp(self):
        env = np.arange(4)
        self.obs = {
            "start": np.column_stack([env, env * 0]),
            "goal": np.column_stack([env + 5, env * 0]),
            "resample_population": env % 2 == 0,
            "states": env[:, None, None] + 10,
            "proprio_obs": env[:, None, None] + 20,
            "extero_obs": env[:, None, None] + 30,
            "add_extero_obs": env[:, None] + 40,
        }

    def test_noncontiguous_reversed_ids_against_full_batch(self):
        # Sentinel observations make wrong reads visible without trained weights.
        ids = [3, 1]
        packed = pack_fdm(self.obs, ids)
        for field in ("states", "proprio_obs", "extero_obs", "add_extero_obs"):
            expected = self.obs[field][ids]
            legacy = self.obs[field][:len(ids)]
            self.assertFalse(np.array_equal(legacy, expected))
            np.testing.assert_array_equal(packed[field], expected)
        for field in ("start", "goal", "resample_population"):
            self.assertIs(packed[field], self.obs[field])

        # Eight candidates, four environments, ten future speed commands.
        actions = np.arange(8 * 4 * 10 * 3).reshape(8, 4, 10, 3)

        def sentinel_inputs(scene, candidates):
            # Candidate axis is outermost on input. Model rows are env-major.
            batch = candidates.shape[1]
            memory = np.repeat(scene["states"][:batch], len(candidates), axis=0)
            order = candidates.swapaxes(0, 1).reshape(-1, 10, 3)
            return (memory + order).reshape(batch, -1, 10, 3)

        reference = sentinel_inputs(self.obs, actions)[ids]
        self.assertFalse(np.array_equal(sentinel_inputs(self.obs, actions[:, ids]), reference))
        np.testing.assert_array_equal(sentinel_inputs(packed, actions[:, ids]), reference)

    def test_invalid_ids_and_double_pack(self):
        for ids in ([], [2, 2], [-1], [4], [1.5], [True]):
            with self.subTest(ids=ids), self.assertRaises((IndexError, ValueError)):
                pack_fdm(self.obs, ids)
        with self.assertRaisesRegex(ValueError, "entire scene"):
            pack_fdm(pack_fdm(self.obs, [3, 1]), [0])


class VisibleGeometry(unittest.TestCase):
    def test_invalid_and_low_hits_are_ignored(self):
        hits = [[0, 0, np.inf], [np.nan, 0, 1], [1, 2, 0.2], [3, 4, 0.201]]
        np.testing.assert_array_equal(obstacle_xy(hits, 0), [[3, 4]])

    def test_segment_interpolation_and_global_obstacle_ids(self):
        # The obstacle lies between endpoints at 40% of a 5 m segment.
        start = np.zeros((4, 2))
        hits = np.array([[[2.0, y, 1.0]] for y in (3.0, 0.8, 3.0, 0.0)])
        states = np.array([[[[5.0, 0]], [[0, 5.0]]]] * 2)
        cost = geometry_cost(states, start, hits, np.zeros(4), [3, 1])
        self.assertEqual(cost.shape, (2, 2, 1))
        np.testing.assert_allclose(cost[..., 0], [[1046, 0], [6, 0]])


class GridGuide(unittest.TestCase):
    def test_distance_field_and_diagonal_edges(self):
        occupied = np.zeros((4, 5), dtype=bool)
        occupied[0, 0] = True
        self.assertEqual(distance_field(occupied)[3, 4], 5.0)
        occupied[3, 3] = True
        self.assertEqual(distance_field(occupied)[3, 4], 1.0)
        cost = np.ones((3, 3))
        path = shortest_path(cost, (0, 0), (2, 2))
        np.testing.assert_array_equal(path, [[0, 0], [1, 1], [2, 2]])
        cost[1, :] = np.inf
        self.assertIsNone(shortest_path(cost, (0, 0), (2, 2)))

    def test_route_around_obstacle_and_persistent_memory(self):
        guide = RouteGuide([0, 0], [4, 0])
        first, stalled = guide.update([0, 0], [[1.5, 0.25, 0.21]], 0)
        self.assertFalse(stalled)
        # Golden waypoint from the original geometric planner, asymmetric layout.
        np.testing.assert_allclose(first, [1.3, -0.8])
        second, _ = guide.update([0.05, 0.02], np.empty((0, 3)), 0)
        np.testing.assert_allclose(second, first)
        self.assertEqual(guide.occupied.sum(), 1)
        self.assertEqual(guide.fallbacks, 0)

    def test_unreachable_goal_falls_back_to_direct_goal(self):
        guide = RouteGuide([0, 0], [4, 0])
        waypoint, _ = guide.update([0, 0], [[4, 0, 0.5]], 0)
        np.testing.assert_array_equal(waypoint, [4, 0])
        self.assertEqual(guide.fallbacks, 1)

    def test_stationary_reset_respects_cooldown(self):
        guide = RouteGuide([0, 0], [4, 0])
        outcomes = [guide.update([0, 0], np.empty((0, 3)), 0) for _ in range(49)]
        self.assertEqual([i for i, (_, stall) in enumerate(outcomes, 1) if stall], [22, 48])
        self.assertEqual(guide.stall_count, 2)
