import unittest

import numpy as np

from src.locomotion import (
    FOOT_NAMES, VARIANTS, critic_input, diagonal_cost, foot_inputs, load_cost, reward_delta,
)


class GaitCosts(unittest.TestCase):
    def test_independent_foot_orders_and_vector_norms(self):
        forces = [[[0, 0, 9], [3, 4, 0], [0, 0, 6], [0, 0, 7]]]
        velocity = [[[0, 3, 40], [0, 2, 30], [0, 1, 20], [0, 0, 10]]]
        force, speed = foot_inputs(
            forces, velocity, (FOOT_NAMES[3], *FOOT_NAMES[:3]), FOOT_NAMES[::-1]
        )
        np.testing.assert_array_equal(force, [[5, 6, 7, 9]])
        np.testing.assert_array_equal(speed, [[0, 1, 2, 3]])
        with self.assertRaises(ValueError):
            foot_inputs(forces, velocity, [FOOT_NAMES[0]] * 4)

    def test_diagonal_support_and_strict_contact_threshold(self):
        force = [
            [20, 1, 1, 20], [0, 20, 20, 0],  # either diagonal
            [20, 0, 20, 0], [20, 20, 0, 0],  # same side or both front
            [0, 0, 0, 0], [20, 20, 20, 20], [20, 0, 0, 0],
        ]
        cost = diagonal_cost(force, [[0.5, 0, 0]] * len(force))
        np.testing.assert_allclose(cost, [0, 0, 1, 1, 0.5, 0.5, 0.75])

    def test_gate_uses_commanded_translation_only(self):
        command = [[0, 0, 1], [0.2, 0, 0], [0, 0.325, 0], [0.3, 0.4, 0]]
        cost = diagonal_cost([[12, 12, 0, 0]] * 4, command)
        np.testing.assert_allclose(cost, [0, 0, 0.5, 1])

    def test_load_caps_and_denominator_floor(self):
        force = [[0, 1, 0, 0], [10, 0, 0, 0], [500, 60, 0, 0]]
        speed = [[2, 2, 2, 2], [1, 8, 8, 8], [3, 1, 0, 0]]
        np.testing.assert_allclose(load_cost(force, speed), [0, 0.25, 3])
        with self.assertRaises(ValueError):
            load_cost(force, speed[:1])

    def test_added_reward_includes_control_dt_once(self):
        args = ([[20, 20, 0, 0]], [[1, 1, 0, 0]], [[0.5, 0, 0]])
        self.assertEqual(len(VARIANTS), 8)
        for variant in VARIANTS:
            rate = {"sync": -0.12, "reward": -0.72, "combo": -0.72}.get(variant, 0)
            with self.subTest(variant=variant):
                np.testing.assert_allclose(reward_delta(*args, variant), [rate * 0.02])


class CriticAblation(unittest.TestCase):
    def setUp(self):
        self.actor = np.full((2, 45), -7.0)
        self.raw = np.arange(120).reshape(2, 60)
        self.actor[:, 6:9] = self.raw[:, 9:12]
        self.force = [[80, 0, 320, 160]] * 2
        self.speed = [[0.5, 1.5, 4, 0]] * 2

    def test_fixed_width_routing_and_masks(self):
        old_actor = self.actor.copy()
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                critic = critic_input(self.actor, self.raw, self.force, self.speed, variant)
                self.assertEqual(critic.shape, (2, 68))
                clean = self.raw[:, [*range(3, 36), *range(48, 60)]]
                shared = self.actor if variant == "sym" else clean
                np.testing.assert_array_equal(critic[:, :45], shared)
                extra = self.raw[:, [0, 1, 2, *range(36, 48)]]
                if variant in ("sym", "clean"):
                    extra = np.zeros_like(extra)
                np.testing.assert_array_equal(critic[:, 45:60], extra)
                foot = [[1, 0, 3, 2, 0.5, 1.5, 3, 0]] * 2
                if variant not in ("contact", "combo"):
                    foot = np.zeros_like(foot)
                np.testing.assert_array_equal(critic[:, 60:], foot)
        np.testing.assert_array_equal(self.actor, old_actor)

    def test_misaligned_critic_rows_fail_early(self):
        with self.assertRaisesRegex(ValueError, "commands"):
            critic_input(self.actor, self.raw[::-1], self.force, self.speed, "contact")
