import unittest

import numpy as np

from offlinerlkit.utils.termination_fns import get_termination_fn


class GetTerminationFnTest(unittest.TestCase):
    def test_unknown_task_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            get_termination_fn("unsupported-task-v0")
        self.assertIn("unsupported-task-v0", str(ctx.exception))

    def test_known_task_returns_callable(self):
        self.assertTrue(callable(get_termination_fn("hopper-medium-v2")))


class HopperTerminationFnTest(unittest.TestCase):
    def test_observation_bounds_are_symmetric(self):
        # Each observation has a healthy height and angle.
        next_obs = np.zeros((7, 11))
        next_obs[:, 0] = 1.0
        next_obs[:, 2] = [-101.0, -100.0, -99.0, 0.0, 99.0, 100.0, 101.0]
        done = get_termination_fn("hopper-medium-v2")(
            np.zeros_like(next_obs), np.zeros((7, 3)), next_obs
        )
        np.testing.assert_array_equal(
            done, np.array([[True], [True], [False], [False], [False], [True], [True]])
        )
        self.assertEqual(done.dtype, np.bool_)

    def test_other_termination_conditions_are_preserved(self):
        next_obs = np.zeros((6, 11))
        next_obs[:, 0] = [1.0, 0.7, 1.0, 1.0, 1.0, 1.0]
        next_obs[:, 1] = [0.0, 0.0, 0.2, -0.2, 0.0, 0.0]
        next_obs[4, 2] = np.nan
        next_obs[5, 2] = np.inf
        done = get_termination_fn("hopper-medium-v2")(
            np.zeros_like(next_obs), np.zeros((6, 3)), next_obs
        )
        np.testing.assert_array_equal(
            done, np.array([[False], [True], [True], [True], [True], [True]])
        )


if __name__ == "__main__":
    unittest.main()
