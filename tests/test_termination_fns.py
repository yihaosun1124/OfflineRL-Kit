import unittest

from offlinerlkit.utils.termination_fns import get_termination_fn


class GetTerminationFnTest(unittest.TestCase):
    def test_unknown_task_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            get_termination_fn("unsupported-task-v0")
        self.assertIn("unsupported-task-v0", str(ctx.exception))

    def test_known_task_returns_callable(self):
        self.assertTrue(callable(get_termination_fn("hopper-medium-v2")))


if __name__ == "__main__":
    unittest.main()
