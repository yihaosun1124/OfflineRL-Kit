import unittest

import numpy as np

from offlinerlkit.utils.load_dataset import SequenceDataset


def make_dataset(n, terminals=(), timeouts=None):
    obs = np.arange(n, dtype=np.float32).reshape(-1, 1)
    dataset = {
        "observations": obs,
        "next_observations": obs + 1,
        "actions": np.zeros_like(obs),
        "rewards": np.ones(n, dtype=np.float32),
        "terminals": np.zeros(n, dtype=bool),
    }
    dataset["terminals"][list(terminals)] = True
    if timeouts is not None:
        dataset["timeouts"] = np.zeros(n, dtype=bool)
        dataset["timeouts"][list(timeouts)] = True
    return dataset


class SequenceDatasetTest(unittest.TestCase):
    def check_episodes(self, data, expected, **kwargs):
        ds = SequenceDataset(data, max_len=20, **kwargs)
        self.assertEqual([len(t["rewards"]) for t in ds.trajs], expected)
        self.assertEqual(len(ds), sum(expected))
        np.testing.assert_array_equal(
            np.concatenate([t["observations"] for t in ds.trajs]),
            data["observations"][:sum(expected)],
        )
        _, _, mask = ds[expected[0] - 1]
        self.assertEqual(mask.sum().item(), 1)
        self.assertEqual(mask.shape[0], 20)

    def test_custom_horizon(self):
        self.check_episodes(make_dataset(600), [200, 200, 200], max_ep_len=200)

    def test_default_horizon(self):
        self.check_episodes(make_dataset(3000), [1000, 1000, 1000])

    def test_terminal_resets_counter(self):
        self.check_episodes(make_dataset(403, terminals=[2]), [3, 200, 200], max_ep_len=200)

    def test_explicit_timeouts_take_precedence(self):
        self.check_episodes(make_dataset(9, terminals=[1], timeouts=[5, 8]), [2, 4, 3], max_ep_len=1)


if __name__ == "__main__":
    unittest.main()
