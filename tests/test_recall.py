import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from prism.recall import Recall, sample
from prism.experiment import run


class RecallTest(unittest.TestCase):
    def test_sampling_and_attention(self):
        b = sample(np.random.default_rng(1), 20, 8)
        self.assertTrue(np.all(b.keys[np.arange(20), b.target] == b.query))
        self.assertTrue(np.allclose(Recall().attention(b).sum(1), 1))
        self.assertTrue(all(len(set(x)) == 8 for x in b.keys))

    def test_gradient(self):
        b = sample(np.random.default_rng(3), 25, 8)
        m = Recall(3)
        before = m.q.copy()
        epsilon = 1e-5
        k = (int(b.query[0]), 0)
        def loss():
            return -np.log(m.attention(b)[np.arange(25), b.target]).mean()
        m.q[k] += epsilon
        plus = loss()
        m.q[k] -= 2 * epsilon
        minus = loss()
        m.q[k] += epsilon
        m.step(b, lr=1)
        self.assertAlmostEqual((before-m.q)[k], (plus-minus)/(2*epsilon), places=7)

    def test_learns_and_intervenes(self):
        m = Recall(42)
        rng = np.random.default_rng(44)
        test = sample(np.random.default_rng(45), 256, 16)
        before = m.evaluate(test)["accuracy"]
        for _ in range(400):
            m.step(sample(rng, 128, 8))
        metrics = m.evaluate(test)
        self.assertGreater(metrics["accuracy"], max(.8, before))
        self.assertEqual(metrics["accuracy"], metrics["patched_accuracy_against_original"])
        self.assertLess(metrics["corrupted_accuracy_against_original"], .2)

    def test_reproducible_run(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            x = run(a, seed=7, n_eval=20, steps=10, seeds=1)
            y = run(b, seed=7, n_eval=20, steps=10, seeds=1)
            self.assertEqual(x["csv_sha256"], y["csv_sha256"])
            with (Path(a)/"recall.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 10)


if __name__ == "__main__":
    unittest.main()
