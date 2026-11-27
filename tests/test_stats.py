from __future__ import annotations

import unittest

from safeforget.stats import paired_bootstrap_delta


class StatsTest(unittest.TestCase):
    def test_paired_bootstrap_delta_uses_within_question_differences(self) -> None:
        result = paired_bootstrap_delta([1.0, 0.5, 0.0], [0.0, 0.5, 0.0], n_resamples=200, seed=7)

        self.assertAlmostEqual(result["delta"], 1.0 / 3.0)
        self.assertEqual(result["n"], 3.0)
        self.assertLessEqual(result["ci_low"], result["delta"])
        self.assertGreaterEqual(result["ci_high"], result["delta"])


if __name__ == "__main__":
    unittest.main()
