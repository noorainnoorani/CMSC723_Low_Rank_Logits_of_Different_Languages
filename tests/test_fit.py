import unittest

import numpy as np

from lrm.analysis import fit_power_law, fit_power_law_centered


class FitPowerLawTest(unittest.TestCase):
    def test_recovers_exact_law_after_dropping_only_sigma1(self):
        # sigma_1 is an outlier; the rest, renumbered 1..n-1, follow the fitted law exactly.
        n, alpha, beta, c = 300, 0.5, 0.2, -1.0
        i = np.arange(1, n)
        tail = np.exp(c - alpha * np.log(i / n) + beta * np.log((n - i) / n))
        a, b, cc = fit_power_law(np.concatenate([[100.0], tail]))
        self.assertAlmostEqual(a, alpha, places=10)
        self.assertAlmostEqual(b, beta, places=10)
        self.assertAlmostEqual(cc, c, places=10)

    def test_ignores_zero_singular_values(self):
        n, alpha, beta = 300, 0.5, 0.2
        i = np.arange(1, n)
        s = np.concatenate([[100.0], np.exp(-alpha * np.log(i / n) + beta * np.log((n - i) / n))])
        expected = fit_power_law(s)
        # Duplicate histories add exact zeros; a centered spectrum has one structural (round-off) zero.
        np.testing.assert_allclose(fit_power_law(np.concatenate([s, [0.0, 1e-14]])), expected)
        np.testing.assert_allclose(fit_power_law_centered(np.concatenate([s, [1e-3]])), expected)


if __name__ == "__main__":
    unittest.main()
