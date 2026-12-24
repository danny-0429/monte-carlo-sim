# -*- coding: utf-8 -*-
"""引擎的基本測試：python -m unittest"""
import unittest

import numpy as np

from baseline import simulate_loop
from mc_engine import BUST, OPEN, TARGET, Params, simulate


class TestEngine(unittest.TestCase):
    def test_same_seed_same_result(self):
        p = Params(n_sim=2_000, n_steps=300, seed=1)
        np.testing.assert_array_equal(simulate(p).capital, simulate(p).capital)

    def test_outcome_rates_sum_to_one(self):
        r = simulate(Params(n_sim=2_000, n_steps=300, seed=1))
        self.assertAlmostEqual(sum(r.rate(k) for k in (TARGET, BUST, OPEN)), 1.0)

    def test_always_win_hand_calculation(self):
        # 每步固定 +10,000、只有 1 單位：5 步後應為 1,050,000
        r = simulate(Params(n_sim=10, n_steps=5, win_rate=1.0, avg_win=10_000,
                            dist="fixed", max_lots=1, seed=1))
        np.testing.assert_allclose(r.capital, 1_050_000)
        np.testing.assert_allclose(r.mdd, 0)

    def test_matches_loop_baseline(self):
        p = Params(n_sim=3_000, n_steps=500, seed=1)
        fast = simulate(p).rate(BUST)
        slow = np.mean(simulate_loop(p, seed=1)["outcome"] == BUST)
        self.assertLess(abs(fast - slow), 0.03)

    def test_invalid_params_raise(self):
        with self.assertRaises(ValueError):
            Params(dist="unknown")
        with self.assertRaises(ValueError):
            Params(dist="bootstrap")


if __name__ == "__main__":
    unittest.main()
