# -*- coding: utf-8 -*-
"""
效能與正確性比較：純 Python 迴圈 vs 執行緒池 vs NumPy 向量化。

    python benchmark.py            # 預設 5,000 條路徑 × 2,000 步
    python benchmark.py 20000      # 指定路徑數

1. 三種實作用同一組參數各跑一次，比較「每秒處理多少條路徑」
2. 比較三者的達標率 / 破產率，確認向量化版本的統計結果與基準一致
"""

import sys
import time
from dataclasses import replace

import numpy as np

from baseline import simulate_loop, simulate_threadpool
from mc_engine import BUST, TARGET, Params, simulate


def rates(outcome):
    n = outcome.size
    f, b = np.count_nonzero(outcome == TARGET) / n, np.count_nonzero(outcome == BUST) / n
    # 二項分佈 95% 信賴區間半寬
    def ci(x):
        return 1.96 * np.sqrt(x * (1 - x) / n)

    return f, ci(f), b, ci(b)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5_000
    p = Params(n_sim=n, n_steps=2000, seed=1, sample_paths=0)

    rows = []
    for name, fn in [("純 Python 迴圈", lambda: simulate_loop(p, seed=1)["outcome"]),
                     ("ThreadPool(8)", lambda: simulate_threadpool(p, 8, seed=1)["outcome"]),
                     ("NumPy 向量化", lambda: simulate(p).outcome)]:
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        rows.append((name, dt, n / dt, *rates(out)))

    base = rows[0][1]
    print(f"\n參數：{n:,} 條路徑 × {p.n_steps:,} 步（每條路徑達標或破產即提前結束）\n")
    print(f"{'實作':<16}{'耗時(秒)':>10}{'路徑/秒':>12}{'加速':>8}   {'達標率':>14}   {'破產率':>14}")
    for name, dt, pps, f, fci, b, bci in rows:
        print(f"{name:<16}{dt:>10.2f}{pps:>12,.0f}{base / dt:>7.1f}x"
              f"   {f:>6.1%} ±{fci:.1%}   {b:>6.1%} ±{bci:.1%}")

    # 向量化版本才跑得動的規模
    big = replace(p, n_sim=200_000)
    t0 = time.perf_counter()
    r = simulate(big)
    dt = time.perf_counter() - t0
    f, fci, b, bci = rates(r.outcome)
    print(f"\n向量化跑 {big.n_sim:,} 條路徑：{dt:.1f} 秒，達標率 {f:.2%} ±{fci:.2%}，破產率 {b:.2%} ±{bci:.2%}")


if __name__ == "__main__":
    main()
