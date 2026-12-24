# -*- coding: utf-8 -*-
"""
效能比較用的基準實作：與 mc_engine.simulate 相同的規則，但「一條路徑一條路徑」地跑。

  * simulate_loop        純 Python 雙層迴圈（路徑 × 步數）
  * simulate_threadpool  把路徑切塊丟給 ThreadPoolExecutor

只支援參數化損益（指數分佈幅度、無自相關、無優勢衰減），足以做公平的效能比較。
"""

from __future__ import annotations

import math
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from mc_engine import BUST, OPEN, TARGET, Params


def _one_path(p: Params, rng: random.Random):
    tpy = max(p.steps_per_year, 1e-9)
    cap = peak = p.initial_capital
    mdd = 0.0
    run = streak = 0
    cost = p.cost_per_lot
    for step in range(1, p.n_steps + 1):
        lots = math.floor(cap / p.compound_interval)
        if p.margin_per_lot > 0:
            lots = min(lots, math.floor(cap * p.margin_usage / p.margin_per_lot))
        lots = min(max(lots, 1), p.max_lots)

        win = rng.random() < p.win_rate
        mag = rng.expovariate(1.0)
        pnl = mag * (p.avg_win if win else -p.avg_loss)
        cap += (pnl - cost) * lots

        peak = max(peak, cap)
        mdd = max(mdd, (peak - cap) / peak)
        run = 0 if win else run + 1
        streak = max(streak, run)

        target = p.target_limit * (1 + p.inflation) ** (step / tpy)
        if cap >= target:
            return cap, mdd, streak, step, TARGET
        if cap < p.bust_limit or (p.margin_per_lot > 0 and cap < p.margin_per_lot):
            return cap, mdd, streak, step, BUST
    return cap, mdd, streak, p.n_steps, OPEN


def _chunk(p: Params, n: int, seed: int):
    rng = random.Random(seed)
    return [_one_path(p, rng) for _ in range(n)]


def _pack(rows):
    a = np.array(rows, dtype=float)
    return {"capital": a[:, 0], "mdd": a[:, 1], "streak": a[:, 2],
            "settled": a[:, 3], "outcome": a[:, 4].astype(np.int8)}


def simulate_loop(p: Params, seed: int = 0):
    return _pack(_chunk(p, p.n_sim, seed))


def simulate_threadpool(p: Params, workers: int = 8, seed: int = 0):
    size = math.ceil(p.n_sim / workers)
    sizes = [min(size, p.n_sim - i * size) for i in range(workers)]
    with ThreadPoolExecutor(workers) as ex:
        parts = ex.map(_chunk, [p] * workers, [s for s in sizes if s > 0],
                       [seed + i for i in range(workers)])
        rows = [r for part in parts for r in part]
    return _pack(rows)
