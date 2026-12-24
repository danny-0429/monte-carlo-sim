# -*- coding: utf-8 -*-
"""
向量化蒙地卡羅路徑模擬引擎

每一步依目前數值決定單位數，再加上隨機損益，直到達標、觸及下限或期滿。
一次平行推進數十萬條路徑，輸出達標率、破產率、最大回撤分佈與達標時間。

損益來源二選一：
  * 參數化     指定勝率與平均盈虧，幅度取自指數 / 固定 / 對數常態分佈，
               勝負可設定 lag-1 自相關（二狀態馬可夫鏈）
  * 實證重抽樣  從給定的單筆損益樣本重抽樣（IID 或區塊重抽樣），不假設分佈形狀

效能設計：
  1. 所有路徑以 NumPy 陣列同步推進，迴圈只跑「步數」而不是「路徑數 × 步數」
  2. 已結算（達標 / 破產）的路徑即時以遮罩移出工作陣列，越後期越快
  3. 迴圈內一律就地運算（out= 參數），緩衝區預先配置，不產生暫存陣列
  4. 只保存少量抽樣路徑的完整歷史，記憶體從 ~400MB 降到 ~13MB
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

OPEN, TARGET, BUST = 0, 1, 2        # outcome 代碼：期滿未結算 / 達標 / 破產


# ======================================================================
# 參數與結果
# ======================================================================

@dataclass
class Params:
    # --- 單筆損益（dist="bootstrap" 時前三項不使用）---
    win_rate: float = 0.40
    avg_win: float = 30_000
    avg_loss: float = 15_000
    dist: str = "exp"                  # exp | fixed | lognorm | bootstrap
    lognorm_sigma: float = 1.0
    stop_loss: float = 0.0             # 單位停損上限，0=無
    gap_prob: float = 0.0              # 跳空穿價機率
    gap_mult: float = 3.0              # 跳空虧損放大倍數
    autocorr: float = 0.0              # 勝負 lag-1 自相關
    empirical: Optional[np.ndarray] = None    # 重抽樣來源（單位損益）
    block_size: int = 1                # 1=IID，>1=區塊重抽樣

    # --- 規模與成本 ---
    initial_capital: float = 1_000_000
    compound_interval: float = 250_000        # 數值每增加多少加一單位
    margin_per_lot: float = 100_000           # 單位保證金，0=不限
    margin_usage: float = 1.0                 # 保證金使用率上限
    max_lots: int = 1000
    fee: float = 0.0                          # 單位手續費
    slippage: float = 0.0                     # 單位滑價

    # --- 結算條件 ---
    bust_limit: float = 100_000               # 破產門檻
    target_limit: float = 10_000_000          # 達標門檻（隨 inflation 逐年上調）
    inflation: float = 0.02
    edge_half_life: float = 0.0               # 優勢半衰期(年)，0=不衰退

    # --- 模擬規模 ---
    steps_per_year: float = 50.0
    n_steps: int = 2000
    n_sim: int = 200_000
    sample_paths: int = 300
    seed: Optional[int] = None

    def __post_init__(self):
        if self.dist not in ("exp", "fixed", "lognorm", "bootstrap"):
            raise ValueError(f"不支援的 dist：{self.dist!r}")
        if self.dist == "bootstrap" and (self.empirical is None or len(self.empirical) == 0):
            raise ValueError('dist="bootstrap" 需要非空的 empirical 樣本')

    @property
    def cost_per_lot(self) -> float:
        return self.fee + self.slippage


@dataclass
class Result:
    capital: np.ndarray                # 最終數值
    mdd: np.ndarray                    # 最大回撤（占高點比例，數值跌破 0 時會大於 1）
    streak: np.ndarray                 # 最大連續虧損筆數
    settled: np.ndarray                # 結算時的步數
    outcome: np.ndarray                # TARGET / BUST / OPEN
    history: np.ndarray                # (n_steps+1, k) 抽樣路徑，結算後為 NaN
    threshold: np.ndarray              # 每步的目標門檻（含通膨）
    params: Params
    steps_done: int = 0
    elapsed: float = 0.0

    def rate(self, kind) -> float:
        return float(np.count_nonzero(self.outcome == kind)) / self.outcome.size

    def years_of(self, kind) -> np.ndarray:
        return self.settled[self.outcome == kind] / max(self.params.steps_per_year, 1e-9)


# ======================================================================
# 損益產生器
# ======================================================================

class _Generator:
    """每步填入 pnl（單位損益）與 win（是否獲利），並隨路徑結算同步壓縮內部狀態。"""

    def reset(self, n: int, rng) -> None: ...
    def compact(self, keep: np.ndarray) -> None: ...
    def draw(self, rng, pnl, win, decay: float) -> None: ...


class Parametric(_Generator):
    """勝負由二狀態馬可夫鏈決定，幅度取自指定分佈（平均值標準化為 1）。"""

    def __init__(self, p: Params):
        self.p = p
        self.rho = float(np.clip(p.autocorr, -0.999, 0.999))
        self.p_star = breakeven(p)
        self.prev = np.empty(0, dtype=bool)

    def reset(self, n, rng):
        self.prev = rng.random(n) < self.p.win_rate

    def compact(self, keep):
        self.prev = self.prev[keep]

    def _unit(self, rng, out):
        p = self.p
        if p.dist == "fixed":
            out.fill(1.0)
        elif p.dist == "lognorm":
            s = p.lognorm_sigma
            rng.standard_normal(out=out)
            out *= s
            out -= 0.5 * s * s          # E[exp(X)] = 1
            np.exp(out, out=out)
        else:
            rng.standard_exponential(out=out)

    def draw(self, rng, pnl, win, decay):
        p, m = self.p, pnl.size
        wr = self.p_star + (p.win_rate - self.p_star) * decay

        u = rng.random(m)
        if self.rho:
            # a=P(勝|前勝), b=P(勝|前敗)，取 a-b=rho 且平穩分佈=wr
            a = min(max(wr + self.rho * (1 - wr), 0.0), 1.0)
            b = min(max(wr * (1 - self.rho), 0.0), 1.0)
            np.less(u, np.where(self.prev, a, b), out=win)
        else:
            np.less(u, wr, out=win)
        np.copyto(self.prev, win)

        self._unit(rng, pnl)
        pnl *= np.where(win, p.avg_win, -p.avg_loss)
        if p.stop_loss > 0:
            np.maximum(pnl, -p.stop_loss, out=pnl, where=~win)
        if p.gap_prob > 0:
            gap = (rng.random(m) < p.gap_prob) & ~win
            pnl[gap] *= p.gap_mult


class Bootstrap(_Generator):
    """從實證損益樣本重抽樣。停損、跳空、分佈形狀、序列相關都已內含於資料。"""

    def __init__(self, p: Params):
        self.pool = np.ascontiguousarray(p.empirical, dtype=np.float64)
        self.mu = float(self.pool.mean())
        self.blk = max(1, int(p.block_size))
        self.pos = np.empty(0, dtype=np.int64)
        self.start = np.empty(0, dtype=np.int64)

    def reset(self, n, rng):
        self.pos = np.zeros(n, dtype=np.int64)
        self.start = rng.integers(0, self.pool.size, n)

    def compact(self, keep):
        if self.blk > 1:
            self.pos = self.pos[keep]
            self.start = self.start[keep]

    def draw(self, rng, pnl, win, decay):
        m, N = pnl.size, self.pool.size
        if self.blk > 1:
            fresh = self.pos == 0
            if fresh.any():
                self.start[fresh] = rng.integers(0, N, int(fresh.sum()))
            np.copyto(pnl, self.pool[(self.start + self.pos) % N])
            self.pos += 1
            self.pos %= self.blk
        else:
            np.copyto(pnl, self.pool[rng.integers(0, N, m)])
        if decay != 1.0:
            pnl -= self.mu * (1.0 - decay)   # 平均值向 0 收斂，保留分佈形狀
        np.greater(pnl, 0.0, out=win)


def make_generator(p: Params) -> _Generator:
    return Bootstrap(p) if p.dist == "bootstrap" else Parametric(p)


def breakeven(p: Params) -> float:
    """損益兩平勝率：wr*W - (1-wr)*L - cost = 0。"""
    total = p.avg_win + p.avg_loss
    return float(np.clip((p.avg_loss + p.cost_per_lot) / total, 0, 1)) if total > 0 else 1.0


# ======================================================================
# 模擬
# ======================================================================

def simulate(p: Params) -> Result:
    t0 = time.perf_counter()
    rng = np.random.default_rng(p.seed)
    n, tpy = p.n_sim, max(p.steps_per_year, 1e-9)
    gen = make_generator(p)

    # 每步的目標門檻與優勢衰減係數（純量序列，先算好）
    yrs = np.arange(p.n_steps + 1) / tpy
    threshold = p.target_limit * (1 + p.inflation) ** yrs
    decay = (0.5 ** (yrs / p.edge_half_life)) if p.edge_half_life > 0 else np.ones_like(yrs)

    # 每條路徑的最終結果
    capital = np.full(n, p.initial_capital, dtype=float)
    mdd_out = np.zeros(n)
    streak_out = np.zeros(n, dtype=np.int32)
    settled = np.full(n, p.n_steps, dtype=np.int32)
    outcome = np.zeros(n, dtype=np.int8)

    # 工作陣列，只含仍存活的路徑
    idx = np.arange(n)
    cap = np.full(n, p.initial_capital, dtype=float)
    peak = cap.copy()
    mdd = np.zeros(n)
    streak = np.zeros(n, dtype=np.int32)
    run = np.zeros(n, dtype=np.int32)
    gen.reset(n, rng)

    # 只保存抽樣路徑的歷史
    k = int(min(p.sample_paths, n))
    slot = np.full(n, -1, dtype=np.int32)
    slot[rng.choice(n, k, replace=False)] = np.arange(k)
    history = np.full((p.n_steps + 1, k), np.nan, dtype=np.float32)
    history[0] = p.initial_capital

    # 預配置緩衝區，迴圈內一律就地運算
    buf = {name: np.empty(n) for name in ("pnl", "lots", "tmp")}
    buf["win"] = np.empty(n, dtype=bool)

    inv_ci = 1.0 / p.compound_interval
    usage = float(np.clip(p.margin_usage, 1e-6, 1.0))
    inv_mg = usage / p.margin_per_lot if p.margin_per_lot > 0 else 0.0
    cost, max_lots = p.cost_per_lot, float(p.max_lots)
    steps_done = 0

    for step in range(1, p.n_steps + 1):
        m = cap.size
        if m == 0:
            break
        steps_done = step
        pnl, lots, tmp = buf["pnl"][:m], buf["lots"][:m], buf["tmp"][:m]
        win = buf["win"][:m]

        # 部位：複利間隔、保證金、部位上限三重約束
        np.multiply(cap, inv_ci, out=lots)
        np.floor(lots, out=lots)
        if inv_mg:
            np.multiply(cap, inv_mg, out=tmp)
            np.floor(tmp, out=tmp)
            np.minimum(lots, tmp, out=lots)
        np.clip(lots, 1.0, max_lots, out=lots)

        gen.draw(rng, pnl, win, decay[step])
        pnl -= cost                     # 成本按單位計
        pnl *= lots
        cap += pnl

        np.maximum(peak, cap, out=peak)             # 回撤
        np.subtract(peak, cap, out=tmp)
        np.divide(tmp, peak, out=tmp)
        np.maximum(mdd, tmp, out=mdd)

        run += 1                                    # 連續虧損
        run[win] = 0
        np.maximum(streak, run, out=streak)

        sel = slot >= 0                             # 抽樣路徑歷史
        if sel.any():
            history[step, slot[sel]] = cap[sel]

        hit = cap >= threshold[step]                # 結算
        bust = cap < p.bust_limit
        if inv_mg:
            bust |= cap < p.margin_per_lot          # 連一單位保證金都付不出
        bust &= ~hit
        done = hit | bust
        if done.any():
            d = idx[done]
            capital[d], mdd_out[d], streak_out[d] = cap[done], mdd[done], streak[done]
            settled[d] = step
            outcome[d] = np.where(hit[done], TARGET, BUST)

            keep = ~done
            idx, cap, peak = idx[keep], cap[keep], peak[keep]
            mdd, streak, run = mdd[keep], streak[keep], run[keep]
            slot = slot[keep]
            gen.compact(keep)

    if idx.size:                                    # 跑完仍存活 = 未達標
        capital[idx], mdd_out[idx], streak_out[idx] = cap, mdd, streak
        outcome[idx] = OPEN

    return Result(capital, mdd_out, streak_out, settled, outcome, history,
                  threshold, p, steps_done, time.perf_counter() - t0)
