# -*- coding: utf-8 -*-
"""
示範：用「合成」的單筆損益樣本做實證重抽樣，輸出統計摘要與資金路徑圖。

樣本是程式隨機產生的（肥尾、勝率偏低、賺大賠小），不是任何真實交易紀錄。

    python demo.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mc_engine import BUST, FREE, OPEN, Params, simulate


def synthetic_pnl(n=600, seed=7):
    """勝率約 40%；獲利為對數常態（肥右尾），虧損大致被停損截斷。"""
    rng = np.random.default_rng(seed)
    win = rng.random(n) < 0.40
    gains = rng.lognormal(mean=np.log(20_000), sigma=0.9, size=n)
    losses = -np.minimum(rng.exponential(12_000, size=n), 30_000)
    return np.where(win, gains, losses)


def main():
    pool = synthetic_pnl()
    p = Params(dist="bootstrap", empirical=pool, block_size=5,
               fee=200, slippage=1_000, n_sim=200_000, seed=42)
    r = simulate(p)

    yrs_free = r.years_of(FREE)
    print(f"樣本：{pool.size} 筆，勝率 {np.mean(pool > 0):.1%}，單筆期望值 {pool.mean():,.0f}")
    print(f"模擬：{p.n_sim:,} 條路徑，耗時 {r.elapsed:.2f} 秒")
    print(f"達標率 {r.rate(FREE):.2%}｜破產率 {r.rate(BUST):.2%}｜期滿未結算 {r.rate(OPEN):.2%}")
    if yrs_free.size:
        print(f"達標年數 中位數 {np.median(yrs_free):.1f} 年，PR90 {np.percentile(yrs_free, 90):.1f} 年")
    print(f"最大回撤 中位數 {np.median(r.mdd):.1%}，PR95 {np.percentile(r.mdd, 95):.1%}，PR99 {np.percentile(r.mdd, 99):.1%}")

    fig, ax = plt.subplots(figsize=(9, 5))
    yrs = np.arange(r.history.shape[0]) / p.trades_per_year
    ax.plot(yrs, r.history[:, :150], lw=0.6, alpha=0.5)
    ax.plot(yrs, r.threshold, "k--", lw=1.2, label="target (inflation-adjusted)")
    ax.axhline(p.bk_limit, color="r", lw=1, label="bust limit")
    ax.set_yscale("log")
    ax.set_xlim(0, np.nanmax(np.where(np.isnan(r.history).all(axis=1), np.nan, yrs)) + 1)
    ax.set_xlabel("years")
    ax.set_ylabel("capital (log)")
    ax.set_title("Sample capital paths (synthetic data)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig("demo_paths.png", dpi=120)
    print("已輸出 demo_paths.png")


if __name__ == "__main__":
    main()
