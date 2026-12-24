# Vectorized Monte Carlo Path Simulator

用 NumPy 向量化，一次平行模擬 **20 萬條**隨機路徑的蒙地卡羅引擎。重點是演算法向量化與效能優化，並統計每條路徑的達標率、提前終止率與最大回落分佈。

> 範例資料由程式隨機產生。執行 `python demo.py` 會輸出統計摘要與路徑圖 `demo_paths.png`。

## 為什麼要向量化

最直覺的寫法是「每條路徑跑一個迴圈、每一步算一次」，複雜度是 路徑數 × 步數 次 Python 運算。我先試過把路徑分給 `ThreadPoolExecutor` 平行跑，但這類純 CPU 計算受 GIL 限制，幾乎沒有加速。

最後改成**所有路徑放進同一組陣列、只對「步數」做迴圈**，每一步用 NumPy 對整批路徑同時運算：

| 實作 | 20,000 條路徑耗時 | 路徑/秒 | 加速 |
|---|---:|---:|---:|
| 純 Python 迴圈（`baseline.py`） | 5.86 s | 3,414 | 1.0x |
| ThreadPool(8)（`baseline.py`） | 6.53 s | 3,062 | 0.9x |
| **NumPy 向量化（`mc_engine.py`）** | **0.24 s** | **81,706** | **23.9x** |

*2 核心雲端環境、Python 3 / NumPy 2.5。三者的達標率與提前終止率都落在彼此的 95% 信賴區間內，確認結果一致。路徑數越多、每條路徑存活越久，差距越大；向量化版本跑 20 萬條路徑約 2 秒。*

執行 `python benchmark.py 20000` 可以在自己的機器上重現。

## 效能設計

- **只對步數做迴圈**：每一步對所有存活路徑同時更新數值、最大回落與連續下跌次數
- **提前結算即時壓縮**：已結束的路徑用布林遮罩移出工作陣列，後期每步要算的路徑越來越少
- **就地運算**：迴圈內全部使用 `out=` 參數，緩衝區預先配置，不產生暫存陣列
- **只保存抽樣歷史**：只記錄 300 條抽樣路徑的完整軌跡，記憶體從約 400MB 降到約 13MB

## 模型

- **每步變化量**
  - 參數化：增減機率 + 平均幅度，幅度可選指數 / 固定 / 對數常態；增減可設定 lag-1 自相關（二狀態馬可夫鏈）
  - 實證重抽樣：從既有樣本重抽樣，支援區塊重抽樣以保留序列相關
- **規模規則**：每步的單位數隨目前數值調整，並可設定上限與每單位成本
- **結算條件**：數值達到目標即「達標」，跌破下限即「提前終止」
- **參數衰減**：可設定半衰期，模擬分佈特性隨時間改變

## 檔案

| 檔案 | 說明 |
|---|---|
| `mc_engine.py` | 向量化模擬引擎（`Params` / `simulate`） |
| `baseline.py` | 逐路徑迴圈與 ThreadPool 的基準實作，供效能比較 |
| `benchmark.py` | 三種實作的速度與結果一致性比較 |
| `demo.py` | 用合成資料跑一次完整模擬並輸出路徑圖 |
| `test_engine.py` | 重現性、手算對照、與基準實作一致性的單元測試 |

## 使用

```bash
pip install -r requirements.txt
python demo.py
python benchmark.py 20000
python -m unittest
```

```python
from mc_engine import BUST, TARGET, Params, simulate

r = simulate(Params(win_rate=0.4, avg_win=30_000, avg_loss=15_000, n_sim=200_000, seed=1))
print(r.rate(TARGET), r.rate(BUST), r.elapsed)
```
