# Final Report: Predicting Stock Returns and Volatility with an LSTM

> For study purposes only. Not financial advice. See also [`PLAN.md`](PLAN.md) and [`../README.md`](../README.md).

## 1. Summary

An LSTM (PyTorch) reads the last 40 days of a stock's returns, volume and indicators and predicts the **next-day
return** and the **volatility over the next 5 days**. Main test: AAPL, 2010-01-04 to 2026-10-22 (4,227 days). The model
was tested once on the most recent, unseen data and compared with simple baselines.

| Target | Result on test data | Meaning |
|---|---|---|
| Volatility | RMSE 0.516 vs 0.537 (training average) and 0.672 (last 5 days). Correlation 0.34, R² 0.076 | Beats both baselines, but only slightly, mostly thanks to 2025 |
| Return | Same error as baselines. Direction right 55.7% vs 56.2% for always "up" (p = 0.61) | No skill. The model almost always says "up" |

Main finding: volatility is partly predictable, tomorrow's return looks like noise, as the efficient-market idea
suggests. We confirmed it with a statistical test.

## 2. What we did

- **Data:** daily prices and volume from Yahoo Finance (`yfinance`), cached as CSV in `data/`.
- **Features (18, all from past data):** 15 stock features and 3 market features, each standardized with
  training-set statistics only. They were chosen to describe four things the next move might depend on: recent
  **direction** (returns, momentum), recent **turbulence** (several volatility measures), **position** relative to
  trend, and the **wider market**. Each feature and why it is included:

  | Feature | What it measures | Why it is useful |
  |---|---|---|
  | `log_ret` | daily log return `ln(Cₜ/Cₜ₋₁)` | the core signal: recent direction and size of moves |
  | `abs_ret` | size of the daily move, ignoring sign | a simple volatility proxy; volatility clusters in time |
  | `vol_chg` | change in log trading volume | volume spikes often mark unusual, more volatile days |
  | `rsi` | RSI(14), 0–1 | momentum / overbought–oversold state |
  | `macd_hist` | MACD histogram, divided by price | trend-change momentum, made comparable across price levels |
  | `volatility_10` | std of log returns over 10 days | short-term realized volatility |
  | `log_vol_22` | log realized volatility over 22 days (~1 month) | slower volatility level; stabilized by the log |
  | `log_parkinson` | log **Parkinson** volatility from the day's High/Low | a daily volatility estimate from the intraday *range*. It uses the whole day's swing, not just the close, so it is statistically more efficient than a close-to-close estimate |
  | `hl_range` | **intraday high-low range** `(High − Low)/Close` | how wide the day traded; a direct, simple measure of that day's uncertainty |
  | `sma_gap_10/20/50` | gap of price from its 10/20/50-day moving average | position relative to short-, medium- and long-term trend |
  | `open_gap` | overnight gap `ln(Openₜ/Cₜ₋₁)` | reaction to news that arrived while the market was closed |
  | `dow_sin`, `dow_cos` | day of week, cyclically encoded | captures any weekly seasonality without a false Mon<Fri ordering |
  | `spy_ret` | S&P 500 (SPY) log return | the broad market's move — the stock's main common factor |
  | `vix_level` | log of the VIX index | the market's expected volatility ("fear gauge") |
  | `vix_chg` | daily change in log VIX | shifts in market-wide risk appetite |

- **Targets:** next-day log return, and log of 5-day volatility.
- **Split:** 40-day windows, split by time 70/15/15 (train/validation/test). Scaler fitted on train only.
- **Model:** LSTM, 1 layer, 32 hidden units, dropout 0.2. Small, because there are only about 3,000 noisy samples.
- **Training:** Huber loss, Adam (lr 3e-4), weight decay 1e-2, batch 64, early stopping (patience 10), seed 42.
- **Evaluation:** RMSE, MAE, MAPE, R² vs training average, correlation, directional accuracy with a binomial test.
- **System:** `main.py` (`train`, `predict`) and a `run.bat` launcher.

The test set is the last 15% of days (624 days from 2024-04-22; 623 used for direction). Not tried: GARCH/ARIMA, tree
models, Transformers.

## 3. Results

<!-- RESULTS:START -->
Source: `outputs/AAPL_lstm_vol/results.json` and `outputs/AAPL_lstm/results.json` (auto-generated).

### Volatility (log units)

| | RMSE | MAE | R² | Correlation |
|---|---|---|---|---|
| **MODEL** | **0.501** | **0.400** | **0.120** | **0.360** |
| TRAIN_MEAN | 0.534 | 0.414 | 0.000 | – |
| TRAILING_5D | 0.667 | 0.521 | -0.562 | 0.220 |

### Return

| | Return RMSE | Return MAE | Direction correct % |
|---|---|---|---|
| **MODEL** | 0.017580 | 0.011856 | 55.0 |
| ZERO (tomorrow = today) | 0.017624 | 0.011913 | – |
| TRAIN_MEAN | 0.017595 | 0.011839 | 55.0 |
| ALWAYS_UP | 0.017624 | 0.011913 | 55.0 |

Direction right on 342 of 622 days. Always "up" gives 55.0%. Binomial test p = 0.52.

**How the direction test works.** Raw directional accuracy is misleading, because the classes are not balanced: over
the test period 55.0% of days are up. A trivial rule that *always* predicts "up" is therefore already right 55.0% of
the time, with no skill at all. So we do not compare the model to 50%; we compare it to the **majority class** (the
rate of the more common direction, here "up"). We then run a **one-sided binomial test**: out of `n = 622` non-zero
days the model was right `hits = 342` times, and the test asks how likely it is to get at least 342 hits purely by
guessing the majority direction on every day (success probability `p₀ = 0.550`). The result, `p = 0.52`, is far above
0.05, so we **cannot** reject the null hypothesis — the model's direction calls are statistically indistinguishable
from the always-"up" rule. We treat a direction result as real skill only if `p < 0.05`.
<!-- RESULTS:END -->

The model beats both baselines, but the gain is small. Volatility level is the same in training and test (-4.34 vs
-4.36), so there is no level shift.

- Not better than the training average on RMSE or MAE. The small price error (MAPE about 1.18%) equals the "tomorrow =
  today" baseline, so it reflects small daily moves, not skill.
- Losses stay at the "predict the average" level and training stops early (15 epochs): there is nothing to learn.

Plots are in `outputs/<run>/` (`loss_curve.png`, `price_prediction.png`, `return_scatter.png`,
`volatility_prediction.png`).

## 4. Error analysis

Made with `python -m src.error_analysis --ticker AAPL`. Details in `outputs/AAPL_error_analysis/`.

**Volatility**
- Predictions stay near the average (spread 0.25 vs 0.54 for real values): too high on calm days (bias +0.74 in the
  calmest group), too low on wild days (-0.50 in the most volatile group).
- The gain comes from wild days: in the most volatile group RMSE is 0.637 vs 0.779 for the training average. In the
  middle groups the model is slightly worse than a constant.
- The gain comes from one year. The model wins only in 2025 (RMSE 0.582 vs 0.640) and is slightly worse in 2024 and
  2026. Seven of the ten biggest misses are in 2025. So the advantage depends on one stormy period and is not stable.

**Return**
- The model is basically a constant "up" predictor: it says "up" on 97.8% of days, and its yearly accuracy equals the
  share of up days (63.4%, 51.6%, 53.7% for 2024, 2025, 2026 vs 63.4%, 52.4%, 53.7%). Correlation with real returns
  is -0.02.
- It misses big moves: the ten largest (for example +14.3% on 2025-04-08) all got predictions between -0.06% and
  +0.14%.
- No market condition or prediction-size group shows hidden skill.

**Limitations:** one split and one seed (no confidence range); one stock; no macro or news inputs; no trading costs, so
nothing is said about profit; a test period of only 2.5 years; explanations are read from tables, not proven by an
experiment.

## 5. Speed and failure handling

Tests: `pytest tests` (21 tests, all pass, offline, about 3 seconds).

- **Speed** (CPU only, no network): one forward pass takes 0.34 ms. `predict` end to end takes 35 ms (return model)
  and 31 ms (volatility model). The Yahoo download is not included. Training time was not measured.
- **Failures handled** (tested in `tests/test_failures.py`): unknown ticker, download error, no network (falls back to
  saved data), missing or corrupted model file, wrong arguments, too little history, constant prices, missing values.
  Each gives a clear message instead of a crash.
- **Fixed while testing:** unclear errors on short history, unhandled `yfinance` errors, `predict` crashing offline
  even with saved data, and raw errors on a corrupted model. Fixes are in `src/data.py`, `src/dataset.py` and
  `main.py`.
- **Not covered:** a corrupted CSV cache, unexpected Yahoo columns, and a wrong but normal-looking output (for example
  -50% in one day).

## 6. Next steps

Feature ablation over several seeds, a GARCH(1,1) baseline, walk-forward validation, more inputs (interest rates, news),
more stocks, and a simple UI or API.

## 7. Reproducibility

```bash
pip install -r requirements.txt
python main.py train --ticker AAPL
python main.py predict --ticker AAPL
```

Seed 42 gives the same results on the same machine. No API keys are needed.

## 8. Conclusions

- The pipeline avoids future data, is repeatable and tested, and one prediction takes about 35 ms.
- For volatility, the LSTM beats both baselines, but the gain is small, comes mostly from 2025, and is not a stable
  skill.
- For returns, it does not beat trivial baselines. The test shows these inputs carry no useful directional
  information.
- The main contribution is reporting the negative result honestly, with baselines.
