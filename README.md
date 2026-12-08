# Greek Stocks ML Trading Strategy

Capstone project for [Stock Markets Analytics Zoomcamp 2026](https://github.com/DataTalksClub/stock-markets-analytics-zoomcamp) (DataTalks.Club).

## Problem

This project builds an end-to-end algorithmic trading strategy for the Greek stock market (Euronext Athens). Most course examples use US stocks; here the market is smaller, less liquid and very dependent on the macro situation (ECB rates, Greek–German bond spread).

**Goal:** every trading day predict for each of the 33 most liquid Greek stocks whether its growth in the next 30 trading days (price adjusted for dividends and splits) will be **higher than the median growth of all 33 stocks** on the same day, and use these predictions to choose stocks to buy.

**How the solution is used:** the pipeline downloads fresh data, recalculates features, makes predictions and shows the list of stocks to buy on the last available date ("latest trades"). The strategy result is compared with a fair baseline ("buy every stock every day" with the same rules), an equal weight buy-and-hold portfolio of the same 33 stocks and the Athens General Composite index (GD.AT).

## Main results

Test period: signals from 2025-03-31 to 2026-10-01, the last trades are closed on 2026-11-13 (about 1.6 years).

* All model strategies beat the fair baseline "buy all" with the same rules (CAGR 26.3%, fee 0.3%). The best are **XGBoost A top-3 stocks per day — 33.2%** and **XGBoost B top 10% — 32.2%**, both also higher than the GD.AT index (31.8%). No strategy beats equal weight buy-and-hold (37.8%), which pays fees only once and reinvests profit.
* Random selection check: XGBoost A top-3 per day (4.73 € per trade) is better than all 1000 runs of 3 random stocks per day (p < 0.001). For XGBoost B top-3 per day p ≈ 0.05 (on the border).
* The signal is weak: AUC on test 0.52–0.57, precision of top 10% signals 0.53–0.57 vs. base rate 0.485.
* The result is for **one test period** and 30-day trades overlap, so it is not a guarantee for other periods (see [Limitations](#limitations)).

## How the project changed

The first submitted version had much better numbers. They were not real, and finding out why is a big part of this project.

| Version | What changed | Best strategy, CAGR (fee 0.3%) | "Buy all" | Random check |
| --- | --- | --- | --- | --- |
| 1. First version (submitted 2026-11-29) | target: growth in 30 days > 1 | XGBoost B top 10% — 40.4% | 26.3% | better than all 1000 random runs |
| 2. Feature normalization | 11 TA-Lib indicators in price units or cumulative excluded, average turnover in euro replaced by turnover ratio | XGBoost B top 25% — 24.3% | 26.3% | **worse** than all 1000 random runs |
| 3. New target (final) | target: growth in 30 days > median growth of all stocks on the same day | XGBoost A top-3 per day — 33.2% | 26.3% | better than all 1000 random runs |

* **Version 1 → 2.** A scale check (median of every feature per stock, max / min between stocks) showed that some indicators differ 10–20 times between stocks only because of the price level (atr, macd, apo, mom, ...) or because they are cumulative (obv, ad, adosc). With such features a model can recognize the stock and the period instead of learning a pattern. After excluding them the "edge" of version 1 disappeared: all strategies were below "buy all".
* **Version 2 → 3.** Precision was above base rate, but profit per trade was lower than "buy all". The target "growth > 1" asks whether the stock goes up at all, so the model mostly learned *when the whole market goes up*, but the strategy needs *which stocks are better than others*. The new target asks exactly this question and doesn't depend on the market regime (base rate is ~0.49 in every year).
* The new target was chosen after seeing test results of version 2, so the test period is not completely "clean" (see [Limitations](#limitations)).

## Data sources

| Source | Data | How |
| --- | --- | --- |
| Euronext Athens (MiFID II files) | list of companies and liquidity groups (average daily number of transactions) | xlsx files, used once to select stocks (notebook 01) |
| yfinance | daily OHLCV + Adj Close for 33 stocks and the GD.AT index, 2016-01-01 – 2026-11-13 | API |
| ECB Data Portal (new source, not in the course) | 10-year government bond yields of Greece and Germany (monthly), ECB deposit facility rate (daily) | REST API, CSV |

Data files are **not** stored in GitHub: everything is downloaded from the APIs by the pipeline into `data/`.

### Stock selection (notebook 01)

Starting list: 63 stocks of Euronext Athens with liquidity groups 3–6 (80+ trades per day), ETFs excluded. Final selection from yfinance data:

| Criterion | Threshold | Why |
| --- | --- | --- |
| Days with trades | at least 1,800 (listed in 2019 or earlier) | enough data to train and test |
| Median daily turnover (Close × Volume) | at least 50,000 EUR | the stock can be traded without moving the price |
| Days with zero volume | not more than 3.5% | the stock is traded regularly |

Result: **33 stocks** (`tickers.csv`). ALPHA and MTLN are excluded: their yfinance history starts only in 2025 after ticker changes.

## Features (notebook 03)

One table: 87,669 rows (stock × day), 102 numerical features and 65 dummies.

* **Adjusted prices.** Open/High/Low are multiplied by `Adj Close / Close`, so the whole candle is in the adjusted scale and dividends or splits don't create false jumps in indicators. Turnover uses the raw Close (real money).
* **Price and volume:** growth for 1, 3, 7, 30, 90, 252 trading days, daily return, 30-day volatility (std of daily returns), turnover ratio (today's turnover / its 30-day average).
* **TA-Lib:** 28 momentum, volume, volatility and cycle indicators + 61 candlestick patterns, calculated for every stock separately.
* **Feature scale check:** 11 indicators are excluded because they are not comparable between stocks: in price units (atr, apo, mom, macd, macdsignal, macdhist, ht_phasor_inphase, ht_phasor_quadrature) or cumulative (obv, ad, adosc). For most of them there is a normalized version (natr, ppo, roc).
* **Macro (new):** Greek and German 10Y yields, Greek–German spread, ECB deposit rate. Merged with `merge_asof` **with publication lag**: monthly yields become known only from the next month, the deposit rate from the next day, so the model never sees data that was not published yet.
* **Dummies:** month, weekday, week of month, ticker, sector.
* **Target:** `growth_future_30d` = Adj Close in 30 trading days / Adj Close today; `is_above_median_growth_30d_future` = 1 if this growth is above the median growth of all stocks on the same date. The last 30 days of every stock have no target and are used for the latest predictions.
* **Feature sets:** `TO_PREDICT`, `NUMERICAL`, `DUMMIES` (saved in `data/feature_set.json`).

**EDA:** base rate is 0.489 and almost the same in every year (with 33 stocks 16 are above the median: 16/33 = 0.485). By sector it differs more: Technology 0.54, Real Estate 0.37. All correlations with 30-day growth are small (|r| < 0.13); the strongest are volatility (natr, volatility_30d) and Greek bond yields / spread.

## Modeling (notebook 04)

* **Temporal split** 70% / 15% / 15% by date with a **45-day gap** before every border (the target looks 30 trading days ahead, so rows near the border would leak the next period). The gap is checked: the last target date of train is 2023-08-08 (validation starts 2023-08-14), of validation 2025-03-27 (test starts 2025-03-31). Base rate: train 0.49, validation 0.48, test 0.485.
* **Models:** Decision Tree, Random Forest, XGBoost; each with two feature sets: **A** — all features, **B** — without macro and month dummies.
* **Hyperparameter tuning** on validation by AUC (functions + `itertools.product` grid). Rule: if the difference of AUC is less than 0.003, the simpler model is taken. When the best value was on the border of the grid, the grid was expanded.
* **Custom decision rules:** instead of the 0.5 threshold, signals are the top 25% / top 10% of probabilities. Thresholds are quantiles of **validation** probabilities and are applied unchanged to test.

Final evaluation on test (base rate 0.485):

| Model | Features | Parameters | AUC val | AUC test | Precision top 25% (signals) | Precision top 10% (signals) |
| --- | --- | --- | --- | --- | --- | --- |
| Decision Tree | all | depth 5 | 0.527 | 0.527 | 0.488 (93%) | 0.488 (93%) |
| Decision Tree | no macro | depth 16 | 0.541 | 0.514 | 0.511 (28%) | 0.510 (12%) |
| Random Forest | all | 100 trees, depth 14 | 0.549 | 0.569 | 0.548 (27%) | 0.539 (11%) |
| Random Forest | no macro | 100 trees, depth 8 | 0.545 | 0.560 | 0.535 (26%) | 0.531 (10%) |
| XGBoost | all | 400 trees, lr 0.01, depth 4 | 0.543 | 0.523 | 0.510 (23%) | 0.569 (9%) |
| XGBoost | no macro | 300 trees, lr 0.001, depth 5 | 0.561 | 0.537 | 0.513 (24%) | 0.529 (17%) |

All trees use `min_samples_leaf=200`, all models `random_state=42`.

* Models A and B are almost equal now. With the old target macro features gave a big advantage (AUC 0.61–0.65 vs. 0.55–0.57): they helped to predict the whole market, but they can't compare stocks inside one day.
* XGBoost B works best with a very small learning rate (0.001): the model learns very little, everything more is noise for validation. Because of this many predictions have the same probability, and top 10% gives 17% of signals.
* Models for the simulation (Random Forest B, XGBoost A, XGBoost B) are the same as in the first version and were not changed after the test evaluation of the final version.

## Trading simulation (notebook 05)

Vector simulation as in the course: **100 € on every signal**, sold after 30 trading days, fee on buy and on sell (0.1% / 0.3% / 0.5%). Capital = trades per day × 30 × 100 €.

| | Strategy | Profit per trade, fee 0.1% | CAGR, fee 0.3% |
| --- | --- | --- | --- |
| — | Equal weight buy-and-hold of 33 stocks | — | 37.8% |
| sim4 | XGBoost A, top-3 stocks per day (new strategy) | 5.14 € | **33.2%** |
| sim2 | XGBoost B, top 10% | 4.99 € | **32.2%** |
| — | Index GD.AT | — | 31.8% |
| sim3 | Random Forest B, top 25% | 4.80 € | 31.0% |
| sim1 | XGBoost B, top 25% | 4.61 € | 29.8% |
| sim5 | XGBoost B, top-3 stocks per day (new strategy) | 4.56 € | 29.4% |
| sim0 | Buy all (baseline) | 4.09 € | 26.3% |

* The fair baseline is **sim0 "buy all"**: same rules, same fees. All model strategies are better than it for all fees (at fee 0.5%: 26.7–30.5% vs. 23.6%).
* Buy-and-hold is better than all strategies because it pays fees only once and reinvests profit.
* By month (XGBoost B top 10%, fee 0.3%): 3 of 19 months are negative (August 2025, February 2026, September 2026). The strategy is not clearly weaker in 2026 than in 2025.
* **Random selection check** (1000 runs of 3 random stocks per day, same rules, fee 0.3%): XGBoost A top-3 per day — none of the random runs reached it (p < 0.001); XGBoost B top-3 per day — 4.9% of random runs were the same or better (p ≈ 0.05).

**Latest trades** (2026-11-13):

| Strategy | Stocks |
| --- | --- |
| sim4 XGBoost A top-3 per day | QUEST.AT, KRI.AT, GEKTERNA.AT |
| sim2 XGBoost B top 10% | GEKTERNA.AT, QUEST.AT, KRI.AT, ALWN.AT, ELLAKTOR.AT |
| sim5 XGBoost B top-3 per day | GEKTERNA.AT, QUEST.AT, KRI.AT |

sim4 is shown because it has the best result on test; this choice was made after the test evaluation.

### Reproducibility

All numbers in this README are from the notebooks, run on data downloaded on 2026-11-16. The scripts give exactly the same features, predictions and simulation results (notebook 06 with `DOWNLOAD = False`). With the same data the pipeline is deterministic (`random_state=42` for all models). Yahoo Finance revises historical data (Adj Close after dividends, volumes), so a new download can give slightly different results.

## Limitations

* **Test period is not completely "clean":** models for the simulation were chosen in the first version after the test evaluation, the target was changed after seeing test results of version 2, and strategy sim4 is shown in latest trades because of its test result.
* **Weak edge, one test period:** AUC on test is 0.52–0.57, 30-day trades overlap, so the real uncertainty is bigger than the random check shows.
* **Survivorship bias:** only stocks that are traded today, selected with liquidity statistics for the whole period (including test). The share of days with zero volume is calculated from the maximum number of trading days (2,702), so for stocks listed later it is a bit lower than real.
* **Simplifications in simulation:** entry at the close of the signal day (not next-day open), no reinvestment, capital by average trades per day (for top 25% / top 10% the real peak capital is higher, so their CAGR is a bit optimistic).
* **Equal probabilities in XGBoost B:** top 10% gives 17% of signals, and in top-3 per day equal probabilities are split by row order.
* **Benchmarks:** GD.AT is a price index without dividends, stocks use Adj Close (with dividends).
* Macro yields have a one-month publication lag; the real publication can be a bit later.

## Project structure

```
├── notebooks/
│   ├── 01_ticker_selection.ipynb   # stock universe
│   ├── 02_data_load.ipynb          # download + data quality checks
│   ├── 03_transform.ipynb          # features, scale check, target, EDA
│   ├── 04_model.ipynb              # split, tuning, test evaluation, predictions
│   ├── 05_simulation.ipynb         # strategies, benchmarks, random check, latest trades
│   └── 06_pipeline.ipynb           # end-to-end run with functions from the scripts
├── src/greek_stocks_ml_trading/
│   ├── config.py                   # paths, dates, data sources, excluded features, model parameters, simulation rules
│   ├── data_load.py                # step 1: yfinance + ECB
│   ├── transform.py                # step 2: features, macro, dummies, target
│   ├── train_predict.py            # step 3: temporal split, final models, predictions
│   ├── simulate.py                 # step 4: simulation, benchmarks, latest trades
│   └── pipeline.py                 # all steps + command line
├── tickers.csv                     # 33 selected stocks with sector
├── pyproject.toml, uv.lock         # dependencies (uv)
├── Dockerfile, .dockerignore       # Docker image for the pipeline
└── requirements.txt                # dependencies for pip

```

## How to run

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SunnyFoxxy/greek_stocks_ml_trading.git
cd greek_stocks_ml_trading
uv sync
```

On **macOS** XGBoost needs OpenMP: `brew install libomp` (once).

Without uv: `pip install -r requirements.txt`, then `pip install -e .`

**With Docker** (no Python or uv needed):


```bash
docker build -t greek-stocks .
docker run --rm -v "$(pwd)/data:/code/data" greek-stocks
```


The image runs the same command `greek-stocks-ml-trading`; options are added after the image name, e.g. `docker run --rm -v "$(pwd)/data:/code/data" greek-stocks --no-download`. The `data/` folder is mounted from your computer, so downloaded data and results stay there.

**Run the whole pipeline** (downloads data, a few minutes):

```bash
uv run greek-stocks-ml-trading
```

| Command | What happens |
| --- | --- |
| `uv run greek-stocks-ml-trading` | download data for the fixed project period (until 2026-11-13) and run all steps |
| `uv run greek-stocks-ml-trading --end-date today` | download the latest data and make predictions for the last available day |
| `uv run greek-stocks-ml-trading --no-download` | use files already saved in `data/` (no internet, no update) |

Or open `notebooks/06_pipeline.ipynb`, select the `.venv` kernel and run all cells (`DOWNLOAD = True` to download data, `False` to use files in `data/`).

**Daily run with cron** (after the Athens close, Monday–Friday):

```bash
mkdir -p logs
crontab -e
# add:
30 19 * * 1-5 cd ~/projects/greek_stocks_ml_trading && ~/.local/bin/uv run greek-stocks-ml-trading --end-date today >> logs/pipeline.log 2>&1
```

Every run downloads the **full** history again (not only new days): yfinance recalculates Adj Close for the whole history after every dividend, so appending new rows to old files would mix two different scales.

## Ideas for improvement

* **Walk-forward:** move train / validation / test windows forward several times to check if the edge is stable in time, and retrain the model regularly.
* **A forward test** on data after 2026-11-13, which the models have never seen.
* Next-day open execution, Sharpe ratio and maximum drawdown, limit of concurrent positions.
* Target with the size of growth (regression or growth above median + X%), because profit depends on how much a stock grows, not only on the direction.
* Market features from the GD.AT index (stock growth minus index growth).
