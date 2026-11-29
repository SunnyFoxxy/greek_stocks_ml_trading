# Greek Stocks ML Trading Strategy

Capstone project for [Stock Markets Analytics Zoomcamp 2026](https://github.com/DataTalksClub/stock-markets-analytics-zoomcamp) (DataTalks.Club).

## Problem

This project builds an end-to-end algorithmic trading strategy for the Greek stock market (Euronext Athens). Most course examples use US stocks; here the market is smaller, less liquid and very dependent on the macro situation (ECB rates, Greek–German bond spread).

**Goal:** every trading day predict for each of the 33 most liquid Greek stocks whether its price (adjusted for dividends and splits) will be higher in 30 trading days, and use these predictions to choose stocks to buy.

**How the solution is used:** the pipeline downloads fresh data, recalculates features, makes predictions and shows the list of stocks to buy on the last available date ("latest trades"). The strategy result is compared with a fair baseline ("buy every stock every day" with the same rules), an equal weight buy-and-hold portfolio of the same 33 stocks and the Athens General Composite index (GD.AT).

## Main results

Test period: signals from 2025-03-31 to 2026-10-01, the last trades are closed on 2026-11-13 (about 1.6 years).

* Models **with macro features** have the highest AUC (0.64–0.66), but feature importance shows they mostly predict *good periods for the whole market* (macro and month are the same for all stocks on one day), not good stocks. On test their probabilities moved down and thresholds from validation almost stopped working.
* Models **without macro and month features** (B) are weaker by AUC (~0.53), but stable: XGBoost B gives precision **0.70** for its top 10% signals vs. base rate 0.63 on test, about +7 points over base rate both on validation and on test.
* In the simulation (fee 0.3%) XGBoost B top 10% has CAGR **40.4%** vs. **26.3%** for the "buy all" baseline with the same rules, 37.8% for equal weight buy-and-hold and 31.8% for the GD.AT index. On data downloaded again later (2026-11-29) the same pipeline gives 37.2% for XGBoost B: the result is sensitive to small revisions of Yahoo data (see [Reproducibility](#reproducibility)).
* The result is **preliminary**: AUC is low, 30-day trades overlap, there is only one test period, and in 2026 the strategy is clearly weaker than in 2025 (see [Limitations](#limitations)).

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

One table: about 88,000 rows (stock × day), 113 numerical features and 65 dummies.

* **Adjusted prices.** Open/High/Low are multiplied by `Adj Close / Close`, so the whole candle is in the adjusted scale and dividends or splits don't create false jumps in indicators. Turnover uses the raw Close (real money).
* **Price and volume:** growth for 1, 3, 7, 30, 90, 252 trading days, daily return, 30-day volatility (std of daily returns), 30-day average turnover.
* **TA-Lib:** 39 momentum, volume, volatility and cycle indicators + 61 candlestick patterns, calculated for every stock separately.
* **Macro (new):** Greek and German 10Y yields, Greek–German spread, ECB deposit rate. Merged with `merge_asof` **with publication lag**: monthly yields become known only from the next month, the deposit rate from the next day, so the model never sees data that was not published yet.
* **Dummies:** month, weekday, week of month, ticker, sector.
* **Target:** `growth_future_30d` = Adj Close in 30 trading days / Adj Close today; `is_positive_growth_30d_future` = 1 if growth > 1. The last 30 days of every stock have no target and are used for the latest predictions.
* **Feature sets:** `TO_PREDICT`, `NUMERICAL`, `DUMMIES` (saved in `data/feature_set.json`).

**EDA:** base rate (share of positive 30-day growth) is 0.57 overall, but changes a lot by year (0.37 in 2018, 0.67 in 2019 and 2025) and less by sector. All correlations with the target are small (|r| < 0.13); the strongest are volatility (natr, volatility_30d) and Greek bond yields / spread.

## Modeling (notebook 04)

* **Temporal split** 70% / 15% / 15% by date with a **45-day gap** before every border (the target looks 30 trading days ahead, so rows near the border would leak the next period). Base rate: train 0.57, validation 0.58, test 0.63.
* **Models:** Decision Tree, Random Forest, XGBoost; each with two feature sets: **A** — all features, **B** — without macro and month dummies.
* **Hyperparameter tuning** on validation by AUC (functions + `itertools.product` grid).
* **Custom decision rules:** instead of the 0.5 threshold, signals are the top 25% / top 10% of probabilities. Thresholds are quantiles of **validation** probabilities and are applied unchanged to test.

Final evaluation on test (base rate 0.631):

| Model | Features | AUC val | AUC test | Precision top 25% (signals) | Precision top 10% (signals) |
| --- | --- | --- | --- | --- | --- |
| Decision Tree | all | 0.544 | 0.540 | no signals | no signals |
| Decision Tree | no macro | 0.506 | 0.494 | 0.633 (59%) | 0.633 (59%) |
| Random Forest | all | 0.636 | 0.660 | 0.687 (8%) | 0.589 (1%) |
| Random Forest | no macro | 0.548 | 0.530 | 0.671 (20%) | 0.655 (7%) |
| XGBoost | all | 0.610 | 0.657 | no signals | no signals |
| **XGBoost** | **no macro** | 0.546 | 0.532 | **0.699 (21%)** | **0.703 (9%)** |

XGBoost B is used for the simulation (Random Forest B and XGBoost A as additional strategies).

## Trading simulation (notebook 05)

Vector simulation as in the course: **100 € on every signal**, sold after 30 trading days, fee on buy and on sell (0.1% / 0.3% / 0.5%). Capital = trades per day × 30 × 100 €.

Strategies:

| | Strategy | Profit per trade, fee 0.1% | CAGR, fee 0.3% |
| --- | --- | --- | --- |
| sim2 | XGBoost B, top 10% | 6.28 € | **40.4%** |
| sim5 | XGBoost B, top-3 stocks per day (new strategy) | 6.02 € | 38.7% |
| — | Equal weight buy-and-hold of 33 stocks | — | 37.8% |
| sim1 | XGBoost B, top 25% | 5.68 € | 36.6% |
| — | Index GD.AT | — | 31.8% |
| sim3 | Random Forest B, top 25% | 4.61 € | 29.8% |
| sim4 | XGBoost A, top-3 stocks per day | 4.11 € | 26.5% |
| sim0 | Buy all (baseline) | 4.09 € | 26.3% |

* The fair baseline is **sim0 "buy all"**: same rules, same fees. XGBoost B is clearly better than it for all fees.
* Against buy-and-hold XGBoost B is on the same level, although buy-and-hold pays fees only once and reinvests profit.
* XGBoost A with top-3 per day is the same as "buy all": it knows *when* the market is good, but not *which* stocks to choose.
* By month: all months of 2025 are positive, in 2026 February, August and September are negative — the model (trained on data up to mid-2023) gets weaker with time and should be retrained regularly.

**Latest trades** (2026-11-13): XGBoost B top 10% — CENER.AT; top-3 per day — CENER.AT, PPA.AT, AKTR.AT (notebook 05). With data downloaded on 2026-11-29 the pipeline gives: top 10% — CENER.AT, AKTR.AT; top-3 per day — CENER.AT, AKTR.AT, EUROB.AT.


### Reproducibility


All numbers in this README are from the notebooks, run on data downloaded on 2026-11-16. Yahoo Finance revises historical data (Adj Close after dividends, volumes), so a new download gives slightly different features. Benchmarks, "buy all" and Random Forest stay the same, but XGBoost B (depth 7, weak signal) changes: on data downloaded on 2026-11-29 the pipeline gives AUC test 0.532, precision 0.689 / 0.717 (top 25% / top 10%) and CAGR 37.2% (top 10%), 36.1% (top-3 per day), 32.7% (top 25%). With the same data the pipeline is deterministic (`random_state=42`).


## Limitations

* **Survivorship bias:** only stocks that are traded today, selected with liquidity statistics for the whole period (including test).
* **Model choice after looking at test:** model B was chosen after the test evaluation, so test is not completely "clean".
* **Weak edge, one test period:** AUC on test is ~0.53 and 30-day trades overlap. A random selection check (1000 runs of 3 random stocks per day, notebook 05) shows that none of the random runs reached XGBoost B top-3 per day (5.60 € vs. 3.68 € per trade on average, p < 0.001), but this is true only for this test period.
* **Simplifications in simulation:** entry at the close of the signal day (not next-day open), no reinvestment, capital by average trades per day (for top 25% / top 10% the real peak capital is higher, so their CAGR is a bit optimistic).
* **Benchmarks:** GD.AT is a price index without dividends, stocks use Adj Close (with dividends).
* **Some TA-Lib indicators are in price units** (atr, macd, apo, mom, obv, ad), so they are not fully comparable between stocks.
* Macro yields have a one-month publication lag; the real publication can be a bit later.
* Results of XGBoost B are sensitive to small revisions of the source data (see [Reproducibility](#reproducibility)).

## Project structure

```
├── notebooks/
│   ├── 01_ticker_selection.ipynb   # stock universe
│   ├── 02_data_load.ipynb          # download + data quality checks
│   ├── 03_transform.ipynb          # features, target, EDA
│   ├── 04_model.ipynb              # split, tuning, test evaluation, predictions
│   ├── 05_simulation.ipynb         # strategies, benchmarks, latest trades
│   └── 06_pipeline.ipynb           # end-to-end run with functions from the scripts
├── src/greek_stocks_ml_trading/
│   ├── config.py                   # paths, dates, data sources, model parameters, simulation rules
│   ├── data_load.py                # step 1: yfinance + ECB
│   ├── transform.py                # step 2: features, macro, dummies, target
│   ├── train_predict.py            # step 3: temporal split, final models, predictions
│   ├── simulate.py                 # step 4: simulation, benchmarks, latest trades
│   └── pipeline.py                 # all steps + command line
├── tickers.csv                     # 33 selected stocks with sector
├── pyproject.toml, uv.lock         # dependencies (uv)
└── requirements.txt                # dependencies for pip
```

## How to run

Requirements: Python 3.14, [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SunnyFoxxy/greek_stocks_ml_trading.git
cd greek_stocks_ml_trading
uv sync
```

On **macOS** XGBoost needs OpenMP: `brew install libomp` (once).

Without uv: `pip install -r requirements.txt`, then `pip install -e .`

**Run the whole pipeline** (downloads data, about 3–5 minutes):

```bash
uv run greek-stocks-ml-trading
```

Two regimes:

| Command | What happens |
| --- | --- |
| `uv run greek-stocks-ml-trading` | download data for the fixed project period (until 2026-11-13) and run all steps |
| `uv run greek-stocks-ml-trading --end-date today` | download the latest data and make predictions for the last available day |
| `uv run greek-stocks-ml-trading --no-download` | use files already saved in `data/` (no internet, no update) |

Or open `notebooks/06_pipeline.ipynb`, select the `.venv` kernel and run all cells.

**Daily run with cron** (after the Athens close, Monday–Friday):

```bash
mkdir -p logs
crontab -e
# add:
30 19 * * 1-5 cd ~/projects/greek_stocks_ml_trading && ~/.local/bin/uv run greek-stocks-ml-trading --end-date today >> logs/pipeline.log 2>&1
```

Every run downloads the **full** history again (not only new days): yfinance recalculates Adj Close for the whole history after every dividend, so appending new rows to old files would mix two different scales.

## Ideas for improvement

* * Repeat the random selection check on other periods (walk-forward) to see if the edge is stable in time.
* Normalize price-unit indicators by price; add market features from the GD.AT index (stock growth minus index growth).
* Walk-forward retraining (e.g. every quarter) instead of one train period.
* Next-day open execution, Sharpe ratio and maximum drawdown for strategies, limit of concurrent positions.
