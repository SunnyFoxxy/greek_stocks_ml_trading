"""Project settings: paths, dates, data sources, model parameters and simulation rules."""

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / 'data'
TICKERS_FILE = PROJECT_ROOT / 'tickers.csv'

# Period of price data (yfinance end date is exclusive: last day is 2026-11-13)
START_DATE = '2016-01-01'
END_DATE = '2026-11-16'

# Athens General Composite index (reference benchmark)
INDEX_TICKER = 'GD.AT'

# ECB Data Portal series: column name -> series key (dataset/key)
ECB_URL = 'https://data-api.ecb.europa.eu/service/data/{key}?format=csvdata&startPeriod={start}'
ECB_SERIES = {
    'gr_10y': 'IRS/M.GR.L.L40.CI.0000.EUR.N.Z',
    'de_10y': 'IRS/M.DE.L.L40.CI.0000.EUR.N.Z',
    'deposit_rate': 'FM/D.U2.EUR.4F.KR.DFR.LEV',
}

# Data quality check: daily return above this (by absolute value) is reported
MAX_DAILY_MOVE = 0.4

# Features and target
GROWTH_PERIODS = [1, 3, 7, 30, 90, 252]
ROLLING_WINDOW = 30
HORIZON = 30
TARGET = 'is_above_median_growth_30d_future'
TARGET_GROWTH = 'growth_future_30d'
MACRO_COLUMNS = ['gr_10y', 'de_10y', 'spread_gr_de', 'deposit_rate']
DUMMY_SOURCE_COLUMNS = ['month', 'weekday', 'wom', 'ticker', 'sector']
# TA-Lib indicators in price units or cumulative: not comparable between stocks (notebook 03)
EXCLUDED_FEATURES = ['adosc', 'obv', 'ad', 'atr', 'apo', 'macd', 'mom',
                     'ht_phasor_inphase', 'ht_phasor_quadrature', 'macdsignal', 'macdhist']

# Temporal split
TRAIN_PROP = 0.7
VAL_PROP = 0.15
GAP_DAYS = 45

# Final models (best parameters found on validation in notebook 04)
FIXED_PARAMS = {'n_jobs': -1, 'random_state': 42}
MODELS = {
    'rf_b': (RandomForestClassifier, 'no_macro',
             {'n_estimators': 100, 'max_depth': 8, 'min_samples_leaf': 200}),
    'xgb_a': (XGBClassifier, 'all',
              {'n_estimators': 400, 'max_depth': 4, 'learning_rate': 0.01, 'min_child_weight': 1}),
    'xgb_b': (XGBClassifier, 'no_macro',
              {'n_estimators': 300, 'max_depth': 5, 'learning_rate': 0.001, 'min_child_weight': 10}),
}
# thresholds are quantiles of validation probabilities: top 25% and top 10%
QUANTILES = {'top25': 0.75, 'top10': 0.9}
TOP_PER_DAY = 3

# Simulation rules
AMOUNT = 100            # euro per trade
HOLD_DAYS = 30          # trading days in open position
FEES = [0.001, 0.003, 0.005]
DAYS_YEAR = 365.25
STRATEGIES = {
    'sim0': 'buy_all',
    'sim1': 'signal_xgb_b_top25',
    'sim2': 'signal_xgb_b_top10',
    'sim3': 'signal_rf_b_top25',
    'sim4': 'signal_xgb_a_top3day',
    'sim5': 'signal_xgb_b_top3day',
}
BEST_STRATEGIES = {'sim2': 'signal_xgb_b_top10', 'sim4': 'signal_xgb_a_top3day', 'sim5': 'signal_xgb_b_top3day'}
