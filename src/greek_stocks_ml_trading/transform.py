"""Step 2. Build one table with features, dummies and target from the raw data."""

import json

import numpy as np
import pandas as pd
import talib

from greek_stocks_ml_trading import config


def prepare_dataset(path, parquet=True):
    """Read a file and make all column names lower snake_case, dates as datetime64[ns]."""
    df = pd.read_parquet(path) if parquet else pd.read_csv(path)
    df.columns = df.columns.str.lower().str.strip().str.replace(' ', '_')
    df.columns.name = None
    if 'date' in df.columns:
        df['date'] = df['date'].astype('datetime64[ns]')
    return df


def adjust_prices(df):
    """Adjust open/high/low by adj_close/close, so all OHLC prices are in the same adjusted scale."""
    df = df.sort_values(['ticker', 'date']).copy()
    df['factor'] = df['adj_close'] / df['close']
    for column in ['open', 'high', 'low']:
        df[column + '_adj'] = df[column] * df['factor']
    return df


def add_price_features(df):
    """Growth for previous periods, daily return, volatility and turnover ratio (per ticker).

    turnover_ratio = today's turnover / its 30-day rolling mean: comparable between stocks."""
    by_ticker = df.groupby('ticker')
    for i in config.GROWTH_PERIODS:
        df['growth_' + str(i) + 'd'] = df['adj_close'] / by_ticker['adj_close'].shift(i)
    df['daily_return'] = by_ticker['adj_close'].pct_change()
    window = config.ROLLING_WINDOW
    df['volatility_30d'] = df.groupby('ticker')['daily_return'].transform(lambda x: x.rolling(window).std())
    df['turnover'] = df['volume'] * df['close']
    df['turnover_ratio'] = df['turnover'] / df.groupby('ticker')['turnover'].transform(lambda x: x.rolling(window).mean())
    return df


def get_talib_indicators(df):
    """TA-Lib indicators for ONE ticker (rows sorted by date), on adjusted prices."""
    o = df['open_adj'].to_numpy(dtype='float64')
    h = df['high_adj'].to_numpy(dtype='float64')
    l = df['low_adj'].to_numpy(dtype='float64')
    c = df['adj_close'].to_numpy(dtype='float64')
    v = df['volume'].to_numpy(dtype='float64')

    ind = {}
    # Momentum
    ind['adx'] = talib.ADX(h, l, c, timeperiod=14)
    ind['adxr'] = talib.ADXR(h, l, c, timeperiod=14)
    ind['apo'] = talib.APO(c, fastperiod=12, slowperiod=26, matype=0)
    ind['aroon_down'], ind['aroon_up'] = talib.AROON(h, l, timeperiod=14)
    ind['aroonosc'] = talib.AROONOSC(h, l, timeperiod=14)
    ind['bop'] = talib.BOP(o, h, l, c)
    ind['cci'] = talib.CCI(h, l, c, timeperiod=14)
    ind['cmo'] = talib.CMO(c, timeperiod=14)
    ind['dx'] = talib.DX(h, l, c, timeperiod=14)
    ind['macd'], ind['macdsignal'], ind['macdhist'] = talib.MACD(c, fastperiod=12, slowperiod=26, signalperiod=9)
    ind['mfi'] = talib.MFI(h, l, c, v, timeperiod=14)
    ind['minus_di'] = talib.MINUS_DI(h, l, c, timeperiod=14)
    ind['plus_di'] = talib.PLUS_DI(h, l, c, timeperiod=14)
    ind['mom'] = talib.MOM(c, timeperiod=10)
    ind['ppo'] = talib.PPO(c, fastperiod=12, slowperiod=26, matype=0)
    ind['roc'] = talib.ROC(c, timeperiod=10)
    ind['rsi'] = talib.RSI(c, timeperiod=14)
    ind['slowk'], ind['slowd'] = talib.STOCH(h, l, c, fastk_period=5, slowk_period=3, slowk_matype=0,
                                            slowd_period=3, slowd_matype=0)
    ind['fastk_rsi'], ind['fastd_rsi'] = talib.STOCHRSI(c, timeperiod=14, fastk_period=5, fastd_period=3,
                                                        fastd_matype=0)
    ind['trix'] = talib.TRIX(c, timeperiod=30)
    ind['ultosc'] = talib.ULTOSC(h, l, c, timeperiod1=7, timeperiod2=14, timeperiod3=28)
    ind['willr'] = talib.WILLR(h, l, c, timeperiod=14)
    # Volume
    ind['ad'] = talib.AD(h, l, c, v)
    ind['adosc'] = talib.ADOSC(h, l, c, v, fastperiod=3, slowperiod=10)
    ind['obv'] = talib.OBV(c, v)
    # Volatility
    ind['atr'] = talib.ATR(h, l, c, timeperiod=14)
    ind['natr'] = talib.NATR(h, l, c, timeperiod=14)
    # Cycle
    ind['ht_dcperiod'] = talib.HT_DCPERIOD(c)
    ind['ht_dcphase'] = talib.HT_DCPHASE(c)
    ind['ht_phasor_inphase'], ind['ht_phasor_quadrature'] = talib.HT_PHASOR(c)
    ind['ht_sine_sine'], ind['ht_sine_leadsine'] = talib.HT_SINE(c)
    ind['ht_trendmode'] = talib.HT_TRENDMODE(c)
    return pd.DataFrame(ind, index=df.index)


def get_talib_patterns(df):
    """All TA-Lib candlestick patterns for ONE ticker: 100 / -100 / 0."""
    o = df['open_adj'].to_numpy(dtype='float64')
    h = df['high_adj'].to_numpy(dtype='float64')
    l = df['low_adj'].to_numpy(dtype='float64')
    c = df['adj_close'].to_numpy(dtype='float64')
    patterns = {name.lower(): getattr(talib, name)(o, h, l, c)
                for name in talib.get_function_groups()['Pattern Recognition']}
    return pd.DataFrame(patterns, index=df.index)


def add_talib_features(df):
    """Add TA-Lib indicators and candlestick patterns, calculated for every ticker separately."""
    for get_features in [get_talib_indicators, get_talib_patterns]:
        parts = [get_features(group) for _, group in df.groupby('ticker')]
        df = df.join(pd.concat(parts))
    return df


def add_macro(df, df_bonds, df_deposit):
    """Merge macro data with publication lag: the value is known only from the next month
    (bond yields, monthly) or the next day (ECB deposit rate)."""
    df_bonds = df_bonds.copy()
    df_deposit = df_deposit.copy()
    df_bonds['spread_gr_de'] = df_bonds['gr_10y'] - df_bonds['de_10y']
    df_bonds['date'] = df_bonds['date'] + pd.DateOffset(months=1)
    df_deposit['date'] = df_deposit['date'] + pd.Timedelta(days=1)

    df = df.sort_values('date')
    df = pd.merge_asof(df, df_bonds.sort_values('date'), on='date')
    df = pd.merge_asof(df, df_deposit.sort_values('date'), on='date')
    return df


def add_calendar_and_dummies(df, df_tickers):
    """Add sector, calendar columns and dummies (original columns are kept)."""
    df = pd.merge(df, df_tickers[['ticker', 'sector']], on='ticker', how='left')
    df['month'] = df['date'].dt.month
    df['weekday'] = df['date'].dt.day_of_week
    df['wom'] = (df['date'].dt.day - 1) // 7 + 1
    cols = config.DUMMY_SOURCE_COLUMNS
    dummies = pd.get_dummies(df[cols], columns=cols, dtype=int)
    return pd.concat([df, dummies], axis=1), dummies.columns.tolist()


def add_target(df):
    """Growth in the next HORIZON trading days and the binary target: 1 if this growth is above
    the median growth of all stocks on the same date. Last HORIZON rows of every ticker have
    no target (NaN) and are kept for the latest predictions."""
    df = df.sort_values(['ticker', 'date']).reset_index(drop=True)
    future_price = df.groupby('ticker')['adj_close'].shift(-config.HORIZON)
    df[config.TARGET_GROWTH] = future_price / df['adj_close']
    median_growth = df.groupby('date')[config.TARGET_GROWTH].transform('median')
    df[config.TARGET] = ((df[config.TARGET_GROWTH] > median_growth)
                         .where(df[config.TARGET_GROWTH].notna()).astype('Int64'))
    return df


def get_feature_sets(df, dummies):
    """Feature sets: TO_PREDICT, DUMMIES and NUMERICAL (everything else except prices, service columns
    and EXCLUDED_FEATURES)."""
    to_predict = [config.TARGET, config.TARGET_GROWTH]
    adjusted_prices = [col for col in df.columns if any(sub in col for sub in ('_adj', 'adj_'))]
    raw_prices = [col.replace('_adj', '').replace('adj_', '') for col in adjusted_prices]
    exclusions = ['date', 'ticker', 'sector', 'factor', 'volume', 'turnover', 'month', 'weekday', 'wom']
    all_excluded = {*to_predict, *dummies, *exclusions, *adjusted_prices, *raw_prices, *config.EXCLUDED_FEATURES}
    numerical = [col for col in df.columns if col not in all_excluded]
    return {'TO_PREDICT': to_predict, 'NUMERICAL': numerical, 'DUMMIES': dummies}


def build_features(df_prices, df_bonds, df_deposit, df_tickers):
    """Full transformation: raw tables -> one table with features and target + feature sets."""
    df = adjust_prices(df_prices)
    df = add_price_features(df)
    df = add_talib_features(df)
    df = add_macro(df, df_bonds, df_deposit)
    df, dummies = add_calendar_and_dummies(df, df_tickers)
    df = add_target(df)
    feature_sets = get_feature_sets(df, dummies)
    numeric = df[feature_sets['NUMERICAL']]
    df[feature_sets['NUMERICAL']] = numeric.replace([np.inf, -np.inf], np.nan)
    return df, feature_sets


def transform(data_dir=config.DATA_DIR, tickers_file=config.TICKERS_FILE):
    """Read raw files from data_dir, build features and save features.parquet and feature_set.json."""
    df_prices = prepare_dataset(data_dir / 'prices.parquet')
    df_bonds = prepare_dataset(data_dir / 'bonds_10y.parquet')
    df_deposit = prepare_dataset(data_dir / 'ecb_deposit_rate.parquet')
    df_tickers = prepare_dataset(tickers_file, parquet=False)

    df, feature_sets = build_features(df_prices, df_bonds, df_deposit, df_tickers)
    df.to_parquet(data_dir / 'features.parquet', index=False)
    with open(data_dir / 'feature_set.json', 'w', encoding='utf-8') as f:
        json.dump(feature_sets, f, indent=2)
    return df, feature_sets
