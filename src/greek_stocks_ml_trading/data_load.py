"""Step 1. Download raw data: stock prices, Athens index and ECB macro series."""

import io

import pandas as pd
import requests
import yfinance as yf

from greek_stocks_ml_trading import config


def download_prices(tickers, start_date, end_date):
    """Download daily OHLCV from yfinance for a list of tickers in long format.

    Returns the price table and a list of (ticker, reason) that were not downloaded.
    """
    stocks = []
    not_downloaded = []
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start_date, end=end_date,
                             progress=False, auto_adjust=False)
        except Exception as e:
            not_downloaded.append((ticker, str(e)))
            continue
        if df.empty:
            not_downloaded.append((ticker, 'no info'))
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df['Ticker'] = ticker
        stocks.append(df)
    df_prices = pd.concat(stocks).reset_index()
    df_prices.columns.name = None
    return df_prices, not_downloaded


def download_ecb_series(key, column_name, start_date):
    """Download one ECB Data Portal series and return a table with columns date and column_name."""
    url = config.ECB_URL.format(key=key, start=start_date)
    resp = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.BytesIO(resp.content))
    df = df[['TIME_PERIOD', 'OBS_VALUE']].rename(columns={'TIME_PERIOD': 'date', 'OBS_VALUE': column_name})
    df['date'] = pd.to_datetime(df['date'])
    return df.sort_values('date').reset_index(drop=True)


def check_prices(df_prices, max_move=config.MAX_DAILY_MOVE):
    """Data quality checks for a long price table. Returns a dictionary with results."""
    df = df_prices.sort_values(['Ticker', 'Date'])
    daily_return = df.groupby('Ticker')['Adj Close'].pct_change()
    last_dates = df.groupby('Ticker')['Date'].max()
    return {
        'duplicates': int(df.duplicated(subset=['Ticker', 'Date']).sum()),
        'nan_values': int(df.isna().sum().sum()),
        'big_daily_moves': df.loc[daily_return.abs() > max_move, ['Ticker', 'Date']].to_dict('records'),
        'tickers_with_other_last_date': last_dates[last_dates != last_dates.max()].index.tolist(),
    }


def load_data(data_dir=config.DATA_DIR, tickers_file=config.TICKERS_FILE,
              start_date=config.START_DATE, end_date=config.END_DATE):
    """Download all raw data and save it to data_dir. Always downloads the full history,
    because yfinance recalculates Adj Close retroactively after every dividend."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tickers = pd.read_csv(tickers_file)['Ticker'].tolist()

    df_prices, failed = download_prices(tickers, start_date, end_date)
    df_prices.to_parquet(data_dir / 'prices.parquet', index=False)

    df_index, failed_index = download_prices([config.INDEX_TICKER], start_date, end_date)
    df_index.to_parquet(data_dir / 'index.parquet', index=False)

    macro = {name: download_ecb_series(key, name, start_date) for name, key in config.ECB_SERIES.items()}
    df_bonds = pd.merge(macro['gr_10y'], macro['de_10y'], on='date', how='inner')
    df_bonds.to_parquet(data_dir / 'bonds_10y.parquet', index=False)
    macro['deposit_rate'].to_parquet(data_dir / 'ecb_deposit_rate.parquet', index=False)

    return {
        'prices_rows': len(df_prices),
        'not_downloaded': failed + failed_index,
        'checks': check_prices(df_prices),
    }
