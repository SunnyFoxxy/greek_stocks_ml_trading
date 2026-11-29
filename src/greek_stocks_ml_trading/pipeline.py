"""End-to-end pipeline: download -> transform -> train and predict -> simulate -> latest trades.

Two regimes:
  * default: download fresh data from yfinance and ECB;
  * --no-download: use the files already saved in data/ (no internet needed, no update).
"""

import argparse

import pandas as pd

from greek_stocks_ml_trading import config
from greek_stocks_ml_trading.data_load import load_data
from greek_stocks_ml_trading.simulate import run_simulation
from greek_stocks_ml_trading.train_predict import run_train_predict
from greek_stocks_ml_trading.transform import transform


def run(download=True, end_date=config.END_DATE, data_dir=config.DATA_DIR):
    """Run all steps and return the main result tables."""
    if download:
        print('1/4 Downloading data...')
        load_info = load_data(data_dir=data_dir, end_date=end_date)
        print(f"    rows: {load_info['prices_rows']}, not downloaded: {load_info['not_downloaded']}")
    else:
        print('1/4 Using saved data from', data_dir)

    print('2/4 Building features...')
    df_features, _ = transform(data_dir=data_dir)
    print(f'    rows: {len(df_features)}, columns: {df_features.shape[1]}')

    print('3/4 Training models and predicting...')
    _, df_metrics = run_train_predict(data_dir=data_dir)

    print('4/4 Simulating strategies...')
    sim = run_simulation(data_dir=data_dir)
    return {'metrics': df_metrics, **sim}


def main():
    """Command line entry point: uv run greek-stocks-ml-trading [--no-download] [--end-date YYYY-MM-DD]."""
    parser = argparse.ArgumentParser(description='Greek stocks ML trading pipeline')
    parser.add_argument('--no-download', action='store_true', help='use saved files in data/')
    parser.add_argument('--end-date', default=config.END_DATE,
                        help="last date for yfinance (exclusive), 'today' for the latest data")
    args = parser.parse_args()

    end_date = args.end_date
    if end_date == 'today':
        end_date = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime('%Y-%m-%d')

    results = run(download=not args.no_download, end_date=end_date)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print('\nModels on test:\n', results['metrics'].round(3).to_string(index=False))
        print('\nCAGR, fee 0.3%:\n', results['compare'].round(3).to_string(index=False))
        print('\nLatest trades:\n', results['latest_trades'].to_string(index=False))


if __name__ == '__main__':
    main()
