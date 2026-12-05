"""Step 4. Vector simulation of strategies on test, benchmarks and the latest trades."""

import pandas as pd

from greek_stocks_ml_trading import config
from greek_stocks_ml_trading.transform import prepare_dataset


def add_top_per_day_signals(df, models, top=config.TOP_PER_DAY):
    """Signal for the `top` stocks with the highest probability inside every day."""
    df = df.copy()
    for model in models:
        df['rank_' + model] = df.groupby('date')['proba_' + model].rank(ascending=False, method='first')
        df['signal_' + model + '_top' + str(top) + 'day'] = (df['rank_' + model] <= top).astype(int)
    df['buy_all'] = 1
    return df


def profit_and_fees(df_sim, signal_col, fee, amount=config.AMOUNT):
    """Profit of one strategy: `amount` euro on every signal, sold after HOLD_DAYS,
    fee is paid on buy and on sell."""
    trades = df_sim[df_sim[signal_col] == 1]
    growth = trades[config.TARGET_GROWTH]
    gross_profit = amount * (growth - 1)
    net_profit = gross_profit - (amount * fee + amount * growth * fee)
    return {'signal': signal_col,
            'fee': fee,
            'trades': len(trades),
            'gross_profit': gross_profit.sum(),
            'net_profit': net_profit.sum(),
            'mean_net_profit': net_profit.mean()}


def get_period_years(df_pred):
    """Length of the simulation period in years: from the first test date to the last date in data
    (trades of the last test day are closed HOLD_DAYS later)."""
    first_date = df_pred.loc[df_pred['split'] == 'test', 'date'].min()
    last_date = df_pred['date'].max()
    return first_date, last_date, (last_date - first_date).days / config.DAYS_YEAR


def simulate(df_pred, strategies=config.STRATEGIES, fees=config.FEES):
    """Results of all strategies for all fees: profit, capital, return on capital and CAGR."""
    df_sim = df_pred[df_pred['split'] == 'test']
    trade_days = df_sim['date'].nunique()
    _, _, years = get_period_years(df_pred)

    results = [profit_and_fees(df_sim, signal, fee) for fee in fees for signal in strategies.values()]
    df_results = pd.DataFrame(results)
    df_results['trades_per_day'] = df_results['trades'] / trade_days
    df_results['capital'] = df_results['trades_per_day'] * config.AMOUNT * config.HOLD_DAYS
    df_results['capital_return'] = df_results['net_profit'] / df_results['capital']
    df_results['cagr'] = (1 + df_results['capital_return']) ** (1 / years) - 1
    return df_results


def benchmarks(df_pred, df_index):
    """CAGR of equal weight buy and hold of all stocks and of the index for the same period."""
    first_date, last_date, years = get_period_years(df_pred)

    df_period = df_pred[df_pred['date'].isin([first_date, last_date])]
    prices = df_period.pivot(index='ticker', columns='date', values='adj_close')
    portfolio_growth = (prices[last_date] / prices[first_date]).mean()

    df_index = df_index[(df_index['date'] >= first_date) & (df_index['date'] <= last_date)].sort_values('date')
    index_growth = df_index['adj_close'].iloc[-1] / df_index['adj_close'].iloc[0]

    return pd.DataFrame({'strategy': ['equal_weight_33', 'index_' + config.INDEX_TICKER],
                         'cagr': [portfolio_growth ** (1 / years) - 1, index_growth ** (1 / years) - 1]})


def compare_with_benchmarks(df_results, df_benchmarks, fee=0.003):
    """One table: CAGR of strategies with given fee and of benchmarks."""
    df_compare = (df_results[df_results['fee'] == fee][['signal', 'cagr']]
                  .rename(columns={'signal': 'strategy'}))
    return pd.concat([df_compare, df_benchmarks], ignore_index=True).sort_values('cagr', ascending=False)


def latest_trades(df_pred, strategies=config.BEST_STRATEGIES, proba_cols=('proba_xgb_b', 'proba_xgb_a')):
    """Stocks with a signal on the last available date for the best strategies."""
    df_latest = df_pred[df_pred['split'] == 'latest']
    df_latest = df_latest[df_latest['date'] == df_latest['date'].max()]
    results = [df_latest[df_latest[signal] == 1].assign(strategy=strategy)
               for strategy, signal in strategies.items()]
    return (pd.concat(results)[['strategy', 'date', 'ticker', *proba_cols]]
            .sort_values(['strategy', proba_cols[0]], ascending=[True, False]))


def run_simulation(data_dir=config.DATA_DIR):
    """Read predictions and index from data_dir and return all simulation tables."""
    df_pred = pd.read_parquet(data_dir / 'predictions.parquet')
    df_pred = add_top_per_day_signals(df_pred, ['xgb_a', 'xgb_b'])
    df_index = prepare_dataset(data_dir / 'index.parquet')

    df_results = simulate(df_pred)
    df_compare = compare_with_benchmarks(df_results, benchmarks(df_pred, df_index))
    return {'results': df_results, 'compare': df_compare, 'latest_trades': latest_trades(df_pred)}
