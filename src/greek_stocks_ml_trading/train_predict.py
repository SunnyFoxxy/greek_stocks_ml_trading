"""Step 3. Temporal split, training of the final models and predictions for test and latest rows."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, roc_auc_score

from greek_stocks_ml_trading import config


def temporal_split_with_gap(df, gap_days=config.GAP_DAYS, train_prop=config.TRAIN_PROP, val_prop=config.VAL_PROP):
    """Add column 'split' (train / validation / test / latest) by date.

    Rows in the last gap_days before every border get no label: their target looks into the next part.
    Test rows without target (last HORIZON days) are marked as 'latest'.
    """
    df = df.copy()
    min_date, max_date = df['date'].min(), df['date'].max()
    days = (max_date - min_date).days
    train_end = min_date + pd.Timedelta(days=days * train_prop)
    val_end = train_end + pd.Timedelta(days=days * val_prop)
    gap = pd.Timedelta(days=gap_days)

    df['split'] = None
    df.loc[df['date'] <= train_end - gap, 'split'] = 'train'
    df.loc[(df['date'] > train_end) & (df['date'] <= val_end - gap), 'split'] = 'validation'
    df.loc[df['date'] > val_end, 'split'] = 'test'
    df.loc[(df['split'] == 'test') & df[config.TARGET].isna(), 'split'] = 'latest'
    return df


def get_features_variants(feature_sets):
    """Two feature sets: 'all' and 'no_macro' (without macro and month dummies)."""
    features_all = feature_sets['NUMERICAL'] + feature_sets['DUMMIES']
    features_no_macro = [col for col in features_all
                         if col not in config.MACRO_COLUMNS and not col.startswith('month_')]
    return {'all': features_all, 'no_macro': features_no_macro}


def get_data(df):
    """Split the table into X/y parts. Returns one dictionary with all parts."""
    data = {}
    for part in ['train', 'validation', 'test', 'latest']:
        df_part = df[df['split'] == part]
        data['df_' + part] = df_part
        data['y_' + part] = df_part[config.TARGET].astype(float)
    return data


def train_model(model_class, params, fixed_params, X_train, y_train):
    """Create the model with given parameters and fit it."""
    model = model_class(**params, **fixed_params)
    model.fit(X_train, y_train.astype(int))
    return model


def train_and_predict(df, feature_sets, models=config.MODELS, quantiles=config.QUANTILES):
    """Train final models on train, take thresholds from validation quantiles and
    predict probabilities and signals for test and latest rows.

    Returns predictions table and a table with test metrics for every model.
    """
    df = temporal_split_with_gap(df)
    data = get_data(df)
    variants = get_features_variants(feature_sets)

    columns = ['date', 'ticker', 'open', 'adj_close', config.TARGET_GROWTH, config.TARGET, 'split']
    df_pred = df[df['split'].isin(['test', 'latest'])][columns].copy()
    test_mask = df_pred['split'] == 'test'
    metrics = []

    for name, (model_class, features_name, params) in models.items():
        features = variants[features_name]
        model = train_model(model_class, params, config.FIXED_PARAMS,
                            data['df_train'][features], data['y_train'])

        proba_val = model.predict_proba(data['df_validation'][features])[:, 1]
        df_pred['proba_' + name] = model.predict_proba(df.loc[df_pred.index, features])[:, 1]

        result = {'model': name, 'features': features_name,
                  'auc_val': roc_auc_score(data['y_validation'], proba_val),
                  'auc_test': roc_auc_score(data['y_test'], df_pred.loc[test_mask, 'proba_' + name])}
        for label, q in quantiles.items():
            threshold = np.quantile(proba_val, q)
            signal = 'signal_' + name + '_' + label
            df_pred[signal] = (df_pred['proba_' + name] >= threshold).astype(int)
            result['threshold_' + label] = threshold
            result['precision_val_' + label] = precision_score(
                data['y_validation'], (proba_val >= threshold).astype(int), zero_division=0)
            result['precision_test_' + label] = precision_score(
                data['y_test'], df_pred.loc[test_mask, signal], zero_division=0)
            result['signal_test_' + label] = df_pred.loc[test_mask, signal].mean()
        metrics.append(result)

    df_metrics = pd.DataFrame(metrics)
    df_metrics['base_rate_test'] = data['y_test'].mean()
    return df_pred, df_metrics


def run_train_predict(data_dir=config.DATA_DIR):
    """Read features from data_dir, train models and save predictions.parquet."""
    df = pd.read_parquet(data_dir / 'features.parquet')
    with open(data_dir / 'feature_set.json', encoding='utf-8') as f:
        feature_sets = json.load(f)
    df_pred, df_metrics = train_and_predict(df, feature_sets)
    df_pred.to_parquet(data_dir / 'predictions.parquet', index=False)
    return df_pred, df_metrics
