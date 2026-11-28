"""Evaluate the published S1--S5 ensembles, or refit them on the original training days."""
import argparse
import json
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from chats_data import ROOT, OUTPUT, read_records


def predictions(data, refit=False):
    config = json.loads((ROOT / 'models/settings.json').read_text())
    train = data.split.eq('train')
    test = data.split.eq('test')
    assert not set(data.loc[train, 'day']) & set(data.loc[test, 'day'])
    assert train.sum() == 111279 and test.sum() == 25527
    result = data.loc[test, ['time', 'cutoff', 'day', 'window_time', 'target',
                             'raw_streamwise', 'qc_streamwise']].copy()
    for scenario, spec in config['scenarios'].items():
        X = data[spec['features']].astype('float32')
        members = []
        for seed in config['seeds']:
            model = XGBRegressor(**spec['parameters'], random_state=seed)
            if refit:
                model.fit(X.loc[train], data.loc[train, 'target'].to_numpy(dtype=float))
            else:
                model.load_model(ROOT / 'models' / f'{scenario}_{seed}.json')
            members.append(model.predict(X.loc[test]).astype(float))
        result[scenario] = np.mean(members, axis=0)
        np.testing.assert_allclose(result[scenario], data.loc[test, scenario], atol=1e-6, rtol=0)
    return result


def compute_stats(y_true, y_pred):
    y_true = np.asarray(y_true, float).reshape(-1)
    y_pred = np.asarray(y_pred, float).reshape(-1)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    bias = float(np.mean(y_pred - y_true))
    return dict(mse=mse, rmse=rmse, mae=mae, r2=r2, bias=bias,
                r=float(np.corrcoef(y_true, y_pred)[0, 1]))


def performance(data):
    matched = data.dropna(subset=['raw_streamwise', 'qc_streamwise'])
    assert len(matched) == 24417 and matched.day.nunique() == 14
    rows = []
    y = matched.target
    for col in ['raw_streamwise', 'qc_streamwise', 'S1', 'S2', 'S3', 'S4', 'S5']:
        rows.append(dict(model=col, n=len(y), **compute_stats(y, matched[col])))
    stats = pd.DataFrame(rows).set_index('model')
    for name in ['mse', 'mae', 'rmse']:
        stats[name + '_reduction_pct'] = 100 * (1 - stats[name] / stats.loc['raw_streamwise', name])
    return stats


def main(refit=False):
    data = read_records('model')
    stats = performance(predictions(data, refit))
    OUTPUT.mkdir(exist_ok=True)
    stats.to_csv(OUTPUT / 'scenario_performance.csv')
    print(stats.round(4).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true', help='Fit all 15 members using the published settings')
    main(parser.parse_args().refit)
