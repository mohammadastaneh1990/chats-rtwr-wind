"""Rebuild the 57 S1 inputs and both lidar baselines from the released tower vectors."""
import numpy as np
import pandas as pd
from chats_data import read_records


def lidar_grid(vectors, days, flag):
    keep = vectors.loc[vectors[flag]].copy()
    keep['cutoff'] = keep.available_at.dt.floor('30s') + pd.Timedelta(seconds=30)
    grid = keep.groupby(['day', 'cutoff']).agg(u_lidar=('rtwr_east','mean'),
        v_lidar=('rtwr_north','mean'), snr0=('image_snr_first','mean'), snr1=('image_snr_second','mean'))
    # Include the midnight endpoint of the last 30-s interval of each source day.
    index = pd.MultiIndex.from_tuples(
        [(day, t) for day in days for t in pd.date_range(day, periods=2881, freq='30s', tz='UTC')],
        names=['day','cutoff'])
    grid = grid.reindex(index).reset_index()
    grid['lidar_speed'] = np.hypot(grid.u_lidar, grid.v_lidar)
    wind = grid.groupby('day', sort=False)[['u_lidar','v_lidar']]
    mean = wind.rolling(60, min_periods=1).mean().reset_index(level=0, drop=True).sort_index()
    yaw = np.arctan2(mean.v_lidar, mean.u_lidar)
    grid['u_pastrot'] = grid.u_lidar*np.cos(yaw) + grid.v_lidar*np.sin(yaw)
    grid['v_pastrot'] = -grid.u_lidar*np.sin(yaw) + grid.v_lidar*np.cos(yaw)
    return grid


def history(grid):
    fast = ['u_pastrot','v_pastrot','u_lidar','v_lidar','snr0','snr1','lidar_speed']
    predictors = grid[fast].copy()
    daily = grid.groupby('day', sort=False)[fast]
    trailing = daily.rolling(20, min_periods=1)
    for op in ['mean','std','min','max']:
        values = trailing.std(ddof=0) if op == 'std' else getattr(trailing, op)()
        values = values.reset_index(level=0, drop=True).sort_index()
        predictors = predictors.join(values.add_suffix('_history_' + op))
    for lag in [1,3,9]:
        predictors = predictors.join(daily.shift(lag).add_suffix(f'_lag{lag}'))
    valid = np.isfinite(grid[['u_lidar','v_lidar','snr0','snr1']]).all(axis=1).astype(float)
    predictors['history_steps'] = valid.groupby(grid.day, sort=False).transform(
        lambda s: s.rolling(20, min_periods=1).sum())
    predictors.index = pd.MultiIndex.from_frame(grid[['day','cutoff']])
    return predictors.astype('float32')


def main():
    vectors = read_records('tower_vector').sort_values(['available_at','id'])
    data = read_records('model').set_index(['day','cutoff'])
    days = sorted(data.index.unique('day'))
    for flag, baseline in [('basic_valid','raw_streamwise'), ('qc_model','qc_streamwise')]:
        grid = lidar_grid(vectors, days, flag)
        rotated = grid.set_index(['day','cutoff']).loc[data.index, 'u_pastrot']
        np.testing.assert_allclose(rotated, data[baseline], rtol=1e-12, atol=1e-12, equal_nan=True)
        if flag == 'qc_model':
            inputs = history(grid).loc[data.index]
            np.testing.assert_array_equal(inputs, data[inputs.columns])
    print('Reproduced both baselines and all 57 lidar predictors for', len(data), 'model intervals.')


if __name__ == '__main__':
    main()
