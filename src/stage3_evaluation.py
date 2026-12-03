"""Chronological model selection and daily evaluation for the H2 experiments."""

import math

import numpy as np
import pandas as pd

from src.forecast import temporal_split


VALIDATION_WINDOWS = (
    ('2016-05-01', '2016-05-31'),
    ('2016-09-01', '2016-09-30'),
    ('2017-01-01', '2017-02-14'),
)
CALIBRATION_WINDOW = ('2017-03-01', '2017-04-15')
TEST_WINDOW = ('2017-05-01', '2017-08-31')


def make_experiment_splits(daily, horizon):
    """Expand training through each fold while respecting label availability.

    Folds are reserved for model selection. The final estimator can learn from
    all resolved dates before calibration begins. Calibration labels can be
    used only when known before the first test forecast is issued.
    """
    first_date = daily.index.min()
    day = pd.Timedelta(days=1)
    upcoming = (*VALIDATION_WINDOWS[1:], CALIBRATION_WINDOW)
    folds = []
    for validation_window, next_window in zip(VALIDATION_WINDOWS, upcoming):
        split = temporal_split(daily, horizon, {
            'train': (first_date, pd.Timestamp(validation_window[0]) - day),
            'validation': validation_window,
            'next': next_window,
        })
        folds.append((split['train'], split['validation']))

    final = temporal_split(daily, horizon, {
        'train': (first_date, pd.Timestamp(CALIBRATION_WINDOW[0]) - day),
        'calibration': CALIBRATION_WINDOW,
        'test': TEST_WINDOW,
    })
    return {'folds': tuple(folds), **final}


def aggregate_predictions(probabilities, arrival, dates):
    """Sum booking probabilities paired positionally with planned dates."""
    values = np.asarray(probabilities, dtype=float)
    arrivals = pd.DatetimeIndex(arrival)
    calendar = pd.DatetimeIndex(dates)
    if values.ndim != 1 or len(values) != len(arrivals):
        raise ValueError('Provide exactly one probability for each booking.')
    if not (np.isfinite(values) & (values >= 0) & (values <= 1)).all():
        raise ValueError('Booking probabilities must be finite and between zero and one.')
    if not calendar.is_unique or calendar.hasnans:
        raise ValueError('The forecast calendar must contain unique, non-missing dates.')
    if not arrivals.isin(calendar).all():
        raise ValueError('Every booking must have an arrival date on the forecast calendar.')
    per_booking = pd.Series(values, index=arrivals)
    return per_booking.groupby(level=0).sum().reindex(calendar, fill_value=0.0)


def _absolute_errors(daily, predictions):
    aligned = predictions.reindex(daily.index)
    if daily.empty or not np.isfinite(aligned).all():
        raise ValueError('Provide a finite point forecast for every evaluated date.')
    return daily['actual'].sub(aligned).abs()


def calibrate_interval(daily, predictions, coverage=0.90):
    """Freeze a finite-sample quantile of residuals from calibration dates only."""
    if not 0 < coverage < 1:
        raise ValueError('Coverage must be between zero and one.')
    scores = _absolute_errors(daily, predictions) / np.sqrt(daily['n'].clip(lower=1))
    rank = math.ceil((len(scores) + 1) * coverage)
    if rank > len(scores):
        return math.inf
    return float(np.sort(scores.to_numpy())[rank - 1])


def prediction_interval(daily, predictions, quantile):
    """Use a frozen calibration quantile to make integer bounds within [0, n]."""
    center = predictions.reindex(daily.index)
    if not np.isfinite(center).all() or math.isnan(quantile) or quantile < 0:
        raise ValueError('Provide finite point forecasts and a nonnegative quantile.')
    count = daily['n']
    radius = quantile * np.sqrt(count.clip(lower=1))
    lower = np.floor(center - radius).clip(lower=0, upper=count)
    upper = np.ceil(center + radius).clip(lower=0, upper=count)
    return pd.DataFrame({'lower': lower.astype(int), 'upper': upper.astype(int)})


def arrival_errors(actual, forecast, active_counts):
    """Score paired daily totals. WAPE is returned as a fraction."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    active_counts = np.asarray(active_counts, dtype=float)
    if actual.ndim != 1 or not actual.size or actual.shape != forecast.shape or actual.shape != active_counts.shape:
        raise ValueError('Provide a forecast and an active count for every evaluated date.')
    if not all(np.isfinite(values).all() and (values >= 0).all()
               for values in (actual, forecast, active_counts)):
        raise ValueError('Actual, forecast, and active counts must be finite and nonnegative.')
    weights = np.maximum(1, active_counts)
    error = np.abs(actual - forecast)
    total_actual = actual.sum()
    return {
        'mae': float(error.mean()),
        'rmse': float(np.sqrt(np.mean(error ** 2))),
        'busy_mae': float(np.average(error, weights=weights)),
        'wape': float(error.sum() / total_actual) if total_actual else np.nan,
    }


def point_metrics(daily, predictions, interval=None):
    """Measure errors by planned date and, when provided, interval performance."""
    metrics = arrival_errors(daily['actual'], predictions.reindex(daily.index), daily['n'])
    if interval is not None:
        bounds = interval.reindex(daily.index)
        if bounds.isna().any().any():
            raise ValueError('Provide both interval bounds for every evaluated date.')
        lower, upper = bounds['lower'], bounds['upper']
        metrics.update({
            'coverage': float(daily['actual'].between(lower, upper).mean()),
            'mean_width': float(upper.sub(lower).mean()),
        })
    return metrics
