"""Booking features available from a single forecast snapshot."""

import numpy as np
import pandas as pd


BASE_FEATURES = ('lead_time',)
CALENDAR_FEATURES = ('weekday_sin', 'weekday_cos', 'month_sin', 'month_cos')
CONTEXT_FEATURES = ('active_count', 'over_median_lead')
DISTRIBUTION_FEATURES = (
    'log_lead_time', 'lead_time_iqr', 'share_created_last_7d', 'share_age_at_least_30d',
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    'base': BASE_FEATURES,
    'calendar': BASE_FEATURES + CALENDAR_FEATURES,
    'context': BASE_FEATURES + CALENDAR_FEATURES + CONTEXT_FEATURES,
    'all': BASE_FEATURES + CALENDAR_FEATURES + CONTEXT_FEATURES + DISTRIBUTION_FEATURES,
}


def feature_frame(active: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Use only planned arrival dates and lead times of currently active bookings."""
    if horizon < 0:
        raise ValueError('The forecast horizon cannot be negative.')
    arrival = active['arrival']
    lead = active['LeadTime'].astype(float)
    if arrival.isna().any() or not np.isfinite(lead).all() or not lead.ge(horizon).all():
        raise ValueError('An active snapshot must have valid dates and lead times of at least the horizon.')

    features = pd.DataFrame({'lead_time': lead}, index=active.index)
    for name, position, period in (
        ('weekday', arrival.dt.day_of_week, 7),
        ('month', arrival.dt.month - 1, 12),
    ):
        phase = 2 * np.pi * position / period
        features[f'{name}_sin'] = np.sin(phase)
        features[f'{name}_cos'] = np.cos(phase)

    by_arrival = lead.groupby(arrival, sort=False)
    features['active_count'] = by_arrival.transform('size')
    features['over_median_lead'] = lead - by_arrival.transform('median')
    features['log_lead_time'] = np.log1p(lead)
    lead_q1 = by_arrival.transform('quantile', q=.25)
    lead_q3 = by_arrival.transform('quantile', q=.75)
    features['lead_time_iqr'] = lead_q3 - lead_q1

    age_at_cutoff = lead - horizon
    recent = age_at_cutoff.lt(7)
    older = age_at_cutoff.ge(30)
    features['share_created_last_7d'] = recent.groupby(arrival, sort=False).transform('mean')
    features['share_age_at_least_30d'] = older.groupby(arrival, sort=False).transform('mean')
    return features
