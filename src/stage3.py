import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.forecast import DETECTOR_FEATURES, forecast_baseline, forecast_by_flag, temporal_split


FOLDS = {
    'Март–апрель 2016': ('2016-03-01', '2016-04-14'),
    'Июль–август 2016': ('2016-07-01', '2016-08-14'),
    'Октябрь–ноябрь 2016': ('2016-10-01', '2016-11-14'),
}
VALIDATION = ('2017-01-01', '2017-02-14')
FEATURES = {
    'Срок': ['log_lead'],
    'Срок и когорта': ['log_lead', 'active_count', 'over_median_lead'],
    'Когорта и календарь': [
        'log_lead', 'active_count', 'over_median_lead',
        'weekday_sin', 'weekday_cos', 'month_sin', 'month_cos',
    ],
    'Расширенные': [
        'log_lead', 'active_count', 'over_median_lead',
        'weekday_sin', 'weekday_cos', 'month_sin', 'month_cos',
        'lead_iqr', 'recent_share',
    ],
}


def booking_features(active, horizon):
    frame = active[['active_count', 'over_median_lead']].assign(log_lead=np.log1p(active['LeadTime']))
    dates = active['arrival'].dt
    for name, value, period in [('weekday', dates.day_of_week, 7), ('month', dates.month - 1, 12)]:
        phase = 2 * np.pi * value / period
        frame[f'{name}_sin'] = np.sin(phase)
        frame[f'{name}_cos'] = np.cos(phase)
    lead = active.groupby('arrival')['LeadTime']
    spread = lead.quantile(.75) - lead.quantile(.25)
    recent = active['LeadTime'].lt(horizon + 7).groupby(active['arrival']).mean()
    return frame.assign(lead_iqr=active['arrival'].map(spread), recent_share=active['arrival'].map(recent))


def reference_flags(active, train):
    features = active[DETECTOR_FEATURES]
    history = features.loc[train]
    q1, q3 = history.quantile([.25, .75]).to_numpy()
    iqr = q3 - q1
    outside = ((features < q1 - 1.5 * iqr) | (features > q3 + 1.5 * iqr)).any(axis=1)
    quantile = 1 - outside.loc[train].mean()
    scaler = RobustScaler().fit(history)
    training = scaler.transform(history)
    holdout = scaler.transform(features.loc[~train])
    neighbors = NearestNeighbors(n_neighbors=20, algorithm='kd_tree').fit(training)
    knn_training = neighbors.kneighbors()[0].mean(axis=1)
    knn_holdout = neighbors.kneighbors(holdout)[0].mean(axis=1)
    lof = LocalOutlierFactor(n_neighbors=20, algorithm='kd_tree', novelty=True).fit(training)
    lof_training = -lof.negative_outlier_factor_
    lof_holdout = -lof.score_samples(holdout)
    flags = pd.DataFrame(index=active.index)
    for name, initial, later in [('knn', knn_training, knn_holdout), ('lof', lof_training, lof_holdout)]:
        threshold = np.quantile(initial, quantile)
        flags[name] = False
        flags.loc[train, name] = initial > threshold
        flags.loc[~train, name] = later > threshold
    return active.assign(knn=flags['knn'], combined=outside | flags['knn'] | flags['lof'])


def configurations():
    for name in FEATURES:
        for c in (.01, .1, 1.0, 10.0):
            yield f'LogReg · {name} · C={c:g}', name, make_pipeline(
                StandardScaler(), LogisticRegression(C=c, max_iter=500)
            )
    for leaves in (7, 15, 31):
        for rate in (.03, .1):
            yield f'HistGB · листьев={leaves}, шаг={rate:g}', 'Расширенные', HistGradientBoostingClassifier(
                max_leaf_nodes=leaves, learning_rate=rate, max_iter=100,
                min_samples_leaf=40, early_stopping=False, random_state=42,
            )


def forecast_recent_knn(scored, train_dates, dates, days, flag='knn'):
    """Estimate show rates from the latest calendar days of eligible history."""
    recent = train_dates[train_dates > train_dates.max() - pd.Timedelta(days=days)]
    return forecast_by_flag(scored, recent, dates, flag)


def evaluate_window(active, daily, horizon, validation, train_end):
    split = temporal_split(daily, horizon, {'train': (daily.index.min(), train_end), 'validation': validation})
    history, dates = split['train'], split['validation']
    eligible = active['arrival'].isin(history.union(dates))
    active = active.loc[eligible]
    train = active['arrival'].isin(history)
    holdout = active.loc[~train]
    actual = daily.loc[dates, 'actual']
    counts = daily.loc[dates, 'n']
    _, baseline, _ = forecast_baseline(active, history, counts)
    scored = reference_flags(active, train)
    predictions = {
        'Baseline': baseline,
        'kNN (этап 2)': forecast_by_flag(scored, history, dates, 'knn'),
        'IQR ИЛИ kNN ИЛИ LOF (этап 2)': forecast_by_flag(scored, history, dates, 'combined'),
    }
    for days in (60, 120, 240):
        predictions[f'kNN · доли за последние {days} дн.'] = forecast_recent_knn(
            scored, history, dates, days
        )
    inputs = booking_features(active, horizon)
    for name, feature_set, model in configurations():
        x = inputs[FEATURES[feature_set]]
        model.fit(x.loc[train], active.loc[train, 'show'])
        probability = model.predict_proba(x.loc[~train])[:, 1]
        predictions[name] = pd.Series(probability, index=holdout.index).groupby(
            holdout['arrival']
        ).sum().reindex(dates, fill_value=0.0)

    daily_x = inputs.groupby(active['arrival']).mean().reindex(daily.index, fill_value=0.0)
    daily_x['active_count'] = daily['n']
    for alpha in (1, 10, 100):
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(daily_x.loc[history], daily.loc[history, 'actual'])
        predictions[f'Ridge по дням · alpha={alpha}'] = pd.Series(
            model.predict(daily_x.loc[dates]), index=dates
        ).clip(lower=0, upper=counts)

    assert all(forecast.index.equals(dates) for forecast in predictions.values())
    assert all((forecast.ge(-1e-8) & forecast.le(counts + 1e-8)).all()
               for forecast in predictions.values())
    metrics = {name: mean_absolute_error(actual, values) for name, values in predictions.items()}
    return metrics, (len(history), len(dates), history.max(), daily.loc[history, 'ready'].max())


def run_stage3(snapshots):
    rows, audit = [], []
    windows = {**FOLDS, 'Январь–февраль 2017': VALIDATION}
    for label, validation in windows.items():
        train_end = '2016-12-15' if validation == VALIDATION else (
            pd.Timestamp(validation[0]) - pd.Timedelta(days=1)
        )
        for h, (active, daily, _) in snapshots.items():
            metrics, (n_train, n_val, last, ready) = evaluate_window(active, daily, h, validation, train_end)
            rows.extend((label, h, name, mae) for name, mae in metrics.items())
            audit.append((label, h, n_train, n_val, last.date(), ready.date()))
    results = pd.DataFrame(rows, columns=['Окно', 'Горизонт', 'Модель', 'MAE'])
    splits = pd.DataFrame(audit, columns=[
        'Окно', 'Горизонт', 'Дат в train', 'Дат в validation', 'Последняя дата train', 'Готовность разметки',
    ])
    return results, splits
