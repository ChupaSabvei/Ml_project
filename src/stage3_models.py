"""Booking classifiers and validation search for the day-level forecast."""

from dataclasses import dataclass, replace

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.stage3_evaluation import aggregate_predictions


@dataclass(frozen=True)
class FoldData:
    horizon: int
    fold: int
    train_features: pd.DataFrame
    train_target: pd.Series
    validation_features: pd.DataFrame
    validation_arrivals: pd.Series
    actual: pd.Series


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    feature_set: str
    params: dict
    use_selector: bool = False
    use_anomalies: bool = False


MODEL_DEFAULTS = {
    'logistic': {'C': 1.0, 'max_iter': 500},
    'extra_trees': {'n_estimators': 64, 'max_depth': 9, 'min_samples_leaf': 40,
                    'max_features': 0.8, 'n_jobs': 1},
    'hist_gradient_boosting': {'max_iter': 100, 'learning_rate': 0.06,
                               'max_leaf_nodes': 15, 'min_samples_leaf': 60,
                               'l2_regularization': 1.0, 'early_stopping': False},
}

TUNING_GRID = {
    'logistic': (
        {'C': 0.01}, {'C': 0.1}, {'C': 10.0},
    ),
    'extra_trees': (
        {'max_depth': 6, 'min_samples_leaf': 80},
        {'max_depth': 12, 'min_samples_leaf': 20},
        {'max_depth': 12, 'min_samples_leaf': 60},
    ),
    'hist_gradient_boosting': (
        {'max_iter': 70, 'max_leaf_nodes': 7, 'min_samples_leaf': 100},
        {'max_iter': 150, 'max_leaf_nodes': 15, 'min_samples_leaf': 60},
        {'max_iter': 120, 'max_leaf_nodes': 25, 'min_samples_leaf': 40,
         'learning_rate': 0.04, 'l2_regularization': 3.0},
    ),
}

ESTIMATORS = {
    'logistic': LogisticRegression,
    'extra_trees': ExtraTreesClassifier,
    'hist_gradient_boosting': HistGradientBoostingClassifier,
}


def default_candidates():
    """Use identical parameters within a family to compare feature groups."""
    return tuple(
        Candidate(f'{family}/{group}/default', family, group, params.copy())
        for family, params in MODEL_DEFAULTS.items()
        for group in ('base', 'calendar', 'context', 'all')
    )


def fit_candidate(candidate, features, target, feature_sets, anomaly_columns=(), seed=42):
    """Fit preprocessing, optional selection, and a classifier on one training set."""
    if not features.index.equals(target.index):
        raise ValueError('Training features and targets must share the same booking index.')
    if set(target.unique()) != {0, 1}:
        raise ValueError('Training targets must contain both binary outcomes, 0 and 1.')

    columns = list(feature_sets[candidate.feature_set])
    if candidate.use_anomalies:
        if not anomaly_columns:
            raise ValueError('An anomaly candidate requires at least one anomaly column.')
        columns.extend(anomaly_columns)

    steps = []
    if candidate.family == 'logistic':
        steps.append(('scale', StandardScaler()))
    if candidate.use_selector:
        steps.append(('select', SelectKBest(f_classif, k=max(1, len(columns) // 2))))
    steps.append(('model', ESTIMATORS[candidate.family](**candidate.params, random_state=seed)))
    with threadpool_limits(limits=2):
        return Pipeline(steps).fit(features.loc[:, columns], target)


def predict_daily(model, features, arrival_dates, dates):
    """Sum arrival probabilities on the requested calendar, including empty days."""
    if not features.index.equals(arrival_dates.index):
        raise ValueError('Prediction features and arrival dates must share the same booking index.')
    if len(features):
        with threadpool_limits(limits=2):
            probabilities = model.predict_proba(features.loc[:, model.feature_names_in_])[:, 1]
    else:
        probabilities = []
    return aggregate_predictions(probabilities, arrival_dates, dates)


def run_search(folds, feature_sets, anomaly_columns=(), candidates=None, seed=42):
    """Compare defaults, tune each family, then ablate selection and anomaly flags.

    Scores weight each horizon and validation fold equally. Supplying candidates
    runs just those configurations on the supplied folds.
    """
    folds = tuple(folds)
    if not folds or len({(f.horizon, f.fold) for f in folds}) != len(folds):
        raise ValueError('Supply at least one fold and use unique horizon/fold pairs.')

    tested = {}
    means = {}
    rows = []

    def evaluate(candidate):
        if candidate.name in tested:
            if candidate != tested[candidate.name]:
                raise ValueError(f'Candidate name reused with different settings: {candidate.name}')
            return
        tested[candidate.name] = candidate
        scores = []
        for fold in folds:
            model = fit_candidate(candidate, fold.train_features, fold.train_target,
                                  feature_sets, anomaly_columns, seed)
            forecast = predict_daily(model, fold.validation_features,
                                     fold.validation_arrivals, fold.actual.index)
            mae = float(mean_absolute_error(fold.actual, forecast))
            scores.append(mae)
            rows.append({'candidate': candidate.name, 'horizon': fold.horizon,
                         'fold': fold.fold, 'mae': mae, 'days': len(fold.actual)})
        means[candidate.name] = sum(scores) / len(scores)

    def best(options):
        return min(options, key=lambda candidate: (means[candidate.name], candidate.name))

    initial = default_candidates() if candidates is None else tuple(candidates)
    if not initial:
        raise ValueError('Supply at least one candidate.')
    for candidate in initial:
        evaluate(candidate)

    if candidates is None:
        for family, grid in TUNING_GRID.items():
            feature_choice = best(c for c in initial if c.family == family)
            tuned = [feature_choice]
            for i, overrides in enumerate(grid, 1):
                variant = replace(feature_choice, name=f'{family}/{feature_choice.feature_set}/grid_{i}',
                                  params={**feature_choice.params, **overrides})
                evaluate(variant)
                tuned.append(variant)
            family_best = best(tuned)

            # Compare added preprocessing at fixed hyperparameters on all features.
            reference = next((c for c in tested.values()
                              if c.family == family and c.feature_set == 'all'
                              and c.params == family_best.params), None)
            if reference is None:
                reference = replace(family_best, name=f'{family}/all/{family_best.name.rsplit("/", 1)[-1]}',
                                    feature_set='all')
                evaluate(reference)

            evaluate(replace(reference, name=f'{reference.name}+select', use_selector=True))
            if anomaly_columns:
                evaluate(replace(reference, name=f'{reference.name}+anomaly', use_anomalies=True))
                evaluate(replace(reference, name=f'{reference.name}+select+anomaly',
                                 use_selector=True, use_anomalies=True))

    ranking = pd.DataFrame([
        {'candidate': c.name, 'family': c.family, 'feature_set': c.feature_set,
         'params': c.params.copy(), 'use_selector': c.use_selector,
         'use_anomalies': c.use_anomalies, 'mean_mae': means[c.name]}
        for c in tested.values()
    ]).sort_values(['mean_mae', 'candidate'], ignore_index=True)
    return ranking, pd.DataFrame(rows), tested
