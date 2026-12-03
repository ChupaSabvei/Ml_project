"""Parallel Optuna studies with chronological early stopping on daily MAE."""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import count, product

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.stage3_evaluation import aggregate_predictions, arrival_errors


PATIENCE = 20
MIN_DELTA = 1e-4
BOOSTING_BLOCK = 256
FAMILIES = ('logistic_sgd', 'extra_trees', 'hist_gradient_boosting')


@dataclass(frozen=True)
class Variant:
    family: str
    group: str
    selector: bool = False
    anomaly: bool = False

    @property
    def name(self):
        return f'{self.family}/{self.group}' + ('+select' if self.selector else '') + (
            '+anomaly' if self.anomaly else '')


def variants(feature_sets):
    base = [Variant(family, group) for family, group in product(FAMILIES, feature_sets)]
    return base + [Variant(family, 'all', select, anomaly)
                   for family, (select, anomaly) in product(
                       FAMILIES, ((True, False), (False, True), (True, True)))]


@dataclass
class Patience:
    best: float = np.inf
    step: int = 0

    def observe(self, iteration, mae):
        if mae < self.best - MIN_DELTA:
            self.best, self.step = mae, iteration
        return iteration - self.step >= PATIENCE


@dataclass(frozen=True)
class DailyTarget:
    codes: np.ndarray
    actual: np.ndarray
    active_counts: np.ndarray

    @classmethod
    def create(cls, arrivals, daily):
        codes = daily.index.get_indexer(arrivals)
        if (codes < 0).any() or daily.empty:
            raise ValueError('Bookings must belong to a nonempty scoring calendar.')
        return cls(codes, daily['actual'].to_numpy(), daily['n'].to_numpy())

    def totals(self, probabilities):
        return np.bincount(self.codes, weights=probabilities, minlength=len(self.actual))

    def mae(self, probabilities):
        return float(np.abs(self.totals(probabilities) - self.actual).mean())

    def metrics(self, probabilities):
        return arrival_errors(self.actual, self.totals(probabilities), self.active_counts)


@dataclass(frozen=True)
class BookingFit:
    features: pd.DataFrame
    labels: np.ndarray


@dataclass(frozen=True)
class OptunaFold:
    horizon: int
    number: int
    inner_train: BookingFit
    stop_features: pd.DataFrame
    stop_labels: np.ndarray
    stop_metric: DailyTarget
    train: BookingFit
    validation_features: pd.DataFrame
    validation_metric: DailyTarget


def prepare_fold(active, daily, horizon, number, train_days, eval_days, design):
    """Reserve earlier stop dates and purge labels unavailable at their first issue."""
    stop_days = train_days[-35:]
    first_issue = daily.loc[stop_days, 'cutoff'].min()
    initial_days = train_days[train_days < stop_days[0]]
    initial_days = initial_days[daily.loc[initial_days, 'ready'].lt(first_issue)]
    if not len(initial_days) or train_days.max() >= eval_days.min():
        raise ValueError('Insufficient chronological history for the inner split.')

    inner_train, stop_x, stop_rows = _design_pair(active, horizon, initial_days, stop_days, design)
    train, eval_x, eval_rows = _design_pair(active, horizon, train_days, eval_days, design)
    return OptunaFold(
        horizon, number, inner_train, stop_x, stop_rows['show'].to_numpy(),
        DailyTarget.create(stop_rows['arrival'], daily.loc[stop_days]),
        train, eval_x, DailyTarget.create(eval_rows['arrival'], daily.loc[eval_days]),
    )


def _design_pair(active, horizon, first, second, design):
    history = active.loc[active['arrival'].isin(first)]
    future = active.loc[active['arrival'].isin(second)]
    scored, _, train_x, later_x = design(history, future, horizon)
    return BookingFit(train_x, scored.loc[train_x.index, 'show'].to_numpy()), later_x, scored.loc[later_x.index]


def _columns(variant, feature_sets, anomaly_columns):
    return list(feature_sets[variant.group]) + (list(anomaly_columns) if variant.anomaly else [])


def _preprocess(variant, training, future, columns):
    transforms = []
    if variant.family == 'logistic_sgd':
        transforms.append(('scale', StandardScaler()))
    if variant.selector:
        transforms.append(('select', SelectKBest(f_classif, k=len(columns) // 2)))
    x = training.features.loc[:, columns].to_numpy(dtype=np.float32)
    later = future.loc[:, columns].to_numpy(dtype=np.float32)
    prep = Pipeline(transforms) if transforms else None
    if prep is not None:
        return prep, prep.fit_transform(x, training.labels), prep.transform(later)
    return prep, x, later


def _model(variant, params, steps, seed):
    if variant.family == 'logistic_sgd':
        return SGDClassifier(loss='log_loss', learning_rate='invscaling', power_t=.25,
                             random_state=seed, **params)
    if variant.family == 'extra_trees':
        return ExtraTreesClassifier(n_estimators=steps, n_jobs=1, random_state=seed, **params)
    return HistGradientBoostingClassifier(max_iter=steps, early_stopping=False, random_state=seed, **params)


def _suggest(trial, family):
    if family == 'logistic_sgd':
        return {'alpha': trial.suggest_float('alpha', 1e-6, .05, log=True),
                'eta0': trial.suggest_float('eta0', .0008, .03, log=True)}
    if family == 'extra_trees':
        return {'max_depth': trial.suggest_int('max_depth', 3, 14),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 12, 160, log=True),
                'max_features': trial.suggest_float('max_features', .5, 1.)}
    return {'learning_rate': trial.suggest_float('learning_rate', .02, .25, log=True),
            'max_leaf_nodes': trial.suggest_int('max_leaf_nodes', 4, 24),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 25, 180, log=True),
            'l2_regularization': trial.suggest_float('l2_regularization', .01, 20., log=True)}


def _best_steps(variant, params, x, y, stop_x, stop_y, metric, seed):
    model = _model(variant, params, 1, seed)
    tracker = Patience()
    if variant.family == 'hist_gradient_boosting':
        # The public scorer is called for train and explicit validation. Compare
        # only the latter; keep its running best so the native patience is global.
        if len(stop_y) == min(len(y), 10_000):
            raise ValueError('Early-stopping scoring needs distinct training and stop sizes.')
        observations = -1

        def score(estimator, features, labels):
            nonlocal observations
            if len(labels) != len(stop_y):
                return 0.
            observations += 1
            mae = metric.mae(estimator.predict_proba(features)[:, 1])
            if observations > 0:
                tracker.observe(observations, mae)
                return -tracker.best
            # The intercept-only score precedes the first fitted boosting tree.
            return -np.inf

        model.set_params(early_stopping=True, scoring=score, n_iter_no_change=PATIENCE,
                         tol=0., warm_start=True)
        # max_iter is required by sklearn. Extend the same fitted ensemble
        # whenever the current block ends before the patience rule fires.
        for boundary in count(BOOSTING_BLOCK, BOOSTING_BLOCK):
            model.set_params(max_iter=boundary).fit(x, y, X_val=stop_x, y_val=stop_y)
            if model.n_iter_ - tracker.step >= PATIENCE:
                return tracker.step, model.n_iter_

    if variant.family == 'logistic_sgd':
        for iteration in count(1):
            model.partial_fit(x, y, classes=(0, 1))
            if tracker.observe(iteration, metric.mae(model.predict_proba(stop_x)[:, 1])):
                return tracker.step, iteration

    # Build small batches, but score every tree. Only new trees need inference.
    model.set_params(warm_start=True)
    probability_sum = np.zeros(len(stop_x))
    for batch_end in count(4, 4):
        model.set_params(n_estimators=batch_end).fit(x, y)
        for iteration, tree in enumerate(model.estimators_[-4:], batch_end - 3):
            probability_sum += tree.predict_proba(stop_x)[:, 1]
            if tracker.observe(iteration, metric.mae(probability_sum / iteration)):
                return tracker.step, iteration


def _refit(variant, params, steps, x, y, seed):
    model = _model(variant, params, steps, seed)
    if variant.family == 'logistic_sgd':
        for _ in range(steps):
            model.partial_fit(x, y, classes=(0, 1))
        return model
    return model.fit(x, y)


@dataclass(frozen=True)
class OptunaModel:
    model: object
    preprocessing: object
    columns: list

    def predict_daily(self, features, arrivals, dates):
        x = features.loc[:, self.columns].to_numpy(dtype=np.float32)
        if len(x):
            x = self.preprocessing.transform(x) if self.preprocessing is not None else x
            probabilities = self.model.predict_proba(x)[:, 1]
        else:
            probabilities = []
        return aggregate_predictions(probabilities, arrivals, dates)


def fit_final(variant, params, fold, feature_sets, anomaly_columns, seed=42):
    columns = _columns(variant, feature_sets, anomaly_columns)
    with threadpool_limits(limits=1):
        _, x, stop_x = _preprocess(variant, fold.inner_train, fold.stop_features, columns)
        steps, stopped = _best_steps(variant, params, x, fold.inner_train.labels, stop_x,
                                     fold.stop_labels, fold.stop_metric, seed)
        prep, x_train, _ = _preprocess(variant, fold.train, fold.validation_features, columns)
        model = _refit(variant, params, steps, x_train, fold.train.labels, seed)
    return OptunaModel(model, prep, columns), steps, stopped


def _study(variant, folds, feature_sets, anomaly_columns, trials, seed):
    columns = _columns(variant, feature_sets, anomaly_columns)
    prepared = []
    for fold in folds:
        _, x, stop_x = _preprocess(variant, fold.inner_train, fold.stop_features, columns)
        _, x_train, eval_x = _preprocess(variant, fold.train, fold.validation_features, columns)
        prepared.append((fold, x, stop_x, x_train, eval_x))

    def objective(trial):
        params = _suggest(trial, variant.family)
        rows = []
        for i, (fold, x, stop_x, x_train, eval_x) in enumerate(prepared):
            steps, stopped = _best_steps(variant, params, x, fold.inner_train.labels, stop_x,
                                         fold.stop_labels, fold.stop_metric, seed)
            model = _refit(variant, params, steps, x_train, fold.train.labels, seed)
            mae = fold.validation_metric.mae(model.predict_proba(eval_x)[:, 1])
            rows.append({'horizon': fold.horizon, 'fold': fold.number, 'mae': mae,
                         'best_steps': steps, 'stop_steps': stopped})
            trial.report(sum(row['mae'] for row in rows) / len(rows), i)
            if i + 1 < len(prepared) and trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr('folds', rows)
        return sum(row['mae'] for row in rows) / len(rows)

    study = optuna.create_study(
        direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=4),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=3),
    )
    study.optimize(objective, n_trials=trials)
    return variant, study


def run_optuna(folds, feature_sets, anomaly_columns, trials=8, workers=None, seed=42, progress=False):
    """Run one single-threaded study per variant; parallelize independent studies."""
    variants_to_run = variants(feature_sets)
    workers = min(6, os.cpu_count() or 1) if workers is None else workers
    old_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(_study, variant, folds, feature_sets, anomaly_columns, trials, seed)
                    for variant in variants_to_run]
            if progress:
                for completed, job in enumerate(as_completed(jobs), 1):
                    variant, study = job.result()
                    print(f'{completed}/{len(jobs)} · {variant.name} · MAE {study.best_value:.4f}', flush=True)
            results = [job.result() for job in jobs]
    finally:
        optuna.logging.set_verbosity(old_verbosity)

    ranking, scores, trial_log = [], [], []
    for variant, study in results:
        best = study.best_trial
        ranking.append({'variant': variant.name, 'mean_mae': best.value, 'params': best.params,
                        'completed': sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
                        'pruned': sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)})
        scores.extend({'variant': variant.name, **row} for row in best.user_attrs['folds'])
        trial_log.extend({'variant': variant.name, 'trial': t.number, 'state': t.state.name,
                          'mean_mae': t.value if t.state == optuna.trial.TrialState.COMPLETE else np.nan,
                          'params': t.params} for t in study.trials)
    ranking = pd.DataFrame(ranking).sort_values(['mean_mae', 'variant'], ignore_index=True)
    return ranking, pd.DataFrame(scores), pd.DataFrame(trial_log)


def rescore_optuna_winners(folds, ranking, scores, feature_sets, anomaly_columns, seed=42, workers=6):
    """Refit frozen best steps and score the same forecasts with all day-level losses."""
    configurations = {variant.name: variant for variant in variants(feature_sets)}
    by_fold = scores.set_index(['variant', 'horizon', 'fold'])
    folds = tuple(folds)

    def evaluate(row):
        variant = configurations[row.variant]
        columns = _columns(variant, feature_sets, anomaly_columns)
        results = []
        for fold in folds:
            original = by_fold.loc[(row.variant, fold.horizon, fold.number)]
            _, train_x, val_x = _preprocess(variant, fold.train, fold.validation_features, columns)
            model = _refit(variant, row.params, int(original['best_steps']), train_x, fold.train.labels, seed)
            metrics = fold.validation_metric.metrics(model.predict_proba(val_x)[:, 1])
            if not np.isclose(metrics['mae'], original['mae'], rtol=0, atol=1e-8):
                raise ValueError(f'Could not reproduce prior MAE for {row.variant} in fold {fold.number}.')
            results.append({'method': row.variant, 'horizon': fold.horizon, 'fold': fold.number,
                            **metrics})
        return results

    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        rows = [result for block in pool.map(evaluate, ranking.itertuples(index=False)) for result in block]
    return pd.DataFrame(rows)
