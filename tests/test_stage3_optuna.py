import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from src.stage3_optuna import (
    FAMILIES, PATIENCE, Patience, Variant, _best_steps,
)


class OptunaEarlyStoppingTests(unittest.TestCase):
    def test_patience_restarts_only_after_real_improvement(self):
        state = Patience()
        self.assertFalse(state.observe(1, 2.0))
        self.assertFalse(state.observe(PATIENCE, 1.99))
        self.assertFalse(state.observe(2 * PATIENCE - 1, 1.989999))
        self.assertTrue(state.observe(2 * PATIENCE, 1.99))
        self.assertEqual(state.step, PATIENCE)

    def test_estimators_stop_after_twenty_checks_on_a_flat_metric(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(80, 2)).astype(np.float32)
        y = np.tile([0, 1], 40)
        class FlatMAE:
            def mae(self, probabilities):
                return 1.0

        metric = FlatMAE()
        params = ({'alpha': .001, 'eta0': .01}, {'max_depth': 3}, {'min_samples_leaf': 5})
        # Five-tree blocks force the booster to resume multiple times before it stops.
        with threadpool_limits(limits=1), patch('src.stage3_optuna.BOOSTING_BLOCK', 5):
            for family, settings in zip(FAMILIES, params):
                with self.subTest(family=family):
                    best, stop = _best_steps(Variant(family, 'base'), settings,
                                             x, y, x[:20], y[:20], metric, 42)
                    self.assertEqual(best, 1)
                    self.assertEqual(stop, 1 + PATIENCE)
