import unittest

import numpy as np
import pandas as pd

from src.stage3_evaluation import aggregate_predictions, arrival_errors, make_experiment_splits
from src.stage3_features import feature_frame


class Stage3Tests(unittest.TestCase):
    def test_arrival_metrics_and_zero_volume(self):
        result = arrival_errors([0, 2, 8], [1, 3, 6], [0, 3, 10])
        self.assertAlmostEqual(result['mae'], 4 / 3)
        self.assertAlmostEqual(result['rmse'], np.sqrt(2))
        self.assertAlmostEqual(result['busy_mae'], 24 / 14)
        self.assertAlmostEqual(result['wape'], .4)
        zeros = arrival_errors([0], [0], [0])
        self.assertTrue(np.isnan(zeros['wape']))
        self.assertEqual((zeros['mae'], zeros['rmse'], zeros['busy_mae']), (0., 0., 0.))

    def test_busy_mae_prioritizes_errors_on_dates_with_more_active_bookings(self):
        quiet_error = arrival_errors([8, 70], [5, 70], [10, 100])
        busy_error = arrival_errors([8, 70], [8, 68], [10, 100])
        self.assertGreater(quiet_error['mae'], busy_error['mae'])
        self.assertLess(quiet_error['busy_mae'], busy_error['busy_mae'])

    def test_feature_frame_uses_only_the_snapshot(self):
        active = pd.DataFrame({
            'arrival': pd.to_datetime(['2017-01-03', '2017-01-03', '2017-01-04']),
            'LeadTime': [7, 42, 75],
            'show': [0, 1, 0],
        })
        original = feature_frame(active, 7).iloc[:2]
        modified = active.iloc[:2].assign(show=[1, 0], DistributionChannel='Different')
        pd.testing.assert_frame_equal(original, feature_frame(modified, 7))

    def test_daily_forecast_rejects_bookings_outside_its_calendar(self):
        dates = pd.date_range('2017-01-01', periods=2)
        result = aggregate_predictions([0.3, 0.6], [dates[0], dates[0]], dates)
        pd.testing.assert_series_equal(result, pd.Series([0.9, 0.0], index=dates))
        outside = dates[-1] + pd.Timedelta(days=1)
        with self.assertRaises(ValueError):
            aggregate_predictions([0.5], [outside], dates)

    def test_training_and_calibration_require_known_outcomes(self):
        dates = pd.date_range('2015-07-01', '2017-08-31')
        horizon = pd.Timedelta(days=14)
        daily = pd.DataFrame({'ready': dates, 'cutoff': dates - horizon}, index=dates)
        first_calibration_issue = pd.Timestamp('2017-03-01') - horizon
        first_test_issue = pd.Timestamp('2017-05-01') - horizon
        daily.loc['2017-02-10', 'ready'] = first_calibration_issue
        daily.loc['2017-04-04', 'ready'] = first_test_issue

        split = make_experiment_splits(daily, horizon.days)
        self.assertNotIn(pd.Timestamp('2017-02-10'), split['train'])
        self.assertNotIn(pd.Timestamp('2017-04-04'), split['calibration'])
        self.assertEqual(len(split['test']), 123)


if __name__ == '__main__':
    unittest.main()
