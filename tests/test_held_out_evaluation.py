import unittest

import numpy as np
import pandas as pd

from evaluation.predictions import measured_predictions
from feature_extraction.feature_definitions import FEATURE_NAMES
from models.model_utils import run_loocv


class HeldOutEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.dataset = pd.DataFrame({
            'program': ['a', 'b'],
            'best_opt': ['O2', 'O3'],
            'O0_median_time': [4.0, 5.0],
            'O1_median_time': [3.0, 4.0],
            'O2_median_time': [1.0, 3.0],
            'O3_median_time': [2.0, 2.0],
        })
        self.folds = pd.DataFrame({
            'program': ['b', 'a'],
            'model': ['RandomForest', 'RandomForest'],
            'best_opt': ['O3', 'O2'],
            'predicted_opt': ['O2', 'O3'],
            'prediction_source': ['LOOCV', 'LOOCV'],
        })

    def test_runtime_uses_the_selected_level_for_the_same_program(self):
        evaluated = measured_predictions(self.dataset, self.folds).set_index('program')
        self.assertEqual(evaluated['ml_selected_time'].to_dict(), {'a': 2.0, 'b': 3.0})
        self.assertEqual(evaluated['oracle_time'].to_dict(), {'a': 1.0, 'b': 2.0})

    def test_rejects_non_held_out_and_duplicate_rows(self):
        with self.assertRaisesRegex(ValueError, 'LOOCV'):
            measured_predictions(self.dataset, self.folds.assign(prediction_source='training'))
        with self.assertRaisesRegex(ValueError, 'one prediction'):
            measured_predictions(self.dataset, self.folds.iloc[[0, 0]])

    def test_basic_block_sizes_are_in_the_registered_feature_schema(self):
        self.assertEqual(len(set(FEATURE_NAMES)), 26)
        self.assertIn('avg_bb_size', FEATURE_NAMES)
        self.assertIn('max_bb_size', FEATURE_NAMES)

    def test_top_k_refits_with_training_fold_feature_importance(self):
        test_case = self

        class FoldCheckingModel:
            def fit(self, X, y):
                self.training = X

            def get_feature_importances(self, names):
                return pd.DataFrame({'feature': names[::-1], 'importance': [1.0, 0.0]})

            def predict(self, X):
                test_case.assertEqual(X.shape, (1, 1))
                test_case.assertGreaterEqual(X[0, 0], 100)
                test_case.assertNotIn(X[0, 0], self.training[:, 0])
                return ['O2']

        X = np.array([[1, 100], [2, 200], [3, 300]])
        _, _, accuracy = run_loocv(FoldCheckingModel(), X, np.array(['O2'] * 3), top_k=1)
        self.assertEqual(accuracy, 1.0)


if __name__ == '__main__':
    unittest.main()
