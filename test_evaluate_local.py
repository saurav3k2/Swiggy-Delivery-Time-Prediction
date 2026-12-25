import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

from evaluate_local import evaluate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        data = self.root / "data/processed"
        data.mkdir(parents=True)
        (self.root / "models").mkdir()
        self.test = data / "test_trans.csv"
        train = pd.DataFrame({"distance": [1, 2, 3], "time_taken": [10, 20, 30]})
        train.to_csv(data / "train_trans.csv", index=False)
        model = LinearRegression().fit(train[["distance"]], train.time_taken)
        joblib.dump(model, self.root / "models/model.joblib")

    def test_errors_in_minutes(self):
        pd.DataFrame({"distance": [4, 5], "time_taken": [41, 47]}).to_csv(self.test, index=False)
        result = evaluate(self.root)
        self.assertAlmostEqual(result["mae_minutes"], 2)
        self.assertAlmostEqual(result["training_median_mae_minutes"], 24)
        self.assertAlmostEqual(result["mae_improvement_minutes"], 22)
        self.assertAlmostEqual(result["r2"], 1 - 10 / 18)

    def test_constant_target_has_no_r2(self):
        pd.DataFrame({"distance": [1, 2], "time_taken": [3, 3]}).to_csv(self.test, index=False)
        self.assertIsNone(evaluate(self.root)["r2"])

    def test_rejects_single_row(self):
        pd.DataFrame({"distance": [1], "time_taken": [5]}).to_csv(self.test, index=False)
        with self.assertRaises(ValueError):
            evaluate(self.root)
