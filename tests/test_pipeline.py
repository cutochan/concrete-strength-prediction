"""Kiểm thử đơn vị cho pipeline xử lý dữ liệu, chống rò rỉ và mô hình ML09."""

import unittest

import numpy as np

from src.config import FEATURE_COLUMNS
from src.data_loader import load_concrete_data, split_train_val_test
from src.models import extract_linear_coefficients, train_linear_model, tune_decision_tree_depth
from src.preprocessing import compute_domain_bounds, validate_input_domain


class TestConcreteML09Pipeline(unittest.TestCase):
    """Bộ kiểm thử toàn vẹn quy trình ML09."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_concrete_data()
        cls.splits = split_train_val_test(cls.df)
        cls.domain_bounds = compute_domain_bounds(cls.splits.X_train)

    def test_dataset_schema_and_size(self) -> None:
        self.assertEqual(self.df.shape, (1030, 9))
        self.assertFalse(self.df.isna().any().any())

    def test_no_group_leakage_across_splits(self) -> None:
        overlaps = self.splits.split_info["group_overlaps"]
        self.assertEqual(overlaps["train_val"], 0)
        self.assertEqual(overlaps["train_test"], 0)
        self.assertEqual(overlaps["val_test"], 0)

        train_tuples = set(map(tuple, self.splits.X_train.to_numpy()))
        val_tuples = set(map(tuple, self.splits.X_val.to_numpy()))
        test_tuples = set(map(tuple, self.splits.X_test.to_numpy()))
        self.assertEqual(len(train_tuples & val_tuples), 0)
        self.assertEqual(len(train_tuples & test_tuples), 0)
        self.assertEqual(len(val_tuples & test_tuples), 0)

    def test_scaler_fit_only_on_train(self) -> None:
        pipe = train_linear_model(self.splits.X_train, self.splits.y_train)
        scaler = pipe.named_steps["scaler"]
        np.testing.assert_allclose(
            scaler.mean_,
            self.splits.X_train[FEATURE_COLUMNS].mean().to_numpy(),
            rtol=1e-6,
        )
        coef_info = extract_linear_coefficients(pipe, X_verify=self.splits.X_test)
        self.assertLess(coef_info["verification_max_abs_diff"], 1e-8)

    def test_tree_tuning_and_prediction(self) -> None:
        best_tree, tuning_df, best_depth = tune_decision_tree_depth(
            self.splits.X_train,
            self.splits.y_train,
            self.splits.X_val,
            self.splits.y_val,
            depth_candidates=[3, 6, 10],
        )
        self.assertIn(best_depth, [3, 6, 10])
        self.assertEqual(len(tuning_df), 3)
        preds = best_tree.predict(self.splits.X_test)
        self.assertEqual(len(preds), len(self.splits.y_test))
        self.assertTrue(np.all(np.isfinite(preds)))

    def test_domain_validation(self) -> None:
        valid_record = {col: self.domain_bounds[col]["median"] for col in FEATURE_COLUMNS}
        if valid_record["age"] <= 0:
            valid_record["age"] = 28.0
        ok, errs, df_rec = validate_input_domain(valid_record, self.domain_bounds)
        self.assertTrue(ok, msg=str(errs))
        self.assertEqual(df_rec.shape, (1, 8))

        invalid_record = dict(valid_record)
        invalid_record["cement"] = 9999.0
        invalid_record["age"] = -5.0
        ok_bad, errs_bad, _ = validate_input_domain(invalid_record, self.domain_bounds)
        self.assertFalse(ok_bad)
        self.assertGreaterEqual(len(errs_bad), 2)


if __name__ == "__main__":
    unittest.main()
