"""Huấn luyện, chọn tham số trên validation, trích xuất hệ số và đánh giá mô hình hồi quy."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import COLUMN_METADATA, FEATURE_COLUMNS, MAX_DEPTH_CANDIDATES, RANDOM_STATE
from src.preprocessing import build_linear_pipeline, build_tree_model


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Tính MAE, RMSE, R2 và các thống kê phần dư e = y_true - y_pred."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    residuals = y_t - y_p

    return {
        "mae": float(mean_absolute_error(y_t, y_p)),
        "rmse": float(root_mean_squared_error(y_t, y_p)),
        "r2": float(r2_score(y_t, y_p)),
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals, ddof=1)),
        "residual_min": float(np.min(residuals)),
        "residual_max": float(np.max(residuals)),
        "residual_abs_p95": float(np.percentile(np.abs(residuals), 95)),
    }


def train_linear_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Huấn luyện pipeline StandardScaler + LinearRegression chỉ trên tập train."""
    pipeline = build_linear_pipeline()
    pipeline.fit(X_train, y_train)
    return pipeline


def extract_linear_coefficients(
    pipeline: Pipeline,
    X_verify: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """Trích xuất hệ số chuẩn hóa và quy đổi chính xác về đơn vị gốc (MPa per unit)."""
    scaler = pipeline.named_steps["scaler"]
    reg = pipeline.named_steps["regressor"]

    w_std = np.asarray(reg.coef_, dtype=float)
    b_std = float(reg.intercept_)
    means = np.asarray(scaler.mean_, dtype=float)
    scales = np.asarray(scaler.scale_, dtype=float)

    w_orig = w_std / scales
    b_orig = float(b_std - np.sum(w_std * means / scales))

    max_diff = 0.0
    if X_verify is not None:
        manual_pred = X_verify.to_numpy(dtype=float) @ w_orig + b_orig
        pipe_pred = pipeline.predict(X_verify)
        max_diff = float(np.max(np.abs(manual_pred - pipe_pred)))
        if max_diff > 1e-8:
            raise RuntimeError(
                f"Sai lệch giữa công thức quy đổi gốc và pipeline: {max_diff}"
            )

    rows: List[Dict[str, Any]] = []
    for idx, col in enumerate(FEATURE_COLUMNS):
        meta = COLUMN_METADATA[col]
        rows.append(
            {
                "feature": col,
                "vietnamese_name": meta.vietnamese_name,
                "unit": meta.unit,
                "coef_original": float(w_orig[idx]),
                "coef_standardized": float(w_std[idx]),
                "abs_coef_standardized": float(abs(w_std[idx])),
                "train_mean": float(means[idx]),
                "train_std": float(scales[idx]),
            }
        )

    return {
        "intercept_original": b_orig,
        "intercept_standardized": b_std,
        "verification_max_abs_diff": max_diff,
        "features": rows,
    }


def tune_decision_tree_depth(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    depth_candidates: List[int | None] = MAX_DEPTH_CANDIDATES,
    random_state: int = RANDOM_STATE,
) -> Tuple[DecisionTreeRegressor, pd.DataFrame, int | None]:
    """Khảo sát max_depth trên validation và chọn độ sâu có RMSE validation thấp nhất."""
    records: List[Dict[str, Any]] = []
    best_model: DecisionTreeRegressor | None = None
    best_depth_param: int | None = None
    best_val_rmse = float("inf")

    for depth in depth_candidates:
        model = build_tree_model(max_depth=depth, random_state=random_state)
        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        train_m = compute_regression_metrics(y_train, train_pred)
        val_m = compute_regression_metrics(y_val, val_pred)

        depth_label = "None (không giới hạn)" if depth is None else str(depth)
        records.append(
            {
                "max_depth_param": depth_label,
                "max_depth_numeric": -1 if depth is None else int(depth),
                "actual_depth": int(model.get_depth()),
                "n_leaves": int(model.get_n_leaves()),
                "train_mae": train_m["mae"],
                "train_rmse": train_m["rmse"],
                "train_r2": train_m["r2"],
                "val_mae": val_m["mae"],
                "val_rmse": val_m["rmse"],
                "val_r2": val_m["r2"],
            }
        )

        if val_m["rmse"] < best_val_rmse:
            best_val_rmse = val_m["rmse"]
            best_model = model
            best_depth_param = depth

    if best_model is None:
        raise RuntimeError("Không tìm được mô hình Decision Tree phù hợp.")

    tuning_df = pd.DataFrame(records)
    return best_model, tuning_df, best_depth_param


def build_worked_example(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    linear_pipeline: Pipeline,
    tree_model: DecisionTreeRegressor,
    coef_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Chọn 1 mẫu điển hình trong tập test để minh họa phép tính tay hồi quy tuyến tính và phần dư."""
    y_pred_lin = linear_pipeline.predict(X_test)
    y_pred_tree = tree_model.predict(X_test)

    # Chọn mẫu gần trung vị cường độ thực tế và có sai số tuyến tính ở mức trung bình
    target_median = float(y_test.median())
    abs_err = np.abs(y_test.to_numpy() - y_pred_lin)
    score = np.abs(y_test.to_numpy() - target_median) + 0.5 * np.abs(
        abs_err - np.median(abs_err)
    )
    idx = int(np.argmin(score))

    row = X_test.iloc[idx]
    y_actual = float(y_test.iloc[idx])
    b_orig = float(coef_info["intercept_original"])

    terms: List[Dict[str, Any]] = []
    running_sum = b_orig
    for feat_info in coef_info["features"]:
        col = feat_info["feature"]
        x_val = float(row[col])
        w_val = float(feat_info["coef_original"])
        contrib = w_val * x_val
        running_sum += contrib
        terms.append(
            {
                "feature": col,
                "vietnamese_name": feat_info["vietnamese_name"],
                "unit": feat_info["unit"],
                "x_value": x_val,
                "coef_original": w_val,
                "contribution": float(contrib),
            }
        )

    residual_lin = y_actual - running_sum
    pred_tree_val = float(y_pred_tree[idx])
    residual_tree = y_actual - pred_tree_val

    return {
        "test_row_index": idx,
        "inputs": {col: float(row[col]) for col in FEATURE_COLUMNS},
        "intercept_original": b_orig,
        "terms": terms,
        "y_actual": y_actual,
        "y_pred_linear": float(running_sum),
        "residual_linear": float(residual_lin),
        "abs_error_linear": float(abs(residual_lin)),
        "y_pred_tree": pred_tree_val,
        "residual_tree": float(residual_tree),
        "abs_error_tree": float(abs(residual_tree)),
    }
