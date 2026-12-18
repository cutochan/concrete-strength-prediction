"""Pipeline tiền xử lý không rò rỉ dữ liệu và kiểm tra miền đầu vào."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import COLUMN_METADATA, FEATURE_COLUMNS, RANDOM_STATE


def build_linear_pipeline() -> Pipeline:
    """Tạo pipeline StandardScaler + LinearRegression (scaler chỉ fit trên train)."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )


def build_tree_model(
    max_depth: int | None = None,
    random_state: int = RANDOM_STATE,
) -> DecisionTreeRegressor:
    """Tạo mô hình Decision Tree Regressor đối chứng (không cần chuẩn hóa đặc trưng)."""
    return DecisionTreeRegressor(
        criterion="squared_error",
        max_depth=max_depth,
        random_state=random_state,
    )


def compute_domain_bounds(X_train: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Tính cận dưới/trên và trung vị của từng đặc trưng trên tập huấn luyện."""
    bounds: Dict[str, Dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        series = X_train[col]
        bounds[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": float(series.mean()),
        }
    return bounds


def validate_input_domain(
    record: Dict[str, Any],
    domain_bounds: Dict[str, Dict[str, float]],
) -> Tuple[bool, List[str], pd.DataFrame]:
    """Kiểm tra bản ghi đầu vào hợp lệ về kiểu số, hữu hạn, không âm và thuộc miền mẫu."""
    errors: List[str] = []
    cleaned: Dict[str, float] = {}

    for col in FEATURE_COLUMNS:
        if col not in record:
            errors.append(f"Thiếu tham số bắt buộc: {col}")
            continue

        raw_val = record[col]
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"Tham số '{col}' không phải giá trị số hợp lệ: {raw_val!r}")
            continue

        if not np.isfinite(val):
            errors.append(f"Tham số '{col}' phải hữu hạn (không NaN/Inf).")
            continue

        if val < 0:
            errors.append(f"Tham số '{col}' không được âm ({val}).")
            continue

        if col == "age" and val <= 0:
            errors.append("Tham số 'age' (tuổi bê tông) phải > 0 ngày.")
            continue

        min_v = domain_bounds[col]["min"]
        max_v = domain_bounds[col]["max"]
        if val < min_v or val > max_v:
            meta = COLUMN_METADATA[col]
            errors.append(
                f"{meta.vietnamese_name} ({col}={val} {meta.unit}) nằm ngoài "
                f"miền tập huấn luyện [{min_v:.2f}, {max_v:.2f}]."
            )

        cleaned[col] = val

    is_valid = len(errors) == 0
    df_record = (
        pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
        if len(cleaned) == len(FEATURE_COLUMNS)
        else pd.DataFrame(columns=FEATURE_COLUMNS)
    )
    return is_valid, errors, df_record
