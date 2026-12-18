"""Tải dữ liệu Concrete Compressive Strength (UCI), kiểm tra chất lượng, EDA và chia tập không rò rỉ."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    ALL_COLUMNS,
    CSV_DATA_PATH,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_RATIO,
    TRAIN_RATIO,
    UCI_DATASET_URL,
    VAL_RATIO,
)


@dataclass
class DatasetSplits:
    """Chứa các tập train / validation / test cùng thống kê kiểm tra rò rỉ."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    split_info: Dict[str, Any]


def ensure_dataset(
    raw_path: Path = RAW_DATA_PATH,
    csv_path: Path = CSV_DATA_PATH,
) -> Path:
    """Đảm bảo tập dữ liệu CSV chuẩn hóa đã tồn tại; tự động tải từ UCI nếu thiếu."""
    if csv_path.exists():
        return csv_path

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        urllib.request.urlretrieve(UCI_DATASET_URL, raw_path)

    df = pd.read_excel(raw_path)
    if df.shape[1] != 9:
        raise ValueError(f"Số cột không hợp lệ: kỳ vọng 9, nhận được {df.shape[1]}")

    df.columns = ALL_COLUMNS
    df.to_csv(csv_path, index=False)
    return csv_path


def load_concrete_data(csv_path: Path = CSV_DATA_PATH) -> pd.DataFrame:
    """Đọc dữ liệu từ CSV và kiểm tra toàn vẹn schema (1.030 mẫu, 9 cột, không NaN)."""
    ensure_dataset(csv_path=csv_path)
    df = pd.read_csv(csv_path)

    missing_cols = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu cột trong dữ liệu: {missing_cols}")

    df = df[ALL_COLUMNS].copy()
    if len(df) != 1030:
        raise ValueError(f"Số mẫu không khớp đề cương UCI (1030): nhận được {len(df)}")

    if df.isna().any().any():
        raise ValueError("Dữ liệu chứa giá trị khuyết (NaN).")

    return df


def compute_eda_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Tính thống kê mô tả, độ lệch, bản ghi trùng lặp và ma trận tương quan Pearson."""
    exact_duplicates = int(df.duplicated().sum())
    feature_groups = df.groupby(FEATURE_COLUMNS, sort=False).ngroup()
    unique_feature_combos = int(feature_groups.nunique())

    stats: Dict[str, Dict[str, float]] = {}
    for col in ALL_COLUMNS:
        series = df[col]
        stats[col] = {
            "count": int(series.count()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)),
            "min": float(series.min()),
            "q25": float(series.quantile(0.25)),
            "median": float(series.median()),
            "q75": float(series.quantile(0.75)),
            "max": float(series.max()),
            "iqr": float(series.quantile(0.75) - series.quantile(0.25)),
            "skew": float(series.skew()),
            "zeros_count": int((series == 0).sum()),
        }

    corr_matrix = df.corr(method="pearson").round(6).to_dict()
    target_corr = (
        df.corr(method="pearson")[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .to_dict()
    )

    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_features": len(FEATURE_COLUMNS),
        "missing_values_total": int(df.isna().sum().sum()),
        "exact_duplicate_rows": exact_duplicates,
        "unique_feature_combinations": unique_feature_combos,
        "feature_target_correlations": {k: float(v) for k, v in target_corr.items()},
        "correlation_matrix": corr_matrix,
        "descriptive_stats": stats,
    }


def split_train_val_test(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> DatasetSplits:
    """Chia train/validation/test theo nhóm tổ hợp đặc trưng X để ngăn rò rỉ dữ liệu.

    Trong bộ UCI có các mẫu trùng lặp hoặc cùng cấp phối đầu vào. Chia theo nhóm
    tổ hợp X đảm bảo mọi mẫu cùng tổ hợp X chỉ nằm trong đúng một tập.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Tổng tỷ lệ train + val + test phải bằng 1.0")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    groups = df.groupby(FEATURE_COLUMNS, sort=False).ngroup().to_numpy()

    holdout_ratio = val_ratio + test_ratio
    gss_outer = GroupShuffleSplit(
        n_splits=1, test_size=holdout_ratio, random_state=random_state
    )
    train_idx, holdout_idx = next(gss_outer.split(X, y, groups))

    X_holdout = X.iloc[holdout_idx]
    y_holdout = y.iloc[holdout_idx]
    groups_holdout = groups[holdout_idx]

    relative_test_ratio = test_ratio / holdout_ratio
    gss_inner = GroupShuffleSplit(
        n_splits=1, test_size=relative_test_ratio, random_state=random_state
    )
    val_rel_idx, test_rel_idx = next(
        gss_inner.split(X_holdout, y_holdout, groups_holdout)
    )

    val_idx = holdout_idx[val_rel_idx]
    test_idx = holdout_idx[test_rel_idx]

    train_groups = set(groups[train_idx].tolist())
    val_groups = set(groups[val_idx].tolist())
    test_groups = set(groups[test_idx].tolist())

    overlap_tv = len(train_groups & val_groups)
    overlap_tt = len(train_groups & test_groups)
    overlap_vt = len(val_groups & test_groups)
    if overlap_tv or overlap_tt or overlap_vt:
        raise RuntimeError("Phát hiện rò rỉ nhóm cấp phối giữa các tập dữ liệu.")

    n_total = len(df)
    split_info: Dict[str, Any] = {
        "strategy": "GroupShuffleSplit theo tổ hợp 8 đặc trưng X",
        "random_state": random_state,
        "target_ratios": {
            "train": train_ratio,
            "validation": val_ratio,
            "test": test_ratio,
        },
        "counts": {
            "train": int(len(train_idx)),
            "validation": int(len(val_idx)),
            "test": int(len(test_idx)),
            "total": int(n_total),
        },
        "actual_ratios": {
            "train": round(len(train_idx) / n_total, 4),
            "validation": round(len(val_idx) / n_total, 4),
            "test": round(len(test_idx) / n_total, 4),
        },
        "unique_groups": {
            "train": len(train_groups),
            "validation": len(val_groups),
            "test": len(test_groups),
        },
        "group_overlaps": {
            "train_val": overlap_tv,
            "train_test": overlap_tt,
            "val_test": overlap_vt,
        },
    }

    return DatasetSplits(
        X_train=X.iloc[train_idx].reset_index(drop=True),
        y_train=y.iloc[train_idx].reset_index(drop=True),
        X_val=X.iloc[val_idx].reset_index(drop=True),
        y_val=y.iloc[val_idx].reset_index(drop=True),
        X_test=X.iloc[test_idx].reset_index(drop=True),
        y_test=y.iloc[test_idx].reset_index(drop=True),
        split_info=split_info,
    )
