"""Điểm chạy thực nghiệm chính cho đề tài ML09: EDA, chia tập không rò rỉ, huấn luyện, tuning, đánh giá và lưu kết quả."""

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    SCOPE_NOTICE,
)
from src.data_loader import (
    compute_eda_summary,
    load_concrete_data,
    split_train_val_test,
)
from src.models import (
    build_worked_example,
    compute_regression_metrics,
    extract_linear_coefficients,
    train_linear_model,
    tune_decision_tree_depth,
)
from src.preprocessing import compute_domain_bounds, validate_input_domain
from src.visualization import (
    plot_actual_vs_predicted,
    plot_boxplots_dispersion,
    plot_correlation_and_nonlinearity,
    plot_feature_distributions,
    plot_feature_importance_comparison,
    plot_residual_analysis,
    plot_tree_depth_tuning,
)


def _save_json(data: Dict[str, Any] | List[Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_pipeline() -> Dict[str, Any]:
    """Thực thi toàn bộ quy trình thực nghiệm ML09 từ dữ liệu thô tới báo cáo kết quả."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Đọc và kiểm tra toàn vẹn dữ liệu
    df = load_concrete_data()
    eda_summary = compute_eda_summary(df)

    # 2. Chia dữ liệu không rò rỉ theo nhóm tổ hợp cấp phối
    splits = split_train_val_test(df)
    eda_summary["split_info"] = splits.split_info
    domain_bounds = compute_domain_bounds(splits.X_train)
    eda_summary["train_domain_bounds"] = domain_bounds
    _save_json(eda_summary, METRICS_DIR / "eda_summary.json")

    # 3. Huấn luyện Linear Regression (StandardScaler fit chỉ trên train)
    linear_pipeline = train_linear_model(splits.X_train, splits.y_train)
    coef_info = extract_linear_coefficients(linear_pipeline, X_verify=splits.X_test)

    # 4. Huấn luyện & chọn độ sâu tối ưu cho Decision Tree trên tập Validation
    best_tree, tuning_df, best_depth_param = tune_decision_tree_depth(
        splits.X_train,
        splits.y_train,
        splits.X_val,
        splits.y_val,
    )
    tuning_df.to_csv(METRICS_DIR / "depth_tuning.csv", index=False, encoding="utf-8-sig")

    best_actual_depth = int(best_tree.get_depth())
    best_n_leaves = int(best_tree.get_n_leaves())

    # 5. Đánh giá trên Train, Validation và đúng một lần trên Test
    results: Dict[str, Dict[str, Dict[str, float]]] = {
        "linear_regression": {},
        "decision_tree": {},
    }
    for split_name, X_s, y_s in [
        ("train", splits.X_train, splits.y_train),
        ("validation", splits.X_val, splits.y_val),
        ("test", splits.X_test, splits.y_test),
    ]:
        results["linear_regression"][split_name] = compute_regression_metrics(
            y_s, linear_pipeline.predict(X_s)
        )
        results["decision_tree"][split_name] = compute_regression_metrics(
            y_s, best_tree.predict(X_s)
        )

    # 6. Lưu bảng hệ số & độ quan trọng đặc trưng
    coef_df = pd.DataFrame(coef_info["features"])
    coef_df["tree_feature_importance"] = best_tree.feature_importances_
    coef_df.to_csv(METRICS_DIR / "coefficients.csv", index=False, encoding="utf-8-sig")

    # 7. Minh họa tính tay hồi quy tuyến tính và phần dư trên 1 mẫu Test
    worked_example = build_worked_example(
        splits.X_test,
        splits.y_test,
        linear_pipeline,
        best_tree,
        coef_info,
    )

    # 8. Lưu mô hình và domain bounds cho predict.py
    joblib.dump(linear_pipeline, MODELS_DIR / "linear_regression_pipeline.joblib")
    joblib.dump(best_tree, MODELS_DIR / "decision_tree_regressor.joblib")
    _save_json(domain_bounds, MODELS_DIR / "domain_bounds.json")

    # 9. Sinh 3 mẫu minh họa dự đoán trong miền mẫu (mác thấp / trung bình / cao)
    demo_cases = [
        {
            "name": "Cấp phối mác thấp - trung bình (tuổi 7 ngày)",
            "inputs": {
                "cement": 200.0,
                "blast_furnace_slag": 0.0,
                "fly_ash": 100.0,
                "water": 190.0,
                "superplasticizer": 4.0,
                "coarse_aggregate": 1020.0,
                "fine_aggregate": 820.0,
                "age": 7.0,
            },
        },
        {
            "name": "Cấp phối phổ thông tiêu chuẩn (tuổi 28 ngày)",
            "inputs": {
                "cement": 320.0,
                "blast_furnace_slag": 50.0,
                "fly_ash": 0.0,
                "water": 180.0,
                "superplasticizer": 6.0,
                "coarse_aggregate": 980.0,
                "fine_aggregate": 780.0,
                "age": 28.0,
            },
        },
        {
            "name": "Cấp phối cường độ cao (xi măng cao, nước thấp, siêu dẻo, 56 ngày)",
            "inputs": {
                "cement": 450.0,
                "blast_furnace_slag": 100.0,
                "fly_ash": 0.0,
                "water": 155.0,
                "superplasticizer": 12.0,
                "coarse_aggregate": 950.0,
                "fine_aggregate": 740.0,
                "age": 56.0,
            },
        },
    ]

    demo_results: List[Dict[str, Any]] = []
    for case in demo_cases:
        ok, errs, df_rec = validate_input_domain(case["inputs"], domain_bounds)
        if not ok:
            raise ValueError(f"Mẫu demo không hợp lệ: {errs}")
        pred_lin = float(linear_pipeline.predict(df_rec)[0])
        pred_tree = float(best_tree.predict(df_rec)[0])
        demo_results.append(
            {
                "name": case["name"],
                "inputs": case["inputs"],
                "domain_valid": True,
                "pred_linear_mpa": round(pred_lin, 2),
                "pred_tree_mpa": round(pred_tree, 2),
            }
        )
    _save_json(demo_results, METRICS_DIR / "demo_predictions.json")

    # 10. Tổng hợp kết quả đánh giá
    eval_payload: Dict[str, Any] = {
        "best_tree_params": {
            "max_depth_param": best_depth_param,
            "actual_depth": best_actual_depth,
            "n_leaves": best_n_leaves,
        },
        "linear_coefficients": coef_info,
        "metrics": results,
        "worked_example": worked_example,
        "test_improvement_tree_vs_linear": {
            "mae_reduction_mpa": float(
                results["linear_regression"]["test"]["mae"]
                - results["decision_tree"]["test"]["mae"]
            ),
            "rmse_reduction_mpa": float(
                results["linear_regression"]["test"]["rmse"]
                - results["decision_tree"]["test"]["rmse"]
            ),
            "r2_gain": float(
                results["decision_tree"]["test"]["r2"]
                - results["linear_regression"]["test"]["r2"]
            ),
        },
    }
    _save_json(eval_payload, METRICS_DIR / "evaluation_results.json")

    # 11. Vẽ đầy đủ 7 biểu đồ phục vụ phân tích và báo cáo
    y_pred_lin_test = linear_pipeline.predict(splits.X_test)
    y_pred_tree_test = best_tree.predict(splits.X_test)

    plot_feature_distributions(df, FIGURES_DIR / "01_feature_distributions.png")
    plot_boxplots_dispersion(df, FIGURES_DIR / "02_boxplots_dispersion.png")
    plot_correlation_and_nonlinearity(
        df, FIGURES_DIR / "03_correlation_and_nonlinearity.png"
    )
    plot_tree_depth_tuning(
        tuning_df, best_depth_param, FIGURES_DIR / "04_tree_depth_tuning.png"
    )
    plot_actual_vs_predicted(
        splits.y_test,
        y_pred_lin_test,
        y_pred_tree_test,
        results["linear_regression"]["test"],
        results["decision_tree"]["test"],
        best_depth_param if best_depth_param is not None else best_actual_depth,
        FIGURES_DIR / "05_actual_vs_predicted.png",
    )
    plot_residual_analysis(
        splits.y_test,
        y_pred_lin_test,
        y_pred_tree_test,
        best_depth_param if best_depth_param is not None else best_actual_depth,
        FIGURES_DIR / "06_residual_analysis.png",
    )
    plot_feature_importance_comparison(
        coef_info["features"],
        best_tree.feature_importances_,
        FIGURES_DIR / "07_feature_importance_comparison.png",
    )

    return eval_payload


def main() -> None:
    payload = run_pipeline()
    lin_test = payload["metrics"]["linear_regression"]["test"]
    tree_test = payload["metrics"]["decision_tree"]["test"]
    best_depth = payload["best_tree_params"]["max_depth_param"]

    print("=" * 72)
    print("ĐỀ TÀI ML09: DỰ ĐOÁN CƯỜNG ĐỘ CHỊU NÉN BÊ TÔNG (UCI CONCRETE)")
    print("=" * 72)
    print(f"Best Decision Tree max_depth (chọn trên validation): {best_depth}")
    print("-" * 72)
    print(
        f"Linear Regression  (Test): MAE={lin_test['mae']:.4f} MPa | "
        f"RMSE={lin_test['rmse']:.4f} MPa | R2={lin_test['r2']:.4f}"
    )
    print(
        f"Decision Tree      (Test): MAE={tree_test['mae']:.4f} MPa | "
        f"RMSE={tree_test['rmse']:.4f} MPa | R2={tree_test['r2']:.4f}"
    )
    print("-" * 72)
    print(SCOPE_NOTICE)


if __name__ == "__main__":
    main()
