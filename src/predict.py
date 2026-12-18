"""CLI demo dự đoán cường độ chịu nén bê tông (MPa) cho đầu vào nằm trong miền mẫu."""

import argparse
import json
from typing import Any, Dict, List

import joblib

from src.config import COLUMN_METADATA, FEATURE_COLUMNS, METRICS_DIR, MODELS_DIR, SCOPE_NOTICE
from src.preprocessing import validate_input_domain


def load_artifacts() -> tuple[Any, Any, Dict[str, Dict[str, float]]]:
    """Tải 2 mô hình đã huấn luyện và cận miền đặc trưng tập train."""
    lin_path = MODELS_DIR / "linear_regression_pipeline.joblib"
    tree_path = MODELS_DIR / "decision_tree_regressor.joblib"
    bounds_path = MODELS_DIR / "domain_bounds.json"

    if not (lin_path.exists() and tree_path.exists() and bounds_path.exists()):
        raise FileNotFoundError(
            "Chưa có mô hình đã huấn luyện. Hãy chạy `python -m src.train_evaluate` trước."
        )

    linear_model = joblib.load(lin_path)
    tree_model = joblib.load(tree_path)
    with open(bounds_path, "r", encoding="utf-8") as f:
        domain_bounds = json.load(f)

    return linear_model, tree_model, domain_bounds


def predict_single(record: Dict[str, Any]) -> Dict[str, Any]:
    """Kiểm tra miền đầu vào và trả về dự đoán MPa từ cả hai mô hình."""
    linear_model, tree_model, domain_bounds = load_artifacts()
    is_valid, errors, df_rec = validate_input_domain(record, domain_bounds)
    if not is_valid:
        raise ValueError("Đầu vào không hợp lệ hoặc ngoài miền mẫu:\n- " + "\n- ".join(errors))

    pred_lin = float(linear_model.predict(df_rec)[0])
    pred_tree = float(tree_model.predict(df_rec)[0])
    return {
        "inputs": df_rec.iloc[0].to_dict(),
        "linear_regression_mpa": round(pred_lin, 2),
        "decision_tree_mpa": round(pred_tree, 2),
    }


def run_demo() -> None:
    """Chạy minh họa 3 cấp phối tiêu biểu nằm trong miền mẫu."""
    demo_path = METRICS_DIR / "demo_predictions.json"
    if demo_path.exists():
        with open(demo_path, "r", encoding="utf-8") as f:
            cases: List[Dict[str, Any]] = json.load(f)
    else:
        cases = [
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
            }
        ]

    print("=" * 76)
    print("DEMO DỰ ĐOÁN CƯỜNG ĐỘ CHỊU NÉN BÊ TÔNG (MPa) TRONG MIỀN MẪU")
    print("=" * 76)
    for idx, case in enumerate(cases, start=1):
        res = predict_single(case["inputs"])
        print(f"\n[Mẫu #{idx}] {case['name']}")
        for col in FEATURE_COLUMNS:
            meta = COLUMN_METADATA[col]
            print(f"  - {meta.vietnamese_name:22s}: {res['inputs'][col]:8.2f} {meta.unit}")
        print(f"  => Linear Regression : {res['linear_regression_mpa']:6.2f} MPa")
        print(f"  => Decision Tree     : {res['decision_tree_mpa']:6.2f} MPa")
    print("\n" + "-" * 76)
    print(SCOPE_NOTICE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dự đoán cường độ chịu nén bê tông (MPa) từ 8 thành phần cấp phối."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Chạy 3 cấp phối minh họa chuẩn nằm trong miền dữ liệu.",
    )
    parser.add_argument("--cement", type=float, help="Xi măng (kg/m³)")
    parser.add_argument("--slag", type=float, default=0.0, help="Xỉ lò cao (kg/m³)")
    parser.add_argument("--fly-ash", type=float, default=0.0, help="Tro bay (kg/m³)")
    parser.add_argument("--water", type=float, help="Nước (kg/m³)")
    parser.add_argument("--superplasticizer", type=float, default=0.0, help="Phụ gia siêu dẻo (kg/m³)")
    parser.add_argument("--coarse", type=float, help="Cốt liệu thô / đá dăm (kg/m³)")
    parser.add_argument("--fine", type=float, help="Cốt liệu mịn / cát (kg/m³)")
    parser.add_argument("--age", type=float, help="Tuổi bê tông (ngày)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.demo or args.cement is None:
        run_demo()
        return

    missing_required = [
        name
        for name, val in [
            ("--cement", args.cement),
            ("--water", args.water),
            ("--coarse", args.coarse),
            ("--fine", args.fine),
            ("--age", args.age),
        ]
        if val is None
    ]
    if missing_required:
        raise SystemExit(
            f"Thiếu tham số bắt buộc: {', '.join(missing_required)}. "
            "Dùng `--demo` hoặc truyền đủ thông số."
        )

    record = {
        "cement": args.cement,
        "blast_furnace_slag": args.slag,
        "fly_ash": args.fly_ash,
        "water": args.water,
        "superplasticizer": args.superplasticizer,
        "coarse_aggregate": args.coarse,
        "fine_aggregate": args.fine,
        "age": args.age,
    }
    res = predict_single(record)
    print("Kết quả dự đoán (đầu vào hợp lệ trong miền tập huấn luyện):")
    print(f"  - Linear Regression : {res['linear_regression_mpa']:.2f} MPa")
    print(f"  - Decision Tree     : {res['decision_tree_mpa']:.2f} MPa")
    print(SCOPE_NOTICE)


if __name__ == "__main__":
    main()
