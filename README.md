# Đề tài ML09 — Dự đoán cường độ chịu nén bê tông bằng hồi quy tuyến tính và cây hồi quy

**Học phần:** Đồ án Cơ sở ngành — Ngành Khoa học Máy tính (Khoa Công nghệ Thông tin, Trường Đại học Nha Trang)  
**Giảng viên hướng dẫn:** Thầy Mai Cường Thọ  
**Sinh viên thực hiện:** Nguyễn Khánh Việt — MSSV: `66134501` — Lớp: `66 KHMT`  
**Mã đề tài:** `ML09` (Nhóm: Hồi quy)

---

## 1. Giới thiệu bài toán và nguồn dữ liệu

- **Mục tiêu:** Dự đoán cường độ chịu nén bê tông (`compressive_strength`, đơn vị `MPa`) từ 8 thành phần cấp phối đầu vào (`cement`, `blast_furnace_slag`, `fly_ash`, `water`, `superplasticizer`, `coarse_aggregate`, `fine_aggregate`, `age`) bằng mô hình chính **Linear Regression** và mô hình đối chứng phi tuyến **Decision Tree Regressor**.
- **Nguồn dữ liệu:** [Concrete Compressive Strength — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
  - Tổng số mẫu: **1.030** bản ghi, **8** đặc trưng đầu vào, **1** biến mục tiêu, **0** giá trị khuyết (`NaN`).
  - Phát hiện **25** bản ghi trùng lặp hoàn toàn và **996** tổ hợp đặc trưng `X` duy nhất.
- **Lưu ý phạm vi:** Đầu ra là cường độ chịu nén (`MPa`) ước lượng trên miền dữ liệu công bố; **không thay thế thí nghiệm nén mẫu thực tế, tính toán an toàn hoặc thiết kế kết cấu**.

---

## 2. Cấu trúc repository

```text
concrete-strength-ml09/
├── data/
│   ├── raw/Concrete_Data.xls          # Dữ liệu gốc tải từ UCI
│   └── concrete_data.csv              # 1.030 mẫu đã chuẩn hóa tên cột
├── models/
│   ├── linear_regression_pipeline.joblib
│   ├── decision_tree_regressor.joblib
│   └── domain_bounds.json             # Cận miền [min, max] trên tập train
├── outputs/
│   ├── figures/                       # 7 biểu đồ PNG 300 DPI phục vụ phân tích & báo cáo
│   └── metrics/                       # Toàn bộ JSON/CSV kết quả EDA, tuning, test
├── src/
│   ├── __init__.py
│   ├── config.py                      # Đường dẫn, metadata 9 biến, seed & tỷ lệ chia
│   ├── data_loader.py                 # Đọc dữ liệu, EDA, chia GroupShuffleSplit không rò rỉ
│   ├── preprocessing.py               # Pipeline chuẩn hóa chỉ fit trên train, kiểm tra miền
│   ├── models.py                      # Huấn luyện, trích xuất hệ số gốc, tuning max_depth
│   ├── visualization.py               # Sinh 7 biểu đồ trực quan
│   ├── train_evaluate.py              # Script chạy toàn bộ quy trình thực nghiệm
│   └── predict.py                     # CLI demo dự đoán với kiểm tra miền đầu vào
├── tests/
│   └── test_pipeline.py               # Unit test kiểm tra schema, chống rò rỉ và dự đoán
├── requirements.txt
└── README.md
```

---

## 3. Quy trình chống rò rỉ dữ liệu

1. **Chia dữ liệu theo nhóm tổ hợp cấp phối (`GroupShuffleSplit`):** Chia 1.030 mẫu theo 996 nhóm tổ hợp `X` với tỷ lệ mục tiêu `70% / 15% / 15%`, thu được:
   - `Train`: **723** mẫu (`70.19%`, 697 nhóm)
   - `Validation`: **156** mẫu (`15.15%`, 149 nhóm)
   - `Test`: **151** mẫu (`14.66%`, 150 nhóm)
   - Giao nhóm giữa `Train–Val`, `Train–Test`, `Val–Test` đều bằng **0**.
2. **Tiền xử lý không rò rỉ:** `StandardScaler` trong `Pipeline` của Linear Regression chỉ `fit` trên tập `Train`, sau đó `transform` cho `Validation` và `Test`.
3. **Chọn tham số và đánh giá độc lập:** `max_depth` của `DecisionTreeRegressor` được chọn duy nhất dựa trên **RMSE thấp nhất trên tập Validation** (`max_depth = 9`, số nút lá = `262`, Val RMSE = `5.9499 MPa`); tập `Test` chỉ được đánh giá đúng một lần sau khi chốt mô hình.

---

## 4. Hướng dẫn cài đặt và chạy tái lập

```powershell
# 1. Cài đặt thư viện phụ thuộc
pip install -r requirements.txt

# 2. Chạy toàn bộ quy trình huấn luyện, tuning, đánh giá và sinh biểu đồ
python -m src.train_evaluate

# 3. Chạy demo dự đoán 3 cấp phối tiêu biểu trong miền mẫu
python -m src.predict --demo

# 4. Dự đoán với một cấp phối cụ thể (bắt buộc nằm trong miền tập huấn luyện)
python -m src.predict --cement 350 --slag 50 --fly-ash 0 --water 175 --superplasticizer 8 --coarse 960 --fine 760 --age 28

# 5. Chạy bộ kiểm thử đơn vị
python -m unittest discover -s tests -v
```

---

## 5. Kết quả thực nghiệm trên tập Test (`n = 151`)

| Mô hình | MAE (MPa) | RMSE (MPa) | R² | TB phần dư (MPa) |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | `8.6946` | `10.8733` | `0.5309` | `-1.1311` |
| **Decision Tree Regressor** (`max_depth=9`) | `4.9745` | `7.3235` | `0.7872` | `-0.1657` |

- **Nhận xét chính:** Cây hồi quy (`max_depth=9`) giảm MAE đi **3.72 MPa**, giảm RMSE đi **3.55 MPa** và tăng $R^2$ thêm **+0.2563** so với hồi quy tuyến tính trên tập Test. Điều này khẳng định mối quan hệ giữa thành phần cấp phối, tuổi dưỡng hộ và cường độ chịu nén mang tính **phi tuyến và tương tác đa biến** rõ rệt mà mô hình tuyến tính thuần túy chưa nắm bắt hết.

---

## 6. Biểu đồ trực quan tiêu biểu

| Khảo sát độ sâu cây (`max_depth`) | Thực tế vs Dự đoán trên Test | Phân tích phần dư |
| :---: | :---: | :---: |
| ![Tuning](outputs/figures/04_tree_depth_tuning.png) | ![Actual vs Predicted](outputs/figures/05_actual_vs_predicted.png) | ![Residual Analysis](outputs/figures/06_residual_analysis.png) |
