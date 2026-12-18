"""Cấu hình trung tâm cho đề tài ML09: Dự đoán cường độ chịu nén bê tông."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "Concrete_Data.xls"
CSV_DATA_PATH: Path = DATA_DIR / "concrete_data.csv"

MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"

UCI_DATASET_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "concrete/compressive/Concrete_Data.xls"
)

RANDOM_STATE: int = 42
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

MAX_DEPTH_CANDIDATES: List[int | None] = list(range(1, 21)) + [None]

FEATURE_COLUMNS: List[str] = [
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
]

TARGET_COLUMN: str = "compressive_strength"
ALL_COLUMNS: List[str] = FEATURE_COLUMNS + [TARGET_COLUMN]


@dataclass(frozen=True)
class ColumnMeta:
    """Thông tin mô tả biến dữ liệu."""

    code: str
    english_name: str
    vietnamese_name: str
    unit: str
    role: str


COLUMN_METADATA: Dict[str, ColumnMeta] = {
    "cement": ColumnMeta(
        code="cement",
        english_name="Cement",
        vietnamese_name="Xi măng",
        unit="kg/m³",
        role="Chất kết dính chính tạo cường độ cho bê tông",
    ),
    "blast_furnace_slag": ColumnMeta(
        code="blast_furnace_slag",
        english_name="Blast Furnace Slag",
        vietnamese_name="Xỉ lò cao",
        unit="kg/m³",
        role="Phụ gia khoáng hoạt tính thay thế một phần xi măng",
    ),
    "fly_ash": ColumnMeta(
        code="fly_ash",
        english_name="Fly Ash",
        vietnamese_name="Tro bay",
        unit="kg/m³",
        role="Phụ gia pozzolan cải thiện độ bền và tính công tác",
    ),
    "water": ColumnMeta(
        code="water",
        english_name="Water",
        vietnamese_name="Nước",
        unit="kg/m³",
        role="Tham gia phản ứng thủy hóa và tạo độ sụt hỗn hợp",
    ),
    "superplasticizer": ColumnMeta(
        code="superplasticizer",
        english_name="Superplasticizer",
        vietnamese_name="Phụ gia siêu dẻo",
        unit="kg/m³",
        role="Giảm lượng nước nhào trộn mà vẫn giữ tính công tác",
    ),
    "coarse_aggregate": ColumnMeta(
        code="coarse_aggregate",
        english_name="Coarse Aggregate",
        vietnamese_name="Cốt liệu thô (đá dăm)",
        unit="kg/m³",
        role="Tạo bộ khung chịu lực chính trong kết cấu bê tông",
    ),
    "fine_aggregate": ColumnMeta(
        code="fine_aggregate",
        english_name="Fine Aggregate",
        vietnamese_name="Cốt liệu mịn (cát)",
        unit="kg/m³",
        role="Điền đầy khoảng trống giữa các hạt cốt liệu thô",
    ),
    "age": ColumnMeta(
        code="age",
        english_name="Age",
        vietnamese_name="Tuổi bê tông",
        unit="ngày",
        role="Thời gian dưỡng hộ từ khi đúc mẫu đến lúc thử nén",
    ),
    "compressive_strength": ColumnMeta(
        code="compressive_strength",
        english_name="Concrete Compressive Strength",
        vietnamese_name="Cường độ chịu nén",
        unit="MPa",
        role="Biến mục tiêu đầu ra đo khả năng chịu nén dọc trục",
    ),
}

SCOPE_NOTICE: str = (
    "LƯU Ý PHẠM VI: Kết quả dự đoán cường độ chịu nén (MPa) chỉ mang tính "
    "ước lượng tham khảo trên miền dữ liệu công bố UCI; tuyệt đối không thay thế "
    "thí nghiệm nén mẫu thực tế, tính toán an toàn hoặc thiết kế kết cấu."
)
