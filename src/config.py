import os
from pathlib import Path

# Thư mục gốc của project
BASE_DIR = Path(__file__).resolve().parent.parent

# Cấu hình tìm kiếm thư mục dữ liệu tự động (Hỗ trợ cả Local Windows, Linux, và Google Drive/Colab)
ENV_DATA_ROOT = os.environ.get("AIC_DATA_ROOT")
POTENTIAL_DATA_DIRS = [
    Path(ENV_DATA_ROOT) if ENV_DATA_ROOT else None,
    Path("/content/drive/MyDrive/AIC/datasetv1"),
    Path("/content/datasetv1"),
    BASE_DIR / "dataset",
    BASE_DIR / "datasetv1"
]

def find_data_root() -> Path:
    """Tự động tìm kiếm thư mục dữ liệu nếu tồn tại, mặc định fallback về dataset/"""
    for path in POTENTIAL_DATA_DIRS:
        if path and path.exists():
            return path
    return BASE_DIR / "dataset"

DATA_ROOT = find_data_root()

# Các thư mục thành phần dữ liệu
MAP_KEYFRAMES_DIR = DATA_ROOT / "map-keyframes"
CLIP_FEATURES_DIR = DATA_ROOT / "clip-features-32"
KEYFRAMES_DIR = DATA_ROOT / "keyframes"
OBJECTS_DIR = DATA_ROOT / "objects"
METADATA_DIR = DATA_ROOT / "metadata"
MEDIA_INFO_DIR = DATA_ROOT / "media-info"
VIDEOS_DIR = DATA_ROOT / "videos"

# Thư mục lưu cache chỉ mục và kết quả nộp bài
CACHE_DIR = BASE_DIR / "cache"
SUBMISSIONS_DIR = BASE_DIR / "submissions"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

# Cấu hình Model
CLIP_MODEL_NAME = "ViT-B/32"
CLIP_PRETRAINED = "openai"

# Cấu hình đánh giá theo thể lệ AIC 2026
TOP_K_EVAL_THRESHOLDS = [1, 5, 20, 50, 100]
MAX_SUBMISSION_PER_QUERY = 100
