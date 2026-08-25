import csv
import json
from pathlib import Path
from typing import Iterable, Mapping


def ensure_dir(path: Path) -> None:
    """Tạo thư mục nếu thư mục chưa tồn tại."""
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: Mapping) -> None:
    """Ghi JSON UTF-8, giữ nguyên tiếng Việt."""
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_mapping_csv(path: Path, rows: Iterable[Mapping]) -> None:
    """Ghi mapping keyframe theo schema tương thích dữ liệu mẫu."""
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["n", "pts_time", "fps", "frame_idx"])
        writer.writeheader()
        writer.writerows(rows)
