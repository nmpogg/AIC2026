from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VideoInfo:
    """Thông tin kỹ thuật được đọc trực tiếp từ file video."""

    video_id: str
    source_path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_seconds: float


@dataclass(frozen=True)
class FrameRecord:
    """Ánh xạ một keyframe với vị trí thật trong video."""

    keyframe_number: int
    timestamp_seconds: float
    fps: float
    frame_idx: int
    image_path: Path
