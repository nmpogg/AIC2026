from pathlib import Path
from typing import Any, Iterator, Tuple

import cv2
from tqdm.auto import tqdm

from .models import VideoInfo


def video_id_from_path(path: Path) -> str:
    """Lấy video_id từ tên file, bỏ phần mở rộng."""
    return path.stem


def read_video_info(path: Path) -> VideoInfo:
    """Đọc thông tin video bằng OpenCV và báo lỗi rõ ràng nếu không mở được."""
    if not hasattr(cv2, "VideoCapture"):
        raise RuntimeError(
            "OpenCV hiện tại không có VideoCapture. Hãy chạy bằng .venv hoặc cài lại opencv-python-headless."
        )
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Không thể mở video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else 0.0
        return VideoInfo(video_id_from_path(path), str(path), fps, frame_count, width, height, duration)
    finally:
        capture.release()


def iter_sampled_frames(path: Path, every_seconds: float, show_progress: bool = True) -> Iterator[Tuple[int, float, Any]]:
    """Đọc tuần tự video và trả về frame theo khoảng thời gian cố định."""
    if every_seconds <= 0:
        raise ValueError("every_seconds phải lớn hơn 0")
    if not hasattr(cv2, "VideoCapture"):
        raise RuntimeError(
            "OpenCV hiện tại không có VideoCapture. Hãy chạy bằng .venv hoặc cài lại opencv-python-headless."
        )
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Không thể mở video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0:
            raise RuntimeError(f"Video không có FPS hợp lệ: {path}")
        # Giải mã tuần tự để decoder H.264 luôn giữ đầy đủ chuỗi frame tham chiếu.
        # Không dùng CAP_PROP_POS_FRAMES vì việc seek lặp lại có thể gây lỗi MMCO.
        step = max(1, round(fps * every_seconds))
        frame_idx = 0
        next_sample_idx = 0

        progress = tqdm(
            total=total_frames if total_frames > 0 else None,
            desc=f"Đọc {path.stem}", unit="frame",
            leave=False, dynamic_ncols=True, position=1,
            disable=not show_progress,
        )
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_idx == next_sample_idx:
                    yield frame_idx, frame_idx / fps, frame
                    next_sample_idx += step
                frame_idx += 1
                progress.update(1)
        finally:
            progress.close()
    finally:
        capture.release()
