from pathlib import Path

import cv2

from .io_utils import ensure_dir, write_mapping_csv
from .models import FrameRecord
from .video_reader import iter_sampled_frames, read_video_info


def extract_keyframes(video_path: Path, keyframes_root: Path, mapping_root: Path,
                      every_seconds: float = 3.0, jpeg_quality: int = 95,
                      overwrite: bool = False, show_progress: bool = True) -> Path:
    """Lưu keyframe JPG và mapping frame thật trong video."""
    info = read_video_info(video_path)
    image_dir = keyframes_root / info.video_id
    mapping_path = mapping_root / f"{info.video_id}.csv"
    ensure_dir(image_dir)
    rows = []
    for number, (frame_idx, timestamp, frame) in enumerate(
        iter_sampled_frames(video_path, every_seconds, show_progress=show_progress), start=1
    ):
        
        image_path = image_dir / f"{number:06d}.jpg"
        if overwrite or not image_path.exists():
            ok = cv2.imwrite(str(image_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            if not ok:
                raise RuntimeError(f"Không thể ghi keyframe: {image_path}")
        rows.append({"n": number, "pts_time": round(timestamp, 6), "fps": info.fps, "frame_idx": frame_idx})
    if overwrite or not mapping_path.exists():
        write_mapping_csv(mapping_path, rows)
    return image_dir
