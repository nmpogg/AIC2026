from dataclasses import asdict
from pathlib import Path

from .io_utils import write_json
from .video_reader import read_video_info


def extract_metadata(video_path: Path, output_dir: Path, overwrite: bool = False) -> Path:
    """Trích xuất metadata và lưu riêng trong dataset/extracted."""
    info = read_video_info(video_path)
    output_path = output_dir / f"{info.video_id}.json"
    if not output_path.exists() or overwrite:
        write_json(output_path, asdict(info))
    return output_path
