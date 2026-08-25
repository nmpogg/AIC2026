from pathlib import Path
from typing import Iterable, List

from tqdm.auto import tqdm

from .config import ExtractionConfig
from .keyframes import extract_keyframes
from .metadata import extract_metadata
from .clip_features import extract_clip_features


class ExtractionPipeline:
    """Điều phối các bước extraction cơ bản, không ghi đè dữ liệu gốc."""

    def __init__(self, config: ExtractionConfig):
        self.config = config

    def discover_videos(self) -> List[Path]:
        """Tìm tất cả video MP4 trong các thư mục con."""
        return sorted(self.config.videos_dir.rglob("*.mp4"))

    def run(self, videos: Iterable[Path] | None = None) -> None:
        """Chạy metadata và keyframe cho từng video."""
        selected = list(videos) if videos is not None else self.discover_videos()
        if not selected:
            raise FileNotFoundError(f"Không tìm thấy video MP4 trong {self.config.videos_dir}")
        for video_path in tqdm(
            selected, desc="Trích xuất video", dynamic_ncols=True, position=0
        ):
            extract_metadata(video_path, self.config.metadata_dir, self.config.overwrite)
            extract_keyframes(
                video_path, self.config.keyframes_dir, self.config.mapping_dir,
                self.config.sample_every_seconds, self.config.jpeg_quality,
                self.config.overwrite,
            )

    def run_features(self, model_name: str = "ViT-B-32", pretrained: str = "openai",
                     device: str | None = None, batch_size: int = 32) -> None:
        """Trích xuất feature sau khi keyframe đã được tạo."""
        extract_clip_features(self.config.keyframes_dir, self.config.output_dir / "clip-features", model_name,
                              pretrained, device, batch_size, self.config.overwrite)
