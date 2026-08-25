from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExtractionConfig:
    """Cấu hình cho bước đọc video và trích xuất keyframe."""

    videos_dir: Path
    output_dir: Path
    sample_every_seconds: float = 3.0
    jpeg_quality: int = 95
    overwrite: bool = False

    @property
    def metadata_dir(self) -> Path:
        return self.output_dir / "media-info"

    @property
    def keyframes_dir(self) -> Path:
        return self.output_dir / "keyframes"

    @property
    def mapping_dir(self) -> Path:
        return self.output_dir / "map-keyframes"
