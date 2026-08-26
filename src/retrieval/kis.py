from pathlib import Path
from typing import List, Optional

from src.dataset import KisResult

from .kis_index import KisFeatureIndex
from .text_encoder import TextEncoder


class KisPipeline:
    """Pipeline Textual KIS: text → vector → Top-K frame chính xác."""

    def __init__(self, features_dir: Path, mappings_dir: Path,
                 keyframes_dir: Optional[Path] = None,
                 model_name: str = "ViT-B-32", pretrained: str = "openai",
                 device: Optional[str] = None, chunk_size: int = 8192):
        self.encoder = TextEncoder(model_name, pretrained, device)
        self.index = KisFeatureIndex(
            features_dir, mappings_dir, keyframes_dir, chunk_size
        )

    def search(self, query: str, top_k: int = 100) -> List[KisResult]:
        """Mã hóa truy vấn và trả danh sách kết quả đã xếp hạng."""
        return self.index.search(self.encoder.encode(query), top_k)
