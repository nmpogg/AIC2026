from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from tqdm.auto import tqdm

from src.dataset import TrakeResult

from ..common.feature_index import FeatureIndex
from ..common.text_encoder import TextEncoder


def _monotonic_alignment(score_matrix: np.ndarray) -> Tuple[float, List[int]]:
    """Tìm chuỗi frame tăng dần có tổng score lớn nhất bằng DP."""
    event_count, frame_count = score_matrix.shape
    if event_count == 0 or frame_count == 0:
        raise ValueError("Không thể căn chỉnh chuỗi rỗng")
    dp = np.full((event_count, frame_count), -np.inf, dtype=np.float32)
    parent = np.full((event_count, frame_count), -1, dtype=np.int64)
    dp[0] = score_matrix[0]
    for event in range(1, event_count):
        best_value = -np.inf
        best_index = -1
        for frame in range(frame_count):
            # Prefix maximum chỉ xét frame trước đó, bảo đảm thứ tự thời gian nghiêm ngặt.
            previous = frame - 1
            if previous >= 0 and dp[event - 1, previous] > best_value:
                best_value = float(dp[event - 1, previous])
                best_index = previous
            if best_index >= 0:
                dp[event, frame] = score_matrix[event, frame] + best_value
                parent[event, frame] = best_index
    end_frame = int(np.argmax(dp[-1]))
    if not np.isfinite(dp[-1, end_frame]):
        raise ValueError("Không đủ keyframe để căn chỉnh các event theo thứ tự")
    rows = [end_frame]
    for event in range(event_count - 1, 0, -1):
        rows.append(int(parent[event, rows[-1]]))
    rows.reverse()
    return float(dp[-1, end_frame] / event_count), rows


class TrakePipeline:
    """TRAKE: truy xuất một video và căn chỉnh frame cho từng event."""

    def __init__(self, features_dir: Path, mappings_dir: Path,
                 keyframes_dir: Optional[Path] = None,
                 model_name: str = "ViT-B-32", pretrained: str = "openai",
                 device: Optional[str] = None, chunk_size: int = 8192):
        self.encoder = TextEncoder(model_name, pretrained, device)
        self.index = FeatureIndex(features_dir, mappings_dir, keyframes_dir, chunk_size)

    def search(self, events: Sequence[str], top_k: int = 100) -> List[TrakeResult]:
        """Xếp hạng video và trả frame_idx cho từng event theo đúng thứ tự."""
        if not events:
            raise ValueError("TRAKE cần ít nhất một event")
        if top_k < 1:
            raise ValueError("top_k phải lớn hơn hoặc bằng 1")
        query_vectors = self.encoder.encode_many(events)
        candidates = []
        for entry in tqdm(self.index.entries, desc="Truy xuất TRAKE", unit="video", dynamic_ncols=True):
            features = np.asarray(np.load(entry.feature_path, mmap_mode="r"), dtype=np.float32)
            if features.shape[0] < len(events):
                continue
            if features.shape[1] != query_vectors.shape[1]:
                raise ValueError(f"Sai số chiều feature ở {entry.video_id}")
            matrix = query_vectors @ features.T
            score, rows = _monotonic_alignment(matrix)
            frame_ids = [int(entry.frame_indices[row]) for row in rows]
            paths = [self.index.keyframe_path(entry.video_id, row) for row in rows]
            candidates.append(TrakeResult(entry.video_id, frame_ids, score, paths))
        if not candidates:
            raise ValueError("Không có video đủ keyframe để căn chỉnh toàn bộ event")
        return sorted(candidates, key=lambda item: item.score, reverse=True)[:top_k]
