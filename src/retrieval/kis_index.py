import csv
import heapq
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from tqdm.auto import tqdm

from src.dataset import KisResult


@dataclass(frozen=True)
class VideoFeatureEntry:
    """Feature và mapping tương ứng của một video."""

    video_id: str
    feature_path: Path
    frame_indices: np.ndarray


def _read_frame_indices(mapping_path: Path) -> np.ndarray:
    """Đọc frame_idx theo đúng thứ tự keyframe trong CSV."""
    with mapping_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or "frame_idx" not in rows[0]:
        raise ValueError(f"Mapping không có cột frame_idx: {mapping_path}")
    return np.asarray([int(row["frame_idx"]) for row in rows], dtype=np.int64)


class KisFeatureIndex:
    """Tìm kiếm cosine trên feature NPY mà không nạp toàn bộ dataset vào RAM."""

    def __init__(self, features_dir: Path, mappings_dir: Path,
                 keyframes_dir: Optional[Path] = None, chunk_size: int = 8192):
        if chunk_size < 1:
            raise ValueError("chunk_size phải lớn hơn hoặc bằng 1")
        self.features_dir = features_dir
        self.mappings_dir = mappings_dir
        self.keyframes_dir = keyframes_dir
        self.chunk_size = chunk_size
        self.entries = self._build_catalog()

    def _build_catalog(self) -> List[VideoFeatureEntry]:
        """Ghép mỗi file feature với đúng mapping CSV cùng video_id."""
        entries = []
        for feature_path in sorted(self.features_dir.glob("*.npy")):
            video_id = feature_path.stem
            mapping_path = self.mappings_dir / f"{video_id}.csv"
            if not mapping_path.exists():
                raise FileNotFoundError(f"Thiếu mapping cho {video_id}: {mapping_path}")
            frame_indices = _read_frame_indices(mapping_path)
            features = np.load(feature_path, mmap_mode="r")
            if features.ndim != 2:
                raise ValueError(f"Feature phải có shape N x D: {feature_path}")
            if features.shape[0] != len(frame_indices):
                raise ValueError(
                    f"Số feature và mapping không khớp ở {video_id}: "
                    f"{features.shape[0]} != {len(frame_indices)}"
                )
            entries.append(VideoFeatureEntry(video_id, feature_path, frame_indices))
        if not entries:
            raise FileNotFoundError(f"Không tìm thấy file NPY trong {self.features_dir}")
        return entries

    def _keyframe_path(self, video_id: str, row_index: int) -> Optional[str]:
        """Tạo đường dẫn keyframe nếu thư mục ảnh được cung cấp."""
        if self.keyframes_dir is None:
            return None
        path = self.keyframes_dir / video_id / f"{row_index + 1:06d}.jpg"
        return str(path) if path.exists() else None

    def search(self, query_vector: np.ndarray, top_k: int = 100) -> List[KisResult]:
        """Tìm Top-K toàn cục bằng tích vô hướng của các vector đã L2-normalize."""
        if top_k < 1:
            raise ValueError("top_k phải lớn hơn hoặc bằng 1")
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        query_norm = float(np.linalg.norm(query))
        if query_norm == 0:
            raise ValueError("Vector truy vấn có norm bằng 0")
        query /= query_norm

        # Heap chỉ giữ Top-K hiện tại, nên bộ nhớ không tăng theo số keyframe.
        heap = []
        for entry in tqdm(self.entries, desc="Tìm kiếm KIS", unit="video", dynamic_ncols=True):
            features = np.load(entry.feature_path, mmap_mode="r")
            if features.shape[1] != query.shape[0]:
                raise ValueError(
                    f"Sai số chiều feature ở {entry.video_id}: "
                    f"ảnh={features.shape[1]}, text={query.shape[0]}"
                )
            for start in range(0, features.shape[0], self.chunk_size):
                end = min(start + self.chunk_size, features.shape[0])
                scores = np.asarray(features[start:end], dtype=np.float32) @ query
                count = min(top_k, len(scores))
                local_ids = np.argpartition(scores, -count)[-count:]
                for local_id in local_ids:
                    row_index = start + int(local_id)
                    item = (float(scores[local_id]), entry.video_id, row_index)
                    if len(heap) < top_k:
                        heapq.heappush(heap, item)
                    elif item[0] > heap[0][0]:
                        heapq.heapreplace(heap, item)

        ranked = sorted(heap, key=lambda item: item[0], reverse=True)
        entry_by_id = {entry.video_id: entry for entry in self.entries}
        return [
            KisResult(
                video_id=video_id,
                frame_id=int(entry_by_id[video_id].frame_indices[row_index]),
                score=score,
                filepath=self._keyframe_path(video_id, row_index),
            )
            for score, video_id, row_index in ranked
        ]
