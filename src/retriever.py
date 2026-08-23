import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging

from src.indexer import VideoDatasetIndexer
from src.text_encoder import ClipTextEncoder
from src.dataset import SearchResult, TrakeResult
from src.config import MAX_SUBMISSION_PER_QUERY

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VideoRetriever:
    """
    Công cụ truy xuất đa năng hỗ trợ cả 3 bài toán: Textual KIS, Visual Q&A, và TRAKE
    """
    def __init__(self, indexer: VideoDatasetIndexer, text_encoder: Optional[ClipTextEncoder] = None):
        self.indexer = indexer
        self.text_encoder = text_encoder if text_encoder else ClipTextEncoder()

    def search_kis(self, query: str, top_k: int = 100, 
                   video_filter: Optional[str] = None,
                   object_filter: Optional[List[str]] = None) -> List[SearchResult]:
        """
        Dạng 1: Textual KIS - Tìm kiếm chính xác khung hình theo mô tả văn bản
        """
        if not self.indexer._is_indexed or self.indexer.features_matrix is None or len(self.indexer.samples) == 0:
            logger.warning("Chưa có chỉ mục dữ liệu!")
            return []

        # 1. Mã hóa văn bản thành vector 512D
        query_vec = self.text_encoder.encode_text(query, auto_translate=True)

        # 2. Tính Cosine Similarity đồng loạt (Dot product vì cả 2 đã L2 norm)
        scores = np.dot(self.indexer.features_matrix, query_vec)

        # 3. Lọc theo video nếu có
        valid_indices = np.arange(len(self.indexer.samples))
        if video_filter:
            vf = video_filter.strip().lower()
            valid_indices = [i for i in valid_indices if vf in self.indexer.samples[i].video_id.lower()]
            if not valid_indices:
                return []
            scores = scores[valid_indices]

        # 4. Lấy Top-K kết quả có điểm cao nhất
        top_k = min(top_k, len(valid_indices), MAX_SUBMISSION_PER_QUERY)
        if len(scores) == 0:
            return []

        top_local_idx = np.argsort(scores)[::-1][:top_k]

        results = []
        for loc_idx in top_local_idx:
            global_idx = valid_indices[loc_idx] if isinstance(valid_indices, list) else loc_idx
            sample = self.indexer.samples[global_idx]
            score_val = float(scores[loc_idx] if isinstance(valid_indices, list) else scores[global_idx])

            # Lọc theo object nếu có
            if object_filter:
                sample_objs = [str(o).lower() for o in sample.objects]
                if not any(f.lower() in " ".join(sample_objs) for f in object_filter):
                    continue

            results.append(
                SearchResult(
                    video_id=sample.video_id,
                    frame_id=sample.frame_idx,
                    score=round(score_val, 4),
                    filepath=sample.filepath,
                    detected_objects=sample.objects
                )
            )

        return results

    def search_qa(self, query: str, question: str, top_k: int = 100) -> List[SearchResult]:
        """
        Dạng 2: Visual Q&A - Tìm kiếm video/khung hình và dự đoán câu trả lời
        """
        # Kết hợp văn bản mô tả sự kiện và câu hỏi
        combined_text = f"{query}. Question: {question}"
        kis_results = self.search_kis(combined_text, top_k=top_k)

        qa_results = []
        q_lower = question.lower()

        for res in kis_results:
            pred_answer = "Unknown"
            
            # Heuristic trích xuất câu trả lời cơ bản từ detected objects hoặc từ khoá
            if res.detected_objects:
                pred_answer = res.detected_objects[0]
                
            if "bao nhiêu" in q_lower or "how many" in q_lower or "số lượng" in q_lower:
                # Đếm số vật thể người/đối tượng trong frame
                person_count = sum(1 for o in res.detected_objects if "person" in str(o).lower() or "người" in str(o).lower())
                pred_answer = str(max(1, person_count)) if person_count > 0 else "1"
            elif "màu" in q_lower or "color" in q_lower:
                colors = ["màu đỏ", "màu xanh", "màu vàng", "màu trắng", "màu đen", "red", "blue", "green", "white", "black"]
                for c in colors:
                    if c in q_lower or c in query.lower():
                        pred_answer = c
                        break
                if pred_answer == "Unknown":
                    pred_answer = "màu trắng"

            res.answer = pred_answer
            qa_results.append(res)

        return qa_results

    def search_trake(self, event_queries: List[str], top_k: int = 100) -> List[TrakeResult]:
        """
        Dạng 3: TRAKE - Temporal Retrieval and Alignment of Key Events
        Truy xuất video và căn chỉnh chuỗi N mốc sự kiện theo trật tự thời gian.
        """
        if not self.indexer._is_indexed or not self.indexer.video_to_indices:
            logger.warning("Chưa có chỉ mục dữ liệu!")
            return []

        N = len(event_queries)
        if N == 0:
            return []

        # 1. Mã hóa N mô tả sự kiện thành N vector CLIP
        event_vectors = self.text_encoder.encode_batch(event_queries, auto_translate=True) # (N, 512)

        video_scores: List[Tuple[str, float, List[int], List[str]]] = []

        # 2. Duyệt qua từng video để căn chỉnh thời gian
        for vid, indices in self.indexer.video_to_indices.items():
            if len(indices) == 0:
                continue

            # Lấy ma trận vector đặc trưng của video (T, 512)
            vid_features = self.indexer.features_matrix[indices] # (T, 512)
            T = len(indices)

            # Tính ma trận tương đồng (N, T) giữa N sự kiện và T khung hình
            sim_matrix = np.dot(event_vectors, vid_features.T) # (N, T)

            # Căn chỉnh thời gian dùng Dynamic Programming (Đảm bảo t_1 <= t_2 <= ... <= t_N)
            dp = np.full((N, T), -np.inf, dtype=np.float32)
            parent = np.zeros((N, T), dtype=np.int32)

            # Khởi tạo cho sự kiện đầu tiên
            dp[0, :] = sim_matrix[0, :]

            for i in range(1, N):
                max_prev = -np.inf
                best_idx = 0
                for t in range(T):
                    if dp[i - 1, t] > max_prev:
                        max_prev = dp[i - 1, t]
                        best_idx = t
                    dp[i, t] = max_prev + sim_matrix[i, t]
                    parent[i, t] = best_idx

            # Tìm vị trí frame kết thúc tốt nhất
            best_final_t = int(np.argmax(dp[N - 1, :]))
            best_total_score = float(dp[N - 1, best_final_t]) / N

            # Truy vết ngược tìm chuỗi frame tối ưu
            chosen_local_indices = [0] * N
            curr_t = best_final_t
            for i in range(N - 1, -1, -1):
                chosen_local_indices[i] = curr_t
                curr_t = int(parent[i, curr_t])

            # Chuyển đổi sang frame_id thực tế và file paths
            matched_frame_ids = []
            matched_paths = []
            for loc in chosen_local_indices:
                global_idx = indices[loc]
                sample = self.indexer.samples[global_idx]
                matched_frame_ids.append(sample.frame_idx)
                matched_paths.append(sample.filepath)

            video_scores.append((vid, best_total_score, matched_frame_ids, matched_paths))

        # 3. Sắp xếp các video theo điểm tổng cao nhất
        video_scores.sort(key=lambda x: x[1], reverse=True)
        top_k = min(top_k, len(video_scores), MAX_SUBMISSION_PER_QUERY)

        trake_results = []
        for vid, score, frame_ids, paths in video_scores[:top_k]:
            trake_results.append(
                TrakeResult(
                    video_id=vid,
                    frame_ids=frame_ids,
                    score=round(score, 4),
                    keyframes_paths=paths
                )
            )

        return trake_results
