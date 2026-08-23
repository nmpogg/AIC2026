import re
from typing import List, Dict, Any, Optional
from src.config import TOP_K_EVAL_THRESHOLDS

def normalize_text(text: Optional[str]) -> str:
    """Chuẩn hoá chuỗi để so sánh đáp án ngữ nghĩa (loại bỏ dấu, khoảng trắng thừa, viết thường)"""
    if not text:
        return ""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def is_answer_correct(pred_answer: Optional[str], gt_answer: Optional[str]) -> bool:
    """So sánh câu trả lời dự đoán với Ground Truth"""
    p_norm = normalize_text(pred_answer)
    g_norm = normalize_text(gt_answer)
    if not p_norm or not g_norm:
        return False
    # Kiểm tra khớp chính xác hoặc là chuỗi con / từ đồng nghĩa
    if p_norm == g_norm or p_norm in g_norm or g_norm in p_norm:
        return True
    
    # Mapping số chữ sang số tự nhiên (Ví dụ: "năm" -> "5")
    num_map = {
        "một": "1", "hai": "2", "ba": "3", "bốn": "4", "năm": "5",
        "sáu": "6", "bảy": "7", "tám": "8", "chín": "9", "mười": "10",
        "one": "1", "two": "2", "three": "3", "four": "4", "five": "5"
    }
    p_digit = num_map.get(p_norm, p_norm)
    g_digit = num_map.get(g_norm, g_norm)
    return p_digit == g_digit

def compute_r_score_kis(pred_video: str, pred_frame: int, gt_video: str, gt_range: tuple) -> float:
    """
    Tính R-Score cho bài toán Textual KIS
    R-Score = 1 nếu đúng video và frame nằm trong [s, e], ngược lại = 0
    """
    if pred_video.strip().lower() != gt_video.strip().lower():
        return 0.0
    s, e = gt_range
    return 1.0 if s <= pred_frame <= e else 0.0

def compute_r_score_qa(pred_video: str, pred_frame: int, pred_answer: str,
                       gt_video: str, gt_range: tuple, gt_answer: str) -> float:
    """
    Tính R-Score cho bài toán Q&A (Visual Question Answering)
    R-Score = 1 nếu đúng video, đúng frame trong [s, e] và đúng đáp án ngữ nghĩa, ngược lại = 0
    """
    if pred_video.strip().lower() != gt_video.strip().lower():
        return 0.0
    s, e = gt_range
    if not (s <= pred_frame <= e):
        return 0.0
    return 1.0 if is_answer_correct(pred_answer, gt_answer) else 0.0

def compute_r_score_trake(pred_video: str, pred_frames: List[int],
                          gt_video: str, gt_ranges: List[tuple]) -> float:
    """
    Tính R-Score cho bài toán TRAKE
    - Nếu sai video -> 0 điểm ngay lập tức.
    - Nếu đúng video -> Tỉ lệ số khung hình khớp với các đoạn [s_j, e_j] tương ứng.
    """
    if pred_video.strip().lower() != gt_video.strip().lower():
        return 0.0
    
    if not gt_ranges or not pred_frames:
        return 0.0
    
    total_events = len(gt_ranges)
    correct_count = 0
    
    for j in range(min(len(pred_frames), total_events)):
        s_j, e_j = gt_ranges[j]
        f_val = pred_frames[j]
        if s_j <= f_val <= e_j:
            correct_count += 1
            
    return correct_count / float(total_events)

def compute_final_score(r_scores: List[float], thresholds: List[int] = None) -> Dict[str, Any]:
    """
    Tính Final Score từ danh sách điểm R-Score của tối đa 100 câu trả lời.
    R@k = max_{1 <= i <= k} { R-Score(r_i) }
    Final Score = (1/5) * sum_{k in {1, 5, 20, 50, 100}} R@k
    """
    if thresholds is None:
        thresholds = TOP_K_EVAL_THRESHOLDS
        
    top_k_scores = {}
    for k in thresholds:
        # Lấy tối đa k kết quả đầu tiên
        subset = r_scores[:k]
        top_k_scores[f"R@{k}"] = max(subset) if subset else 0.0
        
    final_score = sum(top_k_scores.values()) / len(thresholds)
    
    return {
        "final_score": round(final_score, 4),
        "r_at_k": top_k_scores,
        "total_submissions": len(r_scores)
    }
