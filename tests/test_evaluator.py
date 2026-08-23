import unittest
from src.evaluator import (
    compute_r_score_kis,
    compute_r_score_qa,
    compute_r_score_trake,
    compute_final_score,
    is_answer_correct
)

class TestAICEvaluator(unittest.TestCase):
    """
    Kiểm thử độ chính xác của các công thức tính điểm theo thể lệ AIC 2026
    """
    def test_textual_kis_scoring(self):
        # Ví dụ từ PDF: Đáp án video L01_V001, frame [500, 510]
        gt_video = "L01_V001"
        gt_range = (500, 510)
        
        # Test 1: Khớp video và frame trong khoảng -> R-Score = 1.0
        self.assertEqual(compute_r_score_kis("L01_V001", 505, gt_video, gt_range), 1.0)
        
        # Test 2: Đúng video nhưng sai frame -> R-Score = 0.0
        self.assertEqual(compute_r_score_kis("L01_V001", 600, gt_video, gt_range), 0.0)
        
        # Test 3: Sai video -> R-Score = 0.0
        self.assertEqual(compute_r_score_kis("L02_V003", 505, gt_video, gt_range), 0.0)

    def test_qa_scoring(self):
        # Ví dụ từ PDF: Đáp án video L05_V005, frame [800, 900], answer "màu xanh"
        gt_video = "L05_V005"
        gt_range = (800, 900)
        gt_answer = "màu xanh"
        
        # Test 1: Hoàn hảo -> R-Score = 1.0
        self.assertEqual(compute_r_score_qa("L05_V005", 888, "màu xanh", gt_video, gt_range, gt_answer), 1.0)
        
        # Test 2: Sai câu trả lời -> R-Score = 0.0
        self.assertEqual(compute_r_score_qa("L05_V005", 888, "màu trắng", gt_video, gt_range, gt_answer), 0.0)
        
        # Test 3: Sai video -> R-Score = 0.0
        self.assertEqual(compute_r_score_qa("L06_V007", 888, "màu xanh", gt_video, gt_range, gt_answer), 0.0)

    def test_trake_scoring(self):
        # Ví dụ từ PDF: 4 khoảnh khắc: [95, 105], [145, 155], [195, 205], [245, 255]
        gt_video = "L10_V010"
        gt_ranges = [(95, 105), (145, 155), (195, 205), (245, 255)]
        
        # Test 1: Khớp 3 trên 4 khoảnh khắc (101, 156-sai, 203, 251) -> R-Score = 3/4 = 0.75
        pred_frames = [101, 156, 203, 251]
        score = compute_r_score_trake("L10_V010", pred_frames, gt_video, gt_ranges)
        self.assertAlmostEqual(score, 0.75, places=4)
        
        # Test 2: Sai video -> 0.0 ngay lập tức
        score_wrong_vid = compute_r_score_trake("L10_V099", pred_frames, gt_video, gt_ranges)
        self.assertEqual(score_wrong_vid, 0.0)

    def test_final_score_calculation(self):
        # Ví dụ từ PDF:
        # Nộp 100 câu: câu #1 có R-Score = 0.5; câu #3 có R-Score = 0.8; câu #15 có R-Score = 0.6; còn lại thấp hơn
        # Top 1 = 0.5, Top 5 = 0.8, Top 20 = 0.8, Top 50 = 0.8, Top 100 = 0.8
        # Final Score = (0.5 + 0.8 * 4) / 5 = 0.74
        r_scores = [0.0] * 100
        r_scores[0] = 0.5  # câu #1
        r_scores[2] = 0.8  # câu #3
        r_scores[14] = 0.6 # câu #15
        
        res = compute_final_score(r_scores)
        self.assertAlmostEqual(res["final_score"], 0.74, places=4)
        self.assertAlmostEqual(res["r_at_k"]["R@1"], 0.5, places=4)
        self.assertAlmostEqual(res["r_at_k"]["R@5"], 0.8, places=4)
        self.assertAlmostEqual(res["r_at_k"]["R@20"], 0.8, places=4)
        self.assertAlmostEqual(res["r_at_k"]["R@50"], 0.8, places=4)
        self.assertAlmostEqual(res["r_at_k"]["R@100"], 0.8, places=4)

if __name__ == "__main__":
    unittest.main()
