import unittest
import numpy as np
from pathlib import Path
import tempfile
import shutil

from src.indexer import VideoDatasetIndexer
from src.retriever import VideoRetriever
from src.dataset import KeyframeSample
from src.submission import SubmissionExporter

class TestRetrieverPipeline(unittest.TestCase):
    def setUp(self):
        # Tạo indexer giả lập với 3 video và một số keyframes
        self.indexer = VideoDatasetIndexer()
        self.indexer._is_indexed = True
        
        # 10 keyframes, 512 dimensions
        np.random.seed(42)
        feats = np.random.randn(10, 512).astype(np.float32)
        feats /= np.linalg.norm(feats, axis=1, keepdims=True)
        self.indexer.features_matrix = feats
        
        self.indexer.samples = [
            KeyframeSample(video_id="L01_V001", frame_idx=100, frame_id_str="0100", filepath="", objects=["person", "laptop"]),
            KeyframeSample(video_id="L01_V001", frame_idx=200, frame_id_str="0200", filepath="", objects=["person"]),
            KeyframeSample(video_id="L01_V001", frame_idx=300, frame_id_str="0300", filepath="", objects=["laptop"]),
            KeyframeSample(video_id="L02_V002", frame_idx=150, frame_id_str="0150", filepath="", objects=["car"]),
            KeyframeSample(video_id="L02_V002", frame_idx=250, frame_id_str="0250", filepath="", objects=["tree"]),
            KeyframeSample(video_id="L02_V002", frame_idx=350, frame_id_str="0350", filepath="", objects=["car", "road"]),
            KeyframeSample(video_id="L03_V003", frame_idx=10, frame_id_str="0010", filepath="", objects=["dog"]),
            KeyframeSample(video_id="L03_V003", frame_idx=20, frame_id_str="0020", filepath="", objects=["dog", "ball"]),
            KeyframeSample(video_id="L03_V003", frame_idx=30, frame_id_str="0030", filepath="", objects=["grass"]),
            KeyframeSample(video_id="L03_V003", frame_idx=40, frame_id_str="0040", filepath="", objects=["dog"]),
        ]
        self.indexer.video_to_indices = {
            "L01_V001": [0, 1, 2],
            "L02_V002": [3, 4, 5],
            "L03_V003": [6, 7, 8, 9]
        }
        self.indexer.video_list = ["L01_V001", "L02_V002", "L03_V003"]
        self.retriever = VideoRetriever(indexer=self.indexer)

    def test_kis_mock_search(self):
        results = self.retriever.search_kis("person with laptop", top_k=5)
        self.assertTrue(len(results) > 0)
        self.assertTrue(hasattr(results[0], "video_id"))
        self.assertTrue(hasattr(results[0], "frame_id"))
        self.assertTrue(hasattr(results[0], "score"))

    def test_qa_mock_search(self):
        results = self.retriever.search_qa("meeting room", "how many people?", top_k=5)
        self.assertTrue(len(results) > 0)
        self.assertIsNotNone(results[0].answer)

    def test_trake_mock_search(self):
        events = ["person walking", "person opening door", "person sitting"]
        results = self.retriever.search_trake(events, top_k=3)
        self.assertTrue(len(results) > 0)
        self.assertEqual(len(results[0].frame_ids), 3)

    def test_submission_export(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            exporter = SubmissionExporter(output_dir=Path(tmp_dir))
            results = self.retriever.search_kis("person with laptop", top_k=5)
            csv_path = exporter.export_kis_query("q1", results)
            self.assertTrue(csv_path.exists())
            self.assertTrue(csv_path.stat().st_size > 0)

if __name__ == "__main__":
    unittest.main()
