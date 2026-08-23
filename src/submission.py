import csv
import json
import zipfile
from pathlib import Path
from typing import List, Dict, Any, Union
import logging

from src.dataset import SearchResult, TrakeResult
from src.config import SUBMISSIONS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SubmissionExporter:
    """
    Module xuất file kết quả nộp bài đúng chuẩn của BTC AIC 2026
    """
    def __init__(self, output_dir: Path = SUBMISSIONS_DIR):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_kis_query(self, query_id: str, results: List[SearchResult], filename: str = None) -> Path:
        """
        Xuất file dự đoán cho 1 câu hỏi KIS:
        Định dạng mỗi dòng: video_id, frame_id
        """
        if filename is None:
            filename = f"submission_{query_id}_kis.csv"
        out_path = self.output_dir / filename

        with open(out_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            for res in results[:100]:
                writer.writerow([res.video_id, res.frame_id])

        logger.info(f"Đã xuất file KIS: {out_path}")
        return out_path

    def export_qa_query(self, query_id: str, results: List[SearchResult], filename: str = None) -> Path:
        """
        Xuất file dự đoán cho 1 câu hỏi Q&A:
        Định dạng mỗi dòng: video_id, frame_id, answer
        """
        if filename is None:
            filename = f"submission_{query_id}_qa.csv"
        out_path = self.output_dir / filename

        with open(out_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            for res in results[:100]:
                ans = res.answer if res.answer else "Unknown"
                writer.writerow([res.video_id, res.frame_id, ans])

        logger.info(f"Đã xuất file QA: {out_path}")
        return out_path

    def export_trake_query(self, query_id: str, results: List[TrakeResult], filename: str = None) -> Path:
        """
        Xuất file dự đoán cho 1 câu hỏi TRAKE:
        Định dạng mỗi dòng: video_id, frame_id_1, frame_id_2, ..., frame_id_n
        """
        if filename is None:
            filename = f"submission_{query_id}_trake.csv"
        out_path = self.output_dir / filename

        with open(out_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            for res in results[:100]:
                row = [res.video_id] + [str(fid) for fid in res.frame_ids]
                writer.writerow(row)

        logger.info(f"Đã xuất file TRAKE: {out_path}")
        return out_path

    def package_submission_zip(self, files: List[Path], zip_name: str = "FINAL_SUBMISSION.zip") -> Path:
        """Đóng gói tất cả file nộp bài vào file ZIP hoàn chỉnh"""
        zip_path = self.output_dir / zip_name
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for file_path in files:
                if file_path.exists():
                    zf.write(file_path, arcname=file_path.name)

        logger.info(f"Đã đóng gói file ZIP nộp bài: {zip_path}")
        return zip_path
