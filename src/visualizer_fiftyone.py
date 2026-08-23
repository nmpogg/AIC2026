import os
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.dataset import SearchResult, TrakeResult, KeyframeSample
from src.config import DATA_ROOT, CACHE_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FiftyOneVisualizer:
    """
    Module trực quan hóa kết quả tìm kiếm Video Retrieval (KIS, Q&A, TRAKE)
    và khám phá kho dữ liệu Keyframes bằng thư viện FiftyOne.
    Hỗ trợ cả môi trường Google Colab (với Drive mount) và Local/CLI.
    """
    def __init__(self, data_root: Optional[Path] = None):
        self.data_root = Path(data_root) if data_root else DATA_ROOT
        self.preview_cache_dir = CACHE_DIR / "preview_cards"
        self.preview_cache_dir.mkdir(parents=True, exist_ok=True)
        self._fo = None

    def _import_fiftyone(self):
        """Lazy import FiftyOne để tránh overhead khi không gọi chức năng trực quan hóa"""
        if self._fo is None:
            try:
                import fiftyone as fo
                self._fo = fo
            except ImportError as e:
                logger.error("Thư viện FiftyOne chưa được cài đặt. Hãy chạy: pip install fiftyone")
                raise e
        return self._fo

    def get_or_create_image_path(self, video_id: str, frame_idx: int, filepath: Optional[str] = None) -> str:
        """
        Xác thực đường dẫn ảnh keyframe; nếu ảnh chưa được tải hoặc giải nén,
        tạo một card hình ảnh đại diện trực quan chứa thông tin Video ID và Frame Index.
        """
        if filepath and Path(filepath).exists() and Path(filepath).is_file():
            return str(Path(filepath).resolve())

        # Tìm kiếm trong thư mục keyframes nếu filepath rỗng hoặc sai đường dẫn
        kf_dir = self.data_root / "keyframes"
        if kf_dir.exists():
            # Thử tìm trực tiếp thư mục video
            target_dirs = [
                kf_dir / video_id,
                kf_dir / f"Keyframes_{video_id.split('_')[0]}" / "keyframes" / video_id,
                kf_dir / f"Keyframes_{video_id.split('_')[0]}" / video_id,
            ]
            
            # Quét các subfolder lồng nhau
            for sub in kf_dir.glob("*"):
                if sub.is_dir():
                    cand = sub / "keyframes" / video_id
                    if cand.exists():
                        target_dirs.append(cand)
                    cand_direct = sub / video_id
                    if cand_direct.exists():
                        target_dirs.append(cand_direct)

            for vdir in target_dirs:
                if vdir.exists() and vdir.is_dir():
                    # 1. Thử các tên file trực tiếp
                    cands = [
                        f"{frame_idx:03d}.jpg", f"{frame_idx:04d}.jpg", f"{frame_idx:05d}.jpg", f"{frame_idx}.jpg",
                        f"{frame_idx+1:03d}.jpg", f"{frame_idx+1:04d}.jpg", f"{(frame_idx//25)+1:03d}.jpg",
                        f"{frame_idx:03d}.png", f"{frame_idx:04d}.png"
                    ]
                    for c in cands:
                        p = vdir / c
                        if p.exists():
                            return str(p.resolve())
                    
                    # 2. Nếu tên file là 001.jpg, 002.jpg (theo n), lấy danh sách ảnh
                    all_imgs = sorted(list(vdir.glob("*.jpg")) + list(vdir.glob("*.png")))
                    if all_imgs:
                        # Thử lấy theo frame_idx hoặc fallback ảnh đầu tiên / gần nhất
                        if frame_idx < len(all_imgs):
                            return str(all_imgs[frame_idx].resolve())
                        return str(all_imgs[0].resolve())

        # Fallback: Tạo ảnh placeholder trực quan
        card_file = self.preview_cache_dir / f"{video_id}_{frame_idx}.jpg"
        if not card_file.exists():
            img = Image.new("RGB", (640, 360), color=(24, 28, 36))
            draw = ImageDraw.Draw(img)
            
            # Vẽ viền và tiêu đề
            draw.rectangle([10, 10, 630, 350], outline=(0, 200, 255), width=2)
            draw.text((30, 40), "AIC 2026 - Video Keyframe Preview", fill=(0, 220, 255))
            draw.text((30, 100), f"Video ID: {video_id}", fill=(255, 255, 255))
            draw.text((30, 150), f"Frame Index: {frame_idx}", fill=(255, 220, 100))
            draw.text((30, 220), "[Ảnh gốc chưa tải về local/drive]", fill=(180, 180, 180))
            draw.text((30, 270), "Gắn đường dẫn dataset tại Google Drive để xem ảnh thật.", fill=(140, 140, 140))
            
            img.save(card_file, "JPEG")
        return str(card_file.resolve())

    def visualize_kis(self, results: List[SearchResult], query: str,
                      dataset_name: str = "AIC_KIS_Search",
                      port: int = 5151,
                      auto: bool = True) -> Any:
        """
        Trực quan hóa kết quả tìm kiếm Textual KIS trong FiftyOne.
        """
        fo = self._import_fiftyone()
        
        # Xóa dataset cũ nếu trùng tên
        if dataset_name in fo.list_datasets():
            fo.delete_dataset(dataset_name)
            
        dataset = fo.Dataset(name=dataset_name)
        dataset.persistent = False
        
        samples = []
        for i, res in enumerate(results):
            img_path = self.get_or_create_image_path(res.video_id, res.frame_id, res.filepath)
            sample = fo.Sample(
                filepath=img_path,
                video_id=res.video_id,
                frame_id=res.frame_id,
                score=float(res.score),
                rank=i + 1,
                query=query,
                tags=[f"Top_{i+1}", f"Score_{res.score:.2f}"]
            )
            if res.detected_objects:
                sample["detected_objects"] = ", ".join([str(o) for o in res.detected_objects])
            samples.append(sample)
            
        dataset.add_samples(samples)
        logger.info(f"Đã nạp {len(samples)} kết quả KIS vào FiftyOne dataset '{dataset_name}'.")
        
        session = fo.launch_app(dataset, port=port, auto=auto)
        return session

    def visualize_qa(self, results: List[SearchResult], query: str, question: str,
                     dataset_name: str = "AIC_QA_Search",
                     port: int = 5151,
                     auto: bool = True) -> Any:
        """
        Trực quan hóa kết quả Visual Q&A trong FiftyOne kèm đáp án dự đoán.
        """
        fo = self._import_fiftyone()
        
        if dataset_name in fo.list_datasets():
            fo.delete_dataset(dataset_name)
            
        dataset = fo.Dataset(name=dataset_name)
        dataset.persistent = False
        
        samples = []
        for i, res in enumerate(results):
            img_path = self.get_or_create_image_path(res.video_id, res.frame_id, res.filepath)
            sample = fo.Sample(
                filepath=img_path,
                video_id=res.video_id,
                frame_id=res.frame_id,
                score=float(res.score),
                rank=i + 1,
                query=query,
                question=question,
                answer=res.answer if res.answer else "N/A",
                tags=[f"Top_{i+1}", f"Ans: {res.answer}"]
            )
            if res.detected_objects:
                sample["detected_objects"] = ", ".join([str(o) for o in res.detected_objects])
            samples.append(sample)
            
        dataset.add_samples(samples)
        logger.info(f"Đã nạp {len(samples)} kết quả Q&A vào FiftyOne dataset '{dataset_name}'.")
        
        session = fo.launch_app(dataset, port=port, auto=auto)
        return session

    def visualize_trake(self, results: List[TrakeResult], event_queries: List[str],
                        dataset_name: str = "AIC_TRAKE_Search",
                        port: int = 5151,
                        auto: bool = True) -> Any:
        """
        Trực quan hóa chuỗi sự kiện thời gian TRAKE trong FiftyOne (nhóm theo Video và thứ tự Timeline).
        """
        fo = self._import_fiftyone()
        
        if dataset_name in fo.list_datasets():
            fo.delete_dataset(dataset_name)
            
        dataset = fo.Dataset(name=dataset_name)
        dataset.persistent = False
        
        samples = []
        for rank_idx, res in enumerate(results):
            vid = res.video_id
            score = float(res.score)
            
            for e_idx, frame_id in enumerate(res.frame_ids):
                path_cand = res.keyframes_paths[e_idx] if e_idx < len(res.keyframes_paths) else None
                img_path = self.get_or_create_image_path(vid, frame_id, path_cand)
                ev_name = event_queries[e_idx] if e_idx < len(event_queries) else f"Event_{e_idx+1}"
                
                sample = fo.Sample(
                    filepath=img_path,
                    video_id=vid,
                    frame_id=frame_id,
                    score=score,
                    video_rank=rank_idx + 1,
                    event_idx=e_idx + 1,
                    event_description=ev_name,
                    timeline_order=f"{e_idx+1}/{len(res.frame_ids)}",
                    tags=[f"Video_Rank_{rank_idx+1}", f"E{e_idx+1}: {ev_name}"]
                )
                samples.append(sample)
                
        dataset.add_samples(samples)
        logger.info(f"Đã nạp {len(samples)} khung hình sự kiện TRAKE vào FiftyOne dataset '{dataset_name}'.")
        
        session = fo.launch_app(dataset, port=port, auto=auto)
        return session
