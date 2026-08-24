import os
import csv
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from tqdm import tqdm
import pandas as pd

from src.config import (
    DATA_ROOT, KEYFRAMES_DIR, CLIP_FEATURES_DIR, 
    MAP_KEYFRAMES_DIR, OBJECTS_DIR, METADATA_DIR, CACHE_DIR
)
from src.dataset import KeyframeSample

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VideoDatasetIndexer:
    """
    Module quét, nạp và quản lý chỉ mục toàn bộ Keyframes Dataframe và CLIP Embeddings của AIC 2026
    """
    def __init__(self, data_root: Optional[Path] = None):
        self.data_root = Path(data_root) if data_root else DATA_ROOT
        self.cache_index_path = CACHE_DIR / "features_index.npz"
        self.cache_meta_path = CACHE_DIR / "metadata_index.json"
        
        self.features_matrix: Optional[np.ndarray] = None
        self.samples: List[KeyframeSample] = []
        self.video_to_indices: Dict[str, List[int]] = {}
        self.video_list: List[str] = []
        self._is_indexed = False

    def locate_subfolders(self) -> Dict[str, Optional[Path]]:
        """Tự động định vị các thư mục con trong dữ liệu dù giải nén theo các cấu trúc khác nhau"""
        candidates = {
            "map_keyframes": [
                self.data_root / "map-keyframes",
                self.data_root / "map-keyframes-aic25-b1",
                self.data_root / "map_keyframes",
                self.data_root / "dataframes",
            ],
            "clip_features": [
                self.data_root / "clip-features-32",
                self.data_root / "clip-features",
                self.data_root / "clip-features-32-aic25-b1",
                self.data_root / "clip-features-vit-b32-sample" / "clip-features",
                self.data_root / "clip-features-vit-b32",
            ],
            "keyframes": [
                self.data_root / "keyframes",
                self.data_root / "KeyFrames",
                self.data_root / "KeyFrames_L01" / "keyframes",
            ],
            "objects": [
                self.data_root / "objects",
                self.data_root / "objects-sample" / "objects",
            ],
            "metadata": [
                self.data_root / "metadata",
                self.data_root / "video-metadata",
            ]
        }
        
        resolved = {}
        for key, paths in candidates.items():
            found = None
            for p in paths:
                if p.exists() and p.is_dir():
                    found = p
                    break
            if not found and self.data_root.exists():
                for child in self.data_root.rglob("*"):
                    if child.is_dir() and key.replace("_", "-") in child.name.lower():
                        found = child
                        break
            resolved[key] = found
        return resolved

    def _discover_video_dirs(self, root: Optional[Path]) -> Dict[str, Path]:
        """
        Tìm thư mục của từng video (tên bắt đầu bằng 'L', ví dụ L21_V001) CHỈ ở cấp thư mục,
        KHÔNG duyệt đệ quy vào từng file ảnh -> tránh bão stat() trên Google Drive.
        Hỗ trợ cả 2 layout:
          - root/L21_V001/                          (objects)
          - root/Keyframes_L21/keyframes/L21_V001/  (keyframes)
        """
        mapping: Dict[str, Path] = {}
        if not root or not root.exists():
            return mapping
        try:
            # Layout phẳng: root/L21_V001
            for d in root.glob("L*"):
                if d.is_dir():
                    mapping.setdefault(d.name, d)
            # Layout đóng gói: root/<pack>/(keyframes/)?L21_V001
            for pack in root.glob("*"):
                if not pack.is_dir():
                    continue
                for d in pack.glob("L*"):
                    if d.is_dir():
                        mapping.setdefault(d.name, d)
                kf_sub = pack / "keyframes"
                if kf_sub.exists() and kf_sub.is_dir():
                    for d in kf_sub.glob("L*"):
                        if d.is_dir():
                            mapping.setdefault(d.name, d)
        except Exception as e:
            logger.warning(f"Lỗi khi dò thư mục video trong {root}: {e}")
        return mapping

    def build_index(self, force_rebuild: bool = False, load_objects: bool = False) -> bool:
        """
        Quét dữ liệu và xây dựng ma trận đặc trưng index.
        Hỗ trợ cả 2 chiến lược:
        - Chiến lược 1: Đọc từ map-keyframes/*.csv (dataframe) + clip-features/*.npy
        - Chiến lược 2: Quét từ thư mục ảnh keyframes/*.jpg + clip-features/*.npy

        Tối ưu tốc độ (đặc biệt trên Google Drive/Colab): liệt kê file ảnh/object 1 lần cho
        mỗi video thay vì stat() từng frame; mặc định KHÔNG nạp objects (load_objects=False)
        vì mỗi frame là 1 file JSON riêng -> rất chậm trên Drive. Bật load_objects=True nếu cần.
        """
        if not force_rebuild and self.load_from_cache():
            return True

        folders = self.locate_subfolders()
        map_kf_dir = folders.get("map_keyframes")
        clip_dir = folders.get("clip_features")
        kf_dir = folders.get("keyframes")
        obj_dir = folders.get("objects")
        meta_dir = folders.get("metadata")

        logger.info(f"Bắt đầu lập chỉ mục từ: {self.data_root}")
        logger.info(f"Map keyframes (Dataframe) dir: {map_kf_dir}")
        logger.info(f"CLIP features dir: {clip_dir}")
        logger.info(f"Raw Keyframes dir: {kf_dir}")

        features_list = []
        samples_list = []
        video_to_indices = {}
        global_idx = 0

        # Tạo bảng tra cứu thư mục video keyframes và objects (CHỈ cấp thư mục, không rglob toàn bộ ảnh)
        kf_video_folders = self._discover_video_dirs(kf_dir)
        obj_video_folders = self._discover_video_dirs(obj_dir) if load_objects else {}

        # === CHIẾN LƯỢC 1: LẬP CHỈ MỤC TỪ DATAFRAME CSV (MAP-KEYFRAMES) ===
        if map_kf_dir and map_kf_dir.exists():
            csv_files = sorted(list(map_kf_dir.glob("*.csv")))
            logger.info(f"Tìm thấy {len(csv_files)} file CSV dataframe trong map-keyframes.")

            if csv_files:
                for csv_path in tqdm(csv_files, desc="Indexing video dataframes"):
                    video_id = csv_path.stem
                    
                    # Đọc CLIP features .npy tương ứng
                    clip_feats = None
                    if clip_dir and clip_dir.exists():
                        npy_file = clip_dir / f"{video_id}.npy"
                        if npy_file.exists():
                            try:
                                clip_feats = np.load(npy_file)
                            except Exception as e:
                                logger.warning(f"Lỗi nạp CLIP features {npy_file}: {e}")

                    # Đọc metadata nếu có
                    vid_metadata = {}
                    if meta_dir and meta_dir.exists():
                        meta_file = meta_dir / f"{video_id}.json"
                        if meta_file.exists():
                            try:
                                with open(meta_file, 'r', encoding='utf-8') as f:
                                    vid_metadata = json.load(f)
                            except Exception:
                                pass

                    # Đọc Dataframe CSV (n, pts_time, fps, frame_idx)
                    try:
                        df = pd.read_csv(csv_path)
                    except Exception as e:
                        logger.warning(f"Lỗi đọc CSV {csv_path}: {e}")
                        continue

                    vid_indices = []
                    num_rows = len(df)
                    target_kf_dir = kf_video_folders.get(video_id, (kf_dir / video_id) if kf_dir else None)
                    target_obj_dir = obj_video_folders.get(video_id, (obj_dir / video_id) if obj_dir else None)

                    # Liệt kê ảnh & object 1 LẦN cho cả video (thay vì stat() từng frame trên Drive)
                    vid_img_files: List[str] = []
                    if target_kf_dir and target_kf_dir.exists():
                        try:
                            vid_img_files = [
                                str(p) for p in sorted(
                                    (x for x in target_kf_dir.iterdir()
                                     if x.suffix.lower() in (".jpg", ".jpeg", ".png")),
                                    key=lambda p: p.name)
                            ]
                        except Exception:
                            vid_img_files = []

                    vid_obj_files: List[str] = []
                    if load_objects and target_obj_dir and target_obj_dir.exists():
                        try:
                            vid_obj_files = [str(p) for p in sorted(target_obj_dir.glob("*.json"), key=lambda p: p.name)]
                        except Exception:
                            vid_obj_files = []

                    for row_idx, row in df.iterrows():
                        # Lấy frame_idx từ CSV
                        frame_idx = int(row.get("frame_idx", row_idx))
                        pts_time = float(row.get("pts_time", 0.0))
                        fps = float(row.get("fps", 25.0))
                        n_val = int(row.get("n", row_idx + 1))

                        # Lấy vector CLIP embedding
                        if clip_feats is not None and row_idx < len(clip_feats):
                            feat = clip_feats[row_idx]
                        else:
                            feat = np.zeros(512, dtype=np.float32)

                        # Chuẩn hóa L2 norm
                        norm = np.linalg.norm(feat)
                        if norm > 0:
                            feat = feat / norm
                        features_list.append(feat)

                        # Lấy đường dẫn ảnh theo THỨ TỰ keyframe (ảnh đã sort = cùng thứ tự với CSV/npy)
                        img_path = ""
                        if vid_img_files and row_idx < len(vid_img_files):
                            img_path = vid_img_files[row_idx]

                        # Đọc objects (mặc định bỏ qua để tăng tốc; bật bằng load_objects=True)
                        obj_data = []
                        if load_objects and vid_obj_files and row_idx < len(vid_obj_files):
                            try:
                                with open(vid_obj_files[row_idx], 'r', encoding='utf-8') as f:
                                    det_info = json.load(f)
                                    obj_data = det_info.get("detection_class_entities", [])
                            except Exception:
                                pass

                        sample_meta = {
                            "pts_time": pts_time,
                            "fps": fps,
                            "n": n_val,
                            **vid_metadata
                        }

                        sample = KeyframeSample(
                            video_id=video_id,
                            frame_idx=frame_idx,
                            frame_id_str=str(frame_idx),
                            filepath=img_path,
                            objects=obj_data,
                            metadata=sample_meta
                        )
                        samples_list.append(sample)
                        vid_indices.append(global_idx)
                        global_idx += 1

                    video_to_indices[video_id] = vid_indices

        # === CHIẾN LƯỢC 2: FALLBACK QUÉT TỪ THƯ MỤC ẢNH KEYFRAMES ===
        elif kf_dir and kf_dir.exists():
            all_keyframe_files = sorted(list(kf_dir.rglob("*.jpg")) + list(kf_dir.rglob("*.png")))
            if not all_keyframe_files:
                logger.warning("Không tìm thấy ảnh keyframe hay file dataframe nào!")
                return False

            logger.info(f"Tìm thấy {len(all_keyframe_files)} keyframes từ thư mục ảnh.")
            video_keyframe_map: Dict[str, List[Path]] = {}
            for kf_path in all_keyframe_files:
                vid = kf_path.parent.name
                if vid not in video_keyframe_map:
                    video_keyframe_map[vid] = []
                video_keyframe_map[vid].append(kf_path)

            for vid, kf_paths in tqdm(video_keyframe_map.items(), desc="Indexing raw keyframes"):
                clip_file = (clip_dir / f"{vid}.npy") if (clip_dir and (clip_dir / f"{vid}.npy").exists()) else None
                clip_feats = np.load(clip_file) if clip_file else None

                vid_indices = []
                for i, kf_path in enumerate(sorted(kf_paths, key=lambda p: p.stem)):
                    stem = kf_path.stem
                    try:
                        frame_idx = int(stem)
                    except ValueError:
                        frame_idx = i

                    feat = clip_feats[i] if (clip_feats is not None and i < len(clip_feats)) else np.zeros(512, dtype=np.float32)
                    norm = np.linalg.norm(feat)
                    if norm > 0:
                        feat = feat / norm
                    features_list.append(feat)

                    sample = KeyframeSample(
                        video_id=vid,
                        frame_idx=frame_idx,
                        frame_id_str=stem,
                        filepath=str(kf_path),
                        objects=[]
                    )
                    samples_list.append(sample)
                    vid_indices.append(global_idx)
                    global_idx += 1
                video_to_indices[vid] = vid_indices
        else:
            logger.warning("Không tìm thấy thư mục map-keyframes hoặc keyframes!")
            return False

        if features_list:
            self.features_matrix = np.vstack(features_list).astype(np.float32)
        else:
            self.features_matrix = np.empty((0, 512), dtype=np.float32)

        self.samples = samples_list
        self.video_to_indices = video_to_indices
        self.video_list = list(video_to_indices.keys())
        self._is_indexed = True

        self.save_to_cache()
        logger.info(f"Hoàn thành lập chỉ mục {len(self.samples)} keyframes từ {len(self.video_list)} videos!")
        return True

    def save_to_cache(self):
        """Lưu trữ chỉ mục vào disk cache với định dạng JSON phân cấp theo video, đẹp mắt và dễ quan sát."""
        try:
            if self.features_matrix is not None:
                np.savez_compressed(self.cache_index_path, features=self.features_matrix)
            
            # Gom nhóm samples theo video_id
            videos_dict = {}
            for s in self.samples:
                vid = s.video_id
                if vid not in videos_dict:
                    videos_dict[vid] = {
                        "video_id": vid,
                        "num_keyframes": 0,
                        "keyframes": []
                    }
                
                # Cấu trúc thông tin keyframe gọn gàng và trực quan
                pts_time = s.metadata.get("pts_time", 0.0) if s.metadata else 0.0
                fps = s.metadata.get("fps", 25.0) if s.metadata else 25.0
                n_val = s.metadata.get("n", s.frame_idx) if s.metadata else s.frame_idx
                
                kf_info = {
                    "frame_idx": s.frame_idx,
                    "n": n_val,
                    "pts_time": round(float(pts_time), 3) if isinstance(pts_time, (int, float)) else pts_time,
                    "fps": round(float(fps), 2) if isinstance(fps, (int, float)) else fps,
                }
                if s.filepath:
                    kf_info["filepath"] = s.filepath
                if s.objects:
                    kf_info["objects"] = s.objects
                if s.metadata:
                    for k, v in s.metadata.items():
                        if k not in ("pts_time", "fps", "n") and v is not None:
                            kf_info[k] = v
                
                videos_dict[vid]["keyframes"].append(kf_info)

            for vid, vdata in videos_dict.items():
                vdata["num_keyframes"] = len(vdata["keyframes"])

            # Ghi ra JSON đẹp mắt: Indent cấp Video, nén gọn inline từng keyframe
            with open(self.cache_meta_path, 'w', encoding='utf-8') as f:
                f.write('{\n')
                f.write('  "summary": {\n')
                f.write(f'    "total_videos": {len(videos_dict)},\n')
                f.write(f'    "total_keyframes": {len(self.samples)}\n')
                f.write('  },\n')
                f.write('  "videos": {\n')
                
                vid_keys = list(videos_dict.keys())
                for i, vid in enumerate(vid_keys):
                    vdata = videos_dict[vid]
                    f.write(f'    "{vid}": {{\n')
                    f.write(f'      "video_id": "{vid}",\n')
                    f.write(f'      "num_keyframes": {vdata["num_keyframes"]},\n')
                    f.write('      "keyframes": [\n')
                    
                    kfs = vdata["keyframes"]
                    for j, kf in enumerate(kfs):
                        kf_json = json.dumps(kf, ensure_ascii=False)
                        comma = ',' if j < len(kfs) - 1 else ''
                        f.write(f'        {kf_json}{comma}\n')
                        
                    vid_comma = ',' if i < len(vid_keys) - 1 else ''
                    f.write(f'      ]\n    }}{vid_comma}\n')
                    
                f.write('  }\n}\n')
            logger.info(f"Đã lưu cache chỉ mục thành công vào {self.cache_meta_path} (định dạng phân cấp theo video).")
        except Exception as e:
            logger.warning(f"Không thể lưu cache: {e}")

    def load_from_cache(self) -> bool:
        """Nạp chỉ mục từ cache nếu tồn tại (hỗ trợ cả định dạng mới phân cấp theo video và định dạng cũ)."""
        if not self.cache_index_path.exists() or not self.cache_meta_path.exists():
            return False
        try:
            logger.info("Đang nạp chỉ mục từ cache...")
            with np.load(self.cache_index_path) as data:
                self.features_matrix = data["features"]
            
            with open(self.cache_meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
                
            # Trường hợp 1: Định dạng mới phân cấp theo videos
            if "videos" in meta:
                samples_list = []
                video_to_indices = {}
                global_idx = 0
                for vid, vdata in meta["videos"].items():
                    vid_indices = []
                    for kf in vdata.get("keyframes", []):
                        frame_idx = kf.get("frame_idx", 0)
                        filepath = kf.get("filepath", "")
                        objects = kf.get("objects", [])
                        meta_dict = {
                            "pts_time": kf.get("pts_time", 0.0),
                            "fps": kf.get("fps", 25.0),
                            "n": kf.get("n", frame_idx)
                        }
                        for k, v in kf.items():
                            if k not in ("frame_idx", "filepath", "objects", "pts_time", "fps", "n"):
                                meta_dict[k] = v
                        
                        sample = KeyframeSample(
                            video_id=vid,
                            frame_idx=frame_idx,
                            frame_id_str=str(frame_idx),
                            filepath=filepath,
                            objects=objects,
                            metadata=meta_dict
                        )
                        samples_list.append(sample)
                        vid_indices.append(global_idx)
                        global_idx += 1
                    video_to_indices[vid] = vid_indices
                
                self.samples = samples_list
                self.video_to_indices = video_to_indices
                self.video_list = list(video_to_indices.keys())
            # Trường hợp 2: Định dạng cũ (danh sách phẳng samples)
            elif "samples" in meta:
                self.samples = [
                    KeyframeSample(
                        video_id=item["video_id"],
                        frame_idx=item["frame_idx"],
                        frame_id_str=item["frame_id_str"],
                        filepath=item["filepath"],
                        objects=item.get("objects", []),
                        metadata=item.get("metadata", {})
                    ) for item in meta["samples"]
                ]
                self.video_to_indices = meta.get("video_to_indices", {})
                self.video_list = meta.get("video_list", list(self.video_to_indices.keys()))
            
            self._is_indexed = True
            logger.info(f"Nạp cache thành công: {len(self.samples)} keyframes từ {len(self.video_list)} videos!")
            return True
        except Exception as e:
            logger.warning(f"Lỗi khi nạp cache: {e}")
            return False
