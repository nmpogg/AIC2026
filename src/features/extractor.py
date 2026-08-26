from pathlib import Path
from typing import List

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm.auto import tqdm


class VisionFeatureExtractor:
    """Trích xuất vector ảnh bằng model tương thích open_clip."""

    def __init__(self, model_name="ViT-B-32", pretrained="openai", device=None, batch_size=32):
        if batch_size < 1:
            raise ValueError("batch_size phải lớn hơn hoặc bằng 1")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()

    def encode_directory(self, image_dir: Path, output_path: Path, overwrite=False) -> Path:
        """Encode JPG theo thứ tự tên file và lưu ma trận N x D dạng NPY."""
        if output_path.exists() and not overwrite:
            return output_path
        image_paths = sorted(image_dir.glob("*.jpg"))
        if not image_paths:
            raise FileNotFoundError(f"Không tìm thấy JPG trong {image_dir}")

        vectors: List[np.ndarray] = []
        with torch.inference_mode():
            for start in tqdm(
                range(0, len(image_paths), self.batch_size),
                desc=f"Feature {image_dir.name}", unit="batch",
                leave=False, dynamic_ncols=True, position=1,
            ):
                processed = []
                for image_path in image_paths[start:start + self.batch_size]:
                    with Image.open(image_path) as image:
                        processed.append(self.preprocess(image.convert("RGB")))
                images = torch.stack(processed).to(self.device)
                features = self.model.encode_image(images)
                # Chuẩn hóa L2 để dùng cosine similarity bằng tích vô hướng.
                features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                vectors.append(features.cpu().float().numpy())

        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, np.concatenate(vectors, axis=0))
        return output_path


def extract_image_features(keyframes_root: Path, output_root: Path,
                           model_name="ViT-B-32", pretrained="openai",
                           device=None, batch_size=32, overwrite=False):
    """Tạo vector cho mọi thư mục video bên trong keyframes_root."""
    extractor = VisionFeatureExtractor(model_name, pretrained, device, batch_size)
    return [
        extractor.encode_directory(path, output_root / f"{path.name}.npy", overwrite)
        for path in sorted(p for p in keyframes_root.iterdir() if p.is_dir())
    ]
