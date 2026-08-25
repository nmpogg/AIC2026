from pathlib import Path
from typing import List

import numpy as np
import torch
import open_clip
from PIL import Image
from tqdm.auto import tqdm


class VisionFeatureExtractor:
    """Trích xuất vector ảnh bằng các model tương thích open_clip."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai",
                 device: str | None = None, batch_size: int = 32):

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()

    def encode_directory(self, image_dir: Path, output_path: Path, overwrite: bool = False) -> Path:
        """Encode ảnh theo thứ tự tên file và lưu ma trận N x D dạng NPY."""
        if output_path.exists() and not overwrite:
            return output_path
        image_paths = sorted(image_dir.glob("*.jpg"))
        if not image_paths:
            raise FileNotFoundError(f"Không tìm thấy JPG trong {image_dir}")
        vectors: List[np.ndarray] = []
        with torch.inference_mode():
            for start in tqdm(
                range(0, len(image_paths), self.batch_size),
                desc=f"CLIP {image_dir.name}", unit="batch",
                leave=False, dynamic_ncols=True, position=1,
            ):
                batch_paths = image_paths[start:start + self.batch_size]
                # Đóng file ảnh ngay sau khi preprocess để tránh cạn handle khi xử lý nhiều frame.
                processed = []
                for path in batch_paths:
                    with Image.open(path) as image:
                        processed.append(self.preprocess(image.convert("RGB")))
                images = torch.stack(processed)
                features = self.model.encode_image(images.to(self.device))
                features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                vectors.append(features.cpu().float().numpy())
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, np.concatenate(vectors, axis=0))
        return output_path


def extract_clip_features(keyframes_root: Path, output_root: Path, model_name: str,
                          pretrained: str, device: str | None = None,
                          batch_size: int = 32, overwrite: bool = False) -> List[Path]:
    """Trích xuất feature cho tất cả video trong thư mục keyframe."""
    extractor = VisionFeatureExtractor(model_name, pretrained, device, batch_size)
    outputs = []
    for image_dir in sorted(p for p in keyframes_root.iterdir() if p.is_dir()):
        outputs.append(extractor.encode_directory(image_dir, output_root / f"{image_dir.name}.npy", overwrite))
    return outputs
