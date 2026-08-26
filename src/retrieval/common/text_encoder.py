import numpy as np
import open_clip
import torch


class TextEncoder:
    """Mã hóa text bằng đúng không gian vector của model ảnh."""

    def __init__(self, model_name="ViT-B-32", pretrained="openai", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

    def encode(self, text: str) -> np.ndarray:
        """Mã hóa một truy vấn thành vector float32 đã chuẩn hóa L2."""
        return self.encode_many([text])[0]

    def encode_many(self, texts) -> np.ndarray:
        """Mã hóa nhiều truy vấn trong một batch."""
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Danh sách truy vấn không được rỗng hoặc chứa text trống")
        tokens = self.tokenizer(list(texts)).to(self.device)
        with torch.inference_mode():
            features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return features.cpu().float().numpy()
