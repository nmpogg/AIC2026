import numpy as np
import open_clip
import torch


class TextEncoder:
    """Mã hóa truy vấn text bằng đúng không gian vector của model ảnh."""

    def __init__(self, model_name="ViT-B-32", pretrained="openai", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = open_clip.create_model(
            model_name, pretrained=pretrained, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

    def encode(self, text: str) -> np.ndarray:
        """Trả về một vector float32 đã chuẩn hóa L2."""
        if not text.strip():
            raise ValueError("Truy vấn text không được để trống")
        tokens = self.tokenizer([text]).to(self.device)
        with torch.inference_mode():
            feature = self.model.encode_text(tokens)
            feature = feature / feature.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return feature[0].cpu().float().numpy()
