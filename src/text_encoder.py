import torch
import numpy as np
from typing import Optional, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ClipTextEncoder:
    """
    Module mã hóa văn bản truy vấn sang không gian vector CLIP ViT-B/32
    Hỗ trợ tự động dịch truy vấn tiếng Việt sang tiếng Anh để tối ưu độ tương thích với CLIP
    """
    _cached_model = None
    _cached_tokenizer = None
    _cached_device = None

    def __init__(self, model_name: str = "ViT-B/32", pretrained: str = "openai", device: Optional[str] = None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        self.model_name = model_name
        self.pretrained = pretrained
        
    def load_model(self):
        """Khởi tạo mô hình CLIP khi cần sử dụng (Lazy Loading với Class Cache)"""
        if ClipTextEncoder._cached_model is not None and ClipTextEncoder._cached_device == self.device:
            self.model = ClipTextEncoder._cached_model
            self.tokenizer = ClipTextEncoder._cached_tokenizer
            return
        
        logger.info(f"Đang tải CLIP Text Encoder ({self.model_name} - {self.pretrained}) trên thiết bị {self.device}...")
        try:
            import open_clip
            model, _, _ = open_clip.create_model_and_transforms(self.model_name, pretrained=self.pretrained, device=self.device)
            self.model = model.eval()
            self.tokenizer = open_clip.get_tokenizer(self.model_name)
            ClipTextEncoder._cached_model = self.model
            ClipTextEncoder._cached_tokenizer = self.tokenizer
            ClipTextEncoder._cached_device = self.device
            logger.info("Tải OpenCLIP thành công!")
        except Exception as e:
            logger.warning(f"Không thể tải open_clip ({e}), chuyển sang transformers...")
            try:
                from transformers import CLIPTokenizer, CLIPTextModelWithProjection
                self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
                self.model = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").to(self.device).eval()
                self._loaded = True
                logger.info("Tải HuggingFace CLIP thành công!")
            except Exception as e2:
                logger.error(f"Lỗi khi tải CLIP text model: {e2}")
                raise RuntimeError("Vui lòng cài đặt open-clip-torch hoặc transformers để sử dụng Text Encoder.")

    def translate_to_english(self, text: str) -> str:
        """Dịch truy vấn từ Tiếng Việt sang Tiếng Anh nếu cần"""
        try:
            from deep_translator import GoogleTranslator
            translated = GoogleTranslator(source='auto', target='en').translate(text)
            return translated if translated else text
        except Exception:
            return text

    def encode_text(self, text: str, auto_translate: bool = True) -> np.ndarray:
        """
        Mã hóa một câu văn bản thành vector numpy 512-dim đã được chuẩn hóa L2
        """
        self.load_model()
        
        query_en = text
        if auto_translate:
            # Nếu chứa ký tự có dấu tiếng Việt, tự động dịch
            if any(ord(c) > 127 for c in text):
                query_en = self.translate_to_english(text)
                
        with torch.no_grad():
            if hasattr(self.model, "encode_text"): # OpenCLIP
                tokens = self.tokenizer([query_en]).to(self.device)
                text_features = self.model.encode_text(tokens)
            else: # Transformers
                inputs = self.tokenizer([query_en], padding=True, return_tensors="pt").to(self.device)
                outputs = self.model(**inputs)
                text_features = outputs.text_embeds

            # Chuẩn hóa vector (L2 norm)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            return text_features.cpu().numpy().squeeze(0)

    def encode_batch(self, texts: List[str], auto_translate: bool = True) -> np.ndarray:
        """Mã hóa một batch câu văn bản"""
        self.load_model()
        processed_texts = []
        for t in texts:
            if auto_translate and any(ord(c) > 127 for c in t):
                processed_texts.append(self.translate_to_english(t))
            else:
                processed_texts.append(t)
                
        with torch.no_grad():
            if hasattr(self.model, "encode_text"):
                tokens = self.tokenizer(processed_texts).to(self.device)
                features = self.model.encode_text(tokens)
            else:
                inputs = self.tokenizer(processed_texts, padding=True, return_tensors="pt").to(self.device)
                features = self.model(**inputs).text_embeds

            features = features / features.norm(dim=-1, keepdim=True)
            return features.cpu().numpy()
