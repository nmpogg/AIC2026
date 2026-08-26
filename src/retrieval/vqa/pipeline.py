from pathlib import Path
from typing import List, Optional

import torch
from PIL import Image

from src.dataset import VqaResult

from ..common.feature_index import FeatureIndex
from ..common.text_encoder import TextEncoder


class BlipVqaAnswerer:
    """Answerer VQA dùng BLIP của Transformers cho câu hỏi mở."""

    def __init__(self, model_name: str = "Salesforce/blip-vqa-base", device: Optional[str] = None):
        try:
            from transformers import BlipForQuestionAnswering, BlipProcessor
        except ImportError as exc:
            raise RuntimeError("Cần cài transformers để dùng BLIP VQA") from exc
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForQuestionAnswering.from_pretrained(model_name).to(self.device).eval()

    def answer(self, image_path: str, question: str) -> tuple[str, float]:
        """Sinh một câu trả lời; score là độ tin cậy của các token sinh ra."""
        with Image.open(image_path) as image:
            inputs = self.processor(
                images=image.convert("RGB"), text=question, return_tensors="pt"
            ).to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, return_dict_in_generate=True, output_scores=True)
        answer = self.processor.decode(output.sequences[0], skip_special_tokens=True)
        score = 0.0
        if output.scores:
            score = float(torch.stack([step.max() for step in output.scores]).mean().sigmoid().cpu())
        return answer, score


class VqaPipeline:
    """VQA: tìm frame liên quan rồi trả lời câu hỏi trên frame đó."""

    def __init__(self, features_dir: Path, mappings_dir: Path, keyframes_dir: Path,
                 model_name: str = "ViT-B-32", pretrained: str = "openai",
                 device: Optional[str] = None, chunk_size: int = 8192,
                 answerer=None):
        self.encoder = TextEncoder(model_name, pretrained, device)
        self.index = FeatureIndex(features_dir, mappings_dir, keyframes_dir, chunk_size)
        self.answerer = answerer

    def search(self, question: str, top_k: int = 10) -> List[VqaResult]:
        """Truy xuất frame và sinh câu trả lời mở trên từng frame."""
        results = self.index.search(self.encoder.encode(question), top_k)
        output = []
        for result in results:
            answer, answer_confidence = None, 0.0
            if self.answerer is not None and result.filepath:
                answer, answer_confidence = self.answerer.answer(result.filepath, question)
            # Giữ retrieval score là tín hiệu chính; confidence chỉ dùng để rerank nhẹ.
            combined_score = result.score + 0.1 * answer_confidence
            output.append(VqaResult(result.video_id, result.frame_id, combined_score,
                                    result.filepath, answer))
        return sorted(output, key=lambda item: item.score, reverse=True)
