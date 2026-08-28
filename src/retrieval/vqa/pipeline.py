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


class Qwen2VLAnswerer:
    """Answerer VQA dùng Qwen2-VL Instruct của Transformers."""

    def __init__(self, model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
                 device: Optional[str] = None, max_new_tokens: int = 64):
        try:
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "Cần cài transformers>=4.45 để dùng Qwen2-VL"
            ) from exc
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype
        ).to(self.device).eval()

    def answer(self, image_path: str, question: str) -> tuple[str, float]:
        """Sinh câu trả lời ngắn bằng ngôn ngữ của câu hỏi trên một keyframe."""
        messages = [
            {
                "role": "system",
                "content": (
                    "Bạn là hệ thống trả lời câu hỏi về hình ảnh. Chỉ dựa trên nội dung "
                    "nhìn thấy trong ảnh, trả lời ngắn gọn và cùng ngôn ngữ với câu hỏi."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question},
                ],
            },
        ]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        with Image.open(image_path) as image:
            inputs = self.processor(
                text=[prompt], images=[image.convert("RGB")], padding=True,
                return_tensors="pt",
            ).to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs["input_ids"], output.sequences)
        ]
        answer = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        return answer, _generated_token_confidence(output)


def _generated_token_confidence(output) -> float:
    """Tính xác suất trung bình của các token đã sinh cho một mẫu, greedy decoding."""
    if not output.scores:
        return 0.0
    token_ids = output.sequences[0, -len(output.scores):]
    probabilities = [
        torch.softmax(step_scores[0].float(), dim=-1)[token_id]
        for step_scores, token_id in zip(output.scores, token_ids)
    ]
    return float(torch.stack(probabilities).mean().cpu())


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
