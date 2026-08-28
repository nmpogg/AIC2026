import argparse
import csv
import sys
from pathlib import Path

from .pipeline import BlipVqaAnswerer, Qwen2VLAnswerer, VqaPipeline


DEFAULT_VQA_MODELS = {
    "blip": "Salesforce/blip-vqa-base",
    "qwen2-vl": "Qwen/Qwen2-VL-2B-Instruct",
}


def main():
    """Chạy truy xuất VQA từ command line."""
    # Bảo đảm terminal Windows hiển thị tiếng Việt đúng mã UTF-8.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Truy xuất và trả lời VQA")
    parser.add_argument("question")
    parser.add_argument("--features", type=Path, default=Path("dataset/extracted/features"))
    parser.add_argument("--mappings", type=Path, default=Path("dataset/extracted/map-keyframes"))
    parser.add_argument("--keyframes", type=Path, default=Path("dataset/extracted/keyframes"))
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--device", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--answer-mode", choices=["none", "blip", "qwen2-vl"], default="blip")
    parser.add_argument(
        "--vqa-model",
        help="Hugging Face model ID; mặc định phụ thuộc vào --answer-mode",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    encoder_pipeline = VqaPipeline(args.features, args.mappings, args.keyframes,
                                    args.model, args.pretrained, args.device)
    vqa_model = args.vqa_model or DEFAULT_VQA_MODELS.get(args.answer_mode)
    if args.answer_mode == "blip":
        encoder_pipeline.answerer = BlipVqaAnswerer(vqa_model, args.device)
    elif args.answer_mode == "qwen2-vl":
        encoder_pipeline.answerer = Qwen2VLAnswerer(vqa_model, args.device)
    results = encoder_pipeline.search(args.question, args.top_k)
    for rank, result in enumerate(results[:10], 1):
        print(f"{rank:02d}. {result.video_id}, {result.frame_id}, score={result.score:.4f}, answer={result.answer}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["video_id", "frame_id", "answer"])
            for result in results:
                writer.writerow([result.video_id, result.frame_id, result.answer or ""])


if __name__ == "__main__":
    main()
