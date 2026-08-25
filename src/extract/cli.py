import argparse
import sys
from pathlib import Path

from .config import ExtractionConfig
from .pipeline import ExtractionPipeline


def build_parser() -> argparse.ArgumentParser:
    """Tạo parser cho lệnh chạy pipeline."""
    parser = argparse.ArgumentParser(description="Pipeline trích xuất dữ liệu video AIC 2026")
    parser.add_argument("--videos", type=Path, default=Path("dataset/videos"))
    parser.add_argument("--output", type=Path, default=Path("dataset/extracted"))
    parser.add_argument("--every-seconds", type=float, default=3.0)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--video", type=Path, help="Chỉ xử lý một video cụ thể")
    parser.add_argument("--features", action="store_true", help="Trích xuất feature ảnh bằng open_clip")
    parser.add_argument("--model", default="ViT-B-32", help="Tên model open_clip, ví dụ ViT-L-14 hoặc ViT-B-16-SigLIP")
    parser.add_argument("--pretrained", default="openai", help="Tên checkpoint pretrained của model")
    parser.add_argument("--device", default=None, help="cuda, cpu hoặc để tự động chọn")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser


def main() -> None:
    """Điểm vào của CLI."""
    # Bảo đảm terminal Windows hiển thị tiếng Việt đúng mã UTF-8.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("jpeg-quality phải nằm trong khoảng từ 1 đến 100")
    config = ExtractionConfig(args.videos, args.output, args.every_seconds, args.jpeg_quality, args.overwrite)
    pipeline = ExtractionPipeline(config)
    pipeline.run([args.video] if args.video else None)
    if args.features:
        pipeline.run_features(args.model, args.pretrained, args.device, args.batch_size)


if __name__ == "__main__":
    main()
