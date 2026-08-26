import argparse
import sys
from pathlib import Path

from .extractor import extract_image_features


def main():
    """Chạy riêng bước chuyển keyframe thành vector."""
    # Bảo đảm terminal Windows hiển thị tiếng Việt đúng mã UTF-8.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Trích xuất feature từ keyframe")
    parser.add_argument("--keyframes", type=Path, default=Path("dataset/extracted/keyframes"))
    parser.add_argument("--output", type=Path, default=Path("dataset/extracted/features-vit-b32"))
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    extract_image_features(
        args.keyframes, args.output, args.model, args.pretrained,
        args.device, args.batch_size, args.overwrite,
    )


if __name__ == "__main__":
    main()
