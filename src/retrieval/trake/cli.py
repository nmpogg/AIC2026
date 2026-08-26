import argparse
import csv
import sys
from pathlib import Path

from .pipeline import TrakePipeline


def main():
    """Chạy truy xuất và căn chỉnh TRAKE từ command line."""
    # Bảo đảm terminal Windows hiển thị tiếng Việt đúng mã UTF-8.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Truy xuất và căn chỉnh TRAKE")
    parser.add_argument("events", nargs="+", help="Các event theo đúng thứ tự thời gian")
    parser.add_argument("--features", type=Path, default=Path("dataset/extracted/features"))
    parser.add_argument("--mappings", type=Path, default=Path("dataset/extracted/map-keyframes"))
    parser.add_argument("--keyframes", type=Path, default=Path("dataset/extracted/keyframes"))
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--device", default=None)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = TrakePipeline(args.features, args.mappings, args.keyframes,
                            args.model, args.pretrained, args.device).search(
                                args.events, args.top_k
                            )
    for rank, result in enumerate(results[:10], 1):
        print(f"{rank:02d}. {result.video_id}, {result.frame_ids}, score={result.score:.4f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fields = ["video_id"] + [f"frame_id_{index + 1}" for index in range(len(args.events))]
        with args.output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(fields)
            for result in results:
                writer.writerow([result.video_id, *result.frame_ids])


if __name__ == "__main__":
    main()
