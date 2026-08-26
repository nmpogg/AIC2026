import argparse
import csv
import sys
from pathlib import Path

from .pipeline import KisPipeline


def _write_results(path: Path, results, include_score: bool) -> None:
    """Ghi kết quả đầy đủ hoặc file submission hai cột."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["video_id", "frame_id", "score", "filepath"] if include_score else ["video_id", "frame_id"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            row = {"video_id": result.video_id, "frame_id": result.frame_id}
            if include_score:
                row.update(score=result.score, filepath=result.filepath or "")
            writer.writerow(row)


def main() -> None:
    """Chạy truy xuất Textual KIS từ command line."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Truy xuất frame cho Textual KIS")
    parser.add_argument("query", help="Mô tả sự kiện cần tìm")
    parser.add_argument("--features", type=Path, default=Path("dataset/extracted/features-vit-b32"))
    parser.add_argument("--mappings", type=Path, default=Path("dataset/extracted/map-keyframes"))
    parser.add_argument("--keyframes", type=Path, default=Path("dataset/extracted/keyframes"))
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--device", default=None)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--output", type=Path, help="CSV có score và đường dẫn ảnh")
    parser.add_argument("--submission", type=Path, help="CSV chỉ gồm video_id, frame_id")
    args = parser.parse_args()

    pipeline = KisPipeline(
        args.features, args.mappings, args.keyframes,
        args.model, args.pretrained, args.device, args.chunk_size,
    )
    results = pipeline.search(args.query, args.top_k)
    for rank, result in enumerate(results[:10], start=1):
        print(f"{rank:02d}. {result.video_id}, {result.frame_id}, score={result.score:.4f}")
    if args.output:
        _write_results(args.output, results, include_score=True)
    if args.submission:
        _write_results(args.submission, results, include_score=False)


if __name__ == "__main__":
    main()
