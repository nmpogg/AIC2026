import argparse
import sys
import os
import subprocess
from pathlib import Path

# Cấu hình UTF-8 cho Windows Console tránh lỗi UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Thêm thư mục gốc vào sys.path
sys.path.append(str(Path(__file__).resolve().parent))

from src.indexer import VideoDatasetIndexer
from src.text_encoder import ClipTextEncoder
from src.retriever import VideoRetriever
from src.evaluator import compute_final_score
from src.submission import SubmissionExporter
from src.visualizer_fiftyone import FiftyOneVisualizer
from src.config import DATA_ROOT

def cmd_index(args):
    data_path = Path(args.data_dir) if args.data_dir else DATA_ROOT
    print(f"[INFO] Bắt đầu lập chỉ mục dữ liệu từ: {data_path}")
    indexer = VideoDatasetIndexer(data_root=data_path)
    success = indexer.build_index(force_rebuild=args.force)
    if success:
        print(f"[SUCCESS] Đã lập chỉ mục thành công {len(indexer.samples)} keyframes từ {len(indexer.video_list)} videos!")
    else:
        print("[ERROR] Quá trình lập chỉ mục không thành công. Hãy kiểm tra đường dẫn dữ liệu.")

def cmd_kis(args):
    indexer = VideoDatasetIndexer()
    if not indexer.load_from_cache():
        print("[WARNING] Chưa tìm thấy cache chỉ mục. Đang quét dữ liệu...")
        indexer.build_index()

    retriever = VideoRetriever(indexer=indexer)
    print(f"\n[QUERY KIS]: '{args.query}' | Top: {args.top_k}")
    results = retriever.search_kis(args.query, top_k=args.top_k, video_filter=args.video)

    print(f"{'Hạng':<5} | {'Video ID':<15} | {'Frame ID':<10} | {'Score':<8} | {'Image File':<30}")
    print("-" * 75)
    for i, r in enumerate(results, 1):
        img_display = Path(r.filepath).name if r.filepath else "N/A"
        print(f"{i:<5} | {r.video_id:<15} | {r.frame_id:<10} | {r.score:<8} | {img_display:<30}")

    if args.export:
        exporter = SubmissionExporter()
        out = exporter.export_kis_query("cli_query", results)
        print(f"[EXPORT] Đã xuất kết quả ra file: {out}")

    if args.fiftyone:
        print("\n[FIFTYONE] Đang khởi chạy giao diện trực quan FiftyOne...")
        visualizer = FiftyOneVisualizer()
        session = visualizer.visualize_kis(results, query=args.query, port=args.port)
        print(f"[FIFTYONE] Giao diện đã mở tại: http://localhost:{args.port}")
        session.wait()

def cmd_qa(args):
    indexer = VideoDatasetIndexer()
    if not indexer.load_from_cache():
        indexer.build_index()

    retriever = VideoRetriever(indexer=indexer)
    print(f"\n[QUERY Q&A]: Mô tả='{args.query}', Câu hỏi='{args.question}' | Top: {args.top_k}")
    results = retriever.search_qa(args.query, args.question, top_k=args.top_k)

    print(f"{'Hạng':<5} | {'Video ID':<15} | {'Frame ID':<10} | {'Answer':<15} | {'Score':<8}")
    print("-" * 65)
    for i, r in enumerate(results, 1):
        print(f"{i:<5} | {r.video_id:<15} | {r.frame_id:<10} | {str(r.answer):<15} | {r.score:<8}")

    if args.export:
        exporter = SubmissionExporter()
        out = exporter.export_qa_query("cli_query", results)
        print(f"[EXPORT] Đã xuất kết quả ra file: {out}")

    if args.fiftyone:
        print("\n[FIFTYONE] Đang khởi chạy giao diện trực quan FiftyOne...")
        visualizer = FiftyOneVisualizer()
        session = visualizer.visualize_qa(results, query=args.query, question=args.question, port=args.port)
        print(f"[FIFTYONE] Giao diện đã mở tại: http://localhost:{args.port}")
        session.wait()

def cmd_trake(args):
    indexer = VideoDatasetIndexer()
    if not indexer.load_from_cache():
        indexer.build_index()

    retriever = VideoRetriever(indexer=indexer)
    events = [e.strip() for e in args.events.split(";") if e.strip()]
    print(f"\n[QUERY TRAKE] Chuỗi {len(events)} sự kiện:")
    for idx, ev in enumerate(events, 1):
        print(f"  Event {idx}: {ev}")

    results = retriever.search_trake(events, top_k=args.top_k)
    print(f"\n{'Hạng':<5} | {'Video ID':<15} | {'Aligned Frames':<30} | {'Score':<8}")
    print("-" * 65)
    for i, r in enumerate(results, 1):
        frames_str = ", ".join(map(str, r.frame_ids))
        print(f"{i:<5} | {r.video_id:<15} | {frames_str:<30} | {r.score:<8}")

    if args.export:
        exporter = SubmissionExporter()
        out = exporter.export_trake_query("cli_query", results)
        print(f"[EXPORT] Đã xuất kết quả ra file: {out}")

    if args.fiftyone:
        print("\n[FIFTYONE] Đang khởi chạy giao diện trực quan FiftyOne...")
        visualizer = FiftyOneVisualizer()
        session = visualizer.visualize_trake(results, event_queries=events, port=args.port)
        print(f"[FIFTYONE] Giao diện đã mở tại: http://localhost:{args.port}")
        session.wait()

def cmd_test_eval(args):
    print("[INFO] Chạy bộ kiểm thử chấm điểm AIC 2026...")
    subprocess.run([sys.executable, "-m", "unittest", "tests/test_evaluator.py"])

def cmd_app(args):
    print("[INFO] Đang khởi chạy giao diện Web Streamlit...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])

def main():
    parser = argparse.ArgumentParser(description="AIC 2026 - Video Retrieval & QA & TRAKE System")
    subparsers = parser.add_subparsers(dest="command", help="Lệnh cần thực thi")

    # Index command
    p_index = subparsers.add_parser("index", help="Quét và lập chỉ mục dữ liệu")
    p_index.add_argument("--data-dir", type=str, default=None, help="Đường dẫn thư mục dữ liệu")
    p_index.add_argument("--force", action="store_true", help="Bắt buộc quét và tạo lại cache")
    p_index.set_defaults(func=cmd_index)

    # KIS command
    p_kis = subparsers.add_parser("kis", help="Tìm kiếm dạng Textual KIS")
    p_kis.add_argument("--query", "-q", type=str, required=True, help="Câu truy vấn mô tả")
    p_kis.add_argument("--top-k", "-k", type=int, default=10, help="Số lượng kết quả trả về")
    p_kis.add_argument("--video", "-v", type=str, default=None, help="Lọc theo Video ID cụ thể")
    p_kis.add_argument("--export", "-e", action="store_true", help="Xuất kết quả nộp bài")
    p_kis.add_argument("--fiftyone", "-fo", action="store_true", help="Mở FiftyOne để xem trực tiếp ảnh kết quả")
    p_kis.add_argument("--port", "-p", type=int, default=5151, help="Cổng port cho FiftyOne")
    p_kis.set_defaults(func=cmd_kis)

    # QA command
    p_qa = subparsers.add_parser("qa", help="Tìm kiếm dạng Visual Q&A")
    p_qa.add_argument("--query", "-q", type=str, required=True, help="Mô tả sự kiện")
    p_qa.add_argument("--question", "-ques", type=str, required=True, help="Câu hỏi cần trả lời")
    p_qa.add_argument("--top-k", "-k", type=int, default=10, help="Số lượng kết quả trả về")
    p_qa.add_argument("--export", "-e", action="store_true", help="Xuất kết quả nộp bài")
    p_qa.add_argument("--fiftyone", "-fo", action="store_true", help="Mở FiftyOne để xem trực tiếp ảnh kết quả")
    p_qa.add_argument("--port", "-p", type=int, default=5151, help="Cổng port cho FiftyOne")
    p_qa.set_defaults(func=cmd_qa)

    # TRAKE command
    p_trake = subparsers.add_parser("trake", help="Tìm kiếm dạng TRAKE")
    p_trake.add_argument("--events", "-ev", type=str, required=True, help="Các sự kiện phân tách bởi dấu chấm phẩy ';'")
    p_trake.add_argument("--top-k", "-k", type=int, default=10, help="Số lượng kết quả trả về")
    p_trake.add_argument("--export", "-e", action="store_true", help="Xuất kết quả nộp bài")
    p_trake.add_argument("--fiftyone", "-fo", action="store_true", help="Mở FiftyOne để xem trực tiếp ảnh kết quả")
    p_trake.add_argument("--port", "-p", type=int, default=5151, help="Cổng port cho FiftyOne")
    p_trake.set_defaults(func=cmd_trake)

    # Test eval command
    p_eval = subparsers.add_parser("test-eval", help="Chạy unit test công thức chấm điểm AIC 2026")
    p_eval.set_defaults(func=cmd_test_eval)

    # Web App command
    p_app = subparsers.add_parser("app", help="Khởi động Web UI Streamlit")
    p_app.set_defaults(func=cmd_app)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
    else:
        args.func(args)

if __name__ == "__main__":
    main()
