# 🚀 AIC 2026 - Video Retrieval, Q&A & TRAKE System

Hệ thống hoàn chỉnh xây dựng cho **Hội thi Thử thách Trí tuệ Nhân tạo TP.HCM 2026 (AIC 2026)**, giải quyết trọn vẹn cả 3 bài toán của vòng sơ tuyển:
1. **Textual KIS (Known Item Search)**: Tìm kiếm video và khung hình chính xác theo văn bản mô tả.
2. **Visual Q&A (Question Answering)**: Định vị khoảnh khắc và trích xuất/trả lời câu hỏi thị giác.
3. **TRAKE (Temporal Retrieval & Alignment of Key Events)**: Truy xuất video và căn chỉnh chuỗi $N$ sự kiện theo trật tự thời gian (Temporal Dynamic Programming).
4. **Scoring Engine**: Chấm điểm $R\text{-Score}$ và $Final\ Score$ ($R@1, R@5, R@20, R@50, R@100$) chuẩn 100% thể lệ.
5. **Interactive Web Dashboard**: Giao diện trực quan Streamlit hiện đại xem ảnh keyframe, timeline TRAKE và xuất file nộp bài ZIP.

---

## 📁 Cấu trúc Thư mục

```text
AIC/
├── .venv/                      # Môi trường ảo Python
├── src/
│   ├── config.py               # Cấu hình đường dẫn dữ liệu & tham số
│   ├── dataset.py              # Data structures & Classes
│   ├── indexer.py              # Quét dữ liệu, nạp CLIP .npy, build cache
│   ├── text_encoder.py         # Mã hóa văn bản với CLIP ViT-B/32 & dịch đa ngữ
│   ├── retriever.py            # Engine tìm kiếm KIS, Q&A và thuật toán TRAKE
│   ├── evaluator.py            # Chấm điểm R-Score & Final Score
│   └── submission.py           # Xuất file nộp bài CSV/ZIP
├── tests/
│   └── test_evaluator.py       # Unit test cho công thức chấm điểm
├── app.py                      # Giao diện Web Dashboard tương tác (Streamlit)
├── main.py                     # CLI Script điều khiển từ dòng lệnh
├── requirements.txt            # Danh sách thư viện cần thiết
└── docs/                       # Tài liệu hướng dẫn & thể lệ cuộc thi
```

---

## ⚡ Hướng Dẫn Sử Dụng

### 1. Kích hoạt môi trường ảo
```powershell
# Trên Windows PowerShell:
.\.venv\Scripts\Activate.ps1
```

### 2. Lập chỉ mục dữ liệu (Indexing)
Hệ thống tự động quét các thư mục `keyframes`, `clip-features`, `objects`, `metadata`:
```powershell
python main.py index --data-dir "D:\AICBaseline"
```
*(Chỉ mục sẽ được lưu vào `cache/` để nạp tức thì trong các lần chạy sau).*

---

### 3. Tìm kiếm từ Dòng lệnh (CLI)

#### 🎯 Textual KIS:
```powershell
python main.py kis -q "Tìm video về một diễn giả mặc áo đỏ phát biểu ngoài trời" -k 10 --export
```

#### ❓ Visual Q&A:
```powershell
python main.py qa -q "Lễ trao giải âm nhạc trên sân khấu" -ques "Có bao nhiêu người lên sân khấu?" -k 10 --export
```

#### ⏱️ TRAKE (Chuỗi sự kiện cách nhau bởi `;`):
```powershell
python main.py trake -ev "Chạy đà; Giậm nhảy; Bay qua xà; Tiếp đất" -k 10 --export
```

#### 🧪 Chạy Unit Test Chấm Điểm:
```powershell
python main.py test-eval
```

---

### 4. Khởi chạy Giao diện Web Trực quan (Streamlit Dashboard)
```powershell
python main.py app
# hoặc
streamlit run app.py
```
Truy cập trình duyệt tại: `http://localhost:8501` để trải nghiệm tìm kiếm tương tác, xem ảnh keyframe, duyệt chuỗi timeline TRAKE và tải file nộp bài ZIP chỉ với 1 cú nhấp chuột.
