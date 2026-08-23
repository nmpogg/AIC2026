import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path
import os
import sys

# Đảm bảo đường dẫn gốc
sys.path.append(str(Path(__file__).resolve().parent))

from src.indexer import VideoDatasetIndexer
from src.text_encoder import ClipTextEncoder
from src.retriever import VideoRetriever
from src.evaluator import (
    compute_r_score_kis, compute_r_score_qa, compute_r_score_trake, compute_final_score
)
from src.submission import SubmissionExporter
from src.config import DATA_ROOT, CACHE_DIR, SUBMISSIONS_DIR

st.set_page_config(
    page_title="AIC 2026 - Video Retrieval & TRAKE System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich, modern aesthetics
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4F46E5, #06B6D4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #1E293B;
        border-radius: 12px;
        padding: 15px;
        border: 1px solid #334155;
        text-align: center;
    }
    .card-title {
        color: #94A3B8;
        font-size: 0.85rem;
    }
    .card-val {
        color: #38BDF8;
        font-size: 1.6rem;
        font-weight: bold;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
    }
    .result-badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        background: #0284C7;
        color: white;
        margin-right: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Khởi tạo Session State cho Indexer & Retriever
@st.cache_resource
def get_indexer(data_dir_str: str):
    data_path = Path(data_dir_str)
    indexer = VideoDatasetIndexer(data_root=data_path)
    if not indexer.load_from_cache():
        indexer.build_index()
    return indexer

@st.cache_resource
def get_text_encoder():
    encoder = ClipTextEncoder()
    return encoder

# Sidebar: Cấu hình hệ thống & Dữ liệu
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
    st.markdown("### ⚙️ Cấu hình Hệ thống")
    
    data_dir_input = st.text_input(
        "Thư mục dữ liệu (Data Root):",
        value=str(DATA_ROOT),
        help="Đường dẫn chứa keyframes, clip-features, objects, metadata"
    )
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        rebuild = st.button("🔄 Lập lại Index")
    with col_btn2:
        clear_cache = st.button("🗑️ Xoá Cache")
        
    if clear_cache:
        for f in CACHE_DIR.glob("*"):
            try:
                f.unlink()
            except Exception:
                pass
        st.success("Đã xóa cache thành công!")
        st.rerun()

    indexer = get_indexer(data_dir_input)
    if rebuild:
        with st.spinner("Đang quét và lập lại chỉ mục toàn bộ dữ liệu..."):
            indexer.build_index(force_rebuild=True)
            st.success("Đã cập nhật chỉ mục mới!")
            st.rerun()

    st.markdown("---")
    st.markdown("### 📊 Trạng thái Dữ liệu")
    if indexer._is_indexed:
        st.success(f"✅ Đã tải: **{len(indexer.samples):,}** Keyframes")
        st.info(f"📹 Tổng số: **{len(indexer.video_list)}** Videos")
    else:
        st.warning("⚠️ Chưa có dữ liệu keyframes. Hệ thống đang hoạt động ở chế độ Demo.")

    st.markdown("---")
    top_k_slider = st.slider("Số lượng kết quả (Top-K):", min_value=1, max_value=100, value=20)
    auto_trans = st.checkbox("🌐 Tự động dịch Tiếng Việt -> Anh", value=True)

# Main Dashboard Header
st.markdown('<div class="main-header">AIC 2026 Video Intelligence System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Hệ thống Tìm kiếm Video, Hỏi-Đáp Thị giác & Căn chỉnh Chuỗi Sự kiện (TRAKE)</div>', unsafe_allow_html=True)

text_encoder = get_text_encoder()
retriever = VideoRetriever(indexer=indexer, text_encoder=text_encoder)
exporter = SubmissionExporter()

# Tabs chính
tab_kis, tab_qa, tab_trake, tab_eval, tab_export = st.tabs([
    "🎯 1. Textual KIS",
    "❓ 2. Visual Q&A",
    "⏱️ 3. TRAKE (Temporal Alignment)",
    "📈 4. Chấm điểm & Đánh giá",
    "📦 5. Xuất File Nộp Bài"
])

# ----------------- TAB 1: TEXTUAL KIS -----------------
with tab_kis:
    st.subheader("🎯 Tìm kiếm chính xác theo văn bản (Textual KIS)")
    st.caption("Nhập mô tả sự kiện bằng ngôn ngữ tự nhiên để định vị video và khung hình chính xác.")
    
    col_q1, col_q2 = st.columns([4, 1])
    with col_q1:
        kis_query = st.text_input(
            "Nội dung mô tả sự kiện:",
            value="Tìm video về một diễn giả mặc áo đỏ phát biểu ngoài trời",
            key="kis_query_input"
        )
    with col_q2:
        kis_video_filter = st.text_input("Lọc Video ID (tuỳ chọn):", value="", placeholder="L01_V001")
        
    if st.button("🚀 Tìm kiếm KIS", key="btn_kis_search", type="primary"):
        with st.spinner("Đang tìm kiếm trong không gian vector CLIP..."):
            results = retriever.search_kis(
                kis_query, 
                top_k=top_k_slider, 
                video_filter=kis_video_filter if kis_video_filter else None
            )
            st.session_state["kis_results"] = results

    if "kis_results" in st.session_state and st.session_state["kis_results"]:
        results = st.session_state["kis_results"]
        st.success(f"Tìm thấy **{len(results)}** kết quả hàng đầu!")
        
        # Action bar
        col_act1, col_act2 = st.columns([3, 1])
        with col_act2:
            if st.button("📥 Xuất file nộp KIS (.csv)"):
                p = exporter.export_kis_query("kis_current", results)
                st.success(f"Đã xuất: `{p.name}`")

        # Grid view
        cols = st.columns(4)
        for i, res in enumerate(results):
            with cols[i % 4]:
                st.markdown(f"**Top #{i+1}** | Điểm: `{res.score}`")
                if res.filepath and os.path.exists(res.filepath):
                    st.image(res.filepath, use_container_width=True)
                else:
                    st.info(f"Frame ID: {res.frame_id}")
                st.markdown(f"**Video:** `{res.video_id}`  \n**Frame:** `{res.frame_id}`")
                if res.detected_objects:
                    st.caption("Objects: " + ", ".join(res.detected_objects[:3]))
                st.divider()

# ----------------- TAB 2: VISUAL Q&A -----------------
with tab_qa:
    st.subheader("❓ Truy vấn dạng Hỏi – Đáp (Visual Q&A)")
    st.caption("Tìm kiếm khoảnh khắc trong video và trích xuất câu trả lời cho câu hỏi.")
    
    col_qa1, col_qa2 = st.columns([3, 2])
    with col_qa1:
        qa_query = st.text_input("Mô tả sự kiện:", value="Lễ trao giải thưởng âm nhạc trên sân khấu")
    with col_qa2:
        qa_question = st.text_input("Câu hỏi cần trả lời:", value="Có bao nhiêu người lên sân khấu nhận giải?")

    if st.button("🚀 Tìm kiếm & Trả lời Q&A", key="btn_qa_search", type="primary"):
        with st.spinner("Đang phân tích khung hình và trích xuất câu trả lời..."):
            results = retriever.search_qa(qa_query, qa_question, top_k=top_k_slider)
            st.session_state["qa_results"] = results

    if "qa_results" in st.session_state and st.session_state["qa_results"]:
        results = st.session_state["qa_results"]
        st.success(f"Đã trích xuất **{len(results)}** câu trả lời tiềm năng!")
        
        # Grid view
        cols = st.columns(4)
        for i, res in enumerate(results):
            with cols[i % 4]:
                st.markdown(f"**Top #{i+1}** | Điểm: `{res.score}`")
                if res.filepath and os.path.exists(res.filepath):
                    st.image(res.filepath, use_container_width=True)
                st.markdown(f"**Video:** `{res.video_id}` | Frame: `{res.frame_id}`")
                st.markdown(f"💡 **Đáp án:** <span class='result-badge'>{res.answer}</span>", unsafe_allow_html=True)
                st.divider()

# ----------------- TAB 3: TRAKE -----------------
with tab_trake:
    st.subheader("⏱️ Căn chỉnh Chuỗi Sự kiện theo Thời gian (TRAKE)")
    st.caption("Truy xuất 1 video duy nhất và căn chỉnh các khoảnh khắc ngữ nghĩa (semantic keyframes) tuần tự theo tiến trình thời gian.")

    num_events = st.number_input("Số lượng mốc sự kiện (N):", min_value=2, max_value=8, value=4)
    
    default_events = [
        "Chạy đà: khoảnh khắc bàn chân đầu tiên chạm đất và bước qua khỏi vạch xuất phát",
        "Giậm nhảy: khoảnh khắc bàn chân giậm nhảy rời hoàn toàn khỏi mặt đất",
        "Bay qua xà: khoảnh khắc phần hông ở vị trí cao nhất so với xà",
        "Tiếp đất: khoảnh khắc lưng bắt đầu chạm vào đệm"
    ]

    event_inputs = []
    for j in range(num_events):
        val = default_events[j] if j < len(default_events) else f"Sự kiện {j+1}"
        ev = st.text_input(f"Khoảnh khắc {j+1} (Event {j+1}):", value=val, key=f"trake_ev_{j}")
        event_inputs.append(ev)

    if st.button("🚀 Thực hiện Căn chỉnh TRAKE", key="btn_trake_search", type="primary"):
        with st.spinner("Đang chạy thuật toán Temporal Dynamic Programming căn chỉnh chuỗi sự kiện..."):
            results = retriever.search_trake(event_inputs, top_k=top_k_slider)
            st.session_state["trake_results"] = results

    if "trake_results" in st.session_state and st.session_state["trake_results"]:
        results = st.session_state["trake_results"]
        st.success(f"Đã căn chỉnh thành công cho **{len(results)}** video ứng viên!")

        for i, res in enumerate(results[:5]):
            with st.expander(f"🏅 Top #{i+1}: Video **{res.video_id}** (Composite Score: {res.score})", expanded=(i==0)):
                st.markdown(f"**Chuỗi Frame Căn chỉnh:** `{' ➔ '.join(map(str, res.frame_ids))}`")
                
                # Hiển thị hàng ngang các keyframes tương ứng
                img_cols = st.columns(len(res.frame_ids))
                for j, (fid, img_path) in enumerate(zip(res.frame_ids, res.keyframes_paths)):
                    with img_cols[j]:
                        st.markdown(f"**Event {j+1}** (Frame `{fid}`)")
                        if img_path and os.path.exists(img_path):
                            st.image(img_path, use_container_width=True)
                        else:
                            st.info(f"Frame #{fid}")

# ----------------- TAB 4: EVALUATION & BENCHMARK -----------------
with tab_eval:
    st.subheader("📈 Đánh giá & Chấm điểm theo chuẩn AIC 2026")
    st.caption("Công cụ tính toán Điểm Tương Quan (R-Score) và Điểm Cuối Cùng (Final Score) theo đúng thể lệ.")

    st.markdown("""
    $$\\text{Final Score} = \\frac{1}{5} \\sum_{k \\in \\{1, 5, 20, 50, 100\\}} R@k$$
    """)

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown("#### 🧪 Thử nghiệm tính Final Score từ danh sách R-Scores")
        sample_scores_str = st.text_area(
            "Nhập danh sách R-Scores (tối đa 100 số phân tách bởi dấu phẩy):",
            value="0.5, 0.0, 0.8, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6",
            height=100
        )
        if st.button("📊 Tính toán Final Score"):
            try:
                scores_list = [float(x.strip()) for x in sample_scores_str.split(",") if x.strip()]
                # Padding đến 100 nếu cần
                eval_res = compute_final_score(scores_list)
                
                st.markdown("### Kết quả Đánh giá:")
                m_cols = st.columns(6)
                with m_cols[0]:
                    st.metric("🏆 Final Score", f"{eval_res['final_score']}")
                for idx, (k_tag, val) in enumerate(eval_res['r_at_k'].items(), 1):
                    with m_cols[idx]:
                        st.metric(k_tag, f"{val}")
            except Exception as e:
                st.error(f"Lỗi phân tích: {e}")

    with col_e2:
        st.markdown("#### 📋 Kiểm tra R-Score đơn lẻ:")
        eval_task_type = st.selectbox("Chọn dạng bài:", ["Textual KIS", "Visual Q&A", "TRAKE"])
        if eval_task_type == "Textual KIS":
            pred_v = st.text_input("Pred Video:", "L01_V001")
            pred_f = st.number_input("Pred Frame:", value=505)
            gt_v = st.text_input("GT Video:", "L01_V001")
            gt_start = st.number_input("GT Start Frame:", value=500)
            gt_end = st.number_input("GT End Frame:", value=510)
            if st.button("Chấm R-Score KIS"):
                score = compute_r_score_kis(pred_v, pred_f, gt_v, (gt_start, gt_end))
                st.metric("R-Score", f"{score}")

# ----------------- TAB 5: EXPORT SUBMISSION -----------------
with tab_export:
    st.subheader("📦 Xuất Gói Nộp Bài Hoàn Chỉnh (ZIP)")
    st.caption("Quản lý các file CSV dự đoán và đóng gói thành file ZIP chuẩn nộp ban giám khảo.")

    sub_files = list(SUBMISSIONS_DIR.glob("*.csv"))
    if sub_files:
        st.write(f"Tìm thấy **{len(sub_files)}** file dự đoán đã tạo:")
        for f in sub_files:
            st.code(f"{f.name} ({f.stat().st_size} bytes)")
        
        if st.button("📦 Đóng gói ZIP (FINAL_SUBMISSION.zip)", type="primary"):
            zip_path = exporter.package_submission_zip(sub_files)
            st.success(f"Đã đóng gói thành công: `{zip_path.name}`!")
            with open(zip_path, "rb") as fp:
                st.download_button(
                    label="⬇️ Tải file ZIP nộp bài",
                    data=fp,
                    file_name="AIC2026_FINAL_SUBMISSION.zip",
                    mime="application/zip"
                )
    else:
        st.info("Chưa có file CSV nộp bài nào được xuất. Hãy thực hiện tìm kiếm ở các Tab 1, 2, 3 và bấm xuất file.")
