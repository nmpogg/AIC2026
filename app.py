"""Giao diện Streamlit chạy trực tiếp toàn bộ pipeline truy xuất AIC2026."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DEFAULT_FEATURES = ROOT / "dataset/extracted/features-vit-b32"
DEFAULT_MAPPINGS = ROOT / "dataset/extracted/map-keyframes"
DEFAULT_KEYFRAMES = ROOT / "dataset/extracted/keyframes"

st.set_page_config(page_title="AIC2026 retrieval", page_icon=":material/search:", layout="wide")
st.title("AIC2026 retrieval pipeline")

# Xóa phần kết quả đang hiển thị nhưng giữ nguyên model đã tải.
with st.container(horizontal=True, horizontal_alignment="right"):
    clear_screen = st.button(
        "Clear Screen",
        icon=":material/clear_all:",
        disabled="results" not in st.session_state,
    )
if clear_screen:
    st.session_state.pop("results", None)
    st.session_state.pop("task", None)
    st.rerun()
st.caption("Nhập truy vấn và chạy trực tiếp KIS, VQA hoặc TRAKE — không cần tạo CSV trước.")


@st.cache_resource(show_spinner=False)
def load_pipeline(task: str, features: str, mappings: str, keyframes: str, model: str,
                  pretrained: str, device: str, answer_mode: str, vqa_model: str):
    """Khởi tạo pipeline khi người dùng chủ động bấm nút tải model.

    Các import ML nằm bên trong hàm để mở trang Streamlit không phải nạp Torch,
    OpenCLIP hay Transformers trước khi người dùng cần chúng.
    """
    common = (Path(features), Path(mappings), Path(keyframes), model, pretrained, device or None)
    if task == "KIS":
        from src.retrieval.kis.pipeline import KisPipeline
        return KisPipeline(*common, chunk_size=8192)
    if task == "TRAKE":
        from src.retrieval.trake.pipeline import TrakePipeline
        return TrakePipeline(*common)
    from src.retrieval.vqa.pipeline import BlipVqaAnswerer, VqaPipeline
    pipeline = VqaPipeline(*common)
    if answer_mode == "BLIP":
        pipeline.answerer = BlipVqaAnswerer(vqa_model, device or None)
    return pipeline


def results_dataframe(task: str, results) -> pd.DataFrame:
    if task == "KIS":
        return pd.DataFrame([{"video_id": r.video_id, "frame_id": r.frame_id,
                              "score": r.score, "filepath": r.filepath or ""} for r in results])
    if task == "VQA":
        return pd.DataFrame([{"video_id": r.video_id, "frame_id": r.frame_id,
                              "score": r.score, "answer": r.answer or "", "filepath": r.filepath or ""}
                             for r in results])
    rows = [{"video_id": r.video_id, **{f"frame_id_{i + 1}": frame for i, frame in enumerate(r.frame_ids)},
             "score": r.score} for r in results]
    return pd.DataFrame(rows)


def submission_bytes(task: str, results) -> bytes:
    output = io.StringIO()
    writer = csv.writer(output)
    if task == "KIS":
        writer.writerow(["video_id", "frame_id"])
        for r in results:
            writer.writerow([r.video_id, r.frame_id])
    elif task == "VQA":
        writer.writerow(["video_id", "frame_id", "answer"])
        for r in results:
            writer.writerow([r.video_id, r.frame_id, r.answer or ""])
    else:
        count = len(results[0].frame_ids) if results else 0
        writer.writerow(["video_id", *[f"frame_id_{i + 1}" for i in range(count)]])
        for r in results:
            writer.writerow([r.video_id, *r.frame_ids])
    return output.getvalue().encode("utf-8")


with st.sidebar:
    st.header("Cấu hình model")
    task = st.selectbox("Tác vụ", ["KIS", "VQA", "TRAKE"])
    features = st.text_input("Thư mục features", str(DEFAULT_FEATURES))
    mappings = st.text_input("Thư mục mappings", str(DEFAULT_MAPPINGS))
    keyframes = st.text_input("Thư mục keyframes", str(DEFAULT_KEYFRAMES))
    top_k = st.number_input("Số kết quả", min_value=1, max_value=500, value=10, step=1)
    model = st.selectbox("Model CLIP", ["ViT-B-32", "ViT-B-16", "ViT-L-14"])
    pretrained = st.selectbox("Pretrained", ["openai", "laion2b_s34b_b79k"])
    device_choice = st.selectbox("Thiết bị", ["Tự động", "CPU", "CUDA"])
    device = {"Tự động": "", "CPU": "cpu", "CUDA": "cuda"}[device_choice]
    answer_mode = "BLIP"
    vqa_model = "Salesforce/blip-vqa-base"
    if task == "VQA":
        answer_mode = st.selectbox("Chế độ trả lời", ["BLIP", "Không trả lời"])
        vqa_model = st.selectbox(
            "Model VQA",
            ["Salesforce/blip-vqa-base", "Salesforce/blip-vqa-capfilt-large"],
            disabled=answer_mode != "BLIP",
        )

    config = {
        "task": task, "features": features, "mappings": mappings, "keyframes": keyframes,
        "model": model, "pretrained": pretrained, "device": device,
        "answer_mode": answer_mode, "vqa_model": vqa_model,
    }
    loaded_config = st.session_state.get("loaded_config")
    config_is_loaded = loaded_config == config and "pipeline" in st.session_state
    load_clicked = st.button(
        "Tải lại model" if loaded_config else "Tải model",
        type="primary", icon=":material/download:", width="stretch",
    )
    if config_is_loaded:
        st.success(f"Đã tải: {loaded_config['task']} · {loaded_config['model']}")
    elif loaded_config:
        st.warning("Cấu hình đã thay đổi. Cần tải lại model.")
    else:
        st.info("Chưa tải model")

if load_clicked:
    try:
        with st.spinner("Đang tải model và xây dựng index..."):
            pipeline = load_pipeline(
                config["task"], config["features"], config["mappings"], config["keyframes"],
                config["model"], config["pretrained"], config["device"],
                config["answer_mode"], config["vqa_model"],
            )
        st.session_state["pipeline"] = pipeline
        st.session_state["loaded_config"] = config
        st.session_state.pop("results", None)
        st.rerun()
    except Exception as exc:
        st.error(f"Không thể tải model: {exc}")

placeholder = "Mô tả frame cần tìm..." if task != "TRAKE" else "Mỗi event một dòng, theo thứ tự thời gian..."
with st.form("query_form"):
    query = st.text_area("Truy vấn", placeholder=placeholder, height=110)
    submitted = st.form_submit_button("Chạy pipeline", type="primary", icon=":material/play_arrow:")

if submitted:
    query = query.strip()
    if not query:
        st.warning("Vui lòng nhập truy vấn.")
    else:
        pipeline = st.session_state.get("pipeline")
        loaded_config = st.session_state.get("loaded_config")
        if pipeline is None:
            st.warning("Hãy chọn cấu hình rồi bấm `Tải model` trước khi chạy truy vấn.")
        elif loaded_config != config:
            st.warning("Cấu hình hiện tại khác model đã tải. Hãy bấm `Tải lại model`.")
        else:
            try:
                with st.spinner("Đang chạy pipeline..."):
                    results = (pipeline.search(
                        [line.strip() for line in query.splitlines() if line.strip()], int(top_k)
                    ) if task == "TRAKE" else pipeline.search(query, int(top_k)))
                st.session_state["results"] = results
                st.session_state["task"] = task
            except Exception as exc:
                st.error(f"Không thể chạy pipeline: {exc}")

results = st.session_state.get("results")
if results is not None:
    current_task = st.session_state["task"]
    st.subheader(f"Kết quả {current_task} ({len(results)})")
    st.dataframe(
        results_dataframe(current_task, results),
        hide_index=True,
        width="stretch",
        height=260,
    )
    if current_task != "TRAKE":
        image_results = [
            result for result in results
            if result.filepath and Path(result.filepath).exists()
        ][:20]
        if image_results:
            st.subheader("Keyframe previews")
            for start in range(0, len(image_results), 4):
                row = image_results[start:start + 4]
                columns = st.columns(4, gap="small")
                for column, result in zip(columns, row):
                    with column:
                        with st.container(border=True, gap="small"):
                            st.image(result.filepath, width="stretch")
                            st.caption(
                                f"{result.video_id} · frame {result.frame_id}\n"
                                f"score {result.score:.4f}"
                            )
                            if current_task == "VQA" and result.answer:
                                st.write(result.answer)
        elif results:
            st.caption("Không tìm thấy file ảnh keyframe để hiển thị.")
    else:
        st.caption("TRAKE trả về chuỗi frame theo từng video; không hiển thị gallery ảnh.")
    st.download_button("Xuất submission CSV", submission_bytes(current_task, results),
                       file_name=f"{current_task.lower()}_submission.csv", mime="text/csv",
                       type="primary", icon=":material/download:")
