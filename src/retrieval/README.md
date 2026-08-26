# Textual KIS

Pipeline này tìm keyframe gần nhất với mô tả text bằng cosine similarity:

```text
text query → OpenCLIP text vector → cosine search → video_id, frame_idx
```

Chạy từ thư mục gốc project:

```powershell
.\.venv\Scripts\python.exe -m src.retrieval.kis_cli `
  "một người đang mở laptop trong phòng" `
  --features dataset/extracted/features `
  --mappings dataset/extracted/map-keyframes `
  --keyframes dataset/extracted/keyframes `
  --model ViT-B-32 `
  --pretrained openai `
  --device cuda `
  --top-k 100 `
  --output submissions/kis_debug.csv `
  --submission submissions/kis_submission.csv
```

Các file `.npy` phải được tạo bằng cùng model/checkpoint với text encoder. Ví dụ:

```text
features-vit-b32  ↔  --model ViT-B-32 --pretrained openai
features-vit-l14  ↔  --model ViT-L-14 --pretrained openai
features-siglip   ↔  --model ViT-B-16-SigLIP --pretrained webli
```

`frame_id` trong kết quả là `frame_idx` thật đọc từ mapping CSV, không phải số thứ tự JPG. Pipeline giữ tối đa Top-K bằng heap và đọc `.npy` theo memory-map/chunk để giảm RAM.

Đây là baseline trên tập keyframe đã trích xuất. Muốn tăng độ chính xác frame, cần giảm `--every-seconds` khi tạo keyframe hoặc thêm bước refinement đọc lại đoạn video quanh các kết quả đứng đầu.
