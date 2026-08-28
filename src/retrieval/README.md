# Pipeline truy xuat

## KIS

```powershell
.\.venv\Scripts\python.exe -m src.retrieval.kis.cli `
  "mot nguoi dang mo laptop trong phong" `
  --features dataset/extracted/features `
  --mappings dataset/extracted/map-keyframes `
  --keyframes dataset/extracted/keyframes `
  --model ViT-B-32 --pretrained openai --top-k 100
```

## VQA

VQA la cau hoi mo. Query co the bao gom mo ta video va cau hoi; khong can danh sach candidate.

```powershell
.\.venv\Scripts\python.exe -m src.retrieval.vqa.cli `
  "Doan video ve mot chuong trinh tu thien cua cau lac bo FANA. Cau lac bo dang di trao qua tai mot xa thuoc tinh Khanh Hoa. Xa nay ten la gi?" `
  --answer-mode blip --top-k 20 `
  --vqa-model Salesforce/blip-vqa-base `
  --output submissions/vqa.csv
```

`--answer-mode none` chi truy xuat frame. `--answer-mode blip` sinh cau tra loi tu do tren tung frame ung vien.

Dung Qwen2-VL de so sanh voi BLIP:

```powershell
.\.venv\Scripts\python.exe -m src.retrieval.vqa.cli `
  "Xa trong anh nay ten la gi?" `
  --answer-mode qwen2-vl --top-k 20 `
  --vqa-model Qwen/Qwen2-VL-2B-Instruct `
  --output submissions/vqa-qwen2-vl.csv
```

Neu bo `--vqa-model`, CLI tu chon `Salesforce/blip-vqa-base` cho BLIP hoac
`Qwen/Qwen2-VL-2B-Instruct` cho Qwen2-VL. Ban Qwen2-VL 7B co the duoc chon bang
`--vqa-model Qwen/Qwen2-VL-7B-Instruct` neu may co du VRAM.

## TRAKE

```powershell
.\.venv\Scripts\python.exe -m src.retrieval.trake.cli `
  "van dong vien bat dau chay" `
  "van dong vien gim nhay" `
  "van dong vien bay qua xa" `
  "van dong vien tiep dat" `
  --top-k 100 --output submissions/trake.csv
```

TRAKE dung dynamic programming de chon frame tang dan theo thoi gian cho tung event.
