import open_clip

output_file = "open_clip_models.txt"

all_models = open_clip.list_models()
all_pretrained = open_clip.list_pretrained()

with open(output_file, "w", encoding="utf-8") as f:
    f.write("=" * 70 + "\n")
    f.write(f"TỔNG SỐ KIẾN TRÚC MODEL HỖ TRỢ: {len(all_models)}\n")
    f.write(f"TỔNG SỐ CẶP CHECKPOINT (MODEL + PRETRAINED): {len(all_pretrained)}\n")
    f.write("=" * 70 + "\n\n")

    f.write("--- 1. DANH SÁCH TOÀN BỘ KIẾN TRÚC MODEL ---\n")
    for model in all_models:
        f.write(f"- {model}\n")

    f.write("\n" + "=" * 70 + "\n\n")
    f.write("--- 2. DANH SÁCH CHI TIẾT (MODEL_NAME | PRETRAINED_TAG) ---\n")
    f.write(f"{'Model Name':<35} | {'Pretrained Tag'}\n")
    f.write("-" * 70 + "\n")
    for model, tag in all_pretrained:
        f.write(f"{model:<35} | {tag}\n")

print(f"Đã lưu danh sách thành công vào: {output_file}")