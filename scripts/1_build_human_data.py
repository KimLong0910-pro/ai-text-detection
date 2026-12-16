import os
import re
import json
from datasets import load_dataset
from tqdm import tqdm

OUT_FILE = "data/processed/goc_2k.jsonl"
TARGET_SAMPLES = 2000
MIN_WORDS = 125
MAX_WORDS = 175

# Loại bỏ tag nguồn báo, số điện thoại, sao kê tiền ủng hộ, ký tự escape thừa
BAD_PATTERNS = re.compile(
    r"^\([^)]{2,25}\)\s*[-–:]?\s*|"          # (HQ Online)- , (NLĐO) -
    r"\b(ĐT|SĐT|STK|PV|TTXVN|VOV|VTV|NLĐO|TTO|VNE)\b|"
    r"\d{1,3}(\.\d{3}){2,}\s*(đồng|VNĐ|USD)|" # Số tiền lớn như 1.525.233.000 đồng
    r"0\d{2,3}[\.\s-]?\d{3}[\.\s-]?\d{3,4}|" # Số điện thoại
    r"https?://\S+|www\.\S+",
    re.IGNORECASE
)


def clean_and_filter(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Loại bỏ nếu chứa mẫu rác báo chí / sao kê
    if BAD_PATTERNS.search(text):
        return ""
    # Xóa dấu backslash escape thừa như \"tăng quyền\" -> "tăng quyền"
    text = text.replace('\\"', '"')
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    if not (MIN_WORDS <= len(words) <= MAX_WORDS):
        return ""
    if text[-1] not in ".!?":
        return ""

    # Tỷ lệ chữ số < 2% (loại bỏ tin thống kê, nghị quyết, ngày tháng dày đặc)
    if sum(c.isdigit() for c in text) / len(text) > 0.02:
        return ""
    # Tỷ lệ chữ viết hoa < 8% (loại bỏ đoạn dày đặc tên riêng, cơ quan, địa danh)
    if sum(c.isupper() for c in text) / len(text) > 0.08:
        return ""
    # Phải có ít nhất 3 câu hoàn chỉnh trong cùng 1 dòng gốc (đảm bảo mạch văn liền lạc 100%)
    sentences = [s for s in re.split(r"[.!?]+", text) if len(s.split()) >= 5]
    if len(sentences) < 3:
        return ""

    return text


def main():
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    ds = load_dataset("vietgpt/binhvq_news_vi", split="train", streaming=True)

    samples = []
    seen_prefixes = set()
    scanned = 0

    pbar = tqdm(total=TARGET_SAMPLES, desc="Tạo goc.jsonl (binhvq)")

    for row in ds:
        scanned += 1
        if scanned % 5000 == 0:
            pbar.set_postfix_str(f"duyệt {scanned:,} dòng")

        # Chỉ lấy các dòng gốc vốn dĩ đã là 1 đoạn văn hoàn chỉnh, TUYỆT ĐỐI không ghép dòng
        cleaned = clean_and_filter(row.get("text", ""))
        if not cleaned:
            continue

        prefix = cleaned[:80]
        if prefix in seen_prefixes:
            continue
        seen_prefixes.add(prefix)

        samples.append({
            "id": f"human_{len(samples) + 1:05d}",
            "text": cleaned,
            #"n_words": len(cleaned.split())
        })
        pbar.update(1)

        if len(samples) >= TARGET_SAMPLES:
            break

    pbar.close()

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for item in samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Hoàn tất! Đã lưu {len(samples)} mẫu (3 cột: id, text, từ {scanned:,} dòng thô) vào {OUT_FILE}")


if __name__ == "__main__":
    main()