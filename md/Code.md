## Cấu trúc thư mục
```bash
ai-text-detection/
├── data/
│   └── processed/               # Các file .jsonl đầu ra (ignored trên Git)
│       ├── human_binhvq_10k.jsonl      # 10.000 mẫu văn bản người viết đã làm sạch
│       └── hybrid_binhvq_test.jsonl    # 15 mẫu dữ liệu lai chạy thử nghiệm
├── scripts/
│   ├── build_human_data.py      # Script lọc và làm sạch 10.000 mẫu Human
│   └── build_hybrid_data.py     # Script gọi Ollama sinh dữ liệu Hybrid
├── tests/
│   ├── validate_dataset.py      # Kiểm tra tính toàn vẹn cấu trúc dữ liệu
│   └── inspect_samples.py       # Kiểm tra chi tiết văn phong và gắn cờ mẫu lỗi
├── .gitignore                   # Loại trừ venv, .DS_Store và dữ liệu lớn
├── requirements.txt             # Danh sách thư viện Python của dự án
├── Code.md                      # Tổng hợp lại code
└── README.md                    # Tài liệu hướng dẫn toàn bộ dự án
 ```

### build_human_data.py
```py
import json
import os
import random
import re
import unicodedata

from datasets import load_dataset
from huggingface_hub import HfApi
from tqdm import tqdm

HF_DATASET_NAME = "vietgpt/binhvq_news_vi"
OUTPUT_FILE = "data/processed/human_binhvq_10k.jsonl"
TARGET_SAMPLES = 10000
MIN_WORDS = 150
MAX_WORDS = 400


def clean_sentence(raw_text: str) -> str:
    text = unicodedata.normalize("NFC", raw_text).strip()
    if re.match(r"^(Ảnh\s*:|Xem thêm|Đọc thêm|Tin liên quan|\(Ảnh)", text, re.IGNORECASE):
        return ""

    text = re.sub(r"\s+([.,!?;:%\)\]\}])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    text = re.sub(r'"\s*([^"]+?)\s*"', r'"\1"', text)
    text = re.sub(r"\s+-\s+", "-", text)
    text = re.sub(r"\s+", " ", text).strip()

    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def extract_text_from_row(row: dict) -> str:
    for key in ("text", "content", "article", "document"):
        if key in row and isinstance(row[key], str) and row[key].strip():
            return row[key]
    str_vals = [v for v in row.values() if isinstance(v, str)]
    return max(str_vals, key=len) if str_vals else ""


def main():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    api = HfApi()
    repo_files = api.list_repo_files(HF_DATASET_NAME, repo_type="dataset")
    parquet_files = sorted([f for f in repo_files if f.endswith(".parquet")])

    # Dùng đúng 5 file đầu tiên đã tải sẵn trong cache (không tốn mạng/dung lượng)
    target_shards = parquet_files[:5]
    print(f"Đang nạp từ cache ({len(target_shards)} shards)...")
    ds = load_dataset(HF_DATASET_NAME, data_files=target_shards, split="train")

    paragraphs = []
    seen_texts = set()
    buffer_sentences = []
    buffer_words = 0

    pbar = tqdm(total=TARGET_SAMPLES, desc="Gom & lọc đoạn văn")
    for row in ds:
        raw = extract_text_from_row(row)
        if not raw:
            continue

        sent = clean_sentence(raw)
        if not sent or not sent.endswith((".", "!", "?", '"', "”")):
            continue

        words_in_sent = len(sent.split())
        if words_in_sent < 5:
            continue

        # Gom các câu liền kề cho đến khi đạt khung 150 - 400 từ
        if buffer_words + words_in_sent <= MAX_WORDS:
            buffer_sentences.append(sent)
            buffer_words += words_in_sent
        else:
            if buffer_words >= MIN_WORDS:
                full_para = " ".join(buffer_sentences)
                if full_para not in seen_texts:
                    seen_texts.add(full_para)
                    paragraphs.append(full_para)
                    pbar.update(1)
                    if len(paragraphs) >= TARGET_SAMPLES:
                        break
            buffer_sentences = [sent]
            buffer_words = words_in_sent

    pbar.close()

    # Xáo trộn ngẫu nhiên các đoạn văn hoàn chỉnh sau khi đã gom xong
    random.Random(42).shuffle(paragraphs)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for idx, text in enumerate(paragraphs):
            record = {
                "id": f"human_binhvq_{idx:05d}",
                "source_file": "binhvq_5shards_grouped",
                "source": "binhvq_news_vi",
                "label": 0,
                "word_count": len(text.split()),
                "text": text,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Hoàn tất! Đã lưu {len(paragraphs)} mẫu sạch vào {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
```

### build_hybrid_data.py
```py
import json
import os
import random
import re
import time
import unicodedata

import requests
from tqdm import tqdm

INPUT_FILE = "data/processed/human_binhvq_10k.jsonl"
OLLAMA_URL = "http://localhost:11434/api/generate"

# Bật True để test 90 mẫu (30 mẫu/model). Khi chạy thật 10.000 mẫu để False.
IS_TEST_MODE = False

if IS_TEST_MODE:
    OUTPUT_FILE = "data/processed/hybrid_binhvq_test.jsonl"
    START_INDEX = 0
    END_INDEX = 90
    MODEL_BATCHES = [
        ("qwen2.5:7b", 0, 30),
        ("gemma2:9b", 30, 60),
        ("llama3.1:8b", 60, 90),
    ]
else:
    OUTPUT_FILE = "data/processed/hybrid_binhvq_10k.jsonl"
    START_INDEX = 0
    END_INDEX = 10000
    MODEL_BATCHES = [
        ("qwen2.5:7b", 0, 3334),
        ("gemma2:9b", 3334, 6667),
        ("llama3.1:8b", 6667, 10000),
    ]

REFUSAL_PATTERNS = (
    "tôi không thể",
    "xin lỗi",
    "i cannot",
    "i can't",
    "as an ai",
    "dưới đây là",
    "phần viết tiếp",
)


def get_model_for_index(idx: int) -> str:
    for model_name, start, end in MODEL_BATCHES:
        if start <= idx < end:
            return model_name
    return MODEL_BATCHES[0][0]


def find_sentence_cut(words: list, target_ratio: float) -> int:
    target_idx = max(25, int(len(words) * target_ratio))
    best_idx = None
    min_dist = 999
    for i in range(max(25, target_idx - 25), min(len(words) - 20, target_idx + 25)):
        if words[i].endswith((".", "!", "?")):
            dist = abs(i - target_idx)
            if dist < min_dist:
                min_dist = dist
                best_idx = i + 1
    return best_idx if best_idx is not None else target_idx


def call_ollama(
    model_name: str,
    prefix_text: str,
    target_words: int = 90,
    temperature: float = 0.7,
    seed: int = 42,
) -> str:
    prompt = (
        "Bạn là một cây bút báo chí tiếng Việt. Hãy viết tiếp đoạn văn sau khoảng 2 đến 3 câu "
        "một cách tự nhiên, giữ nguyên văn phong, ngữ cảnh và không lặp lại câu đã cho. "
        f"Chỉ trả về đoạn văn xuôi viết tiếp bằng tiếng Việt chuẩn (khoảng {target_words} từ), "
        "tuyệt đối không dùng gạch đầu dòng, không in đậm và không thêm lời dẫn:\n\n"
        f"{prefix_text}"
    )
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "1m",
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "num_predict": 150,
            "seed": seed,
        },
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def clean_ai_output(text: str, prefix_text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    if text.startswith(prefix_text):
        text = text[len(prefix_text) :].strip()

    text = re.sub(r"^(Tiếp theo:|Phần viết tiếp:)\s*", "", text, flags=re.IGNORECASE)
    # Xóa sạch ký tự định dạng Markdown (*, #, `) và gạch đầu dòng để tránh mô hình học vẹt
    text = re.sub(r"[*#`]+", "", text)
    text = re.sub(r"(^|\n)\s*[-•]\s+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Cắt bỏ câu bị ngắt lửng ở cuối nếu chạm trần num_predict
    if text and not text.endswith((".", "!", "?", '"', "”")):
        last_punct = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
        if last_punct != -1 and last_punct > len(text) * 0.4:
            text = text[: last_punct + 1].strip()

    return text


def is_valid_ai_output(ai_part: str) -> bool:
    words = ai_part.split()
    if len(words) < 25:
        return False

    lower_head = ai_part[:80].lower()
    if any(p in lower_head for p in REFUSAL_PATTERNS):
        return False

    # Chặn ký tự tiếng Trung/Nhật/Hàn (lỗi đặc trưng của Qwen)
    if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", ai_part):
        return False

    # Chặn từ viết thường không dấu ngoại lai (như "pasang") không thuộc âm tiết tiếng Việt
    foreign_lowercase = [
        w.strip(".,!?;:\"'()")
        for w in words
        if re.fullmatch(r"[a-z]{5,}", w.strip(".,!?;:\"'()"))
        and not re.search(r"(nh|ng|ch|th|tr|ph|kh|gh|gi|qu|ươ|ưa|uô|iê|yê)", w.lower())
    ]
    if len(foreign_lowercase) >= 1:
        return False

    return True


def load_done_ids(filepath: str) -> set:
    if not os.path.exists(filepath):
        return set()
    done = set()
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["parent_human_id"])
            except Exception:  # noqa: S112
                continue
    return done


def main():
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Chưa tìm thấy {INPUT_FILE}. Bạn cần bấm Play file scripts/build_human_data.py trước!"
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        human_records = [json.loads(line) for line in f]

    done_ids = load_done_ids(OUTPUT_FILE)
    print(
        f"Chế độ Test: {IS_TEST_MODE} | Đã có: {len(done_ids)} mẫu | Chạy [{START_INDEX}, {END_INDEX})..."
    )

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "a", encoding="utf-8") as out:
        for idx in tqdm(range(START_INDEX, END_INDEX), desc="Sinh Hybrid (binhvq)"):
            rec = human_records[idx]
            if rec["id"] in done_ids:
                continue

            rng = random.Random(42 + idx)
            words = rec["text"].split()
            cut_idx = find_sentence_cut(words, rng.uniform(0.25, 0.45))
            human_prefix = " ".join(words[:cut_idx])

            primary_model = get_model_for_index(idx)
            # Thử lại tối đa 3 lần trên đúng model đang nằm sẵn trong RAM để tránh tràn 16GB
            attempts = [
                (primary_model, 0.70, 42 + idx),
                (primary_model, 0.85, 10042 + idx),
                (primary_model, 0.95, 20042 + idx),
            ]

            ai_part = ""
            for model_name, temp, seed in attempts:
                try:
                    raw_ai = call_ollama(
                        model_name,
                        human_prefix,
                        target_words=90,
                        temperature=temp,
                        seed=seed,
                    )
                    cleaned = clean_ai_output(raw_ai, human_prefix)
                    if is_valid_ai_output(cleaned):
                        ai_part = cleaned
                        break
                except Exception as e:  # noqa: BLE001
                    print(f"\n[Chờ 3s thử lại {rec['id']} với {model_name}]: {e}")
                    time.sleep(3)

            if not ai_part:
                print(f"\n[Bỏ qua mẫu {rec['id']}] Không thể sinh hợp lệ sau 3 lần thử.")
                continue

            ai_words = ai_part.split()
            human_words = human_prefix.split()
            full_words = human_words + ai_words
            word_labels = [0] * len(human_words) + [1] * len(ai_words)

            hybrid_record = {
                "id": f"hybrid_binhvq_{idx:05d}",
                "parent_human_id": rec["id"],
                "generator_model": primary_model,
                "label": 2,
                "boundary_word_idx": len(human_words),
                "human_part": human_prefix,
                "ai_part": ai_part,
                "text": " ".join(full_words),
                "word_labels": word_labels,
            }
            out.write(json.dumps(hybrid_record, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
```

### validate_dataset.py
```py
import json
import os


def validate_jsonl(filepath: str, is_hybrid: bool = False):
    if not os.path.exists(filepath):
        print(f"[{filepath}] Chưa tồn tại file này (bỏ qua).")
        return

    seen_ids = set()
    seen_texts = set()
    model_counts = {}
    errors = 0
    total = 0

    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            total += 1
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                errors += 1
                continue

            if item["id"] in seen_ids or item["text"] in seen_texts:
                errors += 1
            seen_ids.add(item["id"])
            seen_texts.add(item["text"])

            words = item["text"].split()
            if len(words) < 50:
                errors += 1

            if is_hybrid:
                b_idx = item["boundary_word_idx"]
                if len(words) != len(item["word_labels"]):
                    errors += 1
                elif not (
                    all(x == 0 for x in item["word_labels"][:b_idx])
                    and all(x == 1 for x in item["word_labels"][b_idx:])
                ):
                    errors += 1
                m = item["generator_model"]
                model_counts[m] = model_counts.get(m, 0) + 1

    print(f"[{filepath}] Tổng dòng: {total} | Số lỗi: {errors}")
    if is_hybrid:
        print("   -> Phân bố model:", model_counts)


if __name__ == "__main__":
    validate_jsonl("data/processed/human_binhvq_10k.jsonl", is_hybrid=False)
    validate_jsonl("data/processed/hybrid_binhvq_test.jsonl", is_hybrid=True)
    validate_jsonl("data/processed/hybrid_binhvq_part1_long.jsonl", is_hybrid=True)
    validate_jsonl("data/processed/hybrid_binhvq_10k.jsonl", is_hybrid=True)
```

### inspect_samples.py
```py
import json
import os
import random
import re
from collections import defaultdict

HUMAN_FILE = "data/processed/human_binhvq_10k.jsonl"
# Đổi thành "data/processed/hybrid_binhvq_part1_long.jsonl" khi kiểm tra bản chạy thật 5.000 mẫu
HYBRID_FILE = "data/processed/hybrid_binhvq_test.jsonl"

MAX_HUMAN_GOOD_DISPLAY = 0  # Số mẫu Human tốt muốn in thử
MAX_HUMAN_BAD_DISPLAY = 0 # Số mẫu Human lỗi muốn in thử
MAX_HYBRID_DISPLAY = 15
USE_COLORS = True  # Tô màu phân biệt trên Terminal macOS

# Mã màu ANSI cho Terminal
C_RESET = "\033[0m" if USE_COLORS else ""
C_HUMAN = "\033[96m" if USE_COLORS else ""  # Xanh lơ nhạt: Phần người viết
C_AI = "\033[92m" if USE_COLORS else ""  # Xanh lá nhạt: Phần AI viết tiếp
C_MARKER = "\033[1;93m" if USE_COLORS else ""  # Vàng đậm: Mốc ranh giới chuyển tiếp
C_WARN = "\033[91m" if USE_COLORS else ""  # Đỏ chữ: Cảnh báo lỗi
C_ERR_BG = (
    "\033[1;41;97m" if USE_COLORS else "【"
)  # Nền đỏ chữ trắng: Bôi đậm đúng chỗ lỗi
C_ERR_END = "\033[0m" if USE_COLORS else "】"
C_NOTE = "\033[95m" if USE_COLORS else ""  # Tím nhạt: Nhận xét phân tích

LLM_CHAT_ARTIFACTS = (
    "dưới đây là",
    "phần viết tiếp",
    "tiếp theo:",
    "tôi không thể",
    "xin lỗi",
    "là một mô hình ngôn ngữ",
    "as an ai",
    "here is",
)

AI_CLICHE_TRANSITIONS = (
    "ngoài ra,",
    "bên cạnh đó,",
    "điều này cho thấy",
    "không chỉ vậy,",
    "tuy nhiên, điều đáng chú ý",
    "nhìn chung,",
    "có thể thấy rằng",
    "trong bối cảnh đó,",
)

VI_STOPWORDS = {
    "và",
    "của",
    "là",
    "các",
    "những",
    "được",
    "trong",
    "cho",
    "với",
    "tại",
    "đã",
    "đang",
    "sẽ",
    "về",
    "từ",
    "này",
    "đó",
    "khi",
    "để",
    "như",
    "một",
    "có",
    "không",
    "người",
    "năm",
    "ngày",
    "theo",
    "cũng",
    "nhưng",
    "vào",
    "ra",
}


def evaluate_human(item: dict) -> tuple[list, str]:
    """
    Kiểm tra lỗi định dạng trong tập Human.
    Trả về: (danh_sách_lý_do, đoạn_văn_đã_bôi_đỏ_chỗ_lỗi)
    """
    warnings = []
    text = item["text"].strip()
    highlighted = text
    words = text.split()

    # 1. Khung độ dài chuẩn [150, 400] từ
    if not (150 <= len(words) <= 400):
        warnings.append(f"Ngoài khung độ dài 150-400 từ ({len(words)} từ)")

    # 2. Dấu ngoặc kép còn dính khoảng trắng thừa bên trong (vd: " tăng tốc ")
    # Chỉ bắt ngoặc mở theo sau bởi dấu cách, hoặc ngoặc đóng đứng trước bởi dấu cách
    bad_quote_pattern = r'(?:^|[\s(\[])"\s+\S|\S\s+"(?:[\s.,!?;:\)\]]|$)'
    if re.search(bad_quote_pattern, text):
        warnings.append("Dấu ngoặc kép còn khoảng trắng thừa bên trong")
        highlighted = re.sub(
            rf"({bad_quote_pattern})", rf"{C_ERR_BG}\1{C_ERR_END}", highlighted
        )

    # 3. Dấu gạch nối bị tách rời (vd: al - Assad)
    if re.search(r"\S+\s+-\s+\S+", text):
        warnings.append("Còn dấu gạch nối bị tách khoảng trắng (' - ')")
        highlighted = re.sub(
            r"(\S+\s+-\s+\S+)", rf"{C_ERR_BG}\1{C_ERR_END}", highlighted
        )

    # 4. Sót chú thích ảnh, tin liên quan
    junk_pattern = r"(?:Ảnh\s*:|Xem thêm|Đọc thêm|Tin liên quan|\(Ảnh)[^.]*"
    if re.search(junk_pattern, text, re.IGNORECASE):
        warnings.append("Còn sót rác báo chí (Ảnh / Xem thêm)")
        highlighted = re.sub(
            rf"({junk_pattern})",
            rf"{C_ERR_BG}\1{C_ERR_END}",
            highlighted,
            flags=re.IGNORECASE,
        )

    # 5. Chữ cái đầu đoạn viết thường
    if text and text[0].islower():
        warnings.append("Chữ cái đầu đoạn viết thường")
        first_word = words[0] if words else text[0]
        highlighted = (
            f"{C_ERR_BG}{first_word}{C_ERR_END}" + highlighted[len(first_word) :]
        )

    # 6. Cuối bài thiếu dấu kết câu
    if text and not text.endswith((".", "!", "?", '"', "”")):
        warnings.append("Cuối bài thiếu dấu kết câu")
        tail = " ".join(words[-6:])
        if highlighted.endswith(tail):
            highlighted = highlighted[: -len(tail)] + f"{C_ERR_BG}{tail}{C_ERR_END}"

    # 7. Tỷ lệ chữ số quá cao (>15%)
    num_tokens = [w for w in words if any(c.isdigit() for c in w)]
    if words and (len(num_tokens) / len(words)) > 0.15:
        warnings.append(
            f"Quá nhiều con số ({len(num_tokens)}/{len(words)} từ - dễ là tin tỷ số/xổ số)"
        )
        highlighted = re.sub(
            r"(\b\S*\d\S*\b)", rf"{C_ERR_BG}\1{C_ERR_END}", highlighted
        )

    # 8. Tỷ lệ từ tiếng Anh / không dấu quá cao (>25%)
    ascii_tokens = [w for w in words if re.fullmatch(r"[A-Za-z]{4,}", w)]
    if words and (len(ascii_tokens) / len(words)) > 0.25:
        warnings.append(
            f"Nhiều từ tiếng Anh/không dấu ({len(ascii_tokens)}/{len(words)} từ)"
        )
        highlighted = re.sub(
            r"\b([A-Za-z]{4,})\b", rf"{C_ERR_BG}\1{C_ERR_END}", highlighted
        )

    return warnings, highlighted


def evaluate_hybrid(item: dict) -> list:
    """Bắt các lỗi nối câu, văn phong LLM và dấu hiệu 'học vẹt' trong Hybrid."""
    warnings = []
    human = item["human_part"].strip()
    ai = item["ai_part"].strip()
    h_words = human.lower().split()
    a_words = ai.lower().split()
    total_words = len(h_words) + len(a_words)

    if human.endswith((".", "!", "?")) and ai and ai[0].islower():
        warnings.append("Chữ cái đầu của AI viết thường sau dấu chấm")
    if not ai.endswith((".", "!", "?", '"', "”")):
        warnings.append("Câu cuối AI bị ngắt lửng")

    human_joined = " ".join(h_words)
    for i in range(max(0, len(a_words) - 6)):
        phrase = " ".join(a_words[i : i + 6])
        if phrase in human_joined:
            warnings.append(f"Lặp lại cụm từ của người viết: '{phrase}'")
            break

    if re.search(r"[\u4e00-\u9fff]", ai):
        warnings.append("Lẫn ký tự tiếng Trung (thường gặp ở Qwen)")

    ai_lower = ai.lower()
    for phrase in LLM_CHAT_ARTIFACTS:
        if phrase in ai_lower[:100]:
            warnings.append(f"Dính lời dẫn/từ chối của chatbot: '{phrase}'")
            break

    if "**" in ai or "##" in ai or re.search(r"(^|\n)\s*[-*•]\s+", ai):
        warnings.append("AI tự chèn Markdown (in đậm/gạch đầu dòng) khác văn báo chí")

    if len(a_words) < 45:
        warnings.append(f"Phần AI hơi ngắn ({len(a_words)} từ)")
    if total_words > 420:
        warnings.append(
            f"Tổng độ dài lớn ({total_words} từ -> dễ bị cắt mất đuôi AI nếu train PhoBERT 256 token)"
        )

    return warnings


def analyze_sample_details(item: dict, warnings: list) -> list:
    """Sinh nhận xét chuyên sâu về độ mượt chuyển tiếp, nhịp điệu câu và dấu vết AI."""
    notes = []
    human = item["human_part"].strip()
    ai = item["ai_part"].strip()

    h_sents = [s.strip() for s in re.split(r"[.!?]+", human) if s.strip()]
    a_sents = [s.strip() for s in re.split(r"[.!?]+", ai) if s.strip()]

    h_tail_text = " ".join(h_sents[-2:]).lower()
    a_head_text = " ".join(a_sents[:2]).lower()

    h_keywords = {
        w.strip(".,!?;:\"'()")
        for w in h_tail_text.split()
        if len(w) > 2 and w.strip(".,!?;:\"'()") not in VI_STOPWORDS
    }
    a_keywords = {
        w.strip(".,!?;:\"'()")
        for w in a_head_text.split()
        if len(w) > 2 and w.strip(".,!?;:\"'()") not in VI_STOPWORDS
    }
    overlap = h_keywords.intersection(a_keywords)

    if len(overlap) >= 2:
        sample_kw = ", ".join(list(overlap)[:4])
        notes.append(
            f"Mạch nối mượt: AI giữ được {len(overlap)} từ khóa ngữ cảnh từ phần người viết ({sample_kw})."
        )
    elif len(overlap) == 1:
        notes.append(
            f"Mạch nối trung bình: Chỉ giữ lại 1 từ khóa chung ('{list(overlap)[0]}'), ý đang mở rộng sang hướng mới."
        )
    else:
        notes.append(
            "Mạch nối rời rạc: Không có từ khóa trùng ở câu giao điểm — cần đọc kiểm tra xem AI có bị lạc đề không."
        )

    h_avg_len = sum(len(s.split()) for s in h_sents) / max(1, len(h_sents))
    a_avg_len = sum(len(s.split()) for s in a_sents) / max(1, len(a_sents))
    notes.append(
        f"Nhịp điệu câu: Người viết TB {h_avg_len:.1f} từ/câu ({len(h_sents)} câu) | "
        f"AI viết tiếp TB {a_avg_len:.1f} từ/câu ({len(a_sents)} câu)."
    )

    ai_lower = ai.lower()
    found_cliches = [c for c in AI_CLICHE_TRANSITIONS if c in ai_lower]
    if found_cliches:
        notes.append(
            f"Dấu vết văn phong LLM: AI dùng từ nối khuôn mẫu ({', '.join(found_cliches)})."
        )
    elif not warnings:
        notes.append(
            "Đánh giá chung: Văn phong AI hòa nhập tự nhiên với giọng báo chí, khó phân biệt bằng mắt thường."
        )

    return notes


def inspect_human():
    print("=" * 95)
    print(f"PHẦN 1: KIỂM TRA CHẤT LƯỢNG BỘ DATA GỐC ({os.path.basename(HUMAN_FILE)})")
    print("=" * 95)
    if not os.path.exists(HUMAN_FILE):
        print(f"Không tìm thấy {HUMAN_FILE}. Hãy chạy build_human_data.py trước!\n")
        return

    with open(HUMAN_FILE, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f]

    good_samples = []
    bad_samples = []
    reason_stats = defaultdict(int)
    word_counts = []

    for item in samples:
        word_counts.append(item["word_count"])
        w_list, highlighted = evaluate_human(item)
        if not w_list:
            good_samples.append(item)
        else:
            bad_samples.append((item, w_list, highlighted))
            for w in w_list:
                key = w.split("(")[0].strip()
                reason_stats[key] += 1

    avg_words = sum(word_counts) / len(word_counts) if word_counts else 0
    print(
        f"Tổng số mẫu: {len(samples)} | Trung bình: {avg_words:.1f} từ/mẫu | "
        f"✅ Đạt chuẩn: {len(good_samples)} ({len(good_samples) / max(1, len(samples)) * 100:.1f}%) | "
        f"⚠️ Bị gắn cờ: {len(bad_samples)}"
    )
    if reason_stats:
        print("Chi tiết các lỗi phát hiện:")
        for k, v in sorted(reason_stats.items(), key=lambda x: -x[1]):
            print(f"   - {k}: {v} mẫu")

    random.seed(42)
    num_good = min(MAX_HUMAN_GOOD_DISPLAY, len(good_samples))
    print(f"\n--- IN THỬ {num_good} MẪU HUMAN ✅ TỐT (NGẪU NHIÊN) ---")
    for item in random.sample(good_samples, num_good):
        print(
            f"[{item['id']}] ({item['word_count']} từ) | Nguồn: {item['source_file']}"
        )
        print(f"   {C_HUMAN}{item['text']}{C_RESET}\n")

    if bad_samples:
        num_bad = min(MAX_HUMAN_BAD_DISPLAY, len(bad_samples))
        print(f"--- IN THỬ {num_bad} MẪU HUMAN ⚠️ CẦN XEM LẠI ---")
        for item, w_list, highlighted in bad_samples[:num_bad]:
            print(
                f"[{item['id']}] ({item['word_count']} từ) | {C_WARN}Lý do: {', '.join(w_list)}{C_RESET}"
            )
            print(f"   📝 Văn bản đánh dấu lỗi:\n      {highlighted}\n")
            print("-" * 95)


def inspect_hybrid():
    print("=" * 95)
    print(f"PHẦN 2: KIỂM TRA & NHẬN XÉT BỘ DATA LAI ({os.path.basename(HYBRID_FILE)})")
    print("=" * 95)
    if not os.path.exists(HYBRID_FILE):
        print(f"Không tìm thấy {HYBRID_FILE}. Hãy chạy build_hybrid_data.py trước!\n")
        return

    with open(HYBRID_FILE, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f]

    good_samples = []
    bad_samples = []
    model_stats = defaultdict(lambda: {"total": 0, "good": 0})
    reason_stats = defaultdict(int)

    for item in samples:
        m = item.get("generator_model", "unknown")
        model_stats[m]["total"] += 1
        warnings = evaluate_hybrid(item)
        if not warnings:
            good_samples.append((item, warnings))
            model_stats[m]["good"] += 1
        else:
            bad_samples.append((item, warnings))
            for w in warnings:
                key = w.split("(")[0].strip()
                reason_stats[key] += 1

    print(
        f"TỔNG KẾT HYBRID: ✅ Đạt chuẩn {len(good_samples)}/{len(samples)} mẫu "
        f"({len(good_samples) / max(1, len(samples)) * 100:.1f}%) | ⚠️ Bị gắn cờ: {len(bad_samples)}"
    )
    print("Thống kê chất lượng theo từng Model AI:")
    for m, st in model_stats.items():
        rate = st["good"] / max(1, st["total"]) * 100
        print(f"   - {m:<15}: {st['good']}/{st['total']} mẫu tốt ({rate:.1f}%)")

    if reason_stats:
        print("Chi tiết các lỗi phát hiện ở tập Hybrid:")
        for k, v in sorted(reason_stats.items(), key=lambda x: -x[1]):
            print(f"   - {k}: {v} mẫu")

    to_display = bad_samples[:10]
    remaining_slots = max(0, MAX_HYBRID_DISPLAY - len(to_display))
    if remaining_slots > 0 and good_samples:
        random.seed(42)
        to_display.extend(
            random.sample(good_samples, min(remaining_slots, len(good_samples)))
        )

    print(
        f"\n--- PHÂN TÍCH CHI TIẾT {len(to_display)} MẪU "
        f"({C_HUMAN}[Người viết]{C_RESET} ➔ {C_AI}[AI viết tiếp]{C_RESET}) ---"
    )
    for item, warnings in to_display:
        status = "✅ TỐT" if not warnings else f"{C_WARN}⚠️ CẦN XEM LẠI{C_RESET}"
        h_words = item["human_part"].split()
        a_words = item["ai_part"].split()
        total_w = len(h_words) + len(a_words)
        h_ratio = len(h_words) / max(1, total_w) * 100
        a_ratio = 100 - h_ratio

        print(
            f"\n[{item['id']}] | Gốc: {item['parent_human_id']} | Model: {item['generator_model']} | {status}"
        )
        print(
            f"   📊 Tỷ lệ đóng góp: Người {len(h_words)} từ ({h_ratio:.0f}%) "
            f"— AI {len(a_words)} từ ({a_ratio:.0f}%) | Tổng: {total_w} từ"
        )

        print("   📝 Toàn văn phân tách ranh giới:")
        print(
            f"      {C_HUMAN}[NGƯỜI VIẾT]: {item['human_part']}{C_RESET} "
            f"{C_MARKER}<<< [RANH GIỚI NGƯỜI -> AI] >>>{C_RESET} "
            f"{C_AI}[AI VIẾT TIẾP]: {item['ai_part']}{C_RESET}"
        )

        if warnings:
            print(f"   {C_WARN}🚨 Cảnh báo kỹ thuật:{C_RESET}")
            for w in warnings:
                print(f"      - {w}")

        notes = analyze_sample_details(item, warnings)
        print(f"   {C_NOTE}💡 Nhận xét mẫu:{C_RESET}")
        for note in notes:
            print(f"      - {note}")
        print("-" * 95)


if __name__ == "__main__":
    inspect_human()
    inspect_hybrid()
```

### train2_chongtancong.py
```py
# -*- coding: utf-8 -*-
"""
====================================================================================
MÔ HÌNH 2 – PHÂN LOẠI CHỐNG TẤN CÔNG (ANTI-ATTACK CLASSIFIER)
====================================================================================
- Mục tiêu: Huấn luyện PhoBERT phân biệt văn bản Người viết (0) và AI viết (1),
  kể cả khi văn bản AI đã bị viết lại (paraphrase), làm mượt (humanize),
  dịch ngược (backtranslate) hoặc chèn lỗi gõ (typo).
- Điểm nâng cấp so với file mẫu trên Drive:
  1. Trỏ đúng đường dẫn thư mục data/processed/ của dự án.
  2. Chuẩn hóa mã ID ('mau2_0001' == 'mau2_1') để chống rò rỉ dữ liệu tuyệt đối.
  3. Tương thích pandas 3.x và tự động tính thời gian chạy để ghi vào file Excel.
====================================================================================
"""

import collections
import json
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, cross_val_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from underthesea import word_tokenize

# ==================================================================================
# PHẦN 1: CẤU HÌNH ĐƯỜNG DẪN & SIÊU THAM SỐ (HYPERPARAMETERS)
# ==================================================================================
# NOTE: Bật cơ chế dự phòng CPU nếu có phép toán PyTorch nào chưa hỗ trợ GPU MPS của Mac M4
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# NOTE: Đường dẫn 3 nguồn dữ liệu đầu vào
FILE_HUMAN = "data/processed/goc.jsonl"  # Nhãn 0: Văn bản người viết gốc
FILE_AI = "data/processed/AI.jsonl"  # Nhãn 1: Văn bản AI nguyên bản (chưa tấn công)
FILE_ATTACK = (
    "data/processed/AIattack.jsonl"  # Nhãn 1: Văn bản AI đã bị chỉnh sửa/tấn công
)

# NOTE: Số lượng mẫu lấy ra để chạy thử Lần 1 (tổng 1.000 mẫu, cân bằng 500 Người : 500 AI).
# Khi chạy thật toàn bộ dataset ở các lần sau, nâng lên ví dụ: N_HUMAN=10000, N_AI=5000, N_ATTACK=5000
N_HUMAN, N_AI, N_ATTACK = 5000, 2500, 2500

# NOTE: Thông số huấn luyện PhoBERT (dùng để ghi vào cột "Ghi chú" trong file Excel)
MODEL_NAME = "vinai/phobert-base-v2"  # Mô hình ngôn ngữ tiếng Việt chuẩn của VinAI
MAX_LEN = 256  # Giới hạn tối đa 256 token của PhoBERT (vượt quá sẽ bị cắt đuôi)
BATCH = 8  # Số mẫu học mỗi bước (nhỏ để không tràn RAM/VRAM của MacBook)
GRAD_ACC = 2  # Cộng dồn gradient 2 bước -> Batch hiệu dụng thực tế = 8 * 2 = 16
EPOCHS = 3  # Số vòng học hết toàn bộ tập Train (tăng quá cao dễ gây Overfitting)
LR = 2e-5  # Tốc độ học (Learning Rate = 0.00002). Nếu Underfit tăng 3e-5; Overfit giảm 1e-5
SEED = (
    42  # Hạt giống ngẫu nhiên cố định để kết quả tái lập giống nhau giữa các lần chạy
)
OUTPUT_DIR = "models/out_model2_lan2"  # Thư mục lưu checkpoint mô hình sau khi train

start_time = time.time()
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==================================================================================
# PHẦN 2: ĐỌC DỮ LIỆU, LẤY MẪU CÂN BẰNG & CHUẨN HÓA ID CHỐNG RÒ RỈ
# ==================================================================================
def read_all(path):
    """Đọc toàn bộ các dòng JSON hợp lệ từ file .jsonl."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Không tìm thấy file: {path} (Kiểm tra lại thư mục data/processed/)"
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sample(rows, n, name):
    """Xáo trộn ngẫu nhiên và rút đúng n mẫu từ danh sách dữ liệu."""
    rows = rows[:]
    random.shuffle(rows)
    if len(rows) < n:
        print(f"⚠️  {name} chỉ có {len(rows)} dòng (ít hơn mức yêu cầu {n})")
    return rows[:n]


def normalize_id(raw_id):
    """
    NOTE (Bản vá chống Data Leakage):
    - File AI.jsonl ghi id là 'mau2_1', nhưng file AIattack.jsonl lại ghi parent_id là 'mau2_0001'.
    - Hàm này ép cả hai về chung dạng 'mau2_1' để hệ thống nhận diện chúng là cùng 1 bài gốc,
      bắt buộc xếp chung vào Train hoặc chung vào Test (không bao giờ chia đôi 2 tập).
    """
    if not raw_id:
        return raw_id
    m = re.match(r"^([a-zA-Z0-9]+)_0*(\d+)$", str(raw_id).strip())
    if m:
        return f"{m.group(1)}_{int(m.group(2))}"
    return str(raw_id).strip()


all_h, all_a, all_k = read_all(FILE_HUMAN), read_all(FILE_AI), read_all(FILE_ATTACK)

# NOTE: Lập bản đồ ánh xạ từ ID con -> ID bài gốc (parent_id)
PARENT = {}
for r in all_h + all_a + all_k:
    nid = normalize_id(r.get("id"))
    pid = normalize_id(r.get("parent_id"))
    if nid:
        PARENT[nid] = pid


def root(i):
    """Truy ngược về ID gốc ban đầu của một đoạn văn bất kỳ."""
    curr = normalize_id(i)
    seen = set()
    while PARENT.get(curr) and curr not in seen:
        seen.add(curr)
        curr = PARENT[curr]
    return curr


def trim_human_to_match_ai(text, rng):
    target_words = rng.randint(100, 220)
    words = text.split()
    if len(words) <= target_words:
        return text
    cut = target_words
    for i in range(max(60, target_words - 25), min(len(words), target_words + 25)):
        if words[i].endswith((".", "!", "?")):
            cut = i + 1
            break
    return " ".join(words[:cut])


# NOTE: Gom 3 nguồn dữ liệu về cùng định dạng thống nhất
rng_trim = random.Random(SEED)
data = []
for r in sample(all_h, N_HUMAN, FILE_HUMAN):
    trimmed_text = trim_human_to_match_ai(r["text"], rng_trim)
    data.append({"id": r["id"], "raw": trimmed_text, "label": 0, "attack": "none"})
for r in sample(all_a, N_AI, FILE_AI):
    data.append({"id": r["id"], "raw": r["text"], "label": 1, "attack": "none"})
for r in sample(all_k, N_ATTACK, FILE_ATTACK):
    data.append(
        {
            "id": r["id"],
            "raw": r["text"],
            "label": 1,
            "attack": r.get("attack") or "attack",
        }
    )
for d in data:
    d["group"] = root(d["id"])  # Gắn nhãn nhóm bài gốc để chia tập an toàn ở Phần 4

print(
    "Số mẫu theo loại:",
    dict(
        collections.Counter(
            "người" if d["label"] == 0 else f"AI-{d['attack']}" for d in data
        )
    ),
)


# ==================================================================================
# PHẦN 3: KIỂM TRA NHANH "DỮ LIỆU CÓ HỌC TỦ KHÔNG" (SANITY CHECK)
# ==================================================================================
# NOTE: Dùng một mô hình hồi quy tuyến tính cực đơn giản chỉ nhìn vào ĐỘ DÀI và TẦN SUẤT DẤU CÂU
# (hoàn toàn không đọc nghĩa chữ). Nếu nó đã đoán trúng >75%, chứng tỏ độ dài bài Người và
# bài AI đang lệch nhau quá lớn -> PhoBERT có nguy cơ học vẹt theo độ dài thay vì văn phong.
def surface_features(t):
    w = t.split()
    return [
        len(w),  # Tổng số từ
        len(t),  # Tổng số ký tự
        np.mean([len(x) for x in w]) if w else 0,  # Độ dài trung bình mỗi từ
        t.count(",") / max(1, len(w)),  # Tỷ lệ dấu phẩy
        t.count(".") / max(1, len(w)),  # Tỷ lệ dấu chấm
        len(re.findall(r"[\"“”:;()\-]", t)) / max(1, len(w)),  # Tỷ lệ dấu câu đặc biệt
    ]


X_s = np.array([surface_features(d["raw"]) for d in data])
y_s = np.array([d["label"] for d in data])
acc_s = cross_val_score(LogisticRegression(max_iter=2000), X_s, y_s, cv=5).mean()
print(f"Độ chính xác chỉ dựa vào độ dài/dấu câu: {acc_s:.1%}")
print(
    "  -> Gần 50%: tốt | Trên ~75%: dữ liệu có dấu hiệu tủ, cần cân bằng lại độ dài/làm sạch"
)

for lab, name in [(0, "Người"), (1, "AI")]:
    lens = [len(d["raw"].split()) for d in data if d["label"] == lab]
    print(
        f"  Độ dài {name}: trung bình {np.mean(lens):.0f} từ (min {min(lens)}, max {max(lens)})"
    )


# ==================================================================================
# PHẦN 4: TÁCH TỪ TIẾNG VIỆT CHO PHOBERT & CHIA TẬP TRAIN / VAL / TEST THEO NHÓM
# ==================================================================================
def segment(text):
    """
    NOTE: PhoBERT được huấn luyện trên văn bản đã nối từ ghép bằng dấu gạch dưới
    (ví dụ: 'học sinh' -> 'học_sinh'). Bắt buộc phải chạy hàm này trước khi tokenize,
    nếu không PhoBERT sẽ hiểu sai nghĩa và tụt điểm F1.
    """
    return word_tokenize(text, format="text")


print("\nĐang tách từ tiếng Việt (underthesea)...")
for d in data:
    d["text"] = segment(d["raw"])

# NOTE: Chia tỷ lệ 70% Train (học) - 15% Val (chọn checkpoint tốt nhất) - 15% Test (chấm điểm cuối)
# Dùng GroupShuffleSplit dựa trên cột 'group' để đảm bảo cùng 1 bài gốc không bao giờ nằm ở 2 tập.
groups = [d["group"] for d in data]
idx = np.arange(len(data))
gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
tr_idx, tmp_idx = next(gss.split(idx, groups=groups))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
va_rel, te_rel = next(gss2.split(tmp_idx, groups=[groups[i] for i in tmp_idx]))
va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]

split = lambda ids: [
    {"text": data[i]["text"], "label": data[i]["label"], "attack": data[i]["attack"]}
    for i in ids
]
train, val, test = split(tr_idx), split(va_idx), split(te_idx)
for n, s in [("Train", train), ("Val", val), ("Test", test)]:
    print(f"{n}: {len(s)} mẫu (AI {sum(x['label'] for x in s)})")


# ==================================================================================
# PHẦN 5: TOKENIZE (CHUYỂN CHỮ THÀNH MÃ SỐ ID CHO MÔ HÌNH)
# ==================================================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tok = lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LEN)
drop = lambda rows: [{"text": r["text"], "label": r["label"]} for r in rows]

ds_train = Dataset.from_list(drop(train)).map(tok, batched=True)
ds_val = Dataset.from_list(drop(val)).map(tok, batched=True)
ds_test = Dataset.from_list(drop(test)).map(tok, batched=True)

# NOTE: Kiểm tra xem có bao nhiêu bài dài hơn 256 token bị cắt bớt phần đuôi
n_trunc = sum(len(tokenizer(d["text"])["input_ids"]) > MAX_LEN for d in train)
print(f"Số mẫu train bị cắt vì dài hơn {MAX_LEN} token: {n_trunc}/{len(train)}")


# ==================================================================================
# PHẦN 6: ĐỊNH NGHĨA 8 CHỈ SỐ ĐÁNH GIÁ THEO YÊU CẦU ĐỀ TÀI NCKH
# ==================================================================================
def tpr_at_fpr(y, p, target=0.01):
    """
    NOTE (TPR @ 1% FPR): Metric chuẩn quốc tế của các bài báo AI Detection (RAID, Binoculars).
    Ý nghĩa: Nếu siết ngưỡng khắt khe sao cho chỉ báo oan tối đa 1% bài Người viết,
    thì mô hình còn bắt được bao nhiêu % bài AI? (Càng cao càng tốt).
    """
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def ece(y, p, n_bins=10):
    """
    NOTE (Expected Calibration Error - Độ tin cậy xác suất):
    Đo xem con số xác suất mô hình đưa ra có thật thà không (ví dụ: khi máy báo '80% là AI'
    thì thực tế có đúng khoảng 80% số bài đó là AI không). Càng gần 0 càng tốt (< 0.05 là chuẩn).
    """
    conf = np.where(p >= 0.5, p, 1 - p)
    pred = (p >= 0.5).astype(int)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def all_metrics(y, p, thr=0.5):
    """Tính trọn bộ 8 chỉ số để điền trực tiếp vào bảng Excel."""
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    human = y == 0
    return {
        "accuracy": accuracy_score(y, pred),  # Tỷ lệ đoán đúng tổng thể
        "precision": precision_score(
            y, pred, zero_division=0
        ),  # Trong các bài đoán là AI, bao nhiêu % là AI thật
        "recall": recall_score(
            y, pred, zero_division=0
        ),  # Trong các bài AI thật, bắt được bao nhiêu %
        "f1": f1_score(
            y, pred, zero_division=0
        ),  # Trung bình hài hòa Precision & Recall (Metric chính)
        "auroc": roc_auc_score(y, p)
        if len(set(y)) > 1
        else float("nan"),  # Khả năng tách 2 lớp ở mọi ngưỡng
        "tpr@1%fpr": tpr_at_fpr(y, p),  # Tỷ lệ bắt AI khi chỉ cho phép nghi oan 1%
        "fpr_nghi_oan": float(pred[human].mean())
        if human.any()
        else float("nan"),  # Tỷ lệ bài Người bị vu oan là AI
        "ece": ece(y, p),  # Sai số hiệu chỉnh độ tự tin
    }


def compute_metrics(eval_pred):
    logits, y = eval_pred
    p = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    return all_metrics(y, p)


# ==================================================================================
# PHẦN 7: KHỞI TẠO & HUẤN LUYỆN PHOBERT
# ==================================================================================
use_cuda = torch.cuda.is_available()
print(
    "Thiết bị:",
    "cuda" if use_cuda else ("mps" if torch.backends.mps.is_available() else "cpu"),
)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=LR,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=BATCH * 2,
    gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS,
    warmup_steps=130,  # Tăng dần LR trong 10% bước đầu để tránh sốc trọng số
    weight_decay=0.01,  # Phạt trọng số lớn giúp giảm Overfitting (học vẹt)
    fp16=use_cuda,  # Chỉ bật trên GPU NVIDIA (Colab); Mac MPS để False
    eval_strategy="epoch",  # Đánh giá trên tập Val sau mỗi vòng Epoch
    save_strategy="epoch",  # Lưu checkpoint sau mỗi vòng Epoch
    load_best_model_at_end=True,  # Kết thúc train tự động nạp lại bản tốt nhất (không lấy bản bị overfit)
    metric_for_best_model="f1",  # Lấy F1 làm tiêu chuẩn chọn mô hình tốt nhất
    save_total_limit=1,  # Chỉ giữ lại đúng 1 checkpoint tốt nhất để tiết kiệm ổ cứng MacBook
    logging_steps=10,
    seed=SEED,
    report_to="none",
    dataloader_pin_memory=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds_train,
    eval_dataset=ds_val,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    # NOTE: Nếu F1 trên tập Val không tăng trong 2 epoch liên tiếp thì tự dừng sớm
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)
trainer.train()


# ==================================================================================
# PHẦN 8: CHẤM ĐIỂM TẬP TEST & XUẤT BẢNG BÁO CÁO EXCEL
# ==================================================================================
res = trainer.evaluate(ds_test)
print("\n===== KẾT QUẢ TRÊN TẬP TEST – MÔ HÌNH 2 =====")
for k, v in res.items():
    if k.startswith("eval_") and isinstance(v, float) and k != "eval_loss":
        print(f"  {k[5:]:<14}: {v:.4f}")

# NOTE: Bảng theo dõi Overfitting / Underfitting qua từng Epoch:
# - Tốt (Good fit): loss giảm đều, eval_loss giảm đều, eval_f1 tăng dần.
# - Overfit (Học vẹt): loss giảm sâu nhưng eval_loss quay đầu tăng ngược lên.
# - Underfit (Học kém): cả loss và eval_loss đều đứng yên ở mức cao (> 0.60).
log = pd.DataFrame(trainer.state.log_history)
print(
    "\nTrain loss / Val loss theo epoch (val loss tăng trong khi train loss giảm = overfit):"
)
cols = [c for c in ["loss", "eval_loss", "eval_f1"] if c in log.columns]
print(log.groupby("epoch")[cols].last().round(4))

# NOTE: Bảng phân tích độ bền theo từng kiểu tấn công (paraphrase, humanize, backtranslate, typo...)
# Cột 'giam_so_voi_AI_sach' càng nhỏ (gần 0.00) chứng tỏ mô hình chống tấn công càng vững.
pred_out = trainer.predict(ds_test)
p_test = torch.softmax(torch.tensor(pred_out.predictions), dim=-1)[:, 1].numpy()
df_t = pd.DataFrame(
    {
        "attack": [r["attack"] for r in test],
        "label": [r["label"] for r in test],
        "p_ai": p_test,
    }
)
ai_part = df_t[df_t["label"] == 1].copy()
ai_part["correct"] = (ai_part["p_ai"] >= 0.5).astype(float)

rob = ai_part.groupby("attack", as_index=True).agg(
    so_mau=("correct", "count"),
    recall=("correct", "mean"),
)
base = float(rob.loc["none", "recall"]) if "none" in rob.index else float("nan")
rob["giam_so_voi_AI_sach"] = base - rob["recall"]

print("\nTỷ lệ bắt được văn bản AI theo kiểu tấn công (giảm càng ít càng bền):")
print(rob.round(3))

elapsed_min = (time.time() - start_time) / 60
print(f"\nTổng thời gian chạy: {elapsed_min:.2f} phút")
``` 