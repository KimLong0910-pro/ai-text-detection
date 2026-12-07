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