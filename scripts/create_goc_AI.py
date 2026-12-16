# -*- coding: utf-8 -*-
"""
SINH BỘ LAI 10k: PHẦN ĐẦU NGƯỜI VIẾT + PHẦN SAU AI VIẾT TIẾP  –  tổng ~120 từ
Dành cho máy 16GB: chạy lần lượt từng model, mỗi lúc chỉ 1 model trong bộ nhớ.

Cách tạo mỗi văn bản lai:
  1. Lấy một bài người viết trong goc_10k.jsonl, tách câu.
  2. Giữ ngẫu nhiên các câu đầu sao cho phần người chiếm 20-80% độ dài (ít nhất 2 câu).
  3. Đưa phần đó cho LLM viết tiếp phần còn lại (ít nhất 2 câu).
  4. Ghép lại, tự ghi vị trí ranh giới (boundary_word = số từ của phần người).

Đầu ra data/processed/gocAI_10k.jsonl (= 2k cũ đã làm sạch + ~8k mới), mỗi dòng gồm:
  id, text, parent_id, llm, human_part, ai_part, boundary_word, n_words

Chuẩn bị (1 lần):
  ollama pull qwen2.5:7b
  ollama pull llama3.1:8b
  ollama pull gemma2:9b
  pip install requests tqdm

Chạy:
  Terminal 1: export OLLAMA_MAX_LOADED_MODELS=1 && ollama serve
  Terminal 2: caffeinate -i python create_gocAI.py
Bị ngắt -> chạy lại Terminal 2, tự chạy tiếp (không sửa INPUT/OUTPUT/SEED)
"""

# %% ============================================================
# CELL 1: Cấu hình
# ================================================================
import json, os, re, random, time, unicodedata, collections
import requests
from tqdm import tqdm

INPUT_HUMAN = "data/processed/goc_10k.jsonl"         # bộ người 10k
OLD_MIX     = "data/processed/gocAI_2k_final.jsonl"  # bộ lai 2k đã làm sạch (dùng lại)
OUTPUT      = "data/processed/gocAI_10k.jsonl"       # kết quả: 2k cũ + ~8k mới

# MODELS    = ["qwen2.5:7b", "gemma2:9b", "llama3.1:8b"]
# MODELS    = ["gemma2:9b", "llama3.1:8b", "qwen2.5:7b"]
MODELS    = ["llama3.1:8b", "qwen2.5:7b", "gemma2:9b"]
# MODELS    = ["gemma2:9b"]
# MODELS    = ["llama3.1:8b"]
# MODELS    = ["qwen2.5:7b"]

N_TOTAL     = 10_000                # bộ người có 9985 bài -> lấy hết

# TARGET_MIN, TARGET_MAX = 110, 130
# FINAL_MIN, FINAL_MAX   = 90, 160 
# TARGET_MIN, TARGET_MAX = 125, 150  # nâng từ 110–130 lên 125–150 từ
# FINAL_MIN, FINAL_MAX   = 110, 170  # nâng từ 90–160 lên 110–170 từ
TARGET_MIN, TARGET_MAX = 115, 135
FINAL_MIN, FINAL_MAX   = 95, 165
SHARE_MIN, SHARE_MAX   = 0.2, 0.8  # tỷ lệ phần người viết
MIN_AI_WORDS = 25                  # phần AI tối thiểu ~2 câu
MAX_RETRY   = 5
SEED        = 7                    # khác seed của bộ AI để chọn bài khác thứ tự
OLLAMA_URL  = "http://localhost:11434/api/generate"

random.seed(SEED)

# Lần chạy đầu: chép bộ lai 2k cũ sang file 10k -> chỉ sinh thêm phần còn thiếu
import shutil
if not os.path.exists(OUTPUT) and os.path.exists(OLD_MIX):
    shutil.copy(OLD_MIX, OUTPUT)
    print(f"Đã chép {OLD_MIX} -> {OUTPUT} để dùng lại bài lai cũ")

PROMPT = """Dưới đây là phần mở đầu của một bài báo tiếng Việt.
Hãy viết TIẾP phần còn lại của bài, dài khoảng {n} từ (ít nhất 2 câu), giữ nguyên chủ đề và văn phong báo chí.

Yêu cầu:
- Chỉ trả về phần viết tiếp, bắt đầu NGAY bằng câu tiếp theo của bài. KHÔNG lặp lại phần mở đầu.
- KHÔNG viết câu dẫn kiểu "Đây là phần tiếp theo...", KHÔNG dùng chỗ trống như [Tên tỉnh], KHÔNG bịa tên kiểu "Nguyễn Văn A".
- Viết hoàn toàn bằng tiếng Việt.
- KHÔNG tiêu đề, KHÔNG gạch đầu dòng, KHÔNG markdown, KHÔNG giải thích.

Phần mở đầu:
{prefix}"""


# %% ============================================================
# CELL 2: Hàm hỗ trợ
# ================================================================
def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def norm(t):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(t))).strip()

def split_sents(text):
    return [s.strip() for s in re.split(r"(?<=[.!?…])\s+", norm(text)) if s.strip()]

nw = lambda t: len(t.split())

# def choose_human_part(text):
#     """Chọn k câu đầu sao cho phần người ≈ share × target. Trả về (phần người, số từ AI cần viết)."""
#     sents = split_sents(text)
#     if len(sents) < 3:
#         return None, 0
#     target = random.randint(TARGET_MIN, TARGET_MAX)
#     want = random.uniform(SHARE_MIN, SHARE_MAX) * target
#     best_k, best_gap = None, 1e9
#     for k in range(2, len(sents)):                         # ít nhất 2 câu người viết
#         gap = abs(nw(" ".join(sents[:k])) - want)
#         if gap < best_gap:
#             best_k, best_gap = k, gap
#     if best_k is None:
#         return None, 0
#     human = " ".join(sents[:best_k])
#     n_ai = max(MIN_AI_WORDS, target - nw(human))
#     return human, n_ai

# def choose_human_part(text):
#     """Chọn k câu đầu sao cho phần người ≈ share × target. Trả về (phần người, số từ AI cần viết)."""
#     sents = split_sents(text)
#     if len(sents) < 2:
#         return None, 0
#     target = random.randint(TARGET_MIN, TARGET_MAX)
#     want = random.uniform(SHARE_MIN, SHARE_MAX) * target
#     best_k, best_gap = None, 1e9
#     for k in range(1, len(sents)):
#         w_human = nw(" ".join(sents[:k]))
#         # Chỉ chọn phần người từ 15 từ đến tối đa (FINAL_MAX - MIN_AI_WORDS) để không bao giờ lố trần
#         if w_human < 15 or w_human > (FINAL_MAX - MIN_AI_WORDS):
#             continue
#         gap = abs(w_human - want)
#         if gap < best_gap:
#             best_k, best_gap = k, gap
#     if best_k is None:
#         return None, 0
#     human = " ".join(sents[:best_k])
#     n_ai = max(MIN_AI_WORDS, target - nw(human))
#     return human, n_ai

def choose_human_part(text):
    """Chọn k câu đầu sao cho phần người ≈ share × target. Trả về (phần người, số từ AI cần viết)."""
    sents = split_sents(text)
    target = random.randint(TARGET_MIN, TARGET_MAX)
    want = random.uniform(SHARE_MIN, SHARE_MAX) * target

    if len(sents) >= 2:
        best_k, best_gap = None, 1e9
        for k in range(1, len(sents)):
            w_human = nw(" ".join(sents[:k]))
            if w_human < 15 or w_human > (FINAL_MAX - MIN_AI_WORDS):
                continue
            gap = abs(w_human - want)
            if gap < best_gap:
                best_k, best_gap = k, gap
        if best_k is not None:
            human = " ".join(sents[:best_k])
            return human, max(MIN_AI_WORDS, target - nw(human))

    # Dự phòng cho 910 bài chỉ có 1 câu hoặc câu đầu quá dài: cắt theo dấu phẩy gần 'want' nhất
    clauses = [c.strip() for c in text.split(",") if c.strip()]
    best_c, best_gap = None, 1e9
    for c in range(1, len(clauses)):
        cand = ", ".join(clauses[:c]) + ","
        w_human = nw(cand)
        if 15 <= w_human <= (FINAL_MAX - MIN_AI_WORDS):
            gap = abs(w_human - want)
            if gap < best_gap:
                best_c, best_gap = cand, gap
    if best_c is not None:
        return best_c, max(MIN_AI_WORDS, target - nw(best_c))

    return None, 0

def clean_ai(text, human):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = norm(re.sub(r"[#*_`>]+", "", text))
    text = re.sub(r"^(Dưới đây là|Sau đây là|Đây là|Để đáp ứng yêu cầu|Phần (viết )?tiếp( theo)?)[^:]*:\s*", "", text, flags=re.I)
    text = re.sub(r"^[\"“]|[\"”]$", "", text).strip()
    if text.startswith(human[:40]):                       # nếu LLM lỡ lặp lại phần mở đầu
        text = text[len(human):].strip()
    if text.startswith("..."):
        text = text[3:].strip()
    # phần người kết thúc bằng dấu câu mà AI viết tiếp bằng chữ thường -> lộ ranh giới -> viết hoa
    if human[-1:] in ".!?…" and text[:1].islower():
        text = text[0].upper() + text[1:]
    return text


# Các lỗi đã gặp ở bộ 2k -> loại ngay lúc sinh (code tự sinh lại)
BAD = re.compile(
    r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff\u0e00-\u0e7f\u0600-\u06ff]"  # chữ Trung/Nhật/Hàn/Nga/Thái
    r"|\[[^\]]{2,40}\]"                                                                   # chỗ trống [địa điểm]
    r"|Nguyễn Văn A\b|Nguyễn Thị B\b|Trần Văn B\b"                                        # tên giả
    r"|dưới đây là|đây là bản|đây là đoạn|đây là phần|phần mở đầu|tôi sẽ viết|để đáp ứng yêu cầu|here is"
    r"|tôi không thể|tôi xin lỗi|là một ai|mô hình ngôn ngữ|as an ai", re.I)
ENG = re.compile(r"\b(?i:the|of|and|to|with|for|is|are|that|these|through|throughout)\b(?:[ ,]+[a-z]+){3}")

def is_bad(text):
    return bool(BAD.search(text) or ENG.search(text))

def call_ollama(model, prompt, temperature):
    payload = {"model": model, "prompt": prompt, "stream": False,
               "options": {"temperature": temperature, "top_p": 0.95, "num_predict": 300}}
    if model.startswith("qwen3"):
        payload["think"] = False
    r = requests.post(OLLAMA_URL, json=payload, timeout=300)
    r.raise_for_status()
    return r.json()["response"]


# %% ============================================================
# CELL 3: Danh sách việc – chia đều model, chạy hết từng model một
# ================================================================
humans = read_jsonl(INPUT_HUMAN)
random.shuffle(humans)
humans = humans[:N_TOTAL]
jobs = [(h, MODELS[i % len(MODELS)]) for i, h in enumerate(humans)]

done = {r["parent_id"] for r in read_jsonl(OUTPUT)}
jobs = [(h, m) for h, m in jobs if h["id"] not in done]
jobs.sort(key=lambda x: MODELS.index(x[1]))              # hết model này mới sang model khác
print(f"Tổng: {len(humans)} | Đã sinh: {len(done)} | Còn lại: {len(jobs)}")


# %% ============================================================
# CELL 4: Sinh văn bản lai
# ================================================================
t0, ok, fail = time.time(), 0, 0
with open(OUTPUT, "a", encoding="utf-8") as fout:
    pbar = tqdm(enumerate(jobs, 1), total=len(jobs), desc="Sinh gocAI_10k")
    for k, (h, model) in pbar:
        pbar.set_postfix_str(f"{model} | OK:{ok} | bỏ:{fail}")
        rec = None
        for attempt in range(MAX_RETRY):
            human, n_ai = choose_human_part(h["text"])
            if human is None:
                break
            try:
                ai = clean_ai(call_ollama(model, PROMPT.format(n=n_ai, prefix=human),
                                          round(random.uniform(0.7, 1.0), 2)), human)
            except Exception as e:
                tqdm.write(f"  Lỗi gọi {model}: {e}"); time.sleep(3); continue
            total = nw(human) + nw(ai)
            ai_ok = nw(ai) >= MIN_AI_WORDS and len(split_sents(ai)) >= 2
            if ai_ok and FINAL_MIN <= total <= FINAL_MAX and not is_bad(ai):
                rec = {"id": f"mix_{h['id']}", "text": f"{human} {ai}", "parent_id": h["id"],
                       "llm": model, "human_part": human, "ai_part": ai,
                       "boundary_word": nw(human), "n_words": total}
                break
        if rec is None:
            fail += 1
            pbar.set_postfix_str(f"{model} | OK:{ok} | bỏ:{fail}")
            continue
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
        ok += 1
        pbar.set_postfix_str(f"{model} | OK:{ok} | bỏ:{fail}")

print(f"\nXong: thêm {ok} bài, bỏ {fail} bài.")


# %% ============================================================
# CELL 5: Thống kê + xem thử ranh giới
# ================================================================
import statistics as st
rows = read_jsonl(OUTPUT)
tot = [r["n_words"] for r in rows]
share = [r["boundary_word"] / r["n_words"] for r in rows]
print(f"Tổng số văn bản lai: {len(rows)}")
print(f"Tổng số từ: trung bình {st.mean(tot):.0f} (min {min(tot)}, max {max(tot)})")
print(f"Tỷ lệ phần người: trung bình {st.mean(share):.0%} (min {min(share):.0%}, max {max(share):.0%})")
print("Theo model:", dict(collections.Counter(r["llm"] for r in rows)))
print("\nVí dụ (||AI>> là chỗ AI bắt đầu viết):")
for r in random.sample(rows, min(3, len(rows))):
    w = r["text"].split(); b = r["boundary_word"]
    print(f"- [{r['llm']}] ...{' '.join(w[max(0, b - 12):b])} ||AI>> {' '.join(w[b:b + 12])}...")