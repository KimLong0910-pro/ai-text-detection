"""
SINH BỘ LAI (gocAI.jsonl): PHẦN ĐẦU NGƯỜI VIẾT + PHẦN SAU AI VIẾT TIẾP  –  tổng ~120 từ
Dành cho máy 16GB: chạy lần lượt từng model, mỗi lúc chỉ 1 model trong bộ nhớ.

Cách tạo mỗi văn bản lai:
1. Lấy một bài người viết trong goc.jsonl, tách câu.
2. Giữ ngẫu nhiên các câu đầu sao cho phần người chiếm 20–80% độ dài (ít nhất ~15 từ).
3. Đưa phần đó cho LLM viết tiếp phần còn lại (ít nhất 2 câu).
4. Ghép lại, tự ghi vị trí ranh giới (boundary_word = số từ của phần người).

Đầu ra gocAI.jsonl, mỗi dòng gồm:
  id, text, parent_id, llm, human_part, ai_part, boundary_word, n_words

Chuẩn bị (1 lần):
  ollama pull qwen3:8b
  ollama pull gemma3:4b
  ollama pull llama3.1:8b
  pip install requests tqdm
  export OLLAMA_MAX_LOADED_MODELS=1     # chạy trước "ollama serve"

Chạy:  caffeinate -i python gen_gocAI.py     (bị ngắt -> chạy lại, tự chạy tiếp)
"""

# %% ============================================================
# CELL 1: Cấu hình
# ================================================================
import json, os, re, random, time, unicodedata, collections
import requests
from tqdm import tqdm

INPUT_HUMAN = "data/processed/goc_2k.jsonl"         # nên dùng bộ bài người viết KHÁC với goc.jsonl nếu có (ví dụ goc_lai.jsonl)
OUTPUT      = "data/processed/gocAI_Phat.jsonl"
MODELS    = ["qwen2.5:7b", "gemma2:9b", "llama3.1:8b"]
# MODELS    = ["gemma2:9b", "llama3.1:8b", "qwen2.5:7b"]
# MODELS    = ["llama3.1:8b", "qwen2.5:7b", "gemma2:9b"]
# MODELS    = ["gemma2:9b"]
# MODELS    = ["llama3.1:8b"]
# MODELS    = ["qwen2.5:7b"]

N_TOTAL     = 2000
TARGET_MIN, TARGET_MAX = 95, 145   # nới từ 110–130 lên 95–145 từ
FINAL_MIN, FINAL_MAX   = 80, 165   # nới từ 100–140 lên 80–165 từ (vẫn < 256 token của PhoBERT)
SHARE_MIN, SHARE_MAX   = 0.15, 0.85 # nới tỷ lệ phần người từ 20–80% lên 15–85%
MIN_AI_WORDS = 20                  # giảm nhẹ từ 25 xuống 20 từ
MIN_HUMAN_WORDS = 12               # giảm nhẹ từ 15 xuống 12 từ
MAX_RETRY   = 5                    # tăng số lần thử lại từ 3 lên 5
SEED        = 7                    # khác seed của bộ AI để chọn bài khác thứ t
OLLAMA_URL  = "http://localhost:11434/api/generate"

random.seed(SEED)

PROMPT = """Dưới đây là phần mở đầu của một bài báo tiếng Việt.
Hãy viết TIẾP phần còn lại của bài, dài khoảng {n} từ (ít nhất 2 câu), nối tiếp tự nhiên với câu cuối, giữ nguyên chủ đề và văn phong báo chí.

Yêu cầu:
- Chỉ trả về phần viết tiếp. KHÔNG lặp lại phần mở đầu.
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

def choose_human_part(text):
    """Chọn k câu đầu (hoặc mệnh đề nếu bài chỉ có 1 câu) sao cho phần người ≈ share × target."""
    sents = split_sents(text)
    if len(sents) < 2:
        # Nếu bài chỉ có 1 câu dài, tách tạm theo dấu phẩy/chấm phẩy để lấy phần mở đầu tự nhiên
        sents = [s.strip() for s in re.split(r"(?<=[,;:])\s+", norm(text)) if s.strip()]
    if len(sents) < 2:
        return None, 0

    target = random.randint(TARGET_MIN, TARGET_MAX)
    want = random.uniform(SHARE_MIN, SHARE_MAX) * target
    best_k, best_gap = None, 1e9
    for k in range(1, len(sents)):
        n_h = nw(" ".join(sents[:k]))
        if n_h < MIN_HUMAN_WORDS:
            continue
        gap = abs(n_h - want)
        if gap < best_gap:
            best_k, best_gap = k, gap
    if best_k is None:
        return None, 0
    human = " ".join(sents[:best_k])
    n_ai = max(MIN_AI_WORDS, target - nw(human))
    return human, n_ai

def clean_ai(text, human):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = norm(re.sub(r"[#*_`>]+", "", text))
    text = re.sub(r"^(Dưới đây là|Sau đây là|Phần (viết )?tiếp( theo)?)[^:]*:\s*", "", text, flags=re.I)
    text = re.sub(r"^[\"“]|[\"”]$", "", text).strip()
    if text.startswith(human[:40]):                       # nếu LLM lỡ lặp lại phần mở đầu
        text = text[len(human):].strip()
    if text.startswith("..."):
        text = text[3:].strip()
    return text

def is_bad(text):
    low = text.lower()
    return any(r in low for r in ["tôi không thể", "xin lỗi", "là một ai", "mô hình ngôn ngữ"])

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
if INPUT_HUMAN == "goc.jsonl":
    print("Lưu ý: đang dùng chung bài với goc.jsonl -> khi chia train/test phải chia theo parent_id.")


# %% ============================================================
# CELL 4: Sinh văn bản lai
# ================================================================
t0, ok, fail = time.time(), 0, 0
pbar = tqdm(jobs, desc="Sinh gocAI", unit="bài")
with open(OUTPUT, "a", encoding="utf-8") as fout:
    for k, (h, model) in enumerate(pbar, 1):
        pbar.set_description(f"Sinh gocAI [{model}]")
        rec = None
        for attempt in range(MAX_RETRY):
            human, n_ai = choose_human_part(h["text"])
            if human is None:
                break
            try:
                ai = clean_ai(call_ollama(model, PROMPT.format(n=n_ai, prefix=human),
                                          round(random.uniform(0.7, 1.0), 2)), human)
            except Exception as e:
                pbar.write(f"  Lỗi gọi {model}: {e}"); time.sleep(3); continue
            total = nw(human) + nw(ai)
            ai_ok = nw(ai) >= MIN_AI_WORDS and len(split_sents(ai)) >= 2
            if ai_ok and FINAL_MIN <= total <= FINAL_MAX and not is_bad(ai):
                rec = {"id": f"mix_{h['id']}", "text": f"{human} {ai}", "parent_id": h["id"],
                       "llm": model, "human_part": human, "ai_part": ai,
                       "boundary_word": nw(human), "n_words": total}
                break
        if rec is None:
            fail += 1
            pbar.set_postfix(OK=ok, bỏ=fail)
            continue
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
        ok += 1
        pbar.set_postfix(OK=ok, bỏ=fail)

pbar.close()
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