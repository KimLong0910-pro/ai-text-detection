# -*- coding: utf-8 -*-
"""
MÔ HÌNH 3 – TÌM RANH GIỚI ĐOẠN AI VIẾT      (chạy thử 1000 mẫu)
Dữ liệu:  gocAI.jsonl (văn bản lai: phần đầu người viết + phần sau AI viết tiếp)
          + một ít goc.jsonl (toàn bộ là người) + AI.jsonl (toàn bộ là AI)
Cách làm: gán nhãn TỪNG TỪ (0 = người, 1 = AI) -> điểm chuyển nhãn chính là ranh giới.
Metric:   MAE (lệch bao nhiêu từ), Accuracy ±5 từ, F1 theo từng từ.

Mỗi dòng trong gocAI.jsonl cần có: "text", "boundary_char" (ký tự bắt đầu phần AI)
(đúng định dạng do script mixed_10.py tạo ra).

Cài thư viện (1 lần):
  pip install torch transformers datasets scikit-learn underthesea pandas accelerate
"""

# %% ============================================================
# CELL 1: Cấu hình (thông số nhẹ, vừa GPU 8GB)
# ================================================================
import os, json, random
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

FILE_MIXED = "data/processed/gocAI_Phat.jsonl"
FILE_HUMAN = "data/processed/goc_2k.jsonl"
FILE_AI    = ""                            # Để trống vì chưa có AI.jsonl riêng
N_MIXED, N_HUMAN, N_AI = 1240, 180, 180     # tổng 1000 mẫu

MODEL_NAME = "vinai/phobert-base-v2"
MAX_LEN    = 256
BATCH      = 8
GRAD_ACC   = 2
EPOCHS     = 3
LR         = 2e-5                    #3e-5
SEED       = 42
OUTPUT_DIR = "models/out_model3_2"

random.seed(SEED)


# %% ============================================================
# CELL 2: Đọc dữ liệu và tách mỗi văn bản thành [phần người, phần AI]
# ================================================================
# def read_jsonl(path, n):
#     with open(path, encoding="utf-8") as f:
#         rows = [json.loads(l) for l in f if l.strip()]
#     random.shuffle(rows)
#     if len(rows) < n:
#         print(f"⚠️  {path} chỉ có {len(rows)} dòng (cần {n})")
#     return rows[:n]

# samples = []
# mixed_rows = read_jsonl(FILE_MIXED, N_MIXED + N_AI)

# for r in mixed_rows[:N_MIXED]:
#     samples.append({"group": r.get("parent_id") or r["id"], "kind": "lai",
#                     "human_part": r["human_part"].strip(), "ai_part": r["ai_part"].strip()})

# for r in read_jsonl(FILE_HUMAN, N_HUMAN):
#     samples.append({"group": r["id"], "kind": "nguoi", "human_part": r["text"], "ai_part": ""})

# if FILE_AI and os.path.exists(FILE_AI):
#     for r in read_jsonl(FILE_AI, N_AI):
#         samples.append({"group": r.get("parent_id") or r["id"], "kind": "ai", "human_part": "", "ai_part": r["text"]})
# else:
#     # Lấy phần ai_part từ 100 mẫu lai dư ra làm mẫu 100% AI (khác parent_id nên không bị leak)
#     for r in mixed_rows[N_MIXED:N_MIXED + N_AI]:
#         samples.append({"group": r.get("parent_id") or r["id"], "kind": "ai", "human_part": "", "ai_part": r["ai_part"].strip()})

# print(f"Tổng: {len(samples)} mẫu (lai {N_MIXED}, người {N_HUMAN}, AI {N_AI})")

import re

def read_jsonl(path, n):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    random.shuffle(rows)
    if len(rows) < n:
        print(f"⚠️  {path} chỉ có {len(rows)} dòng (cần {n})")
    return rows[:n]

def clean_human_end(hp):
    # Thay thế dấu chấm lửng cuối đoạn (..., …, . ..) bằng một dấu chấm câu bình thường
    hp = re.sub(r'(\s*\.\s*\.\s*\.|\s*…)+\s*$', '.', hp.strip())
    # Nếu kết thúc mà chưa có dấu ngắt câu (. ! ?), bổ sung dấu chấm để câu liền mạch với phần AI
    if hp and hp[-1] not in ".!?":
        hp += "."
    return hp

samples = []
mixed_rows = read_jsonl(FILE_MIXED, N_MIXED + N_AI)

for r in mixed_rows[:N_MIXED]:
    samples.append({"group": r.get("parent_id") or r["id"], "kind": "lai",
                    "human_part": clean_human_end(r["human_part"]),
                    "ai_part": r["ai_part"].strip()})

for r in read_jsonl(FILE_HUMAN, N_HUMAN):
    samples.append({"group": r["id"], "kind": "nguoi", "human_part": r["text"].strip(), "ai_part": ""})

if FILE_AI and os.path.exists(FILE_AI):
    for r in read_jsonl(FILE_AI, N_AI):
        samples.append({"group": r.get("parent_id") or r["id"], "kind": "ai", "human_part": "", "ai_part": r["text"].strip()})
else:
    for r in mixed_rows[N_MIXED:N_MIXED + N_AI]:
        samples.append({"group": r.get("parent_id") or r["id"], "kind": "ai", "human_part": "", "ai_part": r["ai_part"].strip()})

print(f"Tổng thực tế: {len(samples)} mẫu (lai {sum(s['kind']=='lai' for s in samples)}, "
      f"người {sum(s['kind']=='nguoi' for s in samples)}, AI {sum(s['kind']=='ai' for s in samples)})")


# %% ============================================================
# CELL 3: Tách từ cho PhoBERT và gán nhãn từng từ
#   Tách từ riêng phần người và phần AI -> biết chính xác từ nào thuộc phần nào
# ================================================================
from underthesea import word_tokenize

def segment_words(text):
    return word_tokenize(text, format="text").split() if text else []

for s in samples:
    hw, aw = segment_words(s["human_part"]), segment_words(s["ai_part"])
    s["words"]  = hw + aw
    s["labels"] = [0] * len(hw) + [1] * len(aw)
    s["boundary"] = len(hw)            # vị trí từ đầu tiên do AI viết

ex = next(s for s in samples if s["kind"] == "lai")
print("Ví dụ:", " ".join(ex["words"][:ex["boundary"]][-8:]), " ||AI>> ",
      " ".join(ex["words"][ex["boundary"]:][:8]))


# %% ============================================================
# CELL 4: Chia train / val / test theo nhóm (chống rò rỉ)
# ================================================================
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

idx, groups = np.arange(len(samples)), [s["group"] for s in samples]
tr, tmp = next(GroupShuffleSplit(1, test_size=0.3, random_state=SEED).split(idx, groups=groups))
va_rel, te_rel = next(GroupShuffleSplit(1, test_size=0.5, random_state=SEED)
                      .split(tmp, groups=[groups[i] for i in tmp]))
train = [samples[i] for i in tr]
val   = [samples[i] for i in tmp[va_rel]]
test  = [samples[i] for i in tmp[te_rel]]
print(f"Train {len(train)} | Val {len(val)} | Test {len(test)}")


# %% ============================================================
# CELL 5: Mã hóa cho PhoBERT, căn chỉnh nhãn với token
#   PhoBERT không có tokenizer "fast" nên tự căn chỉnh:
#   mỗi từ có thể thành nhiều mảnh -> mảnh đầu giữ nhãn, các mảnh sau gán -100 (bỏ qua)
# ================================================================
from transformers import AutoTokenizer
from datasets import Dataset

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def encode(s):
    ids, labs, first_pos = [tokenizer.cls_token_id], [-100], []
    for w, l in zip(s["words"], s["labels"]):
        pieces = tokenizer.encode(w, add_special_tokens=False) or [tokenizer.unk_token_id]
        if len(ids) + len(pieces) >= MAX_LEN - 1:
            break                                   # cắt nếu quá dài
        first_pos.append(len(ids))
        ids += pieces
        labs += [l] + [-100] * (len(pieces) - 1)
    ids.append(tokenizer.sep_token_id); labs.append(-100)
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labs,
            "n_words_kept": len(first_pos)}

enc_train = [encode(s) for s in train]
enc_val   = [encode(s) for s in val]
enc_test  = [encode(s) for s in test]
cut = sum(e["n_words_kept"] < len(s["words"]) for e, s in zip(enc_train, train))
print(f"Số mẫu train bị cắt vì quá {MAX_LEN} token: {cut}/{len(train)}")

cols = ["input_ids", "attention_mask", "labels"]
ds_train = Dataset.from_list([{k: e[k] for k in cols} for e in enc_train])
ds_val   = Dataset.from_list([{k: e[k] for k in cols} for e in enc_val])
ds_test  = Dataset.from_list([{k: e[k] for k in cols} for e in enc_test])


# %% ============================================================
# CELL 6: Hàm tìm ranh giới và các metric
# ================================================================
import torch
from sklearn.metrics import f1_score

def find_boundary(word_preds):
    """Chọn điểm k sao cho ít mâu thuẫn nhất: trước k là người (0), từ k trở đi là AI (1)."""
    word_preds = np.asarray(word_preds)
    n = len(word_preds)
    ai_before = np.concatenate([[0], np.cumsum(word_preds == 1)])           # số từ "AI" trước k
    human_after = np.concatenate([np.cumsum((word_preds == 0)[::-1])[::-1], [0]])  # số từ "người" từ k
    return int(np.argmin(ai_before + human_after))                          # k trong [0, n]

def boundary_metrics(logits, labels, tol=5):
    preds = logits.argmax(-1)
    maes, hits, y_all, p_all = [], [], [], []
    for pr, lb in zip(preds, labels):
        m = lb != -100                       # chỉ lấy mảnh đầu của mỗi từ
        y_w, p_w = lb[m], pr[m]
        true_b = int((y_w == 0).sum())       # dữ liệu luôn dạng 0...0 1...1
        pred_b = find_boundary(p_w)
        maes.append(abs(pred_b - true_b)); hits.append(abs(pred_b - true_b) <= tol)
        y_all += y_w.tolist(); p_all += p_w.tolist()
    return {"mae_tu": float(np.mean(maes)), f"acc_pm{tol}_tu": float(np.mean(hits)),
            "f1_tung_tu": f1_score(y_all, p_all, zero_division=0)}

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    return boundary_metrics(np.asarray(logits), np.asarray(labels))


# %% ============================================================
# CELL 7: Huấn luyện
# ================================================================
from transformers import (AutoModelForTokenClassification, TrainingArguments, Trainer,
                          DataCollatorForTokenClassification, EarlyStoppingCallback)

use_cuda = torch.cuda.is_available()
print("Thiết bị:", "cuda" if use_cuda else ("mps" if torch.backends.mps.is_available() else "cpu"))

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME, num_labels=2, id2label={0: "NGUOI", 1: "AI"}, label2id={"NGUOI": 0, "AI": 1})

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=LR,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=BATCH * 2,
    gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS,
    warmup_steps=20,
    # warmup_ratio=0.1,
    weight_decay=0.05,
    label_smoothing_factor = 0.1,
    fp16=use_cuda,
    eval_strategy="epoch",               # bản transformers cũ: evaluation_strategy
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="mae_tu",
    greater_is_better=False,             # MAE càng nhỏ càng tốt
    save_total_limit=1,
    logging_steps=10,
    seed=SEED,
    report_to="none",
    dataloader_pin_memory=False,
)

trainer = Trainer(model=model, args=args, train_dataset=ds_train, eval_dataset=ds_val,
                  processing_class=tokenizer, data_collator=DataCollatorForTokenClassification(tokenizer),
                  compute_metrics=compute_metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
trainer.train()


# %% ============================================================
# CELL 8: Kết quả + xem thử vài ví dụ
# ================================================================
import pandas as pd

out = trainer.predict(ds_test)
print("\n===== KẾT QUẢ TRÊN TẬP TEST – MÔ HÌNH 3 =====")
for k, v in boundary_metrics(out.predictions, out.label_ids).items():
    print(f"  {k:<12}: {v:.4f}")

# Baseline đơn giản để so sánh: luôn đoán ranh giới ở giữa văn bản
mid_mae = np.mean([abs(len(s["words"]) // 2 - s["boundary"]) for s in test])
print(f"  (Baseline 'đoán giữa bài' MAE = {mid_mae:.1f} từ — mô hình phải thấp hơn nhiều)")

log = pd.DataFrame(trainer.state.log_history)
print("\nTrain loss / Val loss theo epoch:")
print(log.groupby("epoch")[["loss", "eval_loss", "eval_mae_tu"]].last().round(4))

preds = out.predictions.argmax(-1)
print("\nVí dụ dự đoán (văn bản lai):")
shown = 0
for s, pr, lb in zip(test, preds, out.label_ids):
    if s["kind"] != "lai":
        continue
    p_w = pr[lb != -100]
    kb = find_boundary(p_w)
    print(f"- Thật: từ {s['boundary']} | Dự đoán: từ {kb}")
    print("  ...", " ".join(s["words"][max(0, kb - 6):kb]), " ||AI>> ", " ".join(s["words"][kb:kb + 6]))
    shown += 1
    if shown == 3:
        break