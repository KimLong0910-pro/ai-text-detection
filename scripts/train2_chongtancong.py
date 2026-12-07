# -*- coding: utf-8 -*-
"""
MÔ HÌNH 2 – CHỐNG TẤN CÔNG      (chạy thử 1000 mẫu)
Dữ liệu:  goc.jsonl (người viết) + AI.jsonl (AI viết 100%) + AIattack.jsonl (AI bị tấn công)
Mục đích: kiểm tra code, xem các metric, và xem mô hình còn bắt được văn bản AI
          đã bị viết lại / humanize / thêm lỗi gõ hay không.

Cài thư viện (1 lần):
  pip install torch transformers datasets scikit-learn underthesea pandas accelerate
"""

# %% ============================================================
# CELL 1: Cấu hình (thông số nhẹ, vừa GPU 8GB)
# ================================================================
import os, json, random
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

FILE_HUMAN  = "goc.jsonl"
FILE_AI     = "AI.jsonl"
FILE_ATTACK = "AIattack.jsonl"
N_HUMAN, N_AI, N_ATTACK = 500, 250, 250    # tổng 1000 mẫu (người : AI = 1 : 1)

MODEL_NAME = "vinai/phobert-base-v2"
MAX_LEN    = 256
BATCH      = 8                    # vừa 8GB VRAM
GRAD_ACC   = 2                    # batch hiệu dụng = 16
EPOCHS     = 3
LR         = 2e-5
SEED       = 42
OUTPUT_DIR = "out_model2"

random.seed(SEED)


# %% ============================================================
# CELL 2: Đọc dữ liệu, lấy mẫu cân bằng
# ================================================================
def read_all(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def sample(rows, n, name):
    rows = rows[:]
    random.shuffle(rows)
    if len(rows) < n:
        print(f"⚠️  {name} chỉ có {len(rows)} dòng (cần {n})")
    return rows[:n]

all_h, all_a, all_k = read_all(FILE_HUMAN), read_all(FILE_AI), read_all(FILE_ATTACK)

# Bản đồ id -> parent_id để tìm "bài gốc" của mọi văn bản (chống rò rỉ khi chia tập)
PARENT = {r["id"]: r.get("parent_id") for r in all_h + all_a + all_k}
def root(i):
    seen = set()
    while PARENT.get(i) and i not in seen:
        seen.add(i); i = PARENT[i]
    return i

data = []
for r in sample(all_h, N_HUMAN, FILE_HUMAN):
    data.append({"id": r["id"], "raw": r["text"], "label": 0, "attack": "none"})
for r in sample(all_a, N_AI, FILE_AI):
    data.append({"id": r["id"], "raw": r["text"], "label": 1, "attack": "none"})
for r in sample(all_k, N_ATTACK, FILE_ATTACK):
    data.append({"id": r["id"], "raw": r["text"], "label": 1, "attack": r.get("attack", "attack")})
for d in data:
    d["group"] = root(d["id"])

import collections
print("Số mẫu theo loại:", dict(collections.Counter(
    "người" if d["label"] == 0 else f"AI-{d['attack']}" for d in data)))


# %% ============================================================
# CELL 3: Kiểm tra nhanh "dữ liệu có tủ không" (chưa cần PhoBERT)
#   Nếu chỉ dựa vào ĐỘ DÀI, DẤU CÂU mà đoán đúng cao -> dữ liệu có dấu hiệu tủ
# ================================================================
import re, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

def surface_features(t):
    w = t.split()
    return [len(w), len(t), np.mean([len(x) for x in w]) if w else 0,
            t.count(",") / max(1, len(w)), t.count(".") / max(1, len(w)),
            len(re.findall(r"[\"“”:;()\-]", t)) / max(1, len(w))]

X_s = np.array([surface_features(d["raw"]) for d in data])
y_s = np.array([d["label"] for d in data])
acc_s = cross_val_score(LogisticRegression(max_iter=2000), X_s, y_s, cv=5).mean()
print(f"Độ chính xác chỉ dựa vào độ dài/dấu câu: {acc_s:.1%}")
print("  -> Gần 50%: tốt | Trên ~75%: dữ liệu có dấu hiệu tủ, cần cân bằng lại độ dài/làm sạch")

for lab, name in [(0, "Người"), (1, "AI")]:
    lens = [len(d["raw"].split()) for d in data if d["label"] == lab]
    print(f"  Độ dài {name}: trung bình {np.mean(lens):.0f} từ (min {min(lens)}, max {max(lens)})")


# %% ============================================================
# CELL 4: Tách từ cho PhoBERT + chia train/val/test theo nhóm (chống rò rỉ)
# ================================================================
from underthesea import word_tokenize
from sklearn.model_selection import GroupShuffleSplit

def segment(text):
    return word_tokenize(text, format="text")     # "học sinh" -> "học_sinh"

for d in data:
    d["text"] = segment(d["raw"])

# bài AI sinh từ bài người nào thì chung nhóm với bài đó -> không bị chia ra 2 tập
groups = [d["group"] for d in data]
idx = np.arange(len(data))
gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
tr_idx, tmp_idx = next(gss.split(idx, groups=groups))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
va_rel, te_rel = next(gss2.split(tmp_idx, groups=[groups[i] for i in tmp_idx]))
va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]

split = lambda ids: [{"text": data[i]["text"], "label": data[i]["label"],
                      "attack": data[i]["attack"]} for i in ids]
train, val, test = split(tr_idx), split(va_idx), split(te_idx)
for n, s in [("Train", train), ("Val", val), ("Test", test)]:
    print(f"{n}: {len(s)} mẫu (AI {sum(x['label'] for x in s)})")


# %% ============================================================
# CELL 5: Tokenize
# ================================================================
from datasets import Dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tok = lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LEN)
drop = lambda rows: [{"text": r["text"], "label": r["label"]} for r in rows]
ds_train = Dataset.from_list(drop(train)).map(tok, batched=True)
ds_val   = Dataset.from_list(drop(val)).map(tok, batched=True)
ds_test  = Dataset.from_list(drop(test)).map(tok, batched=True)

n_trunc = sum(len(tokenizer(d["text"])["input_ids"]) > MAX_LEN for d in train)
print(f"Số mẫu train bị cắt vì dài hơn {MAX_LEN} token: {n_trunc}/{len(train)}")


# %% ============================================================
# CELL 6: Các hàm tính metric
# ================================================================
import torch
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve)

def tpr_at_fpr(y, p, target=0.01):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0

def ece(y, p, n_bins=10):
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
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    human = y == 0
    return {
        "accuracy":  accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall":    recall_score(y, pred, zero_division=0),
        "f1":        f1_score(y, pred, zero_division=0),
        "auroc":     roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
        "tpr@1%fpr": tpr_at_fpr(y, p),
        "fpr_nghi_oan": float(pred[human].mean()) if human.any() else float("nan"),
        "ece":       ece(y, p),
    }

def compute_metrics(eval_pred):
    logits, y = eval_pred
    p = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    return all_metrics(y, p)


# %% ============================================================
# CELL 7: Huấn luyện
# ================================================================
from transformers import (AutoModelForSequenceClassification, TrainingArguments, Trainer,
                          DataCollatorWithPadding, EarlyStoppingCallback)

use_cuda = torch.cuda.is_available()
print("Thiết bị:", "cuda" if use_cuda else ("mps" if torch.backends.mps.is_available() else "cpu"))

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=LR,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=BATCH * 2,
    gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS,
    warmup_ratio=0.1,
    weight_decay=0.01,
    fp16=use_cuda,                       # chỉ bật trên GPU NVIDIA, giúp tiết kiệm VRAM
    eval_strategy="epoch",               # bản transformers cũ: evaluation_strategy
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=1,
    logging_steps=10,
    seed=SEED,
    report_to="none",
    dataloader_pin_memory=False,
)

trainer = Trainer(model=model, args=args, train_dataset=ds_train, eval_dataset=ds_val,
                  processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
                  compute_metrics=compute_metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
trainer.train()


# %% ============================================================
# CELL 8: Kết quả
# ================================================================
import pandas as pd

res = trainer.evaluate(ds_test)
print("\n===== KẾT QUẢ TRÊN TẬP TEST – MÔ HÌNH 2 =====")
for k, v in res.items():
    if k.startswith("eval_") and isinstance(v, float):
        print(f"  {k[5:]:<14}: {v:.4f}")

log = pd.DataFrame(trainer.state.log_history)
print("\nTrain loss / Val loss theo epoch (val loss tăng trong khi train loss giảm = overfit):")
print(log.groupby("epoch")[["loss", "eval_loss", "eval_f1"]].last().round(4))

# ---- Độ bền: tỷ lệ bắt được văn bản AI theo từng kiểu tấn công ----
pred_out = trainer.predict(ds_test)
p_test = torch.softmax(torch.tensor(pred_out.predictions), dim=-1)[:, 1].numpy()
df_t = pd.DataFrame({"attack": [r["attack"] for r in test],
                     "label": [r["label"] for r in test], "p_ai": p_test})
ai_part = df_t[df_t.label == 1]
rob = ai_part.groupby("attack").apply(
    lambda g: pd.Series({"so_mau": len(g), "recall": (g.p_ai >= 0.5).mean()}))
base = rob.loc["none", "recall"] if "none" in rob.index else float("nan")
rob["giam_so_voi_AI_sach"] = base - rob["recall"]
print("\nTỷ lệ bắt được văn bản AI theo kiểu tấn công (giảm càng ít càng bền):")
print(rob.round(3))

print("\nLưu ý: tập test nhỏ -> TPR@1%FPR và ECE chỉ để kiểm tra code, chưa dùng để kết luận.")