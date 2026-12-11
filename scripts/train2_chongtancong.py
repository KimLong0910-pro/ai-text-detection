# -*- coding: utf-8 -*-
"""
MÔ HÌNH 2 – CHỐNG TẤN CÔNG   (bộ 2k, MacBook M4 Pro – giới hạn ~16GB)
Dữ liệu:  goc_2k_final.jsonl + AI_2k_final.jsonl + AIattack_2k_final.jsonl
Cách ghép (cùng chủ đề, cân bằng 1:1):
  mỗi bài gốc -> 1 mẫu NGƯỜI (nhãn 0) + 1 mẫu AI (nhãn 1)
  mẫu AI là bản AI sạch (50%) hoặc 1 bản bị tấn công của chính bài đó (50%)
Đánh giá độ bền: với mọi bài thuộc tập test -> thử AI sạch + đủ 4 kiểu tấn công.

Cài (1 lần): pip install torch transformers datasets scikit-learn underthesea pandas accelerate
Chạy:        caffeinate -i python train2_chongtancong.py
"""

# %% ============================================================
# CELL 1: Cấu hình
# ================================================================
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.85"   # chặn trên ~16GB
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]  = "0.7"    # phải nhỏ hơn số ở trên
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json, random, re, collections
import numpy as np

FILE_HUMAN  = "data/processed/goc_2k_final.jsonl"
FILE_AI     = "data/processed/AI_2k_final.jsonl"
FILE_ATTACK = "data/processed/AIattack_2k_final.jsonl"

CUT_WORDS   = 90           # GIỐNG kiem_tra_meo.py
ATTACK_RATE = 0.5          # 50% mẫu AI là bản bị tấn công

MODEL_NAME  = "vinai/phobert-base-v2"
MAX_LEN     = 160          # 90 từ ~ 120-150 token
BATCH       = 16           # nếu báo "out of memory": BATCH=8, GRAD_ACC=4
GRAD_ACC    = 2            # batch hiệu dụng = 32
EVAL_BATCH  = 32
EPOCHS      = 6            # có early stopping
LR          = 2e-5
WARMUP      = 0.1
WEIGHT_DECAY= 0.01
SEED        = 42
OUTPUT_DIR  = "models/train02/out_model2"
SEG_CACHE   = "data/cache/seg_cache_model2.jsonl"

random.seed(SEED); np.random.seed(SEED)


# %% ============================================================
# CELL 2: Chuẩn hóa + đọc dữ liệu, ghép theo bài gốc
# ================================================================
def norm(t):                                   # GIỐNG kiem_tra_meo.py
    t = t.replace("…", "...")
    t = re.sub(r"\.{2,}", ".", t)
    t = t.replace(";", ",")
    t = re.sub(r"[()\[\]]", "", t)
    t = re.sub(r"[“”]", '"', t)
    t = re.sub(r"\s*-\s*", " - ", t)
    return re.sub(r"\s+", " ", t).strip()

cut = lambda t: " ".join(norm(t).split()[:CUT_WORDS])
read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

human  = {r["id"]: r for r in read(FILE_HUMAN)}
ai     = {r["parent_id"]: r for r in read(FILE_AI)}               # gốc -> bài AI
attack = collections.defaultdict(list)                             # id AI -> các bản tấn công
for r in read(FILE_ATTACK):
    attack[r["parent_id"]].append(r)

parents = sorted(p for p in human if p in ai)                      # chỉ bài gốc có bài AI
print(f"Số bài gốc dùng được: {len(parents)}")

data = []          # mẫu dùng để train/val/test
for p in parents:
    data.append({"group": p, "raw": human[p]["text"], "label": 0, "kind": "người", "llm": "human"})
    a = ai[p]
    atts = attack.get(a["id"], [])
    if atts and random.random() < ATTACK_RATE:
        k = random.choice(atts)
        data.append({"group": p, "raw": k["text"], "label": 1, "kind": k["attack"], "llm": a["llm"]})
    else:
        data.append({"group": p, "raw": a["text"], "label": 1, "kind": "AI sạch", "llm": a["llm"]})

for d in data:
    d["raw"] = cut(d["raw"])
print("Số mẫu theo loại:", dict(collections.Counter(d["kind"] for d in data)))


# %% ============================================================
# CELL 3: Chia train/val/test THEO BÀI GỐC (70/15/15) – chống rò rỉ
# ================================================================
from sklearn.model_selection import GroupShuffleSplit

groups = [d["group"] for d in data]
idx = np.arange(len(data))
tr_idx, tmp_idx = next(GroupShuffleSplit(1, test_size=0.3, random_state=SEED).split(idx, groups=groups))
va_rel, te_rel  = next(GroupShuffleSplit(1, test_size=0.5, random_state=SEED).split(
                       tmp_idx, groups=[groups[i] for i in tmp_idx]))
va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]
test_groups = {groups[i] for i in te_idx}

# Bộ test độ bền: mọi bài test -> AI sạch + đủ các bản tấn công
robust = []
for p in test_groups:
    a = ai[p]
    robust.append({"raw": cut(a["text"]), "label": 1, "kind": "AI sạch", "llm": a["llm"]})
    for k in attack.get(a["id"], []):
        robust.append({"raw": cut(k["text"]), "label": 1, "kind": k["attack"], "llm": a["llm"]})

for n, ids in [("Train", tr_idx), ("Val", va_idx), ("Test", te_idx)]:
    print(f"{n}: {len(ids)} mẫu (AI {sum(data[i]['label'] for i in ids)})")
print(f"Bộ test độ bền: {len(robust)} mẫu AI")


# %% ============================================================
# CELL 4: Tách từ (underthesea) – có cache để lần sau chạy nhanh
# ================================================================
from underthesea import word_tokenize

cache = json.load(open(SEG_CACHE, encoding="utf-8")) if os.path.exists(SEG_CACHE) else {}
def segment(t):
    if t not in cache:
        cache[t] = word_tokenize(t, format="text")
    return cache[t]

for d in data + robust:
    d["text"] = segment(d["raw"])
json.dump(cache, open(SEG_CACHE, "w", encoding="utf-8"), ensure_ascii=False)


# %% ============================================================
# CELL 5: Tokenize
# ================================================================
from datasets import Dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tok = lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LEN)
mk  = lambda rows: Dataset.from_list([{"text": r["text"], "label": r["label"]} for r in rows]).map(tok, batched=True)

train = [data[i] for i in tr_idx]; val = [data[i] for i in va_idx]; test = [data[i] for i in te_idx]
ds_train, ds_val, ds_test, ds_rob = mk(train), mk(val), mk(test), mk(robust)

lens = [len(x) for x in ds_train["input_ids"]]
print(f"Độ dài token: TB {np.mean(lens):.0f}, max {max(lens)} | bị cắt: {sum(l >= MAX_LEN for l in lens)}/{len(lens)}")


# %% ============================================================
# CELL 6: Metric
# ================================================================
import torch
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve)

def tpr_at_fpr(y, p, target=0.01):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0

def ece(y, p, n_bins=10):
    conf = np.where(p >= 0.5, p, 1 - p); pred = (p >= 0.5).astype(int)
    bins = np.linspace(0.5, 1.0, n_bins + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)

def all_metrics(y, p, thr=0.5):
    y, p = np.asarray(y), np.asarray(p); pred = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "auroc": roc_auc_score(y, p),
            "tpr@1%fpr": tpr_at_fpr(y, p),
            "fpr_nghi_oan": float(pred[y == 0].mean()),
            "ece": ece(y, p)}

def compute_metrics(ev):
    logits, y = ev
    return all_metrics(y, torch.softmax(torch.tensor(logits), -1)[:, 1].numpy())

def prob_ai(ds):
    return torch.softmax(torch.tensor(trainer.predict(ds).predictions), -1)[:, 1].numpy()


# %% ============================================================
# CELL 7: Huấn luyện
# ================================================================
from transformers import (AutoModelForSequenceClassification, TrainingArguments, Trainer,
                          DataCollatorWithPadding, EarlyStoppingCallback, TrainerCallback)

class ClearMPSCache(TrainerCallback):              # giải phóng bộ nhớ MPS định kỳ
    def on_step_end(self, args, state, control, **kw):
        if state.global_step % 50 == 0 and torch.backends.mps.is_available(): torch.mps.empty_cache()
    def on_evaluate(self, args, state, control, **kw):
        if torch.backends.mps.is_available(): torch.mps.empty_cache()

dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Thiết bị:", dev)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
steps_per_epoch = int(np.ceil(len(ds_train) / (BATCH * GRAD_ACC)))

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=LR,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=EVAL_BATCH,
    gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS,
    warmup_steps=int(WARMUP * steps_per_epoch * EPOCHS),
    weight_decay=WEIGHT_DECAY,
    max_grad_norm=1.0,
    fp16=(dev == "cuda"),
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=1,
    logging_steps=20,
    seed=SEED,
    report_to="none",
    dataloader_pin_memory=False,
    dataloader_num_workers=0,
)

trainer = Trainer(model=model, args=args, train_dataset=ds_train, eval_dataset=ds_val,
                  processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
                  compute_metrics=compute_metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=2), ClearMPSCache()])
trainer.train()


# %% ============================================================
# CELL 8: Kết quả trên tập TEST + kiểm tra overfit
# ================================================================
import pandas as pd

y_te = np.array([d["label"] for d in test]); p_te = prob_ai(ds_test)
y_tr = np.array([d["label"] for d in train]); p_tr = prob_ai(ds_train)
m_te, m_tr = all_metrics(y_te, p_te), all_metrics(y_tr, p_tr)

print("\n===== KẾT QUẢ – MÔ HÌNH 2 =====")
print(f"{'metric':<14}{'train':>9}{'test':>9}")
for k in m_te:
    print(f"{k:<14}{m_tr[k]:>9.4f}{m_te[k]:>9.4f}")
gap = m_tr["f1"] - m_te["f1"]
print(f"\nChênh F1 train - test = {gap:.3f} ->",
      "OVERFIT" if gap > 0.05 else "ổn (không overfit rõ)")

# log = pd.DataFrame(trainer.state.log_history)
# print("\nLoss theo epoch (val loss tăng trong khi train loss giảm = overfit):")
# print(log.groupby("epoch")[["loss", "eval_loss", "eval_f1"]].last().round(4))

log = pd.DataFrame(trainer.state.log_history)
metric_cols = [c for c in ["loss", "eval_loss", "eval_mae_tu", "eval_f1"] if c in log.columns]
sub_log = log[log["epoch"].notna()][["epoch"] + metric_cols].copy().reset_index(drop=True)
sub_log.insert(0, "STT", np.arange(1, len(sub_log) + 1))

fmt_log = pd.DataFrame({"STT": sub_log["STT"]})
fmt_log["epoch"] = sub_log["epoch"].apply(lambda v: "-" if pd.isna(v) else f"{v:.4f}")
for c in metric_cols:
    fmt_log[c] = sub_log[c].apply(lambda v: "-" if pd.isna(v) else f"{v:.4f}")

print("\nTrain loss / Val loss theo bước log:")
print(fmt_log.to_string(index=False))


# %% ============================================================
# CELL 9: Độ bền – tỉ lệ bắt được AI theo kiểu tấn công + theo LLM
# ================================================================
p_rob = prob_ai(ds_rob)
df = pd.DataFrame({"kind": [r["kind"] for r in robust], "llm": [r["llm"] for r in robust], "p_ai": p_rob})
df["bat_duoc"] = df.p_ai >= 0.5

rob = df.groupby("kind").agg(so_mau=("bat_duoc", "size"), recall=("bat_duoc", "mean"))
rob["giam_so_voi_AI_sach"] = rob.loc["AI sạch", "recall"] - rob["recall"]
print("\nTỉ lệ bắt được AI theo kiểu tấn công (giảm càng ít càng bền):")
print(rob.sort_values("recall", ascending=False).round(3))

print("\nTỉ lệ bắt được theo LLM sinh bài:")
print(df.groupby("llm").bat_duoc.mean().round(3))

nghi_oan = [(d["raw"][:120], p) for d, p in zip(test, p_te) if d["label"] == 0 and p >= 0.5]
print(f"\nSố bài NGƯỜI bị nghi oan trong test: {len(nghi_oan)}")
for t, p in sorted(nghi_oan, key=lambda x: -x[1])[:3]:
    print(f"  p_AI={p:.2f} | {t}...")


# %% ============================================================
# CELL 10: Lưu mô hình + dự đoán
# ================================================================
# trainer.save_model(f"{OUTPUT_DIR}/best_model"); tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")
# pd.DataFrame({"text": [d["raw"] for d in test], "label": y_te, "kind": [d["kind"] for d in test],
#               "p_ai": p_te}).to_csv(f"{OUTPUT_DIR}/test_predictions.csv", index=False)
# df.to_csv(f"{OUTPUT_DIR}/robust_predictions.csv", index=False)
# print(f"\nĐã lưu mô hình và dự đoán vào {OUTPUT_DIR}/")

import matplotlib.pyplot as plt

os.makedirs(OUTPUT_DIR, exist_ok=True)

df_test_out = pd.DataFrame({
    "stt": np.arange(1, len(test) + 1),
    "text": [d["raw"] for d in test],
    "label": y_te,
    "kind": [d["kind"] for d in test],
    "p_ai": p_te,
})
df_rob_out = df.copy()
df_rob_out.insert(0, "stt", np.arange(1, len(df_rob_out) + 1))

trainer.save_model(f"{OUTPUT_DIR}/best_model")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")
df_test_out.to_csv(f"{OUTPUT_DIR}/test_predictions.csv", index=False)
df_rob_out.to_csv(f"{OUTPUT_DIR}/robust_predictions.csv", index=False)
print(f"\nĐã lưu mô hình và dự đoán vào {OUTPUT_DIR}/")

# Đồ thị mềm mại, rõ đường (chỉ train_loss và eval_loss, không hiển thị eval_f1)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=150)
fig.patch.set_facecolor("#faf8f9")
ax.set_facecolor("#ffffff")

if "loss" in sub_log.columns:
    tr_pts = sub_log[sub_log["loss"].notna()]
    if not tr_pts.empty:
        ax.plot(
            tr_pts["epoch"], tr_pts["loss"],
            color="#2563eb", linewidth=2.4, linestyle="-",
            marker="o", markersize=5.5, markerfacecolor="#3b82f6",
            markeredgecolor="#ffffff", markeredgewidth=1.1,
            alpha=0.95, label="train_loss"
        )

if "eval_loss" in sub_log.columns:
    va_pts = sub_log[sub_log["eval_loss"].notna()]
    if not va_pts.empty:
        ax.plot(
            va_pts["epoch"], va_pts["eval_loss"],
            color="#ea580c", linewidth=2.4, linestyle="-",
            marker="s", markersize=6.0, markerfacecolor="#fb923c",
            markeredgecolor="#ffffff", markeredgewidth=1.1,
            alpha=0.95, label="eval_loss"
        )

ax.set_title("Model 2 - Train vs Eval Loss", fontsize=12.5, fontweight="bold", color="#1e293b", pad=12)
ax.set_xlabel("epoch", fontsize=10.5, color="#334155")
ax.set_ylabel("loss", fontsize=10.5, color="#334155")
ax.tick_params(colors="#475569", labelsize=9.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#cbd5e1")
ax.spines["bottom"].set_color("#cbd5e1")
ax.grid(True, linestyle="--", linewidth=0.75, color="#cbd5e1", alpha=0.65)
ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=9.5)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/Do_Thi.png", dpi=150, facecolor=fig.get_facecolor())
plt.close()

import plotly.graph_objects as go

fig_html = go.Figure()

if "loss" in sub_log.columns:
    tr_pts = sub_log[sub_log["loss"].notna()]
    if not tr_pts.empty:
        fig_html.add_trace(go.Scatter(
            x=tr_pts["epoch"],
            y=tr_pts["loss"],
            mode="lines+markers",
            name="train_loss",
            marker=dict(symbol="circle", size=9, color="#2563eb", line=dict(color="#ffffff", width=1.5)),
            line=dict(color="#2563eb", width=2.5),
            hovertemplate="<b>train_loss</b><br>epoch: %{x:.4f}<br>loss: %{y:.4f}<extra></extra>"
        ))

if "eval_loss" in sub_log.columns:
    va_pts = sub_log[sub_log["eval_loss"].notna()]
    if not va_pts.empty:
        fig_html.add_trace(go.Scatter(
            x=va_pts["epoch"],
            y=va_pts["eval_loss"],
            mode="lines+markers",
            name="eval_loss",
            marker=dict(symbol="square", size=10, color="#ea580c", line=dict(color="#ffffff", width=1.5)),
            line=dict(color="#ea580c", width=2.5),
            hovertemplate="<b>eval_loss</b><br>epoch: %{x:.4f}<br>loss: %{y:.4f}<extra></extra>"
        ))

fig_html.update_layout(
    title="Model 2 - Train vs Eval Loss",
    xaxis_title="epoch",
    yaxis_title="loss",
    hovermode="closest",
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

html_path = f"{OUTPUT_DIR}/Do_Thi.html"
fig_html.write_html(html_path, include_plotlyjs="cdn")
# fig_html.write_html(html_path, include_plotlyjs=True) # khi nào cần lưu kết quả để nộp báo cáo, trình bày
print(f"Đã lưu đồ thị tương tác tại: {html_path}")