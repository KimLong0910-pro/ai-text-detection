# -*- coding: utf-8 -*-
"""
MÔ HÌNH 3 – TÌM RANH GIỚI ĐOẠN AI VIẾT   (bộ 2k, MacBook M4 Pro – giới hạn ~16GB)
Dữ liệu:  gocAI_2k_final.jsonl (lai: đầu người viết + sau AI viết tiếp)
          + một ít goc_2k_final.jsonl (toàn người) + AI_2k_final.jsonl (toàn AI)
Cách làm: gán nhãn TỪNG TỪ (0 = người, 1 = AI) -> điểm chuyển nhãn = ranh giới.
Metric:   MAE (lệch bao nhiêu từ), Accuracy ±5 từ, F1 từng từ, so với baseline "đoán giữa bài".

Cài (1 lần): pip install torch transformers datasets scikit-learn underthesea pandas accelerate
Chạy:        caffeinate -i python train3_ranhgioi.py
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

FILE_MIXED = "data/processed/gocAI_2k_final.jsonl"
FILE_HUMAN = "data/processed/goc_2k_final.jsonl"
FILE_AI    = "data/processed/AI_2k_final.jsonl"
N_PURE     = 400            # số bài toàn-người và toàn-AI thêm vào (mỗi loại)

MODEL_NAME  = "vinai/phobert-base-v2"
MAX_LEN     = 256           # bài lai ~125 từ -> ~180-230 token
BATCH       = 8             # bài dài ~230 token -> batch nhỏ cho vừa 16GB
GRAD_ACC    = 4             # batch hiệu dụng = 32
EVAL_BATCH  = 16
EPOCHS      = 8             # có early stopping
LR          = 3e-5
WARMUP      = 0.1
WEIGHT_DECAY= 0.01
TOL         = 5             # cho phép lệch ±5 từ
SEED        = 42
OUTPUT_DIR  = "models/train03/out_model3"
SEG_CACHE   = "data/cache/seg_cache_model3.jsonl"

random.seed(SEED); np.random.seed(SEED)


# %% ============================================================
# CELL 2: Đọc dữ liệu -> mỗi mẫu = [phần người, phần AI]
# ================================================================
def norm(t):                                   # GIỐNG kiem_tra_meo.py
    t = t.replace("…", "...")
    t = re.sub(r"\.{2,}", ".", t)
    t = t.replace(";", ",")
    t = re.sub(r"[()\[\]]", "", t)
    t = re.sub(r"[“”]", '"', t)
    t = re.sub(r"\s*-\s*", " - ", t)
    return re.sub(r"\s+", " ", t).strip()

read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
mixed, human, ai = read(FILE_MIXED), read(FILE_HUMAN), read(FILE_AI)

def fix_join(h, a):
    # Phần người kết thúc bằng "..." (-> ".") mà AI viết tiếp bằng chữ thường -> lộ ranh giới.
    # Viết hoa chữ đầu phần AI để bỏ "mẹo" này.
    if h[-1:] in ".!?" and a[:1].islower():
        a = a[0].upper() + a[1:]
    return a

samples = []
for r in mixed:
    h, a = norm(r["human_part"]), norm(r["ai_part"])
    samples.append({"group": r["parent_id"], "kind": "lai", "llm": r["llm"],
                    "human_part": h, "ai_part": fix_join(h, a)})
for r in random.sample(human, N_PURE):
    samples.append({"group": r["id"], "kind": "người", "llm": "human",
                    "human_part": norm(r["text"]), "ai_part": ""})
for r in random.sample(ai, N_PURE):
    samples.append({"group": r["parent_id"], "kind": "AI", "llm": r["llm"],
                    "human_part": "", "ai_part": norm(r["text"])})
print("Số mẫu:", dict(collections.Counter(s["kind"] for s in samples)))


# %% ============================================================
# CELL 3: Tách từ RIÊNG phần người và phần AI -> biết chính xác từ nào thuộc phần nào
# ================================================================
from underthesea import word_tokenize

cache = json.load(open(SEG_CACHE, encoding="utf-8")) if os.path.exists(SEG_CACHE) else {}
def seg_words(t):
    if not t: return []
    if t not in cache: cache[t] = word_tokenize(t, format="text")
    return cache[t].split()

for s in samples:
    hw, aw = seg_words(s["human_part"]), seg_words(s["ai_part"])
    s["words"], s["labels"], s["boundary"] = hw + aw, [0] * len(hw) + [1] * len(aw), len(hw)
json.dump(cache, open(SEG_CACHE, "w", encoding="utf-8"), ensure_ascii=False)

ex = next(s for s in samples if s["kind"] == "lai")
print("Ví dụ:", " ".join(ex["words"][:ex["boundary"]][-8:]), " ||AI>> ", " ".join(ex["words"][ex["boundary"]:][:8]))


# %% ============================================================
# CELL 4: Chia train/val/test THEO BÀI GỐC (70/15/15) – chống rò rỉ
# ================================================================
from sklearn.model_selection import GroupShuffleSplit

idx, groups = np.arange(len(samples)), [s["group"] for s in samples]
tr, tmp = next(GroupShuffleSplit(1, test_size=0.3, random_state=SEED).split(idx, groups=groups))
va_rel, te_rel = next(GroupShuffleSplit(1, test_size=0.5, random_state=SEED).split(
                      tmp, groups=[groups[i] for i in tmp]))
train = [samples[i] for i in tr]; val = [samples[i] for i in tmp[va_rel]]; test = [samples[i] for i in tmp[te_rel]]
for n, s_ in [("Train", train), ("Val", val), ("Test", test)]:
    print(f"{n}: {len(s_)} mẫu", dict(collections.Counter(x["kind"] for x in s_)))


# %% ============================================================
# CELL 5: Mã hóa – mảnh đầu của mỗi từ giữ nhãn, các mảnh sau = -100 (bỏ qua)
# ================================================================
from transformers import AutoTokenizer
from datasets import Dataset

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
piece_cache = {}
def pieces(w):
    if w not in piece_cache:
        piece_cache[w] = tokenizer.encode(w, add_special_tokens=False) or [tokenizer.unk_token_id]
    return piece_cache[w]

def encode(s):
    ids, labs, kept = [tokenizer.cls_token_id], [-100], 0
    for w, l in zip(s["words"], s["labels"]):
        p = pieces(w)
        if len(ids) + len(p) >= MAX_LEN - 1: break
        ids += p; labs += [l] + [-100] * (len(p) - 1); kept += 1
    ids.append(tokenizer.sep_token_id); labs.append(-100)
    s["kept"] = kept
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labs}

mk = lambda rows: Dataset.from_list([encode(s) for s in rows])
ds_train, ds_val, ds_test = mk(train), mk(val), mk(test)
n_cut = sum(s["kept"] < len(s["words"]) for s in train)
print(f"Token TB: {np.mean([len(x) for x in ds_train['input_ids']]):.0f} | bị cắt: {n_cut}/{len(train)}")


# %% ============================================================
# CELL 6: Tìm ranh giới + metric
#   Chọn k sao cho tổng "mâu thuẫn" nhỏ nhất: trước k nên là người, từ k trở đi nên là AI
#   (dùng xác suất p(AI) của từng từ -> mượt hơn dùng nhãn 0/1)
# ================================================================
import torch
from sklearn.metrics import f1_score

def find_boundary(p_ai):
    p_ai = np.asarray(p_ai, dtype=float)
    cost_before = np.concatenate([[0], np.cumsum(p_ai)])                    # từ trước k mà giống AI
    cost_after  = np.concatenate([np.cumsum((1 - p_ai)[::-1])[::-1], [0]])  # từ sau k mà giống người
    return int(np.argmin(cost_before + cost_after))                         # k trong [0, n]

def softmax_ai(logits):
    e = np.exp(logits - logits.max(-1, keepdims=True))
    return (e / e.sum(-1, keepdims=True))[..., 1]

def per_sample(logits, labels):
    P = softmax_ai(np.asarray(logits)); out = []
    for p, lb in zip(P, np.asarray(labels)):
        m = lb != -100
        y_w, p_w = lb[m], p[m]
        out.append((int((y_w == 0).sum()), find_boundary(p_w), y_w, (p_w >= 0.5).astype(int)))
    return out                                        # (ranh giới thật, dự đoán, nhãn từ, dự đoán từ)

def summarize(rows):
    err = np.array([abs(b - pb) for b, pb, _, _ in rows])
    y = np.concatenate([r[2] for r in rows]); p = np.concatenate([r[3] for r in rows])
    return {"mae_tu": float(err.mean()), f"acc_pm{TOL}_tu": float((err <= TOL).mean()),
            "acc_dung_tuyet_doi": float((err == 0).mean()), "f1_tung_tu": float(f1_score(y, p, zero_division=0))}

def compute_metrics(ev):
    logits, labels = ev
    return summarize(per_sample(logits, labels))


# %% ============================================================
# CELL 7: Huấn luyện
# ================================================================
from transformers import (AutoModelForTokenClassification, TrainingArguments, Trainer,
                          DataCollatorForTokenClassification, EarlyStoppingCallback, TrainerCallback)

class ClearMPSCache(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if state.global_step % 10 == 0 and torch.backends.mps.is_available(): torch.mps.empty_cache()
    def on_evaluate(self, args, state, control, **kw):
        if torch.backends.mps.is_available(): torch.mps.empty_cache()

dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Thiết bị:", dev)

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME, num_labels=2, id2label={0: "NGUOI", 1: "AI"}, label2id={"NGUOI": 0, "AI": 1})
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
    metric_for_best_model="mae_tu",
    greater_is_better=False,                 # MAE càng nhỏ càng tốt
    save_total_limit=1,
    logging_steps=20,
    seed=SEED,
    report_to="none",
    dataloader_pin_memory=False,
    dataloader_num_workers=0,
    eval_accumulation_steps=4,               # đưa kết quả đánh giá về CPU, không giữ trên GPU
)

trainer = Trainer(model=model, args=args, train_dataset=ds_train, eval_dataset=ds_val,
                  processing_class=tokenizer, data_collator=DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=64),  # ít độ dài khác nhau -> ít tốn RAM MPS
                  compute_metrics=compute_metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=2), ClearMPSCache()])
trainer.train()


# %% ============================================================
# CELL 8: Kết quả TEST + baseline + kiểm tra overfit
# ================================================================
import pandas as pd

out_te = trainer.predict(ds_test); rows_te = per_sample(out_te.predictions, out_te.label_ids)
torch.mps.empty_cache() if torch.backends.mps.is_available() else None
out_tr = trainer.predict(ds_train); rows_tr = per_sample(out_tr.predictions, out_tr.label_ids)
m_te, m_tr = summarize(rows_te), summarize(rows_tr)

print("\n===== KẾT QUẢ – MÔ HÌNH 3 (ranh giới) =====")
print(f"{'metric':<20}{'train':>9}{'test':>9}")
for k in m_te:
    print(f"{k:<20}{m_tr[k]:>9.4f}{m_te[k]:>9.4f}")

# Baseline: luôn đoán ranh giới ở giữa bài
mid = np.array([abs(len(r[2]) // 2 - r[0]) for r in rows_te])
print(f"\nBaseline 'đoán giữa bài': MAE = {mid.mean():.1f} từ | acc±{TOL} = {(mid <= TOL).mean():.3f}")

# Theo loại mẫu
df = pd.DataFrame({"kind": [s["kind"] for s in test], "llm": [s["llm"] for s in test],
                   "that": [r[0] for r in rows_te], "doan": [r[1] for r in rows_te],
                   "n_tu": [len(r[2]) for r in rows_te]})
df["lech"] = (df.that - df.doan).abs()
print("\nTheo loại mẫu:")
print(df.groupby("kind").agg(so_mau=("lech", "size"), mae=("lech", "mean"),
                             acc_pm5=("lech", lambda x: (x <= TOL).mean())).round(3))
print("\nBài lai theo LLM:")
print(df[df.kind == "lai"].groupby("llm").agg(mae=("lech", "mean"),
                             acc_pm5=("lech", lambda x: (x <= TOL).mean())).round(3))
print("  (Bài toàn-người đúng khi đoán ranh giới = cuối bài; toàn-AI đúng khi = 0)")

# log = pd.DataFrame(trainer.state.log_history)
# print("\nLoss theo epoch:")
# print(log.groupby("epoch")[["loss", "eval_loss", "eval_mae_tu"]].last().round(4))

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
# CELL 9: Xem vài ví dụ + lưu
# ================================================================
# print("\nVí dụ dự đoán (bài lai):")
# for s, (b, pb, _, _) in [(s, r) for s, r in zip(test, rows_te) if s["kind"] == "lai"][:4]:
#     w = s["words"]
#     print(f"- Thật: từ {b} | Đoán: từ {pb} | lệch {abs(b - pb)}")
#     print("   ...", " ".join(w[max(0, pb - 6):pb]), " ||AI>> ", " ".join(w[pb:pb + 6]))

# trainer.save_model(f"{OUTPUT_DIR}/best_model"); tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")
# df.to_csv(f"{OUTPUT_DIR}/test_predictions.csv", index=False)
# print(f"\nĐã lưu mô hình và dự đoán vào {OUTPUT_DIR}/")

import matplotlib.pyplot as plt

os.makedirs(OUTPUT_DIR, exist_ok=True)

df_out = df.copy()
df_out.insert(0, "stt", np.arange(1, len(df_out) + 1))

trainer.save_model(f"{OUTPUT_DIR}/best_model")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")
df_out.to_csv(f"{OUTPUT_DIR}/test_predictions.csv", index=False)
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

ax.set_title("Model 3 - Train vs Eval Loss", fontsize=12.5, fontweight="bold", color="#1e293b", pad=12)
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
    title="Model 3 - Train vs Eval Loss",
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