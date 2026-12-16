# -*- coding: utf-8 -*-
"""
MÔ HÌNH 3 – TÌM RANH GIỚI ĐOẠN AI VIẾT – XLM-R   (bộ 10k, MacBook M4 Pro – giới hạn ~16GB)
Cấu hình GIỐNG HỆT bản PhoBERT (train3_ranhgioi.py). Khác duy nhất: mô hình XLM-R,
"từ" = các chữ cách nhau bởi khoảng trắng (không tách từ), MAX_LEN 320.
Dữ liệu:  data/processed/gocAI_10k.jsonl (lai) + một ít goc_10k.jsonl (toàn người) + AI_10k.jsonl (toàn AI)
Cách làm: gán nhãn TỪNG TỪ (0 = người, 1 = AI) -> điểm chuyển nhãn = ranh giới.
Metric:   MAE (lệch bao nhiêu từ), Accuracy ±5 từ, F1 từng từ, so với baseline "đoán giữa bài".

Cài (1 lần): pip install torch transformers datasets scikit-learn pandas accelerate sentencepiece
Chạy:        caffeinate -i python train3_xlmr.py 42   (rồi 123, 2024)
"""

# %% ============================================================
# CELL 1: Cấu hình
# ================================================================
import os, sys
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.85"   # chặn trên ~16GB
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]  = "0.7"    # phải nhỏ hơn số ở trên
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json, random, re, collections
import numpy as np

DATA       = "data/processed"
FILE_MIXED = f"{DATA}/gocAI_10k.jsonl"
FILE_HUMAN = f"{DATA}/goc_10k.jsonl"
FILE_AI    = f"{DATA}/AI_10k.jsonl"
N_PURE     = 800            # số bài toàn-người và toàn-AI thêm vào (mỗi loại)

MODEL_NAME  = "FacebookAI/xlm-roberta-base"   # KHÔNG cần tách từ
MAX_LEN     = 320           # bài lai 10k dài ~140 từ (tối đa 170) -> ~200-300 token XLM-R
BATCH       = 8             # bài dài ~230 token -> batch nhỏ cho vừa 16GB
GRAD_ACC    = 4             # batch hiệu dụng = 32
EVAL_BATCH  = 16
EPOCHS      = 8             # có early stopping
LR          = 3e-5
WARMUP      = 0.1
WEIGHT_DECAY= 0.01
TOL         = 5             # cho phép lệch ±5 từ
SPLIT_SEED  = 42            # chia tập + chọn bài toàn-người/toàn-AI cố định cho mọi seed
SEED        = int(sys.argv[1]) if len(sys.argv) > 1 else 42
OUTPUT_DIR  = f"models/XLM/train3/out_xlmr_model3_seed{SEED}"
os.makedirs("results", exist_ok=True)

random.seed(SEED); np.random.seed(SEED)
rng = random.Random(SPLIT_SEED)
print(f"===== MÔ HÌNH 3 (XLM-R) | SEED {SEED} =====")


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
for r in rng.sample(human, N_PURE):
    samples.append({"group": r["id"], "kind": "người", "llm": "human",
                    "human_part": norm(r["text"]), "ai_part": ""})
for r in rng.sample(ai, N_PURE):
    samples.append({"group": r["parent_id"], "kind": "AI", "llm": r["llm"],
                    "human_part": "", "ai_part": norm(r["text"])})
print("Số mẫu:", dict(collections.Counter(s["kind"] for s in samples)))


# %% ============================================================
# CELL 3: Chia RIÊNG phần người và phần AI thành "từ" (theo khoảng trắng) -> biết từ nào thuộc phần nào
#   XLM-R không cần tách từ underthesea; mỗi chữ cách nhau bởi khoảng trắng là 1 "từ"
# ================================================================
def seg_words(t):
    return t.split() if t else []

for s in samples:
    hw, aw = seg_words(s["human_part"]), seg_words(s["ai_part"])
    s["words"], s["labels"], s["boundary"] = hw + aw, [0] * len(hw) + [1] * len(aw), len(hw)

ex = next(s for s in samples if s["kind"] == "lai")
print("Ví dụ:", " ".join(ex["words"][:ex["boundary"]][-8:]), " ||AI>> ", " ".join(ex["words"][ex["boundary"]:][:8]))


# %% ============================================================
# CELL 4: Chia train/val/test THEO BÀI GỐC (70/15/15) – chống rò rỉ
# ================================================================
from sklearn.model_selection import GroupShuffleSplit

idx, groups = np.arange(len(samples)), [s["group"] for s in samples]
tr, tmp = next(GroupShuffleSplit(1, test_size=0.3, random_state=SPLIT_SEED).split(idx, groups=groups))
va_rel, te_rel = next(GroupShuffleSplit(1, test_size=0.5, random_state=SPLIT_SEED).split(
                      tmp, groups=[groups[i] for i in tmp]))
train = [samples[i] for i in tr]; val = [samples[i] for i in tmp[va_rel]]; test = [samples[i] for i in tmp[te_rel]]
for n, s_ in [("Train", train), ("Val", val), ("Test", test)]:
    print(f"{n}: {len(s_)} mẫu", dict(collections.Counter(x["kind"] for x in s_)))


# %% ============================================================
# CELL 5: Mã hóa – mảnh đầu của mỗi từ giữ nhãn, các mảnh sau = -100 (bỏ qua)
# ================================================================
from transformers import AutoTokenizer
from datasets import Dataset

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)        # tokenizer "fast" -> biết token nào thuộc từ nào

def encode(s):
    enc = tokenizer(s["words"], is_split_into_words=True, truncation=True, max_length=MAX_LEN)
    labs, prev, kept = [], None, set()
    for wid in enc.word_ids():
        if wid is None or wid == prev:
            labs.append(-100)                    # token đặc biệt / mảnh sau của cùng 1 từ
        else:
            labs.append(s["labels"][wid]); kept.add(wid)
        prev = wid
    s["kept"] = len(kept)
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labs}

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

print(f"\n===== KẾT QUẢ – MÔ HÌNH 3 XLM-R (ranh giới, seed {SEED}) =====")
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

log = pd.DataFrame(trainer.state.log_history)
print("\nLoss theo epoch:")
print(log.groupby("epoch")[["loss", "eval_loss", "eval_mae_tu"]].last().round(4))


# %% ============================================================
# CELL 9: Xem vài ví dụ + lưu
# ================================================================
print("\nVí dụ dự đoán (bài lai):")
for s, (b, pb, _, _) in [(s, r) for s, r in zip(test, rows_te) if s["kind"] == "lai"][:4]:
    w = s["words"]
    print(f"- Thật: từ {b} | Đoán: từ {pb} | lệch {abs(b - pb)}")
    print("   ...", " ".join(w[max(0, pb - 6):pb]), " ||AI>> ", " ".join(w[pb:pb + 6]))

trainer.save_model(f"{OUTPUT_DIR}/best_model"); tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")
df.to_csv(f"{OUTPUT_DIR}/test_predictions.csv", index=False)
json.dump({"seed": SEED, "test": m_te, "train": m_tr,
           "baseline_mid": {"mae_tu": float(mid.mean()), f"acc_pm{TOL}_tu": float((mid <= TOL).mean())}},
          open(f"results/xlmr_model3_seed{SEED}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\nĐã lưu mô hình vào {OUTPUT_DIR}/ và kết quả vào results/xlmr_model3_seed{SEED}.json")

# --- Vẽ đồ thị mềm mại, bo tròn, chuẩn thang đo (PNG + HTML) ---
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 1. Tạo sẵn 2 thư mục con ngay đầu CELL 10
IMG_DIR = f"{OUTPUT_DIR}/image"
HTML_DIR = f"{OUTPUT_DIR}/html"
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(HTML_DIR, exist_ok=True)

tr_raw = log[log["loss"].notna()].copy()
tr_raw["epoch_int"] = np.ceil(tr_raw["epoch"]).astype(int)
tr_ep = tr_raw.groupby("epoch_int", as_index=False)["loss"].mean()

va_ep = log[log["eval_loss"].notna()].copy()
va_ep["epoch_int"] = np.round(va_ep["epoch"]).astype(int)

def smooth_xy(x, y, n=200):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3:
        return x, y
    xs = np.linspace(x.min(), x.max(), n)
    ys = PchipInterpolator(x, y)(xs)
    return xs, ys

def style_ax(ax, title, xlabel, ylabel):
    ax.set_facecolor("#ffffff")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#1e293b", pad=12)
    ax.set_xlabel(xlabel, fontsize=10, color="#475569", labelpad=6)
    ax.set_ylabel(ylabel, fontsize=10, color="#475569", labelpad=6)
    ax.tick_params(colors="#64748b", labelsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cbd5e1")
        ax.spines[sp].set_linewidth(0.9)
    ax.grid(True, linestyle="--", linewidth=0.75, color="#cbd5e1", alpha=0.6)

# --- Xuất ảnh tĩnh PNG ---
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)
fig.patch.set_facecolor("#f8fafc")

# Khung trái: Train vs Eval Loss
xs, ys = smooth_xy(tr_ep["epoch_int"], tr_ep["loss"])
ax1.plot(xs, ys, color="#3b82f6", lw=2.6, alpha=0.9)
ax1.plot(tr_ep["epoch_int"], tr_ep["loss"], linestyle="None", marker="o", markersize=8.5,
         markerfacecolor="#2563eb", markeredgecolor="#ffffff", markeredgewidth=1.8,
         label="Train Loss (TB epoch)", zorder=4)

xs, ys = smooth_xy(va_ep["epoch_int"], va_ep["eval_loss"])
ax1.plot(xs, ys, color="#f97316", lw=2.6, alpha=0.9)
ax1.plot(va_ep["epoch_int"], va_ep["eval_loss"], linestyle="None", marker="s", markersize=8.5,
         markerfacecolor="#ea580c", markeredgecolor="#ffffff", markeredgewidth=1.8,
         label="Eval Loss (cuối epoch)", zorder=4)

style_ax(ax1, f"XLM-R Model 3 (Seed {SEED}) – Train vs Eval Loss", "Epoch", "Loss")
ax1.set_xticks(va_ep["epoch_int"])
ax1.set_ylim(bottom=0)
ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=9)

# Khung phải: Eval MAE (tách riêng trục tung đơn vị từ)
xs, ys = smooth_xy(va_ep["epoch_int"], va_ep["eval_mae_tu"])
ax2.plot(xs, ys, color="#8b5cf6", lw=2.6, alpha=0.95)
ax2.fill_between(xs, 0, ys, color="#8b5cf6", alpha=0.08)
ax2.plot(va_ep["epoch_int"], va_ep["eval_mae_tu"], linestyle="None", marker="D", markersize=8.0,
         markerfacecolor="#7c3aed", markeredgecolor="#ffffff", markeredgewidth=1.8,
         label="Eval MAE (số từ)", zorder=4)
for x, y in zip(va_ep["epoch_int"], va_ep["eval_mae_tu"]):
    ax2.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 9),
                 ha="center", fontsize=8.5, fontweight="bold", color="#5b21b6")

style_ax(ax2, f"XLM-R Model 3 (Seed {SEED}) – Sai số ranh giới (MAE)", "Epoch", "Sai số trung bình (từ)")
ax2.set_xticks(va_ep["epoch_int"])
ax2.set_ylim(bottom=0, top=max(va_ep["eval_mae_tu"]) * 1.22)
ax2.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=9)

plt.tight_layout(pad=1.8)
plt.savefig(f"{IMG_DIR}/Do_Thi.png", dpi=160, facecolor=fig.get_facecolor())
plt.close()

# Biểu đồ phân tán Ranh giới thật vs Dự đoán (tỷ lệ 1:1 vuông góc tuyệt đối, nút tròn viền trắng)
lai_df = df[df["kind"] == "lai"]
fig, ax = plt.subplots(figsize=(6.4, 6.0), dpi=160)
fig.patch.set_facecolor("#f8fafc")
style_ax(ax, f"XLM-R Model 3 (Seed {SEED}) – Ranh giới Thật vs Dự đoán",
         "Vị trí ranh giới thật (từ thứ k)", "Vị trí mô hình dự đoán (từ thứ k)")

ax.scatter(lai_df["that"], lai_df["doan"], alpha=0.55, s=34, color="#3b82f6",
           edgecolors="#ffffff", linewidths=0.6, label="Mẫu kiểm thử (lai)", zorder=3)
max_pos = max(lai_df["that"].max(), lai_df["doan"].max()) + 5
ax.plot([0, max_pos], [0, max_pos], color="#ef4444", linestyle="--", lw=2.0,
        label="Chuẩn xác 100% (y = x)", zorder=4)
ax.fill_between([0, max_pos], [max(0, -TOL), max_pos - TOL], [TOL, max_pos + TOL],
                color="#ef4444", alpha=0.08, label=f"Vùng cho phép ±{TOL} từ")

ax.set_xlim(0, max_pos)
ax.set_ylim(0, max_pos)
ax.set_aspect("equal", adjustable="box")
ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=9, loc="upper left")
plt.tight_layout(pad=1.5)
plt.savefig(f"{IMG_DIR}/Do_Thi_RanhGioi.png", dpi=160, facecolor=fig.get_facecolor())
plt.close()

# --- Xuất đồ thị tương tác HTML ---
fig_html = make_subplots(
    rows=1, cols=2,
    subplot_titles=(f"XLM-R Model 3 (Seed {SEED}) – Train vs Eval Loss",
                    f"XLM-R Model 3 (Seed {SEED}) – Sai số ranh giới (MAE)")
)

fig_html.add_trace(go.Scatter(
    x=tr_ep["epoch_int"], y=tr_ep["loss"], mode="lines+markers",
    name="Train Loss (TB epoch)", line=dict(color="#3b82f6", width=3, shape="spline", smoothing=0.8),
    marker=dict(size=10, color="#2563eb", line=dict(color="#ffffff", width=2)),
    hovertemplate="Epoch %{x}<br>Train Loss: %{y:.4f}<extra></extra>"
), row=1, col=1)

fig_html.add_trace(go.Scatter(
    x=va_ep["epoch_int"], y=va_ep["eval_loss"], mode="lines+markers",
    name="Eval Loss (cuối epoch)", line=dict(color="#f97316", width=3, shape="spline", smoothing=0.8),
    marker=dict(symbol="square", size=10, color="#ea580c", line=dict(color="#ffffff", width=2)),
    hovertemplate="Epoch %{x}<br>Eval Loss: %{y:.4f}<extra></extra>"
), row=1, col=1)

fig_html.add_trace(go.Scatter(
    x=va_ep["epoch_int"], y=va_ep["eval_mae_tu"], mode="lines+markers+text",
    name="Eval MAE (số từ)", text=[f"{v:.2f}" for v in va_ep["eval_mae_tu"]], textposition="top center",
    line=dict(color="#8b5cf6", width=3, shape="spline", smoothing=0.8),
    fill="tozeroy", fillcolor="rgba(139, 92, 246, 0.08)",
    marker=dict(symbol="diamond", size=10, color="#7c3aed", line=dict(color="#ffffff", width=2)),
    hovertemplate="Epoch %{x}<br>MAE: %{y:.2f} từ<extra></extra>"
), row=1, col=2)

fig_html.update_xaxes(title_text="Epoch", dtick=1, gridcolor="#e2e8f0", row=1, col=1)
fig_html.update_xaxes(title_text="Epoch", dtick=1, gridcolor="#e2e8f0", row=1, col=2)
fig_html.update_yaxes(title_text="Loss", rangemode="tozero", gridcolor="#e2e8f0", row=1, col=1)
fig_html.update_yaxes(title_text="Sai số trung bình (từ)", range=[0, max(va_ep["eval_mae_tu"]) * 1.22], gridcolor="#e2e8f0", row=1, col=2)

fig_html.update_layout(template="plotly_white", hovermode="x unified", height=460,
                       paper_bgcolor="#f8fafc", plot_bgcolor="#ffffff",
                       legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1))
fig_html.write_html(f"{HTML_DIR}/Do_Thi.html", include_plotlyjs="cdn")

fig_rg_html = go.Figure()
fig_rg_html.add_trace(go.Scatter(
    x=lai_df["that"], y=lai_df["doan"], mode="markers", name="Mẫu kiểm thử (lai)",
    marker=dict(color="#3b82f6", size=7, opacity=0.6, line=dict(color="#ffffff", width=0.8)),
    customdata=np.stack((lai_df["llm"], lai_df["lech"]), axis=-1),
    hovertemplate="Model: %{customdata[0]}<br>Thật: từ %{x}<br>Đoán: từ %{y}<br>Lệch: %{customdata[1]} từ<extra></extra>"
))
fig_rg_html.add_trace(go.Scatter(
    x=[0, max_pos], y=[0, max_pos], mode="lines", name="Chuẩn xác 100% (y = x)",
    line=dict(color="#ef4444", width=2.2, dash="dash")
))
fig_rg_html.update_layout(
    title=f"XLM-R Model 3 (Seed {SEED}) – Ranh giới Thật vs Dự đoán",
    xaxis_title="Vị trí ranh giới thật (từ thứ k)",
    yaxis_title="Vị trí mô hình dự đoán (từ thứ k)",
    xaxis=dict(range=[0, max_pos], gridcolor="#e2e8f0"),
    yaxis=dict(range=[0, max_pos], scaleanchor="x", scaleratio=1, gridcolor="#e2e8f0"),
    paper_bgcolor="#f8fafc", plot_bgcolor="#ffffff", template="plotly_white", width=650, height=620
)
fig_rg_html.write_html(f"{HTML_DIR}/Do_Thi_RanhGioi.html", include_plotlyjs="cdn")
print(f"Đã lưu đồ thị PNG và HTML bo tròn mềm mại vào {OUTPUT_DIR}/")

# --- BỔ SUNG BIỂU ĐỒ TỔNG HỢP CHỈ SỐ VALIDATION CHO MODEL 3 (PNG + HTML) ---
MODEL3_TITLE = f"XLM-R Model 3 (Seed {SEED})" if "SEED" in globals() and "XLM" in OUTPUT_DIR else "Mô hình 3"
acc_pm_col = f"eval_acc_pm{TOL}_tu"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=160)
fig.patch.set_facecolor("#f8fafc")

# Khung trái: Sai số MAE (đơn vị: từ - càng thấp càng tốt)
xs, ys = smooth_xy(va_ep["epoch_int"], va_ep["eval_mae_tu"])
ax1.plot(xs, ys, color="#8b5cf6", lw=2.6, alpha=0.95)
ax1.fill_between(xs, 0, ys, color="#8b5cf6", alpha=0.08)
ax1.plot(va_ep["epoch_int"], va_ep["eval_mae_tu"], linestyle="None", marker="D", markersize=8.0,
         markerfacecolor="#7c3aed", markeredgecolor="#ffffff", markeredgewidth=1.8, label="MAE (số từ)", zorder=4)
for x, y in zip(va_ep["epoch_int"], va_ep["eval_mae_tu"]):
    ax1.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8),
                 ha="center", fontsize=8.5, fontweight="bold", color="#5b21b6")

style_ax(ax1, f"{MODEL3_TITLE} – Sai số ranh giới Validation (MAE)", "Epoch", "Sai số trung bình (từ)")
ax1.set_xticks(va_ep["epoch_int"])
ax1.set_ylim(0, max(va_ep["eval_mae_tu"]) * 1.25)
ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=9)

# Khung phải: Các chỉ số độ chính xác & F1 (thang 0 -> 1 - càng cao càng tốt)
m3_pos = [
    (acc_pm_col, f"Accuracy ±{TOL} từ", "#2563eb", "o"),
    ("eval_acc_dung_tuyet_doi", "Accuracy đúng tuyệt đối", "#0891b2", "s"),
    ("eval_f1_tung_tu", "F1 từng từ", "#059669", "^"),
]
for col_name, label, color, mk_style in m3_pos:
    if col_name in va_ep.columns:
        xs, ys = smooth_xy(va_ep["epoch_int"], va_ep[col_name])
        ax2.plot(xs, ys, color=color, lw=2.4, alpha=0.9)
        ax2.plot(va_ep["epoch_int"], va_ep[col_name], linestyle="None", marker=mk_style, markersize=8.0,
                 markerfacecolor=color, markeredgecolor="#ffffff", markeredgewidth=1.6, label=label, zorder=4)

style_ax(ax2, f"{MODEL3_TITLE} – Độ chính xác & F1 Validation", "Epoch", "Giá trị (0 – 1)")
ax2.set_xticks(va_ep["epoch_int"])
ax2.set_ylim(0, 1.08)
ax2.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.5, loc="lower right")

plt.tight_layout(pad=1.8)
plt.savefig(f"{IMG_DIR}/Do_Thi_Validation.png", dpi=160, facecolor=fig.get_facecolor())
plt.close()

fig_val_html = make_subplots(rows=1, cols=2, subplot_titles=(
    f"{MODEL3_TITLE} – Sai số ranh giới Validation (MAE)",
    f"{MODEL3_TITLE} – Độ chính xác & F1 Validation"
))
fig_val_html.add_trace(go.Scatter(
    x=va_ep["epoch_int"], y=va_ep["eval_mae_tu"], mode="lines+markers+text", name="MAE (số từ)",
    text=[f"{v:.2f}" for v in va_ep["eval_mae_tu"]], textposition="top center",
    line=dict(color="#8b5cf6", width=3, shape="spline", smoothing=0.8),
    fill="tozeroy", fillcolor="rgba(139, 92, 246, 0.08)",
    marker=dict(symbol="diamond", size=10, color="#7c3aed", line=dict(color="#ffffff", width=2))
), row=1, col=1)
for col_name, label, color, _ in m3_pos:
    if col_name in va_ep.columns:
        fig_val_html.add_trace(go.Scatter(
            x=va_ep["epoch_int"], y=va_ep[col_name], mode="lines+markers", name=label,
            line=dict(color=color, width=2.6, shape="spline", smoothing=0.8),
            marker=dict(size=9, color=color, line=dict(color="#ffffff", width=1.6))
        ), row=1, col=2)
fig_val_html.update_xaxes(title_text="Epoch", dtick=1, gridcolor="#e2e8f0")
fig_val_html.update_yaxes(title_text="Sai số trung bình (từ)", range=[0, max(va_ep["eval_mae_tu"]) * 1.25], gridcolor="#e2e8f0", row=1, col=1)
fig_val_html.update_yaxes(title_text="Giá trị (0 – 1)", range=[0, 1.08], gridcolor="#e2e8f0", row=1, col=2)
fig_val_html.update_layout(template="plotly_white", hovermode="x unified", height=480, paper_bgcolor="#f8fafc", plot_bgcolor="#ffffff",
                           legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5))
fig_val_html.write_html(f"{HTML_DIR}/Do_Thi_Validation.html", include_plotlyjs="cdn")